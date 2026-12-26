use std::any::Any;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::thread::{self};

use tokio::sync::mpsc;
use tokio::sync::watch;

use super::event::TokenEvent;
use super::event::unix_now_s;
use super::kv::KvCapacity;
use super::kv::KvPrefix;
use super::kv::SubmittedRequest;
use super::request::GenerateRequest;
use super::wiring::RequestFeatures;
use crate::parallel::ParallelConfig;

/// Launch-time options for building an engine: GPU placement, parallel
/// topology, collective backend, graph capture toggle, seed. Consumed once by
/// the model crate's `start_engine` / `launch`; [`EngineHandle`] is what the
/// frontend holds afterwards.
#[derive(Clone, Debug)]
pub struct EngineLoadOptions {
    pub enable_cuda_graph: bool,
    pub device_ordinals: Vec<usize>,
    pub parallel_config: Option<ParallelConfig>,
    pub ep_backend: EpBackend,
    pub seed: u64,
}

impl Default for EngineLoadOptions {
    fn default() -> Self {
        Self {
            enable_cuda_graph: true,
            device_ordinals: vec![0],
            parallel_config: None,
            ep_backend: EpBackend::Nccl,
            seed: 42,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum EpBackend {
    #[default]
    Nccl,
    DeepEp,
}

use super::metrics::SchedulerMetrics;

#[derive(Clone)]
pub struct EngineHandle {
    inner: Arc<EngineInner>,
    servable_len: Option<u32>,
    /// KV pool capacity in blocks + block size, or `None` if the engine did not
    /// report it. See [`KvCapacity`].
    kv_capacity: Option<KvCapacity>,
    /// Request features this engine honours; anything left `false` is refused
    /// before reaching the scheduler.
    features: RequestFeatures,
    /// One optional live-load feed per scheduler partition. A normal engine
    /// has one partition; a data-parallel engine exposes one per logical DP
    /// rank. Each handle clone owns cloned receivers and `watch` fans out.
    metrics_watches: Vec<Option<watch::Receiver<SchedulerMetrics>>>,
}

struct EngineInner {
    /// One submit channel per scheduler partition (logical DP rank). A
    /// single-partition engine holds exactly one sender.
    submit_txs: Vec<mpsc::UnboundedSender<SubmittedRequest>>,
    join_handles: Vec<JoinHandle<()>>,
}

impl EngineHandle {
    pub fn new(submit_tx: mpsc::UnboundedSender<SubmittedRequest>) -> Self {
        Self::from_parts(vec![submit_tx], Vec::new())
    }

    /// Construct a handle that owns the engine thread shutdown.
    ///
    /// Dropping the last handle clone closes the submit channel and then waits
    /// for the thread to return. That final drop may block until in-flight
    /// generation and backend teardown finish.
    pub fn new_with_join_handle(
        submit_tx: mpsc::UnboundedSender<SubmittedRequest>,
        join_handle: JoinHandle<()>,
    ) -> Self {
        Self::from_parts(vec![submit_tx], vec![join_handle])
    }

    /// Construct a multi-partition handle: one submit channel and one owned
    /// engine thread per logical scheduler partition (e.g. one autonomous
    /// engine per DP rank). [`Self::submit`] routes by the request's
    /// `data_parallel_rank`; unbound requests go to the least-loaded
    /// partition (waiting requests weigh 4x, the vLLM DP policy).
    ///
    /// Dropping the last handle clone closes every channel and joins every
    /// thread in partition order.
    pub fn new_with_join_handles(
        submit_txs: Vec<mpsc::UnboundedSender<SubmittedRequest>>,
        join_handles: Vec<JoinHandle<()>>,
    ) -> Self {
        assert!(
            !submit_txs.is_empty(),
            "an engine must expose at least one scheduler partition"
        );
        Self::from_parts(submit_txs, join_handles)
    }

    fn from_parts(
        submit_txs: Vec<mpsc::UnboundedSender<SubmittedRequest>>,
        join_handles: Vec<JoinHandle<()>>,
    ) -> Self {
        Self {
            inner: Arc::new(EngineInner {
                submit_txs,
                join_handles,
            }),
            servable_len: None,
            kv_capacity: None,
            features: RequestFeatures::default(),
            metrics_watches: vec![None],
        }
    }

    #[must_use]
    pub fn with_servable_len(mut self, servable_len: u32) -> Self {
        self.servable_len = Some(servable_len);
        self
    }

    pub fn servable_len(&self) -> Option<u32> {
        self.servable_len
    }

    #[must_use]
    pub fn with_kv_capacity(mut self, kv_capacity: KvCapacity) -> Self {
        self.kv_capacity = Some(kv_capacity);
        self
    }

    /// KV pool capacity, if the engine reported it. A batch whose per-request
    /// block footprint exceeds [`KvCapacity::total_blocks`] cannot be resident
    /// at once.
    pub(crate) fn kv_capacity(&self) -> Option<KvCapacity> {
        self.kv_capacity
    }

    /// Declare the request features this engine honours. The frontend bridge and
    /// [`Self::submit`] refuse the rest before they reach the scheduler.
    #[must_use]
    pub fn with_features(mut self, features: RequestFeatures) -> Self {
        self.features = features;
        self
    }

    /// Request features this engine honours.
    pub(crate) fn features(&self) -> RequestFeatures {
        self.features
    }

    /// Attach one load feed per logical scheduler partition.
    ///
    /// The vector is also the engine's frontend-visible DP topology, so an
    /// empty vector is an invalid engine rather than a single partition with
    /// missing metrics.
    #[must_use]
    pub fn with_metrics_watches(
        mut self,
        metrics_watches: Vec<watch::Receiver<SchedulerMetrics>>,
    ) -> Self {
        assert!(
            !metrics_watches.is_empty(),
            "an engine must expose at least one scheduler partition"
        );
        self.metrics_watches = metrics_watches.into_iter().map(Some).collect();
        self
    }

    /// Number of logical scheduler partitions exposed to the frontend.
    pub(crate) fn scheduler_partition_count(&self) -> usize {
        self.metrics_watches.len()
    }

    /// A receiver for one partition's live load, if it wired one. Awaiting
    /// [`watch::Receiver::changed`] wakes once per scheduler step under load and
    /// stays quiet when idle, so a consumer republishes on real change rather
    /// than polling. `None` if the partition does not report a load feed or the
    /// index is outside the engine topology.
    pub(crate) fn metrics_watch_for(
        &self,
        partition: usize,
    ) -> Option<watch::Receiver<SchedulerMetrics>> {
        self.metrics_watches.get(partition)?.clone()
    }

    /// Single-partition compatibility accessor.
    pub fn metrics_watch(&self) -> Option<watch::Receiver<SchedulerMetrics>> {
        self.metrics_watch_for(0)
    }

    /// Submit an unresolved request: no KV-prefix resolution ran for it, so
    /// the scheduler receives [`KvPrefix::none`] and prefills from its own
    /// GPU prefix match alone. See [`Self::submit_resolved`].
    #[allow(clippy::result_large_err)]
    pub fn submit(
        &self,
        req: GenerateRequest,
    ) -> std::result::Result<(), mpsc::error::SendError<GenerateRequest>> {
        self.submit_resolved(req, KvPrefix::none())
    }

    /// Submit a request together with its KV-prefix resolution. Routing is by
    /// the request's `data_parallel_rank` (unbound requests go to the
    /// least-loaded partition), so the caller that resolved the prefix must
    /// have bound the request to the rank it resolved against.
    #[allow(clippy::result_large_err)]
    fn submit_resolved(
        &self,
        req: GenerateRequest,
        kv_prefix: KvPrefix,
    ) -> std::result::Result<(), mpsc::error::SendError<GenerateRequest>> {
        if let Some(reason) = self.features.refusal(
            &req.params,
            req.kv_transfer_params.as_ref(),
            req.logprobs,
            req.prompt_logprobs,
        ) {
            reject_at_submit(&req, reason.to_string());
            return Ok(());
        }
        // A resolved prefix binds the request: its hold pins blocks on
        // the rank it resolved against, so that rank wins the routing.
        // A caller-bound rank that disagrees is a caller bug.
        let partition = match (kv_prefix.rank(), req.data_parallel_rank) {
            (Some(resolved), bound) => {
                debug_assert!(
                    bound.is_none_or(|b| b == resolved),
                    "request bound to rank {bound:?} but its prefix resolved on rank {resolved}"
                );
                resolved
            }
            (None, Some(bound)) => bound,
            (None, None) => self.least_loaded_partition(),
        };
        if let Some(submit_tx) = self.inner.submit_txs.get(partition) {
            return submit_tx
                .send((req, kv_prefix))
                .map_err(|err| mpsc::error::SendError(err.0.0));
        }
        // An out-of-range rank is a caller error, not an engine
        // failure: answer the request instead of failing the submit.
        reject_at_submit(
            &req,
            format!(
                "data_parallel_rank {partition} is outside 0..{}",
                self.inner.submit_txs.len()
            ),
        );
        Ok(())
    }

    /// Placement for an unbound request: the partition with the lowest
    /// waiting-weighted load (`running + 4 × waiting`, the same weight the
    /// vLLM DP load balancer uses), ties to the lowest index. Scores come
    /// from the partitions' load watches; a partition without a feed scores
    /// zero, so the single-partition degenerate always returns 0.
    fn least_loaded_partition(&self) -> usize {
        self.inner
            .submit_txs
            .iter()
            .enumerate()
            .min_by_key(|(partition, _)| {
                let score = self
                    .metrics_watches
                    .get(*partition)
                    .and_then(Option::as_ref)
                    .map_or(0, |watch| {
                        let snapshot = watch.borrow();
                        snapshot.num_running_reqs + 4 * snapshot.num_waiting_reqs
                    });
                (score, *partition)
            })
            .map_or(0, |(partition, _)| partition)
    }
}

pub fn panic_message(payload: &dyn Any) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("<non-string panic payload>")
}

/// Answer a request the handle cannot hand to a scheduler with the standard
/// Scheduled → Rejected pair — the same surface a model scheduler's admission
/// rejection produces.
fn reject_at_submit(req: &GenerateRequest, message: String) {
    let queued_at_unix_s = req.queued_at_unix_s.unwrap_or_else(unix_now_s);
    let _ = req.token_tx.send(TokenEvent::Scheduled {
        queued_at_unix_s,
        scheduled_at_unix_s: unix_now_s(),
        prompt_tokens: req.prompt_tokens.len(),
        cached_tokens: 0,
    });
    let _ = req.token_tx.send(TokenEvent::Rejected {
        message,
        prompt_tokens: req.prompt_tokens.len(),
        completion_tokens: 0,
    });
}

impl Drop for EngineInner {
    fn drop(&mut self) {
        self.submit_txs.clear();
        for join_handle in self.join_handles.drain(..) {
            if join_handle.thread().id() != thread::current().id() {
                if let Err(panic) = join_handle.join() {
                    log::warn!(
                        "engine thread panicked during shutdown: {}",
                        panic_message(panic.as_ref())
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;
    use std::thread;

    use super::*;
    use crate::engine::TokenSink;
    use crate::engine::TokenStreamReceiver;
    use crate::sampler::SamplingParams;

    #[test]
    fn joins_owned_thread_after_last_handle_drop() {
        let (submit_tx, mut submit_rx) = mpsc::unbounded_channel::<SubmittedRequest>();
        let exited = Arc::new(AtomicBool::new(false));
        let thread_exited = Arc::clone(&exited);
        let join_handle = thread::spawn(move || {
            while submit_rx.blocking_recv().is_some() {}
            thread_exited.store(true, Ordering::SeqCst);
        });
        let handle = EngineHandle::new_with_join_handle(submit_tx, join_handle);
        let clone = handle.clone();

        drop(handle);
        assert!(!exited.load(Ordering::SeqCst));

        drop(clone);
        assert!(exited.load(Ordering::SeqCst));
    }

    fn routed_request(rank: Option<usize>) -> (GenerateRequest, TokenStreamReceiver) {
        let (token_tx, token_rx) = TokenSink::standalone();
        (
            GenerateRequest {
                request_id: None,
                queued_at_unix_s: None,
                trace_parent: None,
                data_parallel_rank: rank,
                prompt_tokens: vec![1],
                params: SamplingParams::default(),
                max_tokens: 1,
                lora_adapter: None,
                kv_transfer_params: None,
                token_tx,
                logprobs: None,
                prompt_logprobs: None,
            },
            token_rx,
        )
    }

    #[test]
    fn multi_partition_submit_routes_by_bound_rank() {
        let (tx0, mut rx0) = mpsc::unbounded_channel::<SubmittedRequest>();
        let (tx1, mut rx1) = mpsc::unbounded_channel::<SubmittedRequest>();
        let handle = EngineHandle::new_with_join_handles(vec![tx0, tx1], Vec::new());

        let (req, _events) = routed_request(Some(1));
        handle.submit(req).expect("submit");
        assert!(rx0.try_recv().is_err());
        let (routed, kv_prefix) = rx1.try_recv().expect("routed to rank 1");
        assert_eq!(routed.prompt_tokens, [1]);
        assert_eq!(kv_prefix.hit_tokens(), 0);
    }

    #[test]
    fn multi_partition_submit_places_unbound_on_the_least_loaded() {
        let (tx0, mut rx0) = mpsc::unbounded_channel::<SubmittedRequest>();
        let (tx1, mut rx1) = mpsc::unbounded_channel::<SubmittedRequest>();
        let (load_tx0, load_rx0) = watch::channel(SchedulerMetrics {
            num_running_reqs: 2,
            ..SchedulerMetrics::default()
        });
        let (_load_tx1, load_rx1) = watch::channel(SchedulerMetrics {
            num_waiting_reqs: 1,
            ..SchedulerMetrics::default()
        });
        let handle = EngineHandle::new_with_join_handles(vec![tx0, tx1], Vec::new())
            .with_metrics_watches(vec![load_rx0, load_rx1]);

        // Scores are running + 4 × waiting: rank 0 scores 2, rank 1 scores 4.
        let (req, _events) = routed_request(None);
        handle.submit(req).expect("submit");
        assert!(rx0.try_recv().is_ok());
        assert!(rx1.try_recv().is_err());

        // Rank 0 rises to 6 running while rank 1 still waits 1: 4 < 6, so the
        // next unbound request tips to rank 1.
        load_tx0.send_replace(SchedulerMetrics {
            num_running_reqs: 6,
            ..SchedulerMetrics::default()
        });
        let (req, _events) = routed_request(None);
        handle.submit(req).expect("submit");
        assert!(rx1.try_recv().is_ok());
    }

    #[test]
    fn multi_partition_out_of_range_rank_is_rejected_not_dropped() {
        let (tx0, _rx0) = mpsc::unbounded_channel::<SubmittedRequest>();
        let handle = EngineHandle::new_with_join_handles(vec![tx0], Vec::new());

        let (req, mut events) = routed_request(Some(7));
        handle
            .submit(req)
            .expect("out-of-range is answered, not an error");
        assert!(matches!(
            events.try_recv().map(|(_, event)| event),
            Ok(TokenEvent::Scheduled { .. })
        ));
        assert!(matches!(
            events.try_recv().map(|(_, event)| event),
            Ok(TokenEvent::Rejected { ref message, .. }) if message.contains("outside 0..1")
        ));
    }

    #[test]
    fn undeclared_feature_is_rejected_at_submit() {
        let (tx, mut rx) = mpsc::unbounded_channel::<SubmittedRequest>();
        let handle = EngineHandle::new(tx);

        let (mut req, mut events) = routed_request(None);
        req.params.temperature = 0.8;
        handle.submit(req).expect("a refusal is an answer");
        assert!(rx.try_recv().is_err(), "the scheduler must not see it");
        assert!(matches!(
            events.try_recv().map(|(_, event)| event),
            Ok(TokenEvent::Scheduled { .. })
        ));
        assert!(matches!(
            events.try_recv().map(|(_, event)| event),
            Ok(TokenEvent::Rejected { ref message, .. }) if message.contains("sampling")
        ));

        let (req, _events) = routed_request(None);
        handle.submit(req).expect("submit");
        assert!(rx.try_recv().is_ok());
    }

    #[test]
    fn multi_partition_drop_joins_every_thread() {
        let exited: Vec<_> = (0..3).map(|_| Arc::new(AtomicBool::new(false))).collect();
        let (txs, joins): (Vec<_>, Vec<_>) = exited
            .iter()
            .map(|flag| {
                let (tx, mut rx) = mpsc::unbounded_channel::<SubmittedRequest>();
                let flag = Arc::clone(flag);
                let join = thread::spawn(move || {
                    while rx.blocking_recv().is_some() {}
                    flag.store(true, Ordering::SeqCst);
                });
                (tx, join)
            })
            .unzip();
        let handle = EngineHandle::new_with_join_handles(txs, joins);
        drop(handle);
        for flag in &exited {
            assert!(flag.load(Ordering::SeqCst));
        }
    }

    #[test]
    fn metrics_watches_define_scheduler_partitions() {
        let (submit_tx, _submit_rx) = mpsc::unbounded_channel::<SubmittedRequest>();
        let (_load_tx0, load_rx0) = watch::channel(SchedulerMetrics {
            num_running_reqs: 1,
            ..SchedulerMetrics::default()
        });
        let (_load_tx1, load_rx1) = watch::channel(SchedulerMetrics {
            num_waiting_reqs: 2,
            ..SchedulerMetrics::default()
        });
        let handle = EngineHandle::new(submit_tx).with_metrics_watches(vec![load_rx0, load_rx1]);

        assert_eq!(handle.scheduler_partition_count(), 2);
        assert_eq!(
            handle
                .metrics_watch_for(0)
                .expect("rank 0 watch")
                .borrow()
                .num_running_reqs,
            1
        );
        assert_eq!(
            handle
                .metrics_watch_for(1)
                .expect("rank 1 watch")
                .borrow()
                .num_waiting_reqs,
            2
        );
        assert!(handle.metrics_watch_for(2).is_none());
    }
}
