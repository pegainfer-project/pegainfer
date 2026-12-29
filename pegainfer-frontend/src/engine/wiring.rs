//! Wiring between one frontend and one scheduler, plus the engine bundle a
//! model line hands back from `launch`.
//!
//! Both ends of a scheduler are minted together by [`scheduler_pair`], so a
//! model crate cannot cross-wire or forget a line: the scheduler side arrives
//! as one [`SchedulerBackend`] value, the frontend side as one
//! [`SchedulerHandle`]. Channel choices per direction: the submit channel is
//! crossbeam (sync consumer on the scheduler thread; senders never block on
//! unbounded channels), the step stream is tokio (async consumer in the
//! protocol stack; the sync producer's send never blocks either), metrics are
//! a shared cell, with changes signaled on the step stream (see
//! [`super::StepOutputs`]).
//!
//! How many schedulers an engine runs and what each one means (DP replicas,
//! anything else) is the model line's decision; the contract carries the
//! collection and attaches no rank semantics to it. Placement across
//! schedulers is frontend policy.

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Instant;

use tokio_util::sync::CancellationToken;
use tokio_util::sync::DropGuard;
use tokio_util::sync::WaitForCancellationFuture;

use super::control::LoraClient;
use super::kv::KvCapacity;
use super::ledger::RequestLedger;
use super::metrics::SchedulerMetrics;
use super::request_lifecycle::RequestControl;
use super::request_lifecycle::RequestEnvelope;
use super::request_lifecycle::StepReceiver;
use super::step::RejectReason;
use super::step::Request;
use super::step::RequestId;
use super::step::RequestUpdate;
use super::step::StepOutputs;
use super::step::Terminal;
use crate::sampler::SamplingParams;

/// Everything the scheduler thread consumes and produces. The driver
/// ([`super::drive`]) destructures this; model code only ever sees the
/// ledger, through the `step` argument.
pub struct SchedulerBackend {
    pub(crate) submissions: crossbeam_channel::Receiver<RequestEnvelope>,
    pub(crate) ledger: RequestLedger,
    pub(crate) metrics: MetricsPublisher,
    /// Resolves [`SchedulerHandle::exited`] when dropped.
    pub(crate) exit_guard: DropGuard,
}

/// Sole writer of a scheduler's metrics cell; the driver publishes once per
/// iteration from [`super::Scheduler::metrics`].
///
/// A `Mutex` (not per-field atomics) so a reader never sees fields torn
/// across two steps; both sides touch it uncontended for nanoseconds.
pub struct MetricsPublisher(Arc<Mutex<SchedulerMetrics>>);

impl MetricsPublisher {
    pub(crate) fn publish(&self, snapshot: &SchedulerMetrics) -> bool {
        let mut current = self.0.lock().expect("metrics cell poisoned");
        let changed = *current != *snapshot;
        *current = *snapshot;
        changed
    }
}

/// Read-only view of one scheduler's metrics cell, safe to clone for HTTP
/// scrape handlers and routers without holding the submit handle.
#[derive(Clone, Debug)]
pub struct MetricsReader(Arc<Mutex<SchedulerMetrics>>);

impl MetricsReader {
    /// Most recent metrics snapshot published by the scheduler.
    pub fn snapshot(&self) -> SchedulerMetrics {
        *self.0.lock().expect("metrics cell poisoned")
    }
}

/// The frontend's end of one running scheduler.
pub struct SchedulerHandle {
    submit_tx: crossbeam_channel::Sender<RequestEnvelope>,
    steps: Option<StepReceiver>,
    metrics: Arc<Mutex<SchedulerMetrics>>,
    next_id: AtomicU64,
    /// Kept so requests minted after the scheduler thread exits still get
    /// their drop-bomb terminal delivered (the envelope needs a live sender).
    step_tx: super::request_lifecycle::StepSender,
    exited: CancellationToken,
    /// What [`Self::submit`] lets through. [`Engine::new`] sets the engine's
    /// declaration; a bare [`scheduler_pair`] refuses nothing.
    features: RequestFeatures,
    pub(crate) grammar_supported: bool,
}

impl SchedulerHandle {
    /// Mint identity, queue timestamp, and abort flag, then hand the request
    /// to the scheduler. Never fails: if the scheduler is gone, the
    /// [`RequestEnvelope`]'s drop bomb answers the request with a
    /// `Failed` terminal on the step stream, which the caller observes like
    /// any other terminal. A request for a feature the engine does not declare
    /// is answered there too, with a `Rejected` terminal, and the scheduler
    /// never sees it.
    pub fn submit(&self, request: Request) -> RequestControl {
        self.submit_with_retire_guard(request, None)
    }

    /// Opt into constrained decoding. Ordinary [`Self::submit`] requests have no grammar.
    pub fn submit_with_grammar(
        &self,
        request: Request,
        grammar: crate::sampler::GrammarConstraint,
    ) -> RequestControl {
        self.submit_inner(request, Some(grammar), None)
    }

    /// Submit with a resource that must survive until the scheduler retires
    /// the request — the frontend's engine-admission permit. The permit rides
    /// the request's ledger account, so a client that disconnects or cancels
    /// keeps occupying capacity until the engine actually retires the request.
    pub fn submit_with_retire_guard(
        &self,
        request: Request,
        retire: Option<super::sink::RetireGuard>,
    ) -> RequestControl {
        self.submit_inner(request, None, retire)
    }

    pub(crate) fn submit_inner(
        &self,
        request: Request,
        grammar: Option<crate::sampler::GrammarConstraint>,
        retire: Option<super::sink::RetireGuard>,
    ) -> RequestControl {
        let id = RequestId::new(self.next_id.fetch_add(1, Ordering::Relaxed));
        let abort = Arc::new(AtomicBool::new(false));
        let control = RequestControl::new(id, Arc::clone(&abort));
        if let Some(reason) = self.features.refusal(
            &request.params,
            request.kv_transfer_params.as_ref(),
            request.logprobs,
            request.prompt_logprobs,
        ) {
            let mut update = RequestUpdate::empty(id);
            update.terminal = Some(Terminal::Rejected {
                reason,
                prompt_tokens: request.prompt_tokens.len(),
            });
            let _ = self.step_tx.send(StepOutputs {
                updates: vec![update],
            });
            return control;
        }
        let envelope = RequestEnvelope::new(
            id,
            abort,
            self.step_tx.clone(),
            request,
            grammar,
            Instant::now(),
            retire,
        );
        if let Err(returned) = self.submit_tx.send(envelope) {
            drop(returned.into_inner());
        }
        control
    }

    pub fn supports_grammar(&self) -> bool {
        self.grammar_supported
    }

    /// The step stream, handed out once (there is one stream and one
    /// consumer — the protocol stack's translation loop).
    pub fn take_steps(&mut self) -> Option<StepReceiver> {
        self.steps.take()
    }

    /// The scheduler's most recent metrics snapshot. Read it when routing a
    /// request, receiving a step, or serving a scrape.
    pub fn metrics(&self) -> SchedulerMetrics {
        *self.metrics.lock().expect("metrics cell poisoned")
    }

    /// Clone a read-only handle to this scheduler's metrics cell.
    pub fn metrics_reader(&self) -> MetricsReader {
        MetricsReader(Arc::clone(&self.metrics))
    }

    /// Resolves once the driver has returned, after a fatal step or a drained
    /// shutdown, or its thread has unwound.
    pub fn exited(&self) -> WaitForCancellationFuture<'_> {
        self.exited.cancelled()
    }
}

/// Mint both ends of one scheduler's wiring.
#[must_use]
pub fn scheduler_pair() -> (SchedulerHandle, SchedulerBackend) {
    let (submit_tx, submit_rx) = crossbeam_channel::unbounded();
    let (step_tx, step_rx) = tokio::sync::mpsc::unbounded_channel();
    let metrics = Arc::new(Mutex::new(SchedulerMetrics::default()));
    let exited = CancellationToken::new();
    (
        SchedulerHandle {
            submit_tx,
            steps: Some(step_rx),
            metrics: Arc::clone(&metrics),
            next_id: AtomicU64::new(0),
            step_tx: step_tx.clone(),
            exited: exited.clone(),
            features: RequestFeatures::ALL,
            grammar_supported: false,
        },
        SchedulerBackend {
            submissions: submit_rx,
            ledger: RequestLedger::new(step_tx),
            metrics: MetricsPublisher(metrics),
            exit_guard: exited.drop_guard(),
        },
    )
}

/// What `ModelLine::launch` returns for a step-driven engine — a handoff
/// package the protocol stack dissolves at wiring time. Required fields are
/// the onboarding checklist: an engine that reports no capacity or no
/// servable length says so explicitly with `None`, it cannot just forget.
///
/// Built with [`Engine::new`] only, so no handle leaves a model line without
/// the engine's declared features.
#[non_exhaustive]
pub struct Engine {
    /// The engine's running schedulers, one handle each. How many and what
    /// they mean is the model line's business.
    pub schedulers: Vec<LiveScheduler>,
    pub info: EngineInfo,
    /// LoRA adapter control, for engines that serve it. The `Option` is the
    /// capability — no separate flag exists to disagree with it.
    pub lora: Option<LoraClient>,
}

pub struct LiveScheduler {
    pub handle: SchedulerHandle,
    /// The driver thread. Joined by the server at shutdown, after the handles
    /// (and with them the submit senders) are dropped.
    pub join: std::thread::JoinHandle<()>,
    /// Liveness of this scheduler's driver. Shared with the frontend's
    /// watchdog; a driver that stops stepping, or reports a fatal error,
    /// turns this into a failed engine.
    pub health: super::health::EngineHealth,
}

impl Engine {
    /// Bundle the running schedulers and make each handle refuse what
    /// `info.features` does not declare.
    #[must_use]
    pub fn new(
        mut schedulers: Vec<LiveScheduler>,
        info: EngineInfo,
        lora: Option<LoraClient>,
    ) -> Self {
        for scheduler in &mut schedulers {
            scheduler.handle.features = info.features;
        }
        Self {
            schedulers,
            info,
            lora,
        }
    }

    /// The engine's liveness, one handle per scheduler. Every scheduler is a
    /// served partition, so a failure in any of them fails the engine.
    pub fn healths(&self) -> Vec<super::health::EngineHealth> {
        self.schedulers
            .iter()
            .map(|scheduler| scheduler.health.clone())
            .collect()
    }

    /// Read-only metrics handles, one per scheduler partition in index order.
    pub fn metrics_readers(&self) -> Vec<MetricsReader> {
        self.schedulers
            .iter()
            .map(|scheduler| scheduler.handle.metrics_reader())
            .collect()
    }
}

/// What `ModelLine::launch` returns during the contract migration: either a
/// legacy per-token engine or a step-driven one. Deleted (in favor of
/// [`Engine`] alone) once every model line is migrated.
pub enum LaunchedEngine {
    Handle(super::handle::EngineHandle),
    Stepped(Engine),
}

impl From<super::handle::EngineHandle> for LaunchedEngine {
    fn from(handle: super::handle::EngineHandle) -> Self {
        Self::Handle(handle)
    }
}

impl From<Engine> for LaunchedEngine {
    fn from(engine: Engine) -> Self {
        Self::Stepped(engine)
    }
}

/// Request-level features a model line honours.
///
/// Anything left `false` is refused before a request reaches the scheduler,
/// with a reason that names the feature (HTTP 400) instead of being silently
/// dropped. The frontend bridge and both typed entry points
/// ([`SchedulerHandle::submit`], [`super::EngineHandle::submit`]) apply the
/// same check. `request_stop_ids` is the exception: only the bridge can tell a
/// client's stop IDs from the model's own EOS IDs, so only the bridge checks it.
///
/// Defaults to all `false` (strictest) so a newly onboarded model line must
/// opt into each feature it actually consumes.
// Five independent capability flags, not a state machine.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RequestFeatures {
    /// Honours explicit per-request `stop_token_ids` via [`super::Request::stop_policy`].
    pub request_stop_ids: bool,
    /// Honours non-greedy sampling (`temperature > 0`, `top_k`, `top_p`, `min_p`).
    pub sampling: bool,
    /// Honours P/D `kv_transfer_params`.
    pub kv_transfer: bool,
    /// Returns completion token `logprobs`.
    pub logprobs: bool,
    /// Returns prompt echo `prompt_logprobs`.
    pub prompt_logprobs: bool,
}

impl RequestFeatures {
    /// Every request feature enabled (useful for struct update syntax and tests).
    pub const ALL: Self = Self {
        request_stop_ids: true,
        sampling: true,
        kv_transfer: true,
        logprobs: true,
        prompt_logprobs: true,
    };

    /// Why a request asking for these options cannot be served, if it cannot.
    ///
    /// Any non-null `kv_transfer_params` (including `{}`) asks for a transfer:
    /// clients attach it only when they request P/D transfer.
    pub(crate) fn refusal(
        self,
        params: &SamplingParams,
        kv_transfer_params: Option<&serde_json::Value>,
        logprobs: Option<usize>,
        prompt_logprobs: Option<usize>,
    ) -> Option<RejectReason> {
        let feature = if !self.sampling && !params.is_greedy() {
            "non-greedy sampling: set temperature=0 or top_k=1"
        } else if !self.kv_transfer && kv_transfer_params.is_some_and(|value| !value.is_null()) {
            "kv_transfer_params"
        } else if !self.logprobs && logprobs.is_some() {
            "logprobs"
        } else if !self.prompt_logprobs && prompt_logprobs.is_some() {
            "prompt_logprobs"
        } else {
            return None;
        };
        Some(RejectReason::Unsupported {
            feature: feature.to_string(),
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EngineInfo {
    /// KV pool capacity, or an explicit `None` for engines that do not report
    /// one (the frontend then skips batch-fit checks).
    pub kv_capacity: Option<KvCapacity>,
    /// Longest servable request in tokens, or an explicit `None` to leave the
    /// protocol stack's max-length validation at the model context window.
    pub servable_len: Option<u32>,
    /// Request features this engine honours; anything left `false` is refused
    /// before reaching the scheduler.
    pub features: RequestFeatures,
    /// Maximum concurrent resident sequences declared by the engine (reported as
    /// `max_num_seqs` on the handshake; `None` falls back to the frontend default).
    pub max_num_seqs: Option<usize>,
}
