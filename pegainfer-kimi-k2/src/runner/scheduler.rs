use std::collections::VecDeque;

pub(in crate::runner) mod dp;
pub(in crate::runner) mod lifecycle;

use anyhow::Context;
use anyhow::Result;
use anyhow::ensure;
use lifecycle::PreflightVerdict;
use lifecycle::emit_generated_token;
use lifecycle::fail_or_retire;
use lifecycle::finish_or_retire;
use lifecycle::preflight_request;
use lifecycle::request_lifetime_blocks;
use lifecycle::validate_kv_capacity;
use pegainfer_frontend::engine::FinishReason;
use pegainfer_frontend::engine::PrefixCacheCounters;
use pegainfer_frontend::engine::QueuedRequest;
use pegainfer_frontend::engine::RejectReason;
use pegainfer_frontend::engine::Request;
use pegainfer_frontend::engine::RequestId;
use pegainfer_frontend::engine::RequestLedger;
use pegainfer_frontend::engine::Scheduler;
use pegainfer_frontend::engine::SchedulerMetrics;
use pegainfer_frontend::engine::StopPolicy;
use pegainfer_kv_cache::BlockPool;
use pegainfer_kv_cache::RequestKv;

use crate::runner::affinity::KimiRankThreadPlacementPlan;
use crate::runner::affinity::pin_scheduler_thread;
use crate::runner::executor::ForwardExecutor;
use crate::runner::executor::tp8_row_refusal;
use crate::runner::worker::KimiKvStepPages;
use crate::runner::worker::KimiRowOptions;

const KIMI_RUNNER_MAX_BATCH: usize = 64;

pub(super) struct KimiK2Scheduler {
    executor: Box<dyn ForwardExecutor + Send>,
    stop_token_ids: Vec<u32>,
    pool: BlockPool,
    pending: VecDeque<QueuedRequest>,
    active: Vec<ActiveKimiRequest>,
    prefix_cache: PrefixCacheCounters,
    thread_placement: Option<KimiRankThreadPlacementPlan>,
    pinned: bool,
}

/// Options for the row that produces the request's first token. Later decode
/// steps advance `step`.
fn row_options(req: &Request) -> KimiRowOptions {
    KimiRowOptions {
        logprobs: req.logprobs,
        sampling: req.params,
        step: 0,
    }
}

struct ActiveKimiRequest {
    id: RequestId,
    prompt_len: usize,
    completion_tokens: usize,
    max_tokens: usize,
    last_token: u32,
    stop_policy: StopPolicy,
    options: KimiRowOptions,
    /// Pool pages backing this request's KV; dropping the request releases
    /// them back to the pool.
    kv: RequestKv,
}

impl ActiveKimiRequest {
    /// Blocks this request may still pull from the pool: peak lifetime draw
    /// (`prompt + max_tokens`, because kvbm provisions the final dangling
    /// token's block even though its KV is never written) minus a lower bound
    /// on blocks already drawn.
    fn future_blocks(&self, block_size: usize) -> usize {
        let lifetime_tokens = self.prompt_len + self.max_tokens;
        let current_tokens = self.prompt_len + self.completion_tokens.saturating_sub(1);
        lifetime_tokens
            .div_ceil(block_size)
            .saturating_sub(current_tokens.div_ceil(block_size))
    }
}

impl KimiK2Scheduler {
    pub(super) fn new(
        executor: Box<dyn ForwardExecutor + Send>,
        stop_token_ids: Vec<u32>,
        pool: BlockPool,
        thread_placement: Option<KimiRankThreadPlacementPlan>,
    ) -> Result<Self> {
        executor
            .ensure_decode_batch(KIMI_RUNNER_MAX_BATCH)
            .with_context(|| {
                format!("Kimi-K2 warm decode arena bs{KIMI_RUNNER_MAX_BATCH} before serving")
            })?;
        let warm_tokens = (0..KIMI_RUNNER_MAX_BATCH)
            .map(|idx| 100 + (idx % 1000) as u32)
            .collect::<Vec<_>>();
        let warm_positions = vec![0; KIMI_RUNNER_MAX_BATCH];
        let warm_rows = vec![KimiRowOptions::default(); KIMI_RUNNER_MAX_BATCH];
        // Warm rows all ride the padding page: garbage in, output discarded.
        let warm_pages = KimiKvStepPages::new(
            vec![vec![pool.padding_block_id()]; KIMI_RUNNER_MAX_BATCH],
            pool.padding_block_id(),
        );
        let _ = executor
            .forward_decode_batch(
                &warm_tokens,
                &warm_positions,
                KIMI_RUNNER_MAX_BATCH,
                &warm_pages,
                &warm_rows,
                0,
            )
            .with_context(|| {
                format!("Kimi-K2 warm decode admission bs{KIMI_RUNNER_MAX_BATCH} before serving")
            })?;
        Ok(Self {
            executor,
            stop_token_ids,
            pool,
            pending: VecDeque::new(),
            active: Vec::new(),
            prefix_cache: PrefixCacheCounters::default(),
            thread_placement,
            pinned: false,
        })
    }

    fn prune_aborted_active(&mut self, ledger: &mut RequestLedger) {
        self.active.retain(|req| {
            if ledger.is_aborted(req.id) {
                ledger.retire(req.id);
                false
            } else {
                true
            }
        });
    }

    /// One pass over the queue: retire aborted requests, answer requests that
    /// need no forward work, and reject requests this path can never serve.
    /// Everything else keeps its submit order.
    fn sanitize_pending(&mut self, ledger: &mut RequestLedger) {
        let mut sanitized = VecDeque::with_capacity(self.pending.len());
        while let Some(queued) = self.pending.pop_front() {
            let id = queued.id;
            if ledger.is_aborted(id) {
                ledger.retire(id);
                continue;
            }

            match preflight_request(&queued.request) {
                Some(PreflightVerdict::EmptyCompletion) => {
                    ledger.admit(id);
                    ledger.set_cached_tokens(id, 0);
                    finish_or_retire(id, FinishReason::Length, None, ledger);
                    continue;
                }
                Some(PreflightVerdict::Reject(reason)) => {
                    ledger.reject(id, reason);
                    continue;
                }
                None => {}
            }

            // This scheduler drives the TP8 path. Refusing here keeps one
            // request the executor cannot serve from failing its whole batch.
            if let Some(message) = tp8_row_refusal(&row_options(&queued.request)) {
                ledger.reject(
                    id,
                    RejectReason::Unsupported {
                        feature: message.to_string(),
                    },
                );
                continue;
            }

            if let Err(reason) = validate_kv_capacity(
                &queued.request,
                self.pool.block_size(),
                self.pool.max_request_blocks(),
                None,
            ) {
                ledger.reject(id, reason);
                continue;
            }

            sanitized.push_back(queued);
        }
        self.pending = sanitized;
    }

    fn active_future_blocks(&self, block_size: usize) -> usize {
        self.active
            .iter()
            .map(|req| req.future_blocks(block_size))
            .sum()
    }

    /// Admit at most one prefill or one decode-admission group per step. The
    /// bound keeps a burst of arrivals from starving active decode and keeps
    /// each step well under the driver's 30 s watchdog.
    fn admit_pending(&mut self, ledger: &mut RequestLedger) -> Result<()> {
        let block_size = self.pool.block_size();
        let mut budget = self
            .pool
            .available_blocks()
            .saturating_sub(self.active_future_blocks(block_size));
        let mut free_slots = KIMI_RUNNER_MAX_BATCH.saturating_sub(self.active.len());
        if free_slots == 0 {
            return Ok(());
        }

        let Some(head) = self.pending.front() else {
            return Ok(());
        };

        if head.request.prompt_tokens.len() == 1 {
            let mut group = Vec::new();
            while free_slots > 0 {
                let Some(front) = self.pending.front() else {
                    break;
                };
                if front.request.prompt_tokens.len() != 1 {
                    break;
                }
                let blocks = request_lifetime_blocks(&front.request, block_size);
                if blocks > budget {
                    break;
                }
                let queued = self
                    .pending
                    .pop_front()
                    .expect("front request checked before pop");
                budget -= blocks;
                free_slots -= 1;
                group.push(queued);
            }
            if !group.is_empty() {
                self.admit_decode_batch(group, ledger)?;
            }
            return Ok(());
        }

        let blocks = request_lifetime_blocks(&head.request, block_size);
        if blocks > budget {
            return Ok(());
        }
        let queued = self
            .pending
            .pop_front()
            .expect("front request checked before pop");
        self.admit_prefill(queued, ledger)
    }

    /// 1-token prompts run their "prefill" through the decode path; the KV
    /// lifecycle is still a prefill of one token, and prefix matching always
    /// leaves at least one token uncached, so the hit count is zero.
    fn admit_decode_batch(
        &mut self,
        group: Vec<QueuedRequest>,
        ledger: &mut RequestLedger,
    ) -> Result<()> {
        let mut prepared = Vec::with_capacity(group.len());
        for queued in group {
            let id = queued.id;
            let req = queued.request;
            ledger.admit(id);
            ledger.set_cached_tokens(id, 0);
            self.prefix_cache.queries += 1;
            let mut kv = self
                .pool
                .new_request(req.prompt_tokens.clone(), req.max_tokens, None);
            if let Err(err) = kv.schedule_prefill(1, &self.pool) {
                fail_or_retire(
                    id,
                    format!(
                        "Kimi-K2 admission KV block accounting violated full-lifetime reservation: {err}"
                    ),
                    ledger,
                );
                continue;
            }
            prepared.push((id, req, kv));
        }
        if prepared.is_empty() {
            return Ok(());
        }

        let decode_batch_size = prepared.len();
        self.executor
            .ensure_decode_batch(decode_batch_size)
            .with_context(|| {
                format!(
                    "Kimi-K2 decode arena allocation failed for batch size {decode_batch_size} after {}/{} ranks loaded",
                    self.executor.gpu_weight_ready_count(),
                    self.executor.worker_count()
                )
            })?;

        let token_ids = prepared
            .iter()
            .map(|(_, req, _)| req.prompt_tokens[0])
            .collect::<Vec<_>>();
        let append_positions = vec![0; token_ids.len()];
        let rows = prepared
            .iter()
            .map(|(_, req, _)| row_options(req))
            .collect::<Vec<_>>();
        let kv_pages = KimiKvStepPages::new(
            prepared
                .iter()
                .map(|(_, _, kv)| kv.step_page_indices(1))
                .collect(),
            self.pool.padding_block_id(),
        );
        let reports = self
            .executor
            .forward_decode_batch(
                &token_ids,
                &append_positions,
                decode_batch_size,
                &kv_pages,
                &rows,
                0,
            )
            .with_context(|| {
                format!(
                    "Kimi-K2 decode admission forward failed after {}/{} ranks loaded",
                    self.executor.gpu_weight_ready_count(),
                    self.executor.worker_count()
                )
            })?;
        ensure!(
            reports.len() == prepared.len(),
            "Kimi-K2 decode admission returned {} reports for {} rows",
            reports.len(),
            prepared.len()
        );

        for ((id, req, mut kv), report) in prepared.into_iter().zip(reports) {
            let token_id = report.local_next_token_global_id;
            if let Err(err) = kv.apply_prefill(token_id, &self.pool) {
                fail_or_retire(
                    id,
                    format!("Kimi-K2 admission KV bookkeeping failed: {err:#}"),
                    ledger,
                );
                continue;
            }
            if emit_generated_token(
                id,
                token_id,
                report.logprob,
                &req.stop_policy,
                &self.stop_token_ids,
                req.max_tokens,
                ledger,
            ) {
                continue;
            }
            let options = row_options(&req);
            self.active.push(ActiveKimiRequest {
                id,
                prompt_len: req.prompt_tokens.len(),
                completion_tokens: ledger.completion_tokens(id),
                max_tokens: req.max_tokens,
                last_token: token_id,
                stop_policy: req.stop_policy,
                options,
                kv,
            });
        }
        Ok(())
    }

    fn admit_prefill(&mut self, queued: QueuedRequest, ledger: &mut RequestLedger) -> Result<()> {
        let id = queued.id;
        let req = queued.request;
        ledger.admit(id);

        let prompt_len = req.prompt_tokens.len();
        let mut kv = self
            .pool
            .new_request(req.prompt_tokens.clone(), req.max_tokens, None);
        let cached_tokens = match kv.match_and_add_prefix(&self.pool) {
            Ok(cached) => cached,
            Err(err) => {
                fail_or_retire(
                    id,
                    format!("Kimi-K2 prefix cache matching failed: {err:#}"),
                    ledger,
                );
                return Ok(());
            }
        };
        self.prefix_cache.queries += prompt_len as u64;
        self.prefix_cache.hits += cached_tokens as u64;
        ledger.set_cached_tokens(id, cached_tokens);

        let suffix_len = prompt_len - cached_tokens;
        if let Err(err) = kv.schedule_prefill(suffix_len, &self.pool) {
            fail_or_retire(
                id,
                format!(
                    "Kimi-K2 prefill KV block accounting violated full-lifetime reservation: {err}"
                ),
                ledger,
            );
            return Ok(());
        }
        let kv_pages = KimiKvStepPages::single(
            kv.step_page_indices(suffix_len),
            self.pool.padding_block_id(),
        );
        let report = self
            .executor
            .forward_prefill(
                &req.prompt_tokens[cached_tokens..],
                0,
                KIMI_RUNNER_MAX_BATCH,
                cached_tokens,
                0,
                &kv_pages,
                Some(row_options(&req)),
                0,
            )
            .with_context(|| {
                format!(
                    "Kimi-K2 prompt forward failed after {}/{} ranks loaded",
                    self.executor.gpu_weight_ready_count(),
                    self.executor.worker_count()
                )
            })?;

        let token_id = report.local_next_token_global_id;
        if let Err(err) = kv.apply_prefill(token_id, &self.pool) {
            fail_or_retire(
                id,
                format!("Kimi-K2 prefill KV bookkeeping failed: {err:#}"),
                ledger,
            );
            return Ok(());
        }
        if emit_generated_token(
            id,
            token_id,
            report.logprob,
            &req.stop_policy,
            &self.stop_token_ids,
            req.max_tokens,
            ledger,
        ) {
            return Ok(());
        }

        let options = row_options(&req);
        self.active.push(ActiveKimiRequest {
            id,
            prompt_len,
            completion_tokens: ledger.completion_tokens(id),
            max_tokens: req.max_tokens,
            last_token: token_id,
            stop_policy: req.stop_policy,
            options,
            kv,
        });
        Ok(())
    }

    /// Advance every active request by one token. The arena allocation runs as
    /// a separate pre-step before the forward: a rank-local allocation failure
    /// must fail this rank before any rank enters the TP8 collective barrier.
    fn decode_step(&mut self, ledger: &mut RequestLedger) -> Result<()> {
        self.prune_aborted_active(ledger);
        if self.active.is_empty() {
            return Ok(());
        }

        let mut failed = Vec::new();
        for (index, req) in self.active.iter_mut().enumerate() {
            if let Err(err) = req.kv.schedule_decode(&self.pool) {
                failed.push((
                    index,
                    format!(
                        "Kimi-K2 decode KV block accounting violated full-lifetime reservation: {err}"
                    ),
                ));
            }
        }
        for (index, message) in failed.into_iter().rev() {
            let req = self.active.remove(index);
            fail_or_retire(req.id, message, ledger);
        }
        if self.active.is_empty() {
            return Ok(());
        }

        let decode_batch_size = self.active.len();
        self.executor
            .ensure_decode_batch(decode_batch_size)
            .with_context(|| {
                format!(
                    "Kimi-K2 decode arena allocation failed for batch size {decode_batch_size} after {}/{} ranks loaded",
                    self.executor.gpu_weight_ready_count(),
                    self.executor.worker_count()
                )
            })?;

        let token_ids = self
            .active
            .iter()
            .map(|req| req.last_token)
            .collect::<Vec<_>>();
        let append_positions = self
            .active
            .iter()
            .map(|req| req.prompt_len + req.completion_tokens - 1)
            .collect::<Vec<_>>();
        let rows = self
            .active
            .iter()
            .map(|req| KimiRowOptions {
                step: req.completion_tokens as u64,
                ..req.options
            })
            .collect::<Vec<_>>();
        let kv_pages = KimiKvStepPages::new(
            self.active
                .iter()
                .map(|req| req.kv.step_page_indices(1))
                .collect(),
            self.pool.padding_block_id(),
        );
        let reports = self
            .executor
            .forward_decode_batch(
                &token_ids,
                &append_positions,
                decode_batch_size,
                &kv_pages,
                &rows,
                0,
            )
            .with_context(|| {
                format!(
                    "Kimi-K2 batch decode forward failed after {}/{} ranks loaded",
                    self.executor.gpu_weight_ready_count(),
                    self.executor.worker_count()
                )
            })?;
        ensure!(
            reports.len() == self.active.len(),
            "Kimi-K2 batch decode returned {} reports for {} rows",
            reports.len(),
            self.active.len()
        );

        let mut active = std::mem::take(&mut self.active);
        let mut keep = Vec::with_capacity(active.len());
        for (mut req, report) in active.drain(..).zip(reports) {
            let token_id = report.local_next_token_global_id;
            if let Err(err) = req.kv.apply_decode(token_id, &self.pool) {
                fail_or_retire(
                    req.id,
                    format!("Kimi-K2 decode KV bookkeeping failed: {err:#}"),
                    ledger,
                );
                continue;
            }
            if emit_generated_token(
                req.id,
                token_id,
                report.logprob,
                &req.stop_policy,
                &self.stop_token_ids,
                req.max_tokens,
                ledger,
            ) {
                continue;
            }
            req.completion_tokens = ledger.completion_tokens(req.id);
            req.last_token = token_id;
            keep.push(req);
        }
        self.active = keep;
        Ok(())
    }
}

impl Scheduler for KimiK2Scheduler {
    fn submit(&mut self, request: QueuedRequest) {
        self.pending.push_back(request);
    }

    fn step(&mut self, ledger: &mut RequestLedger) -> Result<()> {
        if !self.pinned {
            if let Some(placement) = &self.thread_placement {
                pin_scheduler_thread(placement);
            }
            self.pinned = true;
        }

        self.prune_aborted_active(ledger);
        self.sanitize_pending(ledger);
        self.admit_pending(ledger)?;
        self.decode_step(ledger)
    }

    fn metrics(&self) -> SchedulerMetrics {
        SchedulerMetrics {
            kv_total_blocks: self.pool.total_blocks() as u64,
            kv_used_blocks: self
                .pool
                .total_blocks()
                .saturating_sub(self.pool.available_blocks()) as u64,
            num_running_reqs: self.active.len() as u64,
            num_waiting_reqs: self.pending.len() as u64,
            spec_decode: None,
            prefix_cache: Some(self.prefix_cache),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Arc;
    use std::sync::Condvar;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;
    use std::time::Duration;
    use std::time::Instant;

    use anyhow::anyhow;
    use pegainfer_frontend::engine::EnginePhase;
    use pegainfer_frontend::engine::EosPolicy;
    use pegainfer_frontend::engine::LiveScheduler;
    use pegainfer_frontend::engine::RejectReason;
    use pegainfer_frontend::engine::RequestControl;
    use pegainfer_frontend::engine::RequestUpdate;
    use pegainfer_frontend::engine::StepReceiver;
    use pegainfer_frontend::engine::StopCause;
    use pegainfer_frontend::engine::Terminal;
    use pegainfer_frontend::engine::spawn_scheduler;

    use super::*;
    use crate::runner::worker::KimiOneTokenForwardReport;

    const WAIT: Duration = Duration::from_secs(5);

    #[derive(Clone, Debug, Eq, PartialEq)]
    enum ForwardCall {
        EnsureDecodeBatch(usize),
        Prefill {
            input_ids: Vec<u32>,
            slot: usize,
            cached_tokens: usize,
        },
        Decode {
            token_ids: Vec<u32>,
        },
    }

    #[derive(Default)]
    struct DecodeGate {
        state: Mutex<(bool, usize)>,
        cv: Condvar,
    }

    impl DecodeGate {
        fn wait(&self) {
            let mut state = self.state.lock().expect("decode gate");
            while !state.0 && state.1 == 0 {
                state = self.cv.wait(state).expect("decode gate wait");
            }
            if !state.0 {
                state.1 -= 1;
            }
        }

        fn allow(&self, permits: usize) {
            self.state.lock().expect("decode gate").1 += permits;
            self.cv.notify_all();
        }

        fn release(&self) {
            self.state.lock().expect("decode gate").0 = true;
            self.cv.notify_all();
        }
    }

    struct TestExecutor {
        calls: Arc<Mutex<Vec<ForwardCall>>>,
        decode_fail: AtomicBool,
        gate: Option<Arc<DecodeGate>>,
        prefill_next: u32,
        decode_next: u32,
    }

    impl TestExecutor {
        fn new(calls: Arc<Mutex<Vec<ForwardCall>>>) -> Self {
            Self {
                calls,
                decode_fail: AtomicBool::new(false),
                gate: None,
                prefill_next: 1,
                decode_next: 2,
            }
        }

        fn with_gate(mut self, gate: Arc<DecodeGate>) -> Self {
            self.gate = Some(gate);
            self
        }

        fn with_prefill_next(mut self, token: u32) -> Self {
            self.prefill_next = token;
            self
        }

        fn with_decode_next(mut self, token: u32) -> Self {
            self.decode_next = token;
            self
        }

        fn fail_next_decode(&self) {
            self.decode_fail.store(true, Ordering::SeqCst);
        }
    }

    impl ForwardExecutor for TestExecutor {
        fn ensure_decode_batch(&self, decode_batch_size: usize) -> Result<()> {
            self.calls
                .lock()
                .expect("calls")
                .push(ForwardCall::EnsureDecodeBatch(decode_batch_size));
            Ok(())
        }

        fn forward_prefill(
            &self,
            input_ids: &[u32],
            slot: usize,
            _decode_batch_size: usize,
            cached_tokens: usize,
            _ep_recv_tokens: usize,
            _kv_pages: &KimiKvStepPages,
            _row: Option<KimiRowOptions>,
            _seed: u64,
        ) -> Result<KimiOneTokenForwardReport> {
            self.calls
                .lock()
                .expect("calls")
                .push(ForwardCall::Prefill {
                    input_ids: input_ids.to_vec(),
                    slot,
                    cached_tokens,
                });
            Ok(report(
                slot,
                *input_ids.last().expect("prompt"),
                self.prefill_next,
            ))
        }

        fn forward_decode_batch(
            &self,
            token_ids: &[u32],
            _append_positions: &[usize],
            _decode_batch_size: usize,
            _kv_pages: &KimiKvStepPages,
            _rows: &[KimiRowOptions],
            _seed: u64,
        ) -> Result<Vec<KimiOneTokenForwardReport>> {
            self.calls.lock().expect("calls").push(ForwardCall::Decode {
                token_ids: token_ids.to_vec(),
            });
            if let Some(gate) = &self.gate {
                gate.wait();
            }
            if self.decode_fail.swap(false, Ordering::SeqCst) {
                return Err(anyhow!("injected decode failure"));
            }
            Ok(token_ids
                .iter()
                .enumerate()
                .map(|(row, token_id)| report(row, *token_id, self.decode_next))
                .collect())
        }

        fn worker_count(&self) -> usize {
            1
        }

        fn gpu_weight_ready_count(&self) -> usize {
            1
        }
    }

    fn report(row: usize, input_token_id: u32, next_token_id: u32) -> KimiOneTokenForwardReport {
        KimiOneTokenForwardReport {
            rank: 0,
            batch_row: row,
            input_token_id,
            local_next_token_id: next_token_id,
            local_next_token_global_id: next_token_id,
            local_top_logit_f32: 0.0,
            vocab_start: 0,
            vocab_rows: 1,
            dense_layers_executed: 0,
            moe_layers_executed: 0,
            logprob: None,
        }
    }

    #[derive(Clone, Copy)]
    struct Pending {
        id: RequestId,
    }

    struct Collected {
        tokens: Vec<u32>,
        cached_tokens: Option<usize>,
        terminal: Terminal,
    }

    struct Harness {
        live: LiveScheduler,
        steps: StepCollector,
    }

    impl Harness {
        fn spawn(scheduler: KimiK2Scheduler) -> Self {
            let mut live = spawn_scheduler("kimi-k2-test", scheduler);
            let steps = StepCollector::new(
                live.handle
                    .take_steps()
                    .expect("a fresh scheduler yields its step stream once"),
            );
            Self { live, steps }
        }

        fn submit(&self, request: Request) -> (RequestControl, Pending) {
            let control = self.live.handle.submit(request);
            let pending = Pending { id: control.id() };
            (control, pending)
        }

        fn collect(&mut self, pending: Pending) -> Collected {
            self.steps.collect(pending)
        }

        fn shutdown(self) {
            let Self { live, steps } = self;
            let LiveScheduler {
                handle,
                join,
                health: _,
            } = live;
            drop(handle);
            drop(steps);
            join.join().expect("scheduler driver exits cleanly");
        }
    }

    struct StepCollector {
        steps: StepReceiver,
        buffered: std::collections::HashMap<RequestId, VecDeque<RequestUpdate>>,
    }

    impl StepCollector {
        fn new(steps: StepReceiver) -> Self {
            Self {
                steps,
                buffered: std::collections::HashMap::new(),
            }
        }

        fn next_for(&mut self, pending: Pending, deadline: Instant) -> RequestUpdate {
            loop {
                if let Some(update) = self
                    .buffered
                    .get_mut(&pending.id)
                    .and_then(VecDeque::pop_front)
                {
                    return update;
                }
                match self.steps.try_recv() {
                    Ok(step) => {
                        for update in step.updates {
                            self.buffered
                                .entry(update.id)
                                .or_default()
                                .push_back(update);
                        }
                    }
                    Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                        assert!(
                            Instant::now() < deadline,
                            "no step for {} within {WAIT:?}",
                            pending.id
                        );
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                        panic!("step stream closed before {} finished", pending.id)
                    }
                }
            }
        }

        fn collect(&mut self, pending: Pending) -> Collected {
            let deadline = Instant::now() + WAIT;
            let mut tokens = Vec::new();
            let mut cached_tokens = None;
            loop {
                let update = self.next_for(pending, deadline);
                tokens.extend(update.tokens);
                if update.cached_tokens.is_some() {
                    cached_tokens = update.cached_tokens;
                }
                if let Some(terminal) = update.terminal {
                    return Collected {
                        tokens,
                        cached_tokens,
                        terminal,
                    };
                }
            }
        }
    }

    fn request(prompt_tokens: Vec<u32>, max_tokens: usize, stop_policy: StopPolicy) -> Request {
        Request {
            prompt_tokens,
            params: pegainfer_frontend::sampler::SamplingParams::default(),
            history_tokens: None,
            history_marks: Vec::new(),
            stop_policy,
            max_tokens,
            lora_adapter: None,
            kv_transfer_params: None,
            logprobs: None,
            prompt_logprobs: None,
            trace_parent: None,
            client_label: None,
        }
    }

    fn test_scheduler(
        executor: TestExecutor,
        pool: BlockPool,
        stop_token_ids: Vec<u32>,
    ) -> KimiK2Scheduler {
        KimiK2Scheduler {
            executor: Box::new(executor),
            stop_token_ids,
            pool,
            pending: VecDeque::new(),
            active: Vec::new(),
            prefix_cache: PrefixCacheCounters::default(),
            thread_placement: None,
            pinned: false,
        }
    }

    fn wait_until(mut predicate: impl FnMut() -> bool) {
        let deadline = Instant::now() + WAIT;
        while Instant::now() < deadline {
            if predicate() {
                return;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        panic!("condition not met within {WAIT:?}");
    }

    fn decode_call_count(calls: &Arc<Mutex<Vec<ForwardCall>>>) -> usize {
        calls
            .lock()
            .expect("calls")
            .iter()
            .filter(|call| matches!(call, ForwardCall::Decode { .. }))
            .count()
    }

    #[test]
    fn continuous_batching_admits_b_while_a_decodes() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let gate = Arc::new(DecodeGate::default());
        let executor = TestExecutor::new(Arc::clone(&calls))
            .with_gate(Arc::clone(&gate))
            .with_prefill_next(7)
            .with_decode_next(8);
        let scheduler = test_scheduler(executor, BlockPool::new(16, 64).expect("pool"), vec![]);
        let mut harness = Harness::spawn(scheduler);

        let (_a_control, a) = harness.submit(request(vec![1, 2, 3], 3, StopPolicy::default()));
        wait_until(|| {
            calls
                .lock()
                .expect("calls")
                .iter()
                .any(|call| matches!(call, ForwardCall::Decode { .. }))
        });

        let (b_control, _b) = harness.submit(request(vec![4, 5, 6], 100, StopPolicy::default()));
        gate.release();

        wait_until(|| {
            calls.lock().expect("calls").iter().any(
                |call| matches!(call, ForwardCall::Decode { token_ids } if token_ids.len() == 2),
            )
        });

        let a = harness.collect(a);
        assert_eq!(a.tokens, vec![7, 8, 8]);
        assert!(matches!(
            a.terminal,
            Terminal::Finished {
                reason: FinishReason::Length,
                completion_tokens: 3,
                ..
            }
        ));

        let (_c_control, c) = harness.submit(request(vec![9, 10, 11], 1, StopPolicy::default()));
        let c = harness.collect(c);
        assert_eq!(c.tokens, vec![7]);
        assert!(matches!(
            c.terminal,
            Terminal::Finished {
                reason: FinishReason::Length,
                completion_tokens: 1,
                ..
            }
        ));

        b_control.abort();
        wait_until(|| harness.live.handle.metrics().num_running_reqs == 0);
        harness.shutdown();
    }

    #[test]
    fn abort_retires_queued_and_active_requests() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let gate = Arc::new(DecodeGate::default());
        let executor = TestExecutor::new(Arc::clone(&calls)).with_gate(Arc::clone(&gate));
        let pool = BlockPool::new(16, 64).expect("pool");
        let baseline = (pool.total_blocks() - pool.available_blocks()) as u64;
        let scheduler = test_scheduler(executor, pool, vec![]);
        let harness = Harness::spawn(scheduler);

        let (a_control, _a) =
            harness.submit(request(vec![1, 2, 3, 4, 5], 8, StopPolicy::default()));
        wait_until(|| decode_call_count(&calls) >= 1);

        let (b_control, _b) = harness.submit(request(vec![11, 12, 13], 8, StopPolicy::default()));
        b_control.abort();
        gate.allow(1);

        wait_until(|| {
            decode_call_count(&calls) >= 2
                && harness.live.handle.metrics().kv_used_blocks > baseline
        });
        let used_before = harness.live.handle.metrics().kv_used_blocks;
        assert!(used_before > baseline, "active request must hold KV blocks");
        assert!(
            !calls
                .lock()
                .expect("calls")
                .iter()
                .any(|call| matches!(call, ForwardCall::Prefill { input_ids, .. } if input_ids.first() == Some(&11))),
            "an aborted queued request must never reach forward_prefill"
        );

        a_control.abort();
        gate.release();
        wait_until(|| {
            let metrics = harness.live.handle.metrics();
            metrics.num_running_reqs == 0 && metrics.kv_used_blocks == baseline
        });
        harness.shutdown();
    }

    #[test]
    fn stop_policy_keeps_the_triggering_token() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let executor = TestExecutor::new(Arc::clone(&calls))
            .with_prefill_next(1)
            .with_decode_next(99);
        let scheduler = test_scheduler(executor, BlockPool::new(16, 64).expect("pool"), vec![99]);
        let mut harness = Harness::spawn(scheduler);

        let (_eos_control, eos) = harness.submit(request(vec![1, 2, 3], 4, StopPolicy::default()));
        let eos = harness.collect(eos);
        assert_eq!(eos.tokens, vec![1, 99]);
        assert!(matches!(
            eos.terminal,
            Terminal::Finished {
                reason: FinishReason::Stop,
                stop_cause: Some(StopCause::Eos(99)),
                completion_tokens: 2,
                ..
            }
        ));

        let explicit_policy = StopPolicy::new(EosPolicy::Ignore, vec![99]);
        let (_token_control, explicit) = harness.submit(request(vec![1, 2, 3], 4, explicit_policy));
        let explicit = harness.collect(explicit);
        assert_eq!(explicit.tokens, vec![1, 99]);
        assert!(matches!(
            explicit.terminal,
            Terminal::Finished {
                reason: FinishReason::Stop,
                stop_cause: Some(StopCause::Token(99)),
                completion_tokens: 2,
                ..
            }
        ));
        harness.shutdown();
    }

    #[test]
    fn invalid_min_p_is_rejected_before_forward() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let executor = TestExecutor::new(Arc::clone(&calls));
        let scheduler = test_scheduler(executor, BlockPool::new(16, 64).expect("pool"), vec![]);
        let mut harness = Harness::spawn(scheduler);

        for (min_p, label) in [(1.0, "one"), (-0.1, "negative")] {
            let mut req = request(vec![1, 2, 3], 4, StopPolicy::default());
            req.params.temperature = 0.8;
            req.params.top_p = 1.0;
            req.params.min_p = min_p;
            let (_control, pending) = harness.submit(req);
            let collected = harness.collect(pending);
            assert!(collected.tokens.is_empty(), "{label} min_p emitted tokens");
            match collected.terminal {
                Terminal::Rejected {
                    reason: RejectReason::Unsupported { feature },
                    ..
                } => assert!(
                    feature.contains("min_p"),
                    "{label} rejection must name min_p: {feature}"
                ),
                other => panic!("{label} min_p must be rejected, got {other:?}"),
            }
        }

        assert!(
            calls.lock().expect("calls").is_empty(),
            "a rejected sampling parameter must not reach the executor"
        );
        harness.shutdown();
    }

    #[test]
    fn fatal_decode_failure_reaches_the_driver() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let executor = TestExecutor::new(Arc::clone(&calls));
        executor.fail_next_decode();
        let scheduler = test_scheduler(executor, BlockPool::new(16, 64).expect("pool"), vec![]);
        let mut harness = Harness::spawn(scheduler);

        let (_control, pending) = harness.submit(request(vec![1, 2, 3], 10, StopPolicy::default()));
        let collected = harness.collect(pending);
        match collected.terminal {
            Terminal::Failed { message, .. } => assert!(
                message.contains("injected decode failure"),
                "the write-off must carry the real error: {message}"
            ),
            other => panic!("fatal decode must fail the request, got {other:?}"),
        }
        assert_eq!(harness.live.health.phase(), EnginePhase::Failed);
        harness.shutdown();
    }

    #[test]
    fn prefix_cache_hits_report_cached_tokens_and_metrics() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let executor = TestExecutor::new(Arc::clone(&calls));
        let scheduler = test_scheduler(executor, BlockPool::new(16, 64).expect("pool"), vec![]);
        let mut harness = Harness::spawn(scheduler);

        let prompt_a: Vec<u32> = (100..133).collect();
        let (_a_control, a) = harness.submit(request(prompt_a.clone(), 1, StopPolicy::default()));
        let a = harness.collect(a);
        assert_eq!(a.tokens, vec![1]);
        assert_eq!(a.cached_tokens, Some(0));

        wait_until(|| {
            harness
                .live
                .handle
                .metrics()
                .prefix_cache
                .expect("prefix")
                .queries
                == 33
        });
        let after_a = harness.live.handle.metrics();
        assert_eq!(after_a.prefix_cache.expect("prefix").hits, 0);
        assert_eq!(after_a.kv_total_blocks, 64);
        assert!(after_a.kv_used_blocks > 0);
        assert!(after_a.kv_used_blocks <= after_a.kv_total_blocks);

        let mut prompt_b = prompt_a[..32].to_vec();
        prompt_b.extend([900, 901]);
        let (_b_control, b) = harness.submit(request(prompt_b, 1, StopPolicy::default()));
        let b = harness.collect(b);
        assert_eq!(b.cached_tokens, Some(32));
        wait_until(|| {
            let prefix = harness.live.handle.metrics().prefix_cache.expect("prefix");
            prefix.queries == 67 && prefix.hits == 32
        });
        harness.shutdown();
    }

    #[test]
    fn metrics_report_pool_and_queue_occupancy() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let executor = TestExecutor::new(Arc::clone(&calls));
        let pool = BlockPool::new(16, 32).expect("pool");
        let baseline = (pool.total_blocks() - pool.available_blocks()) as u64;
        let mut scheduler = test_scheduler(executor, pool, vec![]);

        let empty = scheduler.metrics();
        assert_eq!(empty.kv_total_blocks, 32);
        assert_eq!(empty.kv_used_blocks, baseline);
        assert_eq!(empty.num_running_reqs, 0);
        assert_eq!(empty.num_waiting_reqs, 0);
        assert_eq!(empty.prefix_cache, Some(PrefixCacheCounters::default()));

        scheduler.submit(QueuedRequest {
            id: RequestId::new(1),
            request: request(vec![1, 2, 3, 4], 8, StopPolicy::default()),
        });
        assert_eq!(scheduler.metrics().num_waiting_reqs, 1);

        let mut kv = scheduler.pool.new_request(vec![1, 2, 3, 4], 8, None);
        kv.schedule_prefill(4, &scheduler.pool)
            .expect("active prefill blocks");
        scheduler.active.push(ActiveKimiRequest {
            id: RequestId::new(2),
            prompt_len: 4,
            completion_tokens: 1,
            max_tokens: 8,
            last_token: 1,
            stop_policy: StopPolicy::default(),
            options: KimiRowOptions::default(),
            kv,
        });

        let occupied = scheduler.metrics();
        assert_eq!(occupied.num_running_reqs, 1);
        assert_eq!(occupied.num_waiting_reqs, 1);
        assert!(occupied.kv_used_blocks > baseline);
        assert!(occupied.kv_used_blocks <= occupied.kv_total_blocks);
    }

    #[test]
    fn oversized_requests_and_page_boundaries_are_rejected_before_forward() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        // 4 pages total: 1 padding block leaves 3 usable blocks (48 lifetime tokens).
        let executor = TestExecutor::new(Arc::clone(&calls));
        let scheduler = test_scheduler(executor, BlockPool::new(16, 4).expect("tiny pool"), vec![]);
        let mut harness = Harness::spawn(scheduler);

        // Per-request context ceiling: prompt (2) + max_tokens (8192) - 1 = 8193 > 8192.
        let (_c1, over_ctx) = harness.submit(request(
            vec![11, 22],
            crate::runner::worker::KIMI_MAX_REQUEST_TOKENS,
            StopPolicy::default(),
        ));
        let over_ctx = harness.collect(over_ctx);
        assert!(over_ctx.tokens.is_empty());
        assert!(matches!(
            over_ctx.terminal,
            Terminal::Rejected {
                reason: RejectReason::ContextLength { .. },
                ..
            }
        ));

        // Page boundary: 48-token prompt + 1 output = 49 lifetime tokens = ceil(49/16) = 4 > 3 blocks.
        let (_c2, over_pool) = harness.submit(request((0..48).collect(), 1, StopPolicy::default()));
        let over_pool = harness.collect(over_pool);
        assert!(over_pool.tokens.is_empty());
        assert!(matches!(
            over_pool.terminal,
            Terminal::Rejected {
                reason: RejectReason::KvBudget {
                    prompt_tokens: 48,
                    worst_case_tokens: 48,
                },
                ..
            }
        ));
        assert!(
            calls.lock().expect("calls").is_empty(),
            "rejected oversized requests must not reach the executor"
        );

        // One token shorter fits exactly: 47-token prompt + 1 output = 48 tokens = 3 blocks.
        let (_c3, exact_fit) = harness.submit(request((0..47).collect(), 1, StopPolicy::default()));
        let exact_fit = harness.collect(exact_fit);
        assert_eq!(exact_fit.tokens, vec![1]);
        assert!(matches!(
            exact_fit.terminal,
            Terminal::Finished {
                reason: FinishReason::Length,
                completion_tokens: 1,
                ..
            }
        ));
        harness.shutdown();
    }

    #[test]
    fn full_pool_defers_until_active_request_finishes_and_releases_budget() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let gate = Arc::new(DecodeGate::default());
        let executor = TestExecutor::new(Arc::clone(&calls))
            .with_gate(Arc::clone(&gate))
            .with_prefill_next(7)
            .with_decode_next(8);
        // 5 pages total: 1 padding block leaves 4 usable blocks.
        let pool = BlockPool::new(16, 5).expect("tiny pool");
        let baseline = (pool.total_blocks() - pool.available_blocks()) as u64;
        let scheduler = test_scheduler(executor, pool, vec![]);
        let mut harness = Harness::spawn(scheduler);

        // Request A: 33 prompt + 4 output = 37 lifetime tokens -> ceil(37/16) = 3 blocks.
        let (_a_control, a) =
            harness.submit(request((100..133).collect(), 4, StopPolicy::default()));
        wait_until(|| decode_call_count(&calls) >= 1);

        // Request B: 17 prompt + 1 output = 18 lifetime tokens -> ceil(18/16) = 2 blocks.
        // Only 1 budget block remains while A is active, so B must wait rather than
        // being rejected or over-admitted. Advance two decode steps so step 1 drains
        // B into `pending`, defers it, and publishes `num_waiting_reqs == 1` while A
        // still holds its lifetime reservation on step 2.
        let (_b_control, b) =
            harness.submit(request((200..217).collect(), 1, StopPolicy::default()));
        gate.allow(2);
        wait_until(|| {
            decode_call_count(&calls) >= 3 && harness.live.handle.metrics().num_waiting_reqs == 1
        });
        assert!(
            !calls
                .lock()
                .expect("calls")
                .iter()
                .any(|call| matches!(call, ForwardCall::Prefill { input_ids, .. } if input_ids.first() == Some(&200))),
            "B must stay deferred while A holds its lifetime KV budget"
        );

        // Letting A finish releases its KV reservation so B is admitted and completes.
        gate.release();
        let a = harness.collect(a);
        assert_eq!(a.tokens, vec![7, 8, 8, 8]);
        assert!(matches!(
            a.terminal,
            Terminal::Finished {
                reason: FinishReason::Length,
                completion_tokens: 4,
                ..
            }
        ));

        let b = harness.collect(b);
        assert_eq!(b.tokens, vec![7]);
        assert!(matches!(
            b.terminal,
            Terminal::Finished {
                reason: FinishReason::Length,
                completion_tokens: 1,
                ..
            }
        ));

        wait_until(|| {
            let metrics = harness.live.handle.metrics();
            metrics.num_running_reqs == 0
                && metrics.num_waiting_reqs == 0
                && metrics.kv_used_blocks == baseline
        });
        harness.shutdown();
    }
}
