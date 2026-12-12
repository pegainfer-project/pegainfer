//! Mixed-request greedy serving for the DeepSeek-V2-Lite EP2 gate.
//!
//! This is the first serving-semantics gate for the model. It keeps one
//! `DecodeCache` per active request, admits only shapes the current runtime can
//! honour exactly, and retires each request independently when validation, an
//! abort, a stop token, length, or its own decode error ends it.

use std::collections::VecDeque;
use std::mem;
use std::time::Instant;

mod grouping;
mod trace;

use anyhow::Result;
use anyhow::ensure;
use grouping::common_decode_position;
use grouping::restore_surviving_rows;
use grouping::take_decode_position_groups;
use log::info;
use pegainfer_frontend::engine::FinishReason;
use pegainfer_frontend::engine::QueuedRequest;
use pegainfer_frontend::engine::RejectReason;
use pegainfer_frontend::engine::Request;
use pegainfer_frontend::engine::RequestId;
use pegainfer_frontend::engine::RequestLedger;
use pegainfer_frontend::engine::Scheduler;
use pegainfer_frontend::engine::SchedulerMetrics;
use pegainfer_frontend::engine::StopPolicy;
use pegainfer_frontend::engine::unix_now_s;
use trace::RequestTrace;
use trace::ScheduledTrace;
use trace::http_trace_payload;

use crate::Config;
use crate::attribution::DecodeAttributionProfile;
use crate::host_ops::DecodeCache;
use crate::runtime::DeepSeekV2LiteEp2Generator;
use crate::runtime::GenerationStats;

pub(crate) const DEFAULT_MAX_ACTIVE_REQUESTS: usize = 8;

/// Prompt attention pairs one step prefills. Prefill attention runs on the
/// host, one query against each position up to its own, so its cost grows
/// with these pairs. Bounding them keeps every step well inside the
/// frontend's heartbeat timeout: a short prompt prefills whole, a long one a
/// chunk per step that shrinks as it goes deeper, and running requests decode
/// between its chunks.
pub(crate) const PREFILL_PAIRS_PER_STEP: usize = 1 << 16;

pub(crate) struct MixedRequestScheduler {
    generator: DeepSeekV2LiteEp2Generator,
    pending: VecDeque<PendingRequest>,
    prefilling: Option<PrefillingRequest>,
    active: Vec<ActiveRequestState>,
    max_active_requests: usize,
}

/// An admitted request whose prompt has more chunks to prefill.
struct PrefillingRequest {
    pending: PendingRequest,
    scheduled: ScheduledTrace,
    started: Instant,
    cache: DecodeCache,
    stats: GenerationStats,
    prefilled: usize,
}

struct PendingRequest {
    id: RequestId,
    /// When the scheduler took the request; the HTTP trace measures queue
    /// wait from here.
    queued_at_unix_s: f64,
    request: Request,
}

struct ActiveRequestState {
    id: RequestId,
    label: String,
    prompt_len: usize,
    max_tokens: usize,
    generated: usize,
    last_token: u32,
    finish_policy: FinishPolicy,
    cache: DecodeCache,
    stats: GenerationStats,
    trace: RequestTrace,
}

struct FinishPolicy {
    eos_token_ids: Vec<u32>,
    stop: StopPolicy,
}

struct AdmissionBatch {
    admitted: Vec<PendingRequest>,
    rejected: Vec<(PendingRequest, RejectReason)>,
    finished: Vec<PendingRequest>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum AdmissionDecision {
    Admit,
    Reject(RejectReason),
    Finish(FinishReason),
}

impl Scheduler for MixedRequestScheduler {
    fn submit(&mut self, request: QueuedRequest) {
        self.pending.push_back(PendingRequest {
            id: request.id,
            queued_at_unix_s: unix_now_s(),
            request: request.request,
        });
    }

    fn step(&mut self, ledger: &mut RequestLedger) -> Result<()> {
        retire_aborted(
            ledger,
            &mut self.pending,
            &mut self.prefilling,
            &mut self.active,
        );
        let budget = match self.prefilling.take() {
            Some(prefilling) => {
                let pairs = self.prefill_chunk(prefilling, ledger);
                // A request aborted while the chunk ran retires before admission
                // can reject or finish it.
                retire_aborted(
                    ledger,
                    &mut self.pending,
                    &mut self.prefilling,
                    &mut self.active,
                );
                PREFILL_PAIRS_PER_STEP.saturating_sub(pairs)
            }
            None => PREFILL_PAIRS_PER_STEP,
        };
        self.admit_ready_requests(ledger, budget);
        if !self.active.is_empty() {
            self.decode_round(ledger);
        }
        Ok(())
    }

    fn metrics(&self) -> SchedulerMetrics {
        SchedulerMetrics {
            num_running_reqs: (self.active.len() + usize::from(self.prefilling.is_some())) as u64,
            num_waiting_reqs: self.pending.len() as u64,
            ..SchedulerMetrics::default()
        }
    }

    // One process drives both EP ranks, so no peer waits on an idle step.
    fn may_park_when_idle(&self) -> bool {
        true
    }
}

impl MixedRequestScheduler {
    pub(crate) fn new(generator: DeepSeekV2LiteEp2Generator) -> Self {
        Self {
            generator,
            pending: VecDeque::new(),
            prefilling: None,
            active: Vec::new(),
            max_active_requests: DEFAULT_MAX_ACTIVE_REQUESTS,
        }
    }

    fn admit_ready_requests(&mut self, ledger: &mut RequestLedger, budget: usize) {
        let supported_context = self.generator.config().supported_plain_rope_context();
        let batch = take_admission_batch(
            &mut self.pending,
            self.active.len() + usize::from(self.prefilling.is_some()),
            self.max_active_requests,
            supported_context,
            budget,
            PREFILL_PAIRS_PER_STEP,
        );

        for (pending, reason) in batch.rejected {
            log_pending_terminal_trace(
                &pending,
                &scheduled_trace(&pending),
                FinishReason::Error,
                0,
                Some(&reason.to_string()),
                self.active.len(),
                self.pending.len(),
            );
            ledger.reject(pending.id, reason);
        }

        for pending in batch.finished {
            ledger.admit(pending.id);
            log_pending_terminal_trace(
                &pending,
                &scheduled_trace(&pending),
                FinishReason::Length,
                0,
                None,
                self.active.len(),
                self.pending.len(),
            );
            ledger.finish(pending.id, FinishReason::Length);
        }

        for pending in batch.admitted {
            if self.active.len() >= self.max_active_requests {
                self.pending.push_front(pending);
                break;
            }
            // The frontend may abort a request while an earlier one prefills.
            if ledger.is_aborted(pending.id) {
                log_schedule_disconnect_trace(
                    &pending,
                    &scheduled_trace(&pending),
                    self.active.len(),
                    self.pending.len(),
                );
                ledger.retire(pending.id);
                continue;
            }
            let scheduled = scheduled_trace(&pending);
            ledger.admit(pending.id);
            let prefilling = PrefillingRequest {
                cache: DecodeCache::new(self.generator.config()),
                stats: self
                    .generator
                    .new_generation_stats(pending.request.prompt_tokens.len()),
                started: Instant::now(),
                prefilled: 0,
                scheduled,
                pending,
            };
            self.prefill_chunk(prefilling, ledger);
        }
    }

    /// Prefill the request's next chunk and return its attention pairs. A request
    /// whose prompt ends here ships its first token and joins the active set;
    /// one with more prompt left waits for the next step.
    fn prefill_chunk(
        &mut self,
        mut prefilling: PrefillingRequest,
        ledger: &mut RequestLedger,
    ) -> usize {
        let prompt = &prefilling.pending.request.prompt_tokens;
        let start = prefilling.prefilled;
        let end = start + prefill_chunk_len(start, prompt.len() - start, PREFILL_PAIRS_PER_STEP);
        let mut attribution = DecodeAttributionProfile::disabled();
        let next = self
            .generator
            .prefill_next_token(
                &prompt[start..end],
                start,
                &mut prefilling.cache,
                &mut prefilling.stats,
                &mut attribution,
            )
            .and_then(|token| {
                if end == prompt.len() {
                    self.generator.attach_device_kv(&mut prefilling.cache)?;
                }
                Ok(token)
            });
        let next = match next {
            Ok(_) if end < prompt.len() => {
                prefilling.prefilled = end;
                self.prefilling = Some(prefilling);
                return prefill_pairs(start, end - start);
            }
            Ok(token) => token,
            Err(err) => {
                let message = err.to_string();
                log_prefill_error_trace(
                    &prefilling.pending,
                    &prefilling.scheduled,
                    prompt.len(),
                    prefilling.started.elapsed().as_secs_f64() * 1000.0,
                    &message,
                    self.active.len(),
                    self.pending.len(),
                );
                ledger.fail(prefilling.pending.id, message);
                return prefill_pairs(start, end - start);
            }
        };
        let prefill_done_unix_s = unix_now_s();
        let prefill_ms = prefilling.started.elapsed().as_secs_f64() * 1000.0;
        let PrefillingRequest {
            pending,
            scheduled,
            cache,
            stats,
            ..
        } = prefilling;
        let prompt_len = pending.request.prompt_tokens.len();

        let mut active = ActiveRequestState {
            id: pending.id,
            label: trace_request_id(&pending),
            prompt_len,
            max_tokens: pending.request.max_tokens,
            generated: 0,
            last_token: next,
            finish_policy: FinishPolicy {
                eos_token_ids: self.generator.config().eos_token_ids.clone(),
                stop: pending.request.stop_policy,
            },
            cache,
            stats,
            trace: RequestTrace::new(
                scheduled.queued_at_unix_s,
                scheduled.scheduled_at_unix_s,
                prefill_done_unix_s,
                prefill_ms,
            ),
        };
        active
            .trace
            .note_scheduler_state(self.active.len() + 1, self.pending.len());

        if !active.emit_token_or_finish(ledger, next, self.active.len(), self.pending.len()) {
            self.active.push(active);
        }
        prefill_pairs(start, end - start)
    }

    fn decode_round(&mut self, ledger: &mut RequestLedger) {
        self.retire_bad_cache_positions(ledger);
        let active_set_size = self.active.len();
        if active_set_size == 0 {
            return;
        }
        for state in &mut self.active {
            state
                .trace
                .note_scheduler_state(active_set_size, self.pending.len());
        }
        if active_set_size == 1 {
            let row = self.active.pop().expect("single active row present");
            let mut active_remaining = active_set_size;
            if let Some(survivor) = self.decode_single_row(ledger, (0, row), &mut active_remaining)
            {
                self.active.push(survivor.1);
            }
            return;
        }

        // Device attention gives every row its own position, so all active rows
        // share one step. Host attention needs one position per batch.
        if self.generator.device_decode_enabled() || common_decode_position(&self.active).is_some()
        {
            let rows: Vec<_> = self.active.drain(..).enumerate().collect();
            let mut active_remaining = active_set_size;
            self.active = restore_surviving_rows(self.decode_batch_group(
                ledger,
                rows,
                &mut active_remaining,
            ));
            return;
        }

        let groups = take_decode_position_groups(&mut self.active);
        let mut survivors = Vec::new();
        let mut active_remaining = active_set_size;
        for group in groups {
            if group.rows.len() > 1 {
                survivors.extend(self.decode_batch_group(
                    ledger,
                    group.rows,
                    &mut active_remaining,
                ));
            } else {
                let mut rows = group.rows;
                if let Some(row) = rows.pop() {
                    if let Some(survivor) =
                        self.decode_single_row(ledger, row, &mut active_remaining)
                    {
                        survivors.push(survivor);
                    }
                }
            }
        }
        self.active = restore_surviving_rows(survivors);
    }

    fn retire_bad_cache_positions(&mut self, ledger: &mut RequestLedger) {
        let config = self.generator.config();
        let active_set_size = self.active.len();
        let pending_queue_size = self.pending.len();
        let mut active_set_size_after_terminal = active_set_size;
        let mut survivors = Vec::with_capacity(self.active.len());
        for state in self.active.drain(..) {
            match state.cache_position(config) {
                Ok(()) => survivors.push(state),
                Err(message) => {
                    active_set_size_after_terminal =
                        active_set_size_after_terminal.saturating_sub(1);
                    state.emit_error(
                        ledger,
                        message.to_string(),
                        active_set_size_after_terminal,
                        pending_queue_size,
                    );
                }
            }
        }
        self.active = survivors;
    }

    fn decode_batch_group(
        &mut self,
        ledger: &mut RequestLedger,
        rows: Vec<(usize, ActiveRequestState)>,
        active_remaining: &mut usize,
    ) -> Vec<(usize, ActiveRequestState)> {
        let group_size = rows.len();
        let (indices, mut states): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
        let tokens: Vec<_> = states.iter().map(|state| state.last_token).collect();
        let positions: Vec<_> = states
            .iter()
            .map(ActiveRequestState::next_decode_position)
            .collect();
        let token_index = states
            .iter()
            .map(|state| state.generated)
            .min()
            .unwrap_or(0);
        let prompt_tokens = states.iter().map(|state| state.prompt_len).sum();
        let mut stats = self.generator.new_generation_stats(prompt_tokens);
        let mut attribution = DecodeAttributionProfile::disabled();
        let mut caches: Vec<_> = states
            .iter_mut()
            .map(|state| mem::take(&mut state.cache))
            .collect();
        let decode_start = Instant::now();
        let result = self.generator.decode_next_tokens_batch(
            &tokens,
            &positions,
            &mut caches,
            &mut stats,
            &mut attribution,
            token_index,
        );
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;

        let pending_queue_size = self.pending.len();
        match result {
            Ok(next_tokens) if next_tokens.len() == group_size => {
                for (state, cache) in states.iter_mut().zip(caches) {
                    state.cache = cache;
                    state.trace.note_decode_step(group_size, decode_ms);
                }
                apply_decoded_tokens_to_rows(
                    ledger,
                    indices,
                    states,
                    next_tokens,
                    active_remaining,
                    pending_queue_size,
                )
            }
            // The batched path mutates per-row caches as it advances through the
            // model. This gate avoids full-cache rollback clones; a batch decode
            // failure is therefore a shared runtime error for the active rows.
            Ok(next_tokens) => {
                retire_rows_with_error(
                    ledger,
                    states,
                    &format!(
                        "DeepSeek-V2-Lite batched decode returned {} rows for {} active requests",
                        next_tokens.len(),
                        group_size
                    ),
                    active_remaining,
                    pending_queue_size,
                );
                Vec::new()
            }
            Err(err) => {
                retire_rows_with_error(
                    ledger,
                    states,
                    &format!(
                        "DeepSeek-V2-Lite batched decode failed for {} active requests: {err}",
                        group_size
                    ),
                    active_remaining,
                    pending_queue_size,
                );
                Vec::new()
            }
        }
    }

    fn decode_single_row(
        &mut self,
        ledger: &mut RequestLedger,
        (idx, mut state): (usize, ActiveRequestState),
        active_remaining: &mut usize,
    ) -> Option<(usize, ActiveRequestState)> {
        let token = state.last_token;
        let position = state.next_decode_position();
        let token_index = state.generated;
        let decode_start = Instant::now();
        let result = self.generator.decode_next_token(
            token,
            position,
            &mut state.cache,
            &mut state.stats,
            &mut DecodeAttributionProfile::disabled(),
            token_index,
        );
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        match result {
            Ok(next) => {
                state.trace.note_decode_step(1, decode_ms);
                let terminal_active_set_size = active_remaining.saturating_sub(1);
                if state.emit_token_or_finish(
                    ledger,
                    next,
                    terminal_active_set_size,
                    self.pending.len(),
                ) {
                    *active_remaining = terminal_active_set_size;
                    None
                } else {
                    Some((idx, state))
                }
            }
            Err(err) => {
                *active_remaining = active_remaining.saturating_sub(1);
                state.emit_error(
                    ledger,
                    err.to_string(),
                    *active_remaining,
                    self.pending.len(),
                );
                None
            }
        }
    }
}

/// Drop every request the frontend aborted, queued or running, before the
/// step spends work on it.
fn retire_aborted(
    ledger: &mut RequestLedger,
    pending: &mut VecDeque<PendingRequest>,
    prefilling: &mut Option<PrefillingRequest>,
    active: &mut Vec<ActiveRequestState>,
) {
    let mut queued = pending.len();
    pending.retain(|req| {
        if !ledger.is_aborted(req.id) {
            return true;
        }
        queued -= 1;
        log_schedule_disconnect_trace(req, &scheduled_trace(req), active.len(), queued);
        ledger.retire(req.id);
        false
    });

    if let Some(req) = prefilling.take_if(|req| ledger.is_aborted(req.pending.id)) {
        log_pending_terminal_trace(
            &req.pending,
            &req.scheduled,
            FinishReason::Error,
            0,
            Some(&abort_message(0, "the end of its prefill")),
            active.len(),
            pending.len(),
        );
        ledger.retire(req.pending.id);
    }

    let mut active_remaining = active.len();
    active.retain_mut(|state| {
        if !ledger.is_aborted(state.id) {
            return true;
        }
        active_remaining -= 1;
        let message = abort_message(state.generated, "token emit");
        state.log_http_trace(
            FinishReason::Error,
            Some(&message),
            active_remaining,
            pending.len(),
        );
        ledger.retire(state.id);
        false
    });
}

fn apply_decoded_tokens_to_rows(
    ledger: &mut RequestLedger,
    indices: Vec<usize>,
    states: Vec<ActiveRequestState>,
    next_tokens: Vec<u32>,
    active_remaining: &mut usize,
    pending_queue_size: usize,
) -> Vec<(usize, ActiveRequestState)> {
    indices
        .into_iter()
        .zip(states.into_iter().zip(next_tokens))
        .filter_map(|(idx, (mut state, token))| {
            let terminal_active_set_size = active_remaining.saturating_sub(1);
            if state.emit_token_or_finish(
                ledger,
                token,
                terminal_active_set_size,
                pending_queue_size,
            ) {
                *active_remaining = terminal_active_set_size;
                None
            } else {
                Some((idx, state))
            }
        })
        .collect()
}

fn retire_rows_with_error(
    ledger: &mut RequestLedger,
    states: Vec<ActiveRequestState>,
    message: &str,
    active_remaining: &mut usize,
    pending_queue_size: usize,
) {
    for state in states {
        *active_remaining = active_remaining.saturating_sub(1);
        state.emit_error(
            ledger,
            message.to_string(),
            *active_remaining,
            pending_queue_size,
        );
    }
}

impl ActiveRequestState {
    fn next_decode_position(&self) -> usize {
        self.prompt_len + self.generated - 1
    }

    fn cache_position(&self, config: &Config) -> Result<()> {
        let expected = self.next_decode_position();
        let actual = self.cache.position(config)?;
        ensure!(
            actual == expected,
            "DeepSeek-V2-Lite request {} cache position mismatch: cache_len={}, expected={expected}",
            self.label,
            actual
        );
        Ok(())
    }

    /// Ship `token` and report whether it ended the request. A stop token
    /// ships too: the frontend decides what of it reaches the client.
    fn emit_token_or_finish(
        &mut self,
        ledger: &mut RequestLedger,
        token: u32,
        active_set_size_at_terminal: usize,
        pending_queue_size_at_terminal: usize,
    ) -> bool {
        // An abort that lands during this step's prefill or decode retires the
        // request before anything ships, as one that lands between steps does.
        if ledger.is_aborted(self.id) {
            let message = abort_message(self.generated, "token emit");
            self.log_http_trace(
                FinishReason::Error,
                Some(&message),
                active_set_size_at_terminal,
                pending_queue_size_at_terminal,
            );
            ledger.retire(self.id);
            return true;
        }
        self.last_token = token;
        ledger.push_tokens(self.id, &[token], &[]);
        self.trace
            .first_token_emit_unix_s
            .get_or_insert_with(unix_now_s);
        self.generated += 1;

        let policy = &self.finish_policy;
        let (reason, cause) = match policy
            .stop
            .classify(token, |id| policy.eos_token_ids.contains(&id))
        {
            Some(cause) => (FinishReason::Stop, Some(cause)),
            None if self.generated == self.max_tokens => (FinishReason::Length, None),
            None => return false,
        };
        self.log_http_trace(
            reason,
            None,
            active_set_size_at_terminal,
            pending_queue_size_at_terminal,
        );
        ledger.finish_with_cause(self.id, reason, cause);
        true
    }

    fn emit_error(
        mut self,
        ledger: &mut RequestLedger,
        message: String,
        active_set_size_at_terminal: usize,
        pending_queue_size_at_terminal: usize,
    ) {
        self.log_http_trace(
            FinishReason::Error,
            Some(&message),
            active_set_size_at_terminal,
            pending_queue_size_at_terminal,
        );
        ledger.fail(self.id, message);
    }

    fn log_http_trace(
        &mut self,
        finish_reason: FinishReason,
        error: Option<&str>,
        active_set_size_at_terminal: usize,
        pending_queue_size_at_terminal: usize,
    ) {
        self.trace
            .note_terminal_state(active_set_size_at_terminal, pending_queue_size_at_terminal);
        log_http_trace(
            &self.label,
            &self.trace,
            self.prompt_len,
            self.generated,
            finish_reason,
            error,
        );
    }
}

fn scheduled_trace(pending: &PendingRequest) -> ScheduledTrace {
    ScheduledTrace {
        queued_at_unix_s: pending.queued_at_unix_s,
        scheduled_at_unix_s: unix_now_s(),
    }
}

/// An abort before any token shipped reads as a disconnect, after one as a
/// cancel, the split the trace's terminal reasons report.
fn abort_message(completion_tokens: usize, stage: &str) -> String {
    if completion_tokens == 0 {
        format!("client disconnected before {stage}")
    } else {
        format!("client cancelled before {stage}")
    }
}

fn trace_request_id(pending: &PendingRequest) -> String {
    pending
        .request
        .client_label
        .as_deref()
        .map_or_else(|| pending.id.to_string(), str::to_string)
}

fn log_pending_terminal_trace(
    pending: &PendingRequest,
    scheduled: &ScheduledTrace,
    finish_reason: FinishReason,
    completion_tokens: usize,
    error: Option<&str>,
    active_set_size_at_terminal: usize,
    pending_queue_size_at_terminal: usize,
) {
    let mut trace =
        RequestTrace::terminal(scheduled.queued_at_unix_s, scheduled.scheduled_at_unix_s);
    trace.note_terminal_state(active_set_size_at_terminal, pending_queue_size_at_terminal);
    log_http_trace(
        &trace_request_id(pending),
        &trace,
        pending.request.prompt_tokens.len(),
        completion_tokens,
        finish_reason,
        error,
    );
}

fn log_schedule_disconnect_trace(
    pending: &PendingRequest,
    scheduled: &ScheduledTrace,
    active_set_size_at_terminal: usize,
    pending_queue_size_at_terminal: usize,
) {
    log_pending_terminal_trace(
        pending,
        scheduled,
        FinishReason::Error,
        0,
        Some(&abort_message(0, "scheduled event")),
        active_set_size_at_terminal,
        pending_queue_size_at_terminal,
    );
}

fn log_prefill_error_trace(
    pending: &PendingRequest,
    scheduled: &ScheduledTrace,
    prompt_tokens: usize,
    prefill_ms: f64,
    message: &str,
    active_set_size_at_terminal: usize,
    pending_queue_size_at_terminal: usize,
) {
    let mut trace =
        RequestTrace::terminal(scheduled.queued_at_unix_s, scheduled.scheduled_at_unix_s);
    trace.prefill_done_unix_s = Some(unix_now_s());
    trace.prefill_ms = Some(prefill_ms);
    trace.note_terminal_state(active_set_size_at_terminal, pending_queue_size_at_terminal);
    log_http_trace(
        &trace_request_id(pending),
        &trace,
        prompt_tokens,
        0,
        FinishReason::Error,
        Some(message),
    );
}

fn log_http_trace(
    request_id: &str,
    trace: &RequestTrace,
    prompt_tokens: usize,
    completion_tokens: usize,
    finish_reason: FinishReason,
    error: Option<&str>,
) {
    let payload = http_trace_payload(
        request_id,
        trace,
        prompt_tokens,
        completion_tokens,
        finish_reason,
        error,
    );
    info!("pegainfer_http_trace {payload}");
}

/// Attention pairs of prefilling `len` prompt tokens from position `start`.
fn prefill_pairs(start: usize, len: usize) -> usize {
    len * start + len * (len + 1) / 2
}

/// Prompt tokens from position `start`, at least one and at most `remaining`,
/// whose prefill fits `pairs`.
fn prefill_chunk_len(start: usize, remaining: usize, pairs: usize) -> usize {
    let mut len = 1;
    while len < remaining && prefill_pairs(start, len + 1) <= pairs {
        len += 1;
    }
    len
}

/// Take the queue's head in order while slots and the step's prefill
/// `budget` of attention pairs last. A prompt that fits `per_step` prefills
/// whole in this step. A longer one starts only on an untouched budget, so its
/// chunks fall on the same boundaries however the steps around it run.
fn take_admission_batch(
    pending: &mut VecDeque<PendingRequest>,
    active_len: usize,
    max_active_requests: usize,
    supported_context: usize,
    mut budget: usize,
    per_step: usize,
) -> AdmissionBatch {
    let mut batch = AdmissionBatch {
        admitted: Vec::new(),
        rejected: Vec::new(),
        finished: Vec::new(),
    };

    while let Some(pending_req) = pending.pop_front() {
        let pairs = prefill_pairs(0, pending_req.request.prompt_tokens.len());
        let fits = if pairs <= per_step {
            pairs <= budget
        } else {
            budget == per_step
        };
        let can_admit = active_len + batch.admitted.len() < max_active_requests && fits;
        match admission_decision(&pending_req, supported_context) {
            AdmissionDecision::Admit if can_admit => {
                budget = budget.saturating_sub(pairs);
                batch.admitted.push(pending_req);
            }
            AdmissionDecision::Admit => {
                pending.push_front(pending_req);
                break;
            }
            AdmissionDecision::Reject(reason) => batch.rejected.push((pending_req, reason)),
            AdmissionDecision::Finish(FinishReason::Length) => batch.finished.push(pending_req),
            AdmissionDecision::Finish(reason) => {
                batch.rejected.push((
                    pending_req,
                    RejectReason::Unsupported {
                        feature: format!("an admission finish reason of {reason:?}"),
                    },
                ));
            }
        }
    }

    batch
}

fn admission_decision(req: &PendingRequest, supported_context: usize) -> AdmissionDecision {
    let request = &req.request;
    let unsupported =
        |feature: String| AdmissionDecision::Reject(RejectReason::Unsupported { feature });
    if !request.params.is_greedy() {
        return unsupported(format!(
            "sampling (temperature={}, top_k={}, top_p={}): it decodes greedily only",
            request.params.temperature, request.params.top_k, request.params.top_p
        ));
    }
    if request.logprobs.is_some() || request.prompt_logprobs.is_some() {
        return unsupported("completion or prompt logprobs".to_string());
    }
    if request.lora_adapter.is_some() {
        return unsupported("LoRA adapters".to_string());
    }
    // Nothing here hands the K/V over; served as a plain generation, a
    // request that asks for a transfer would lose it without a word.
    if request
        .kv_transfer_params
        .as_ref()
        .is_some_and(|params| !params.is_null())
    {
        return unsupported("kv_transfer".to_string());
    }
    if request.prompt_tokens.is_empty() {
        return unsupported("an empty prompt".to_string());
    }
    if request.max_tokens == 0 {
        return AdmissionDecision::Finish(FinishReason::Length);
    }

    let prompt_tokens = request.prompt_tokens.len();
    let requested_context = prompt_tokens.checked_add(request.max_tokens);
    if requested_context.is_none_or(|total| total > supported_context) {
        return AdmissionDecision::Reject(RejectReason::ContextLength {
            prompt_tokens,
            max_tokens: request.max_tokens,
            limit: supported_context,
        });
    }

    AdmissionDecision::Admit
}

#[cfg(test)]
mod tests;
