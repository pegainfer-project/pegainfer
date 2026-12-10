//! Qwen3.5 step scheduler: batches requests on a dedicated GPU owner thread.
//!
//! Retains model-specific state alongside the frontend request ledger:
//! - `RecurrentState` alongside content-hashed `RequestKv` (hybrid attention)
//! - `BatchDecodeGraphState` for CUDA Graph batch decode (stable-address slots)

mod backend;
#[cfg(test)]
mod chunked_prefill_tests;
#[cfg(test)]
mod e2e_tests;
mod emit;
pub(crate) mod plan;
mod steps;
mod telemetry;
mod tp;
use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::mpsc as std_mpsc;
use std::thread;
use std::time::Instant;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use anyhow::Result;
use cudarc::driver::CudaEvent;
use cudarc::driver::CudaStream;
use cudarc::driver::sys;
use log::debug;
use log::info;
use log::warn;
use pegainfer_core::tensor::HiddenStates;
use pegainfer_frontend::engine::Engine;
use pegainfer_frontend::engine::EngineHealth;
use pegainfer_frontend::engine::EngineInfo;
use pegainfer_frontend::engine::FinishReason;
use pegainfer_frontend::engine::KvCapacity;
use pegainfer_frontend::engine::LiveScheduler;
use pegainfer_frontend::engine::QueuedRequest;
use pegainfer_frontend::engine::RejectReason as EngineRejectReason;
use pegainfer_frontend::engine::Request;
use pegainfer_frontend::engine::RequestId as FrontendRequestId;
use pegainfer_frontend::engine::RequestLedger;
use pegainfer_frontend::engine::Scheduler;
use pegainfer_frontend::engine::SchedulerMetrics;
use pegainfer_frontend::engine::StopPolicy;
use pegainfer_frontend::engine::TokenLogprob;
use pegainfer_frontend::engine::drive_with_health;
use pegainfer_frontend::engine::panic_message;
use pegainfer_frontend::engine::scheduler_pair;
use pegainfer_frontend::engine::spawn_scheduler;
use pegainfer_frontend::sampler::SamplingParams;
use pegainfer_kv_cache::KvView;
use pegainfer_kv_store::RequestKv;
use rand::SeedableRng;
use rand::rngs::StdRng;

use self::backend::*;
use self::emit::*;
use self::plan::ActiveKvBudget;
use self::plan::CohortId;
use self::plan::PrefillKvBudget;
use self::plan::PrefillQueueState;
use self::plan::RejectReason;
use self::plan::StepPlan;
use self::plan::StepPolicy;
use self::plan::admit_pending_requests;
use self::plan::assign_cohort;
use self::plan::compaction_after_retire;
use self::plan::next_decode_cohort;
use self::plan::plan_step;
use self::plan::prefilling_future_pages;
use self::plan::slot_for_new_request;
use self::plan::survivors_fit_one_cohort;
use self::steps::*;
use self::telemetry::*;
use self::tp::*;
use crate::Qwen35DecodeOverlap;
use crate::batch_decode_graph::BatchDecodeGraphState;
use crate::executor::DecodeRequestResult;
use crate::executor::DecodeResult;
use crate::executor::PrefillRequestResult;
use crate::executor::PrefillResult;
use crate::executor::RequestId;
use crate::logprobs::snapshot_requested_logprobs;
use crate::prefix_cache::Qwen35PrefixCache;
use crate::prefix_cache::RecurrentStateStore;
use crate::recurrent_state::RecurrentState;
use crate::tp_executor::DropExpectation;
use crate::tp_executor::Qwen35TpExecutor;
use crate::tp_executor::TpDecodeStepItem;
use crate::tp_executor::TpPrefillChunkItem;
use crate::tp_executor::TpSlotCompaction;
use crate::tp_executor::TpUnifiedPlan;
use crate::weights::Qwen35Model;

// ── Internal types ──────────────────────────────────────────────────────

/// An in-flight request being decoded. Recurrent state lives in the
/// `BatchDecodeGraphState` at `graph_slot_idx` — NOT owned here.
struct ActiveRequest35 {
    id: FrontendRequestId,
    client_label: Option<Arc<str>>,
    backend_state: ActiveBackendState,
    last_token: u32,
    max_tokens: usize,
    prompt_len: usize,
    params: SamplingParams,
    stop_policy: StopPolicy,
    /// Optional top-logprob count; Some(0) scores only the chosen token.
    logprobs: Option<usize>,
}

/// A request whose prompt is being prefilled across multiple scheduler steps.
/// It owns its growing KV and recurrent state until the prompt is exhausted,
/// at which point it is promoted into the decode batch.
struct PrefillingRequest35 {
    req: QueuedRequest,
    backend_state: PrefillBackendState,
    /// Prompt tokens prefilled so far.
    cursor: usize,
    /// Tokens to prefill in the step currently scheduled (set by `take_prefill_chunks`).
    step_chunk: usize,
}

enum ActiveBackendState {
    Single {
        kv: Box<RequestKv>,
        /// Decode cohort owning this request (A or B).
        cohort: CohortId,
        /// Slot index within this cohort's `BatchDecodeGraphState.slot_states`.
        graph_slot_idx: usize,
    },
    Tp {
        request_id: RequestId,
        /// Dense decode slot (`active` position). Graph-mode workers assert
        /// `slot_idx == row` on every decode command; eager workers ignore it.
        slot_idx: usize,
    },
}

enum PrefillBackendState {
    Single {
        kv: Box<RequestKv>,
        /// Target cohort and slot reserved at admission; prefill writes in place without allocating a new RecurrentState.
        cohort: CohortId,
        slot_idx: usize,
    },
    Tp {
        request_id: RequestId,
    },
}

#[derive(Clone, Debug, PartialEq)]
struct PrefillArtifact {
    token: u32,
    logprob: Option<TokenLogprob>,
}

#[derive(Clone, Debug, PartialEq)]
struct DecodeArtifact {
    token: u32,
    logprob: Option<TokenLogprob>,
}

struct AlignedUnifiedArtifacts {
    prefill: Vec<Option<PrefillArtifact>>,
    decode: Vec<DecodeArtifact>,
}

enum PrefillStepArtifacts {
    Single {
        tokens: Vec<u32>,
        logprobs: Vec<Option<TokenLogprob>>,
    },
    Tp(Vec<Option<PrefillArtifact>>),
}

impl PrefillStepArtifacts {
    fn final_artifact(&self, idx: usize) -> PrefillArtifact {
        match self {
            Self::Single { tokens, logprobs } => PrefillArtifact {
                token: tokens[idx],
                logprob: logprobs[idx].clone(),
            },
            Self::Tp(artifacts) => artifacts[idx]
                .clone()
                .expect("validated TP final-prefill row must contain an artifact"),
        }
    }
}

/// Default per-step prompt budget, overridden by `--max-prefill-tokens`.
pub const DEFAULT_MAX_PREFILL_TOKENS: usize = plan::STANDARD_PROMPT_CHUNK;

// ── Entry point ─────────────────────────────────────────────────────────

pub fn start_with_capacity(
    model: Qwen35Model,
    seed: u64,
    max_prefill_tokens: usize,
) -> Result<Engine> {
    start_with_capacity_and_overlap(
        model,
        seed,
        max_prefill_tokens,
        Qwen35DecodeOverlap::Off,
        StepPolicy::Fixed,
        None,
        0,
    )
}

fn scheduler_thread_name(base: &str, dp_rank: Option<usize>) -> String {
    match dp_rank {
        Some(rank) => format!("{base}-dp{rank}"),
        None => base.to_owned(),
    }
}

pub(crate) fn start_with_capacity_and_overlap(
    model: Qwen35Model,
    seed: u64,
    max_prefill_tokens: usize,
    decode_overlap: Qwen35DecodeOverlap,
    step_policy: StepPolicy,
    dp_rank: Option<usize>,
    host_slot_count: usize,
) -> Result<Engine> {
    assert!(
        max_prefill_tokens > 0,
        "max_prefill_tokens must be positive: a zero budget can never schedule a prefill chunk"
    );
    // Static instance cap for the vLLM bridge's max_model_len. Live admission
    // still uses the current page budget inside the scheduler loop.
    let backend =
        SingleGpuBackend::new(model, max_prefill_tokens, decode_overlap, host_slot_count)?;
    let total_blocks = backend.capacity_pages_for_requests();
    let block_size = backend.page_size();
    let max_num_seqs = backend.max_resident();
    let servable = servable_len(
        backend.model().capacity().max_model_len,
        total_blocks,
        block_size,
    );

    let (handle, wiring) = scheduler_pair();
    let (startup_tx, startup_rx) = std_mpsc::channel();
    let health = EngineHealth::new();
    let drive_health = health.clone();

    let join_handle = thread::Builder::new()
        .name(scheduler_thread_name("scheduler-qwen35", dp_rank))
        .spawn(move || match bind_model_thread(backend.model()) {
            Ok(_guard) => {
                let _ = startup_tx.send(Ok(()));
                drive_with_health(
                    Qwen35Scheduler::new(
                        SchedulerBackend::Single(backend),
                        seed,
                        max_prefill_tokens,
                        step_policy,
                    ),
                    wiring,
                    &drive_health,
                );
            }
            Err(err) => {
                let _ = startup_tx.send(Err(err));
            }
        })
        .expect("failed to spawn Qwen3.5 scheduler thread");

    let Ok(startup) = startup_rx.recv() else {
        let panic_note = match join_handle.join() {
            Err(panic) => format!(" (thread panicked: {})", panic_message(panic.as_ref())),
            Ok(()) => String::new(),
        };
        anyhow::bail!("Qwen3.5 scheduler exited during startup{panic_note}");
    };
    if let Err(err) = startup {
        let _ = join_handle.join();
        return Err(err);
    }
    Ok(Engine {
        schedulers: vec![LiveScheduler {
            handle,
            join: join_handle,
            health,
        }],
        info: EngineInfo {
            servable_len: Some(servable),
            kv_capacity: Some(KvCapacity {
                total_blocks,
                block_size,
            }),
            max_num_seqs: Some(max_num_seqs),
        },
        lora: None,
    })
}

pub(crate) fn start_tp_with_capacity(
    model_path: &str,
    seed: u64,
    device_ordinals: &[usize],
    decode_width: usize,
    max_resident: usize,
    max_model_len: Option<usize>,
    max_prefill_tokens: usize,
    enable_cuda_graph: bool,
    prefix_snapshot_bytes: usize,
    step_policy: StepPolicy,
    dp_rank: Option<usize>,
    host_snapshot_bytes: usize,
) -> Result<Engine> {
    assert!(
        max_prefill_tokens > 0,
        "max_prefill_tokens must be positive: a zero budget can never schedule a prefill chunk"
    );
    crate::capacity::ServingCapacity::validate_request(
        decode_width,
        max_resident,
        device_ordinals.len(),
    )?;
    let backend = TpSchedulerBackend::new(
        model_path,
        device_ordinals,
        max_resident,
        max_model_len,
        max_prefill_tokens,
        enable_cuda_graph,
        prefix_snapshot_bytes,
        host_snapshot_bytes,
    )?;
    let max_num_seqs = backend.max_batch();
    let servable = servable_len(
        backend.max_position_embeddings(),
        backend.capacity_pages_for_requests(),
        backend.page_size(),
    );
    let kv_capacity = KvCapacity {
        total_blocks: backend.capacity_pages_for_requests(),
        block_size: backend.page_size(),
    };

    let thread_name = scheduler_thread_name("scheduler-qwen35-tp", dp_rank);
    Ok(Engine {
        schedulers: vec![spawn_scheduler(
            &thread_name,
            Qwen35Scheduler::new(
                SchedulerBackend::Tp(backend),
                seed,
                max_prefill_tokens,
                step_policy,
            ),
        )],
        info: EngineInfo {
            servable_len: Some(servable),
            kv_capacity: Some(kv_capacity),
            max_num_seqs: Some(max_num_seqs),
        },
        lora: None,
    })
}

fn servable_len(max_context: usize, max_pages: usize, page_size: usize) -> u32 {
    max_context
        .min(max_pages.saturating_mul(page_size))
        .try_into()
        .unwrap_or(u32::MAX)
}

struct CublasThreadGuard;

impl Drop for CublasThreadGuard {
    fn drop(&mut self) {
        unsafe {
            crate::ffi::cublas_destroy();
        }
    }
}

fn bind_model_thread(model: &Qwen35Model) -> Result<CublasThreadGuard> {
    let ctx = model.device_ctx();
    unsafe {
        let err = crate::ffi::cuda_set_device(ctx.device_ordinal as i32);
        if err != 0 {
            return Err(anyhow::anyhow!(
                "Failed to set CUDA device {} on Qwen3.5 scheduler thread: cudaError={}",
                ctx.device_ordinal,
                err
            ));
        }
    }
    ctx.ctx.bind_to_thread().map_err(|e| {
        anyhow::anyhow!("Failed to bind CUDA context to Qwen3.5 scheduler thread: {e}")
    })?;
    unsafe {
        crate::ffi::cublas_init();
    }
    let guard = CublasThreadGuard;
    model.tune_decode_gemm_algos()?;
    Ok(guard)
}

// ── Main loop ───────────────────────────────────────────────────────────

fn reject_or_retire(id: FrontendRequestId, reason: EngineRejectReason, ledger: &mut RequestLedger) {
    if ledger.is_aborted(id) {
        ledger.retire(id);
    } else {
        ledger.reject(id, reason);
    }
}

fn fail_or_retire(id: FrontendRequestId, message: impl Into<String>, ledger: &mut RequestLedger) {
    if ledger.is_aborted(id) {
        ledger.retire(id);
    } else {
        ledger.fail(id, message);
    }
}

struct Qwen35Scheduler {
    // Drain asynchronous work before releasing its request allocations or backend.
    inflight_prefill: Option<InflightPrefill>,
    /// Active decode requests grouped by cohort (A/B on single GPU, A only on TP).
    active_cohorts: [Vec<ActiveRequest35>; 2],
    /// Next turn cursor when both cohorts are active.
    next_decode_turn: CohortId,
    prefilling: Vec<PrefillingRequest35>,
    pending: Vec<QueuedRequest>,
    rng: StdRng,
    prefill_budget: usize,
    step_policy: StepPolicy,
    failed: bool,
    backend: SchedulerBackend,
}

impl Qwen35Scheduler {
    fn new(
        backend: SchedulerBackend,
        seed: u64,
        prefill_budget: usize,
        step_policy: StepPolicy,
    ) -> Self {
        info!(
            "scheduler ready (decode_width={}, max_resident={}, cohorts={})",
            backend.decode_width(),
            backend.max_resident(),
            backend.cohort_count(),
        );
        Self {
            inflight_prefill: None,
            active_cohorts: [Vec::new(), Vec::new()],
            next_decode_turn: CohortId::A,
            prefilling: Vec::new(),
            pending: Vec::new(),
            rng: StdRng::seed_from_u64(seed),
            prefill_budget,
            step_policy,
            failed: false,
            backend,
        }
    }

    fn advance(&mut self, ledger: &mut RequestLedger) -> Result<()> {
        let Self {
            inflight_prefill,
            active_cohorts,
            next_decode_turn,
            prefilling,
            pending,
            rng,
            prefill_budget,
            step_policy,
            backend,
            ..
        } = self;
        let decode_width = backend.decode_width();
        let max_resident = backend.max_resident();
        backend.debug_assert_slot_conservation(
            active_cohorts,
            prefilling,
            inflight_prefill.as_ref(),
        );

        let prefill_ready = inflight_prefill
            .as_mut()
            .is_some_and(|prefill| prefill.output.is_ready());
        if prefill_ready {
            let (prefill_tokens, prefill_reqs) =
                inflight_prefill.as_ref().map_or((0, 0), |prefill| {
                    (
                        prefill.chunk.windows.iter().map(Vec::len).sum(),
                        prefill.chunk.reqs.len(),
                    )
                });
            let decode_n = active_cohorts[0].len() + active_cohorts[1].len();
            let step_start = itl_debug_enabled().then(Instant::now);
            let finish_result = finish_async_prefill(
                backend,
                active_cohorts,
                prefilling,
                inflight_prefill
                    .take()
                    .expect("ready async prefill must still be present"),
                ledger,
            );
            let (prefill_queue_reqs, prefill_queue_tok) = if step_start.is_some() {
                prefill_queue_depth(prefilling)
            } else {
                (0, 0)
            };
            log_itl_step(
                step_start,
                "overlap_complete",
                prefill_tokens,
                prefill_reqs,
                decode_n,
                prefill_queue_reqs,
                prefill_queue_tok,
            );
            finish_result?;
        }

        prune_closed_requests(backend, active_cohorts, prefilling, pending, ledger)?;
        // Repack before the decode decision: survivors of a burst that now fit one
        // cohort decode together instead of alternating one cohort per step.
        backend.repack_survivors_into_cohort_a(active_cohorts)?;
        reject_unsupported_prompt_logprobs(pending, ledger);

        if prefill_ready {
            // Commit completed prefill updates before starting another prefill or decode.
            return Ok(());
        }

        // One async prefill owns its scheduled request state. Do not admit or
        // launch a second chunk until it resolves. Active decode keeps moving;
        // if it retires first, wait for the prefill event to complete.
        if inflight_prefill.is_some() {
            let itl_step_start = itl_debug_enabled().then(Instant::now);
            let (itl_prefill_tokens, itl_prefill_reqs) =
                inflight_prefill.as_ref().map_or((0, 0), |prefill| {
                    (
                        prefill.chunk.windows.iter().map(Vec::len).sum(),
                        prefill.chunk.reqs.len(),
                    )
                });
            let active_counts = [active_cohorts[0].len(), active_cohorts[1].len()];
            let chosen = next_decode_cohort(active_counts, *next_decode_turn);
            let itl_decode_n = chosen.map_or(0, |(c, _)| active_cohorts[c.index()].len());
            let (itl_plan_kind, step_result) = if let Some((cohort, next_after)) = chosen {
                *next_decode_turn = next_after;
                let plan = StepPlan {
                    decode: true,
                    prefill: Vec::new(),
                };
                let snapshot_stride = backend.snapshot_stride();
                let result = run_step(
                    backend,
                    Some(cohort),
                    active_cohorts,
                    prefilling,
                    &plan,
                    inflight_prefill,
                    rng,
                    ledger,
                    snapshot_stride,
                )
                .map(|_| ());
                ("overlap_decode", result)
            } else {
                let result = finish_async_prefill(
                    backend,
                    active_cohorts,
                    prefilling,
                    inflight_prefill
                        .take()
                        .expect("async prefill must be present before blocking wait"),
                    ledger,
                );
                ("overlap_wait", result)
            };
            let (itl_queue_reqs, itl_queue_tok) = if itl_step_start.is_some() {
                prefill_queue_depth(prefilling)
            } else {
                (0, 0)
            };
            log_itl_step(
                itl_step_start,
                itl_plan_kind,
                itl_prefill_tokens,
                itl_prefill_reqs,
                itl_decode_n,
                itl_queue_reqs,
                itl_queue_tok,
            );
            return step_result;
        }

        let total_active = active_cohorts[0].len() + active_cohorts[1].len();
        if pending.is_empty() && total_active == 0 && prefilling.is_empty() {
            return Ok(());
        }

        // Admit pending requests against total resident capacity `max_resident` (128 single-GPU, 64 TP),
        // summing future KV growth across both cohorts' active requests and in-flight prefills.
        let active_budget: Vec<ActiveKvBudget> = active_cohorts
            .iter()
            .flat_map(|cohort| cohort.iter())
            .map(|req| ActiveKvBudget {
                prompt_len: req.prompt_len,
                generated_count: ledger.completion_tokens(req.id),
                max_tokens: req.max_tokens,
            })
            .collect();
        let page_size = backend.page_size();
        let mut admission_pending = std::mem::take(pending);
        loop {
            let prefilling_budget: Vec<PrefillKvBudget> = prefilling
                .iter()
                .map(|p| PrefillKvBudget {
                    current_tokens: p.cursor,
                    prompt_len: p.req.request.prompt_tokens.len(),
                    max_tokens: p.req.request.max_tokens,
                })
                .collect();
            let page_budget = backend
                .available_pages()
                .saturating_sub(prefilling_future_pages(&prefilling_budget, page_size));
            let resident_slot_cap = max_resident.saturating_sub(prefilling.len());
            let admission = admit_pending_requests(
                admission_pending,
                &active_budget,
                resident_slot_cap,
                page_size,
                page_budget,
                // KvPool capacity includes the CUDA Graph padding page reserved at
                // construction, so a real request can use at most the remaining pages.
                backend.capacity_pages_for_requests(),
                backend.max_position_embeddings(),
                |req| req.request.prompt_tokens.len(),
                |req| req.request.max_tokens,
                |req| backend.active_joint_prefix_pages(&req.request),
            );
            for (rejected, reason) in &admission.rejected {
                send_rejection(rejected, *reason, ledger);
            }

            // Materialize admitted prompts. A restore can move cached KV out
            // of the available pool, so re-run admission for FIFO followers.
            let mut restored_prefix = false;
            for req in admission.pending {
                debug!(
                    "request admitted: request_id={:?} prompt_len={} max_tokens={}",
                    req.request.client_label,
                    req.request.prompt_tokens.len(),
                    req.request.max_tokens
                );
                match backend.alloc_prefill_state(&req.request) {
                    Ok((backend_state, cached_tokens)) => {
                        restored_prefix |= cached_tokens > 0;
                        ledger.admit(req.id);
                        ledger.set_cached_tokens(req.id, cached_tokens);
                        prefilling.push(PrefillingRequest35 {
                            req,
                            backend_state,
                            cursor: cached_tokens,
                            step_chunk: 0,
                        });
                    }
                    Err(AdmissionError::Recoverable(error)) => {
                        warn!("failed to admit new request: {error}");
                        fail_or_retire(req.id, error.to_string(), ledger);
                    }
                    Err(AdmissionError::Fatal(error)) => return Err(error),
                }
            }
            if admission.deferred.is_empty() || !restored_prefix {
                *pending = admission.deferred;
                break;
            }
            admission_pending = admission.deferred;
        }

        let active_counts = [active_cohorts[0].len(), active_cohorts[1].len()];
        let chosen_decode = next_decode_cohort(active_counts, *next_decode_turn);
        let decode_cohort = chosen_decode.map(|(cohort, _)| cohort);
        let decode_rows = decode_cohort.map_or(0, |cohort| active_cohorts[cohort.index()].len());

        let prefill_queue: Vec<PrefillQueueState> = prefilling
            .iter()
            .map(|req| PrefillQueueState {
                cursor: req.cursor,
                remaining_tokens: req
                    .req
                    .request
                    .prompt_tokens
                    .len()
                    .saturating_sub(req.cursor),
            })
            .collect();
        let max_prefill_reqs = decode_width.min(max_resident);
        let plan = plan_step(
            decode_rows,
            *prefill_budget,
            max_prefill_reqs,
            &prefill_queue,
            *step_policy,
        );
        if !plan.is_empty() {
            if let Some((_, next_after)) = chosen_decode
                && plan.decode
            {
                *next_decode_turn = next_after;
            }
            let overlap = backend.overlap_enabled();
            let itl_plan_kind = match (plan.decode, plan.prefill.is_empty()) {
                (true, true) => "decode",
                (true, false) if overlap => "overlap_launch",
                (true, false) => "unified",
                (false, _) => "prefill",
            };
            // Snapshot alignment may shorten planned chunks, so telemetry
            // reports the rows the executor actually forwards.
            let itl_debug = itl_debug_enabled();
            let itl_prefill_reqs = plan.prefill.len();
            let itl_decode_n = decode_rows;
            let (itl_queue_reqs, itl_queue_tok) = if itl_debug {
                prefill_queue_depth(prefilling)
            } else {
                (0, 0)
            };
            let itl_step_start = itl_debug.then(Instant::now);
            let snapshot_stride = backend.snapshot_stride();
            let step_result = run_step(
                backend,
                decode_cohort,
                active_cohorts,
                prefilling,
                &plan,
                inflight_prefill,
                rng,
                ledger,
                snapshot_stride,
            );
            if let Ok(forwarded) = &step_result {
                log_itl_step(
                    itl_step_start,
                    itl_plan_kind,
                    *forwarded,
                    itl_prefill_reqs,
                    itl_decode_n,
                    itl_queue_reqs,
                    itl_queue_tok,
                );
            }
            step_result?;
        }
        Ok(())
    }
}

impl Scheduler for Qwen35Scheduler {
    fn submit(&mut self, request: QueuedRequest) {
        self.pending.push(request);
    }

    fn step(&mut self, ledger: &mut RequestLedger) -> Result<()> {
        let result = self.advance(ledger);
        if result.is_err() {
            // The driver answers every open account after this returns.
            if let Some(inflight) = self.inflight_prefill.take() {
                self.backend.release_chunk_slots(&inflight.chunk);
                drop(inflight);
            }
            for cohort in &mut self.active_cohorts {
                self.backend.release_active_slots(cohort);
                cohort.clear();
            }
            for p in self.prefilling.drain(..) {
                let _ = self
                    .backend
                    .drop_prefill_state(&p.backend_state, DropExpectation::MustExist);
            }
            self.pending.clear();
            self.failed = true;
        }
        result
    }

    fn metrics(&self) -> SchedulerMetrics {
        let kv_total_blocks = self.backend.capacity_pages_for_requests() as u64;
        let inflight_prefill_reqs = self
            .inflight_prefill
            .as_ref()
            .map_or(0, |prefill| prefill.chunk.reqs.len());
        let active_reqs = self.active_cohorts[0].len() + self.active_cohorts[1].len();
        SchedulerMetrics {
            kv_used_blocks: if self.failed {
                // TP pages stay owned until backend teardown; zero is display-only.
                0
            } else {
                kv_total_blocks.saturating_sub(self.backend.available_pages() as u64)
            },
            kv_total_blocks,
            num_running_reqs: (active_reqs + self.prefilling.len() + inflight_prefill_reqs) as u64,
            num_waiting_reqs: self.pending.len() as u64,
            spec_decode: None,
            prefix_cache: self.backend.prefix_cache_counters(),
        }
    }

    fn may_park_when_idle(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests;

fn active_request_kv(request: &mut ActiveRequest35) -> Option<&mut RequestKv> {
    match &mut request.backend_state {
        ActiveBackendState::Single { kv, .. } => Some(kv),
        ActiveBackendState::Tp { .. } => None,
    }
}
fn prefill_queue_depth(prefilling: &[PrefillingRequest35]) -> (usize, usize) {
    (
        prefilling.len(),
        prefilling
            .iter()
            .map(|p| p.req.request.prompt_tokens.len().saturating_sub(p.cursor))
            .sum(),
    )
}

/// Tokens one prefill step forwards: with the cache on, an unfinished step ends on a
/// stride boundary and the history stop is always a step end.
fn prefill_step_chunk(
    cursor: usize,
    chunk: usize,
    prompt_len: usize,
    history_tokens: Option<usize>,
    snapshot_stride: Option<usize>,
) -> usize {
    let Some(stride) = snapshot_stride else {
        return chunk;
    };
    debug_assert!(stride > 0 && chunk > 0 && cursor + chunk <= prompt_len);
    let end = cursor + chunk;
    let last_stop = crate::prefix_cache::history_stop(prompt_len, history_tokens, stride);
    if cursor < last_stop && last_stop < end {
        return last_stop - cursor;
    }
    if end == prompt_len {
        return chunk;
    }
    // A budget share that cannot reach the next boundary runs unaligned rather than stall.
    let aligned = end / stride * stride;
    if aligned > cursor {
        aligned - cursor
    } else {
        chunk
    }
}
