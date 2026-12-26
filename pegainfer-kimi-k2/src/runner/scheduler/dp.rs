use std::collections::VecDeque;
use std::thread::JoinHandle;

use anyhow::Result;
use anyhow::anyhow;
use anyhow::ensure;
use crossbeam_channel::Receiver;
use crossbeam_channel::Select;
use crossbeam_channel::Sender;
use crossbeam_channel::bounded;
use log::error;
use pegainfer_frontend::engine::FinishReason;
use pegainfer_frontend::engine::PrefixCacheCounters;
use pegainfer_frontend::engine::QueuedRequest;
use pegainfer_frontend::engine::Request;
use pegainfer_frontend::engine::RequestId;
use pegainfer_frontend::engine::RequestLedger;
use pegainfer_frontend::engine::Scheduler;
use pegainfer_frontend::engine::SchedulerMetrics;
use pegainfer_frontend::engine::StopPolicy;
use pegainfer_kv_cache::BlockPool;
use pegainfer_kv_cache::RequestKv;
use rand::rngs::StdRng;

use super::lifecycle::PreflightVerdict;
use super::lifecycle::emit_generated_token;
use super::lifecycle::fail_or_retire;
use super::lifecycle::finish_or_retire;
use super::lifecycle::preflight_request;
use super::lifecycle::request_lifetime_blocks;
use super::lifecycle::validate_kv_capacity;
use super::row_options;
use crate::runner::executor::DP_MAX_BATCH_PER_RANK;
use crate::runner::executor::ForwardExecutor;
use crate::runner::load_balancer::DpLoadBalancer;
use crate::runner::moe_deepep::DEEPEP_MAX_DISPATCH_TOKENS;
use crate::runner::moe_deepep::DEEPEP_PREFILL_MAX_RECV_TOKENS;
use crate::runner::worker::KIMI_MAX_REQUEST_TOKENS;
use crate::runner::worker::KimiKvStepPages;
use crate::runner::worker::KimiOneTokenForwardReport;
use crate::runner::worker::KimiRowOptions;

/// Stable per-rank decode arena capacity. Logical slot IDs are arena rows, so
/// every TP1 DP8 decode/prefill command must keep this capacity stable.
const MAX_BATCH_PER_DP: usize = DP_MAX_BATCH_PER_RANK;

/// Coordinated DP engine: one coordinator thread drives all DP ranks in
/// lock-step. Every decode step, ALL ranks execute forward simultaneously
/// (active ranks with real tokens, idle ranks with padding). This satisfies
/// the DeepEP contract that requires all ranks to participate in every MoE
/// layer's dispatch/combine collective.
pub(in crate::runner) struct DpCoordinator {
    dp_world: usize,
    ranks: Vec<DpRankState>,
    /// One logical block pool per rank, mirroring that rank's physical
    /// worker KV pool (same page count and page size).
    pools: Vec<BlockPool>,
    executors: Vec<Box<dyn ForwardExecutor + Send>>,
    step_txs: Vec<Sender<StepCommand>>,
    result_rxs: Vec<Receiver<StepResult>>,
    /// Rank forward threads, spawned by [`DpCoordinator::new`] when executors
    /// are present. Dummy coordinators in tests leave both this and
    /// `executors` empty.
    handles: Vec<JoinHandle<()>>,
    stop_token_ids: Vec<u32>,
    /// Requests waiting for a slot, in submit order.
    pending: VecDeque<QueuedRequest>,
    lb: DpLoadBalancer,
    prefix_cache: PrefixCacheCounters,
    /// A rank failed mid lock-step. No recovery exists — the other ranks are
    /// inside device collectives — so teardown must leak the rank threads
    /// instead of joining them.
    poisoned: bool,
    /// Maximum prompt length admitted on this DP coordinator (defaults to
    /// `DEEPEP_MAX_DISPATCH_TOKENS = 2048`; opt-in up to `KIMI_MAX_REQUEST_TOKENS = 8192`).
    max_prompt_tokens: usize,
    /// Drives non-greedy sampling: every step command carries a fresh philox
    /// seed per rank (rows within a rank decorrelate through the philox
    /// subsequence; ranks must not share a seed or same-index rows across
    /// ranks would draw the same uniform).
    rng: StdRng,
}

pub(in crate::runner) struct DpRankState {
    slots: Vec<Option<SlotState>>,
}

enum SlotState {
    Prefilling(Box<PrefillState>),
    Decoding(Box<RequestState>),
}

impl SlotState {
    fn id(&self) -> RequestId {
        match self {
            Self::Prefilling(state) => state.id,
            Self::Decoding(state) => state.id,
        }
    }

    fn future_blocks(&self, block_size: usize) -> usize {
        match self {
            Self::Prefilling(state) => state.future_blocks(block_size),
            Self::Decoding(state) => state.future_blocks(block_size),
        }
    }
}

struct PrefillState {
    id: RequestId,
    req: Request,
    kv: RequestKv,
}

impl PrefillState {
    fn remaining_tokens(&self) -> usize {
        self.req.prompt_tokens.len() - self.kv.kv_position()
    }

    /// Blocks this in-flight prefill may still pull from the pool over the
    /// remainder of its lifetime (remaining prompt chunks plus decode).
    fn future_blocks(&self, block_size: usize) -> usize {
        request_lifetime_blocks(&self.req, block_size)
            .saturating_sub(self.kv.kv_position().div_ceil(block_size))
    }
}

struct RequestState {
    id: RequestId,
    prompt_len: usize,
    completion_tokens: usize,
    max_tokens: usize,
    last_token: u32,
    stop_policy: StopPolicy,
    options: KimiRowOptions,
    /// Pool pages backing this request's KV; dropping the state (retire,
    /// disconnect, failure) releases them back to the rank's pool.
    kv: RequestKv,
}

impl RequestState {
    /// Blocks this request may still pull from the pool: peak lifetime draw
    /// (`prompt + max_tokens`, because kvbm provisions the final dangling
    /// token's block even though its KV is never written) minus a lower bound
    /// on blocks already drawn (`ceil((prompt + completion - 1)/bs)`).
    fn future_blocks(&self, block_size: usize) -> usize {
        let lifetime_tokens = self.prompt_len + self.max_tokens;
        let current_tokens = self.prompt_len + self.completion_tokens.saturating_sub(1);
        lifetime_tokens
            .div_ceil(block_size)
            .saturating_sub(current_tokens.div_ceil(block_size))
    }
}

struct DecodeAdmission {
    slot: usize,
    id: RequestId,
    token_id: u32,
    prompt_len: usize,
    max_tokens: usize,
    stop_policy: StopPolicy,
    options: KimiRowOptions,
    /// Created at admission with the single prompt-token page already
    /// scheduled; applied once the fused decode step reports back.
    kv: RequestKv,
}

struct DecodeInput {
    /// Rank-local request slot: the arena row that holds this request's KV.
    /// It identifies the request state a report belongs to; the forward pass
    /// itself is row-indexed and never sees it.
    slot: usize,
    token_id: u32,
    append_position: usize,
    options: KimiRowOptions,
    pages: Vec<i32>,
}

enum DecodeBatchRow {
    Active(DecodeInput),
    Admission(Box<DecodeAdmission>),
}

impl DecodeBatchRow {
    fn token_id(&self) -> u32 {
        match self {
            Self::Active(input) => input.token_id,
            Self::Admission(admission) => admission.token_id,
        }
    }

    fn append_position(&self) -> usize {
        match self {
            Self::Active(input) => input.append_position,
            Self::Admission(_) => 0,
        }
    }

    fn options(&self) -> KimiRowOptions {
        match self {
            Self::Active(input) => input.options,
            Self::Admission(admission) => admission.options,
        }
    }

    fn pages(&self) -> Vec<i32> {
        match self {
            Self::Active(input) => input.pages.clone(),
            Self::Admission(admission) => admission.kv.step_page_indices(1),
        }
    }
}

struct PlannedPrefill {
    slot: usize,
    id: RequestId,
    req: Request,
    /// Prompt tokens already materialized in this request's KV pages before
    /// this chunk (prefix-cache hit on chunk 1; cumulative committed tokens on
    /// continuation chunks).
    cached_tokens: usize,
    /// Number of prompt tokens computed in this chunk.
    chunk_tokens: usize,
    /// True when this chunk reaches the end of `req.prompt_tokens` and must
    /// project logits and emit the first generated token.
    is_final: bool,
    kv_pages: KimiKvStepPages,
    kv: RequestKv,
}

enum StepCommand {
    Decode {
        token_ids: Vec<u32>,
        positions: Vec<usize>,
        decode_batch_size: usize,
        kv_pages: KimiKvStepPages,
        rows: Vec<KimiRowOptions>,
        seed: u64,
    },
    Prefill {
        input_ids: Vec<u32>,
        slot: usize,
        decode_batch_size: usize,
        cached_tokens: usize,
        ep_recv_tokens: usize,
        kv_pages: KimiKvStepPages,
        row: Option<KimiRowOptions>,
        seed: u64,
    },
    Shutdown,
}

enum StepResult {
    Decode(Result<Vec<KimiOneTokenForwardReport>>),
    Prefill(Result<KimiOneTokenForwardReport>),
}

impl DpCoordinator {
    pub(in crate::runner) fn new(
        executors: Vec<Box<dyn ForwardExecutor + Send>>,
        stop_token_ids: Vec<u32>,
        seed: u64,
        pools: Vec<BlockPool>,
        lb: DpLoadBalancer,
        max_prompt_tokens: usize,
    ) -> Self {
        let dp_world = pools.len();
        assert!(
            executors.is_empty() || executors.len() == dp_world,
            "Kimi-K2 DP coordinator needs one executor per KV pool"
        );
        assert!(
            (1..=KIMI_MAX_REQUEST_TOKENS).contains(&max_prompt_tokens),
            "Kimi-K2 DP max_prompt_tokens {max_prompt_tokens} must be in 1..={KIMI_MAX_REQUEST_TOKENS}"
        );
        let mut ranks = Vec::with_capacity(dp_world);
        for _ in 0..dp_world {
            ranks.push(DpRankState {
                slots: (0..MAX_BATCH_PER_DP).map(|_| None).collect(),
            });
        }

        let mut coordinator = Self {
            dp_world,
            ranks,
            pools,
            executors,
            step_txs: Vec::new(),
            result_rxs: Vec::new(),
            handles: Vec::new(),
            stop_token_ids,
            pending: VecDeque::new(),
            lb,
            prefix_cache: PrefixCacheCounters::default(),
            poisoned: false,
            max_prompt_tokens,
            rng: rand::SeedableRng::seed_from_u64(seed),
        };
        coordinator.spawn_forward_threads();
        coordinator
    }

    fn spawn_forward_threads(&mut self) {
        if self.executors.is_empty() {
            return;
        }
        let mut step_txs = Vec::with_capacity(self.dp_world);
        let mut result_rxs = Vec::with_capacity(self.dp_world);
        let mut handles = Vec::with_capacity(self.dp_world);

        for (dp_rank, executor) in std::mem::take(&mut self.executors).into_iter().enumerate() {
            let (cmd_tx, cmd_rx) = bounded::<StepCommand>(1);
            let (res_tx, res_rx) = bounded::<StepResult>(1);
            step_txs.push(cmd_tx);
            result_rxs.push(res_rx);

            let handle = std::thread::Builder::new()
                .name(format!("kimi-k2-dp-fwd-{dp_rank}"))
                .spawn(move || rank_forward_loop(executor, cmd_rx, res_tx))
                .expect("failed to spawn DP rank forward thread");
            handles.push(handle);
        }

        self.step_txs = step_txs;
        self.result_rxs = result_rxs;
        self.handles = handles;
    }

    fn next_step_seed(&mut self) -> u64 {
        rand::RngExt::random(&mut self.rng)
    }

    fn global_active_count(&self) -> usize {
        self.ranks.iter().map(DpRankState::active_count).sum()
    }

    fn global_decoding_count(&self) -> usize {
        self.ranks.iter().map(DpRankState::decoding_count).sum()
    }

    fn has_prefilling(&self) -> bool {
        self.ranks
            .iter()
            .any(|rank| rank.prefilling_slot().is_some())
    }

    /// Blocks the rank's pool can still promise to new requests: free blocks
    /// minus what active requests may still allocate over their lifetimes
    /// (full-lifetime reservation — admitted requests can never run out of
    /// pages mid-decode).
    fn rank_kv_budget(&self, dp_rank: usize) -> usize {
        let block_size = self.pools[dp_rank].block_size();
        let future: usize = self.ranks[dp_rank]
            .slots
            .iter()
            .flatten()
            .map(|state| state.future_blocks(block_size))
            .sum();
        self.pools[dp_rank]
            .available_blocks()
            .saturating_sub(future)
    }

    fn prune_aborted_slots(&mut self, ledger: &mut RequestLedger) {
        for rank in 0..self.dp_world {
            for slot in 0..self.ranks[rank].slots.len() {
                let Some(state) = self.ranks[rank].slots[slot].as_ref() else {
                    continue;
                };
                if ledger.is_aborted(state.id()) {
                    let id = state.id();
                    self.ranks[rank].slots[slot] = None;
                    ledger.retire(id);
                }
            }
        }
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

            if let Err(reason) = validate_kv_capacity(
                &queued.request,
                self.pools[0].block_size(),
                self.pools[0].max_request_blocks(),
                Some(self.max_prompt_tokens),
            ) {
                ledger.reject(id, reason);
                continue;
            }

            sanitized.push_back(queued);
        }
        self.pending = sanitized;
    }

    /// Collect consecutive 1-token requests that fit a rank's remaining slots
    /// and KV budget, then run one fused decode step that also advances every
    /// active request. Returns whether any admission was executed.
    fn admit_decode_admissions(&mut self, ledger: &mut RequestLedger) -> Result<bool> {
        let Some(head) = self.pending.front() else {
            return Ok(false);
        };
        if head.request.prompt_tokens.len() != 1 {
            return Ok(false);
        }

        let block_size = self.pools[0].block_size();
        let mut free_slots = self.free_slot_lists();
        let kv_budgets = (0..self.dp_world)
            .map(|rank| self.rank_kv_budget(rank))
            .collect::<Vec<_>>();
        let mut round_reserved = vec![0usize; self.dp_world];
        let mut admissions: Vec<Vec<DecodeAdmission>> =
            (0..self.dp_world).map(|_| Vec::new()).collect();

        while let Some(front) = self.pending.front() {
            if front.request.prompt_tokens.len() != 1 {
                break;
            }
            let blocks_needed = request_lifetime_blocks(&front.request, block_size);
            let Some(rank) =
                pick_decode_rank(&free_slots, &kv_budgets, &round_reserved, blocks_needed)
            else {
                break;
            };
            let slot = free_slots[rank].remove(0);
            let queued = self
                .pending
                .pop_front()
                .expect("front request checked before pop");
            let id = queued.id;
            let req = queued.request;

            ledger.admit(id);
            ledger.set_cached_tokens(id, 0);
            self.prefix_cache.queries += 1;
            let mut kv =
                self.pools[rank].new_request(req.prompt_tokens.clone(), req.max_tokens, None);
            if let Err(err) = kv.schedule_prefill(1, &self.pools[rank]) {
                fail_or_retire(
                    id,
                    format!(
                        "Kimi-K2 admission KV block accounting violated full-lifetime reservation: {err}"
                    ),
                    ledger,
                );
                continue;
            }

            round_reserved[rank] += blocks_needed;
            let options = row_options(&req);
            admissions[rank].push(DecodeAdmission {
                slot,
                id,
                token_id: req.prompt_tokens[0],
                prompt_len: req.prompt_tokens.len(),
                max_tokens: req.max_tokens,
                stop_policy: req.stop_policy,
                options,
                kv,
            });
        }

        if admissions.iter().all(Vec::is_empty) {
            return Ok(false);
        }
        self.synchronized_decode_admissions(admissions, ledger)?;
        Ok(true)
    }

    /// Advance in-flight chunked prefills and admit new multi-token prefills
    /// (up to one per DP rank) in a single lock-step collective prefill.
    ///
    /// Each rank sends at most `DEEPEP_MAX_DISPATCH_TOKENS` tokens and the
    /// fleet's aggregate tokens stay within `DEEPEP_PREFILL_MAX_RECV_TOKENS`
    /// so transient prefill VRAM and step latency stay bounded by the
    /// single-rank chunk budget. Non-final chunks commit KV without projecting
    /// logits and yield between chunks so active decode requests make progress.
    fn admit_prefill_batch(&mut self, ledger: &mut RequestLedger) -> Result<()> {
        let block_size = self.pools[0].block_size();
        let kv_budgets = (0..self.dp_world)
            .map(|rank| self.rank_kv_budget(rank))
            .collect::<Vec<_>>();
        let mut assigned = vec![false; self.dp_world];
        let mut planned: Vec<Option<PlannedPrefill>> = (0..self.dp_world).map(|_| None).collect();
        // Every unassigned rank dispatches one dummy padding token in the step.
        let mut fleet_tokens = self.dp_world;
        let mut planned_count = 0usize;

        // Phase 1: continue in-flight chunked prefills (shortest remaining
        // first so near-done requests finish into decode sooner while leftover
        // fleet budget packs onto longer in-flight prefills). Each rank holds
        // at most one in-flight prefill at a time.
        let mut in_flight: Vec<(usize, usize, usize)> = (0..self.dp_world)
            .filter_map(|rank| {
                let (slot, remaining) = self.ranks[rank].prefilling_slot()?;
                assigned[rank] = true;
                Some((rank, slot, remaining))
            })
            .collect();
        in_flight.sort_by_key(|&(rank, _, remaining)| (remaining, rank));

        for (dp_rank, slot, remaining) in in_flight {
            let max_rank_tokens = DEEPEP_MAX_DISPATCH_TOKENS
                .min(DEEPEP_PREFILL_MAX_RECV_TOKENS.saturating_sub(fleet_tokens - 1));
            let Some(chunk_tokens) =
                chunk_tokens_for_budget(remaining, max_rank_tokens, block_size)
            else {
                continue;
            };
            let Some(SlotState::Prefilling(mut state)) = self.ranks[dp_rank].slots[slot].take()
            else {
                unreachable!("prefilling slot checked before take");
            };
            let cached_tokens = state.kv.kv_position();
            let prompt_len = state.req.prompt_tokens.len();
            let is_final = cached_tokens + chunk_tokens == prompt_len;
            let actual_fleet_tokens = fleet_tokens - 1 + chunk_tokens;
            ensure!(
                actual_fleet_tokens <= DEEPEP_PREFILL_MAX_RECV_TOKENS,
                "Kimi-K2 DP prefill fleet tokens {actual_fleet_tokens} exceed DeepEP recv cap {DEEPEP_PREFILL_MAX_RECV_TOKENS}"
            );
            if let Err(err) = state
                .kv
                .schedule_prefill(chunk_tokens, &self.pools[dp_rank])
            {
                fail_or_retire(
                    state.id,
                    format!(
                        "Kimi-K2 prefill KV block accounting violated full-lifetime reservation: {err}"
                    ),
                    ledger,
                );
                continue;
            }
            let kv_pages = KimiKvStepPages::single(
                state.kv.step_page_indices(chunk_tokens),
                self.pools[dp_rank].padding_block_id(),
            );
            fleet_tokens = actual_fleet_tokens;
            planned_count += 1;
            planned[dp_rank] = Some(PlannedPrefill {
                slot,
                id: state.id,
                req: state.req,
                cached_tokens,
                chunk_tokens,
                is_final,
                kv_pages,
                kv: state.kv,
            });
        }

        // Phase 2: pack new multi-token prompts from `pending` onto remaining
        // unassigned ranks within the remaining fleet budget.
        while planned_count < self.dp_world {
            let Some(front) = self.pending.front() else {
                break;
            };
            if front.request.prompt_tokens.len() == 1 {
                break;
            }
            let max_rank_tokens = DEEPEP_MAX_DISPATCH_TOKENS
                .min(DEEPEP_PREFILL_MAX_RECV_TOKENS.saturating_sub(fleet_tokens - 1));
            if max_rank_tokens == 0 {
                break;
            }
            let blocks_needed = request_lifetime_blocks(&front.request, block_size);
            let prefix_hashes =
                self.pools[0].prompt_prefix_hashes(&front.request.prompt_tokens, None);
            let prefix_hits = (0..self.dp_world)
                .map(|rank| {
                    if assigned[rank] {
                        0
                    } else {
                        self.pools[rank].resident_prefix_tokens(&prefix_hashes)
                    }
                })
                .collect::<Vec<_>>();
            let Some(dp_rank) = self.lb.pick_prefill_rank(
                &self.ranks,
                &kv_budgets,
                &prefix_hits,
                &assigned,
                blocks_needed,
            ) else {
                break;
            };
            let Some(slot) = self.ranks[dp_rank].find_free_slot() else {
                break;
            };

            let expected_cached = prefix_hits[dp_rank];
            let expected_suffix = front
                .request
                .prompt_tokens
                .len()
                .saturating_sub(expected_cached)
                .max(1);
            let Some(planned_chunk) =
                new_request_chunk_tokens(expected_suffix, max_rank_tokens, block_size)
            else {
                break;
            };

            let queued = self
                .pending
                .pop_front()
                .expect("front request checked before pop");
            let id = queued.id;
            let req = queued.request;
            ledger.admit(id);

            let prompt_len = req.prompt_tokens.len();
            let mut kv =
                self.pools[dp_rank].new_request(req.prompt_tokens.clone(), req.max_tokens, None);
            let cached_tokens = match kv.match_and_add_prefix(&self.pools[dp_rank]) {
                Ok(cached) => cached,
                Err(err) => {
                    fail_or_retire(
                        id,
                        format!("Kimi-K2 prefix cache matching failed: {err:#}"),
                        ledger,
                    );
                    continue;
                }
            };
            debug_assert_eq!(cached_tokens, expected_cached);
            self.prefix_cache.queries += prompt_len as u64;
            self.prefix_cache.hits += cached_tokens as u64;
            ledger.set_cached_tokens(id, cached_tokens);

            let chunk_tokens = planned_chunk;
            let is_final = cached_tokens + chunk_tokens == prompt_len;
            let actual_fleet_tokens = fleet_tokens - 1 + chunk_tokens;
            ensure!(
                chunk_tokens > 0 && chunk_tokens <= DEEPEP_MAX_DISPATCH_TOKENS,
                "Kimi-K2 DP prefill chunk {chunk_tokens} outside 1..={DEEPEP_MAX_DISPATCH_TOKENS}"
            );
            ensure!(
                actual_fleet_tokens <= DEEPEP_PREFILL_MAX_RECV_TOKENS,
                "Kimi-K2 DP prefill fleet tokens {actual_fleet_tokens} exceed DeepEP recv cap {DEEPEP_PREFILL_MAX_RECV_TOKENS}"
            );
            if let Err(err) = kv.schedule_prefill(chunk_tokens, &self.pools[dp_rank]) {
                fail_or_retire(
                    id,
                    format!(
                        "Kimi-K2 prefill KV block accounting violated full-lifetime reservation: {err}"
                    ),
                    ledger,
                );
                continue;
            }
            let kv_pages = KimiKvStepPages::single(
                kv.step_page_indices(chunk_tokens),
                self.pools[dp_rank].padding_block_id(),
            );

            assigned[dp_rank] = true;
            fleet_tokens = actual_fleet_tokens;
            planned_count += 1;
            planned[dp_rank] = Some(PlannedPrefill {
                slot,
                id,
                req,
                cached_tokens,
                chunk_tokens,
                is_final,
                kv_pages,
                kv,
            });
        }

        if planned_count == 0 {
            return Ok(());
        }

        self.synchronized_prefill_batch(&planned, fleet_tokens)?;
        let results = self.recv_all_results("prefill")?;

        let mut reports = Vec::with_capacity(self.dp_world);
        for (rank, result) in results.into_iter().enumerate() {
            match result {
                StepResult::Prefill(Ok(report)) => reports.push(report),
                StepResult::Prefill(Err(err)) => {
                    self.poisoned = true;
                    return Err(anyhow!(
                        "Kimi-K2 DP rank {rank} poisoned the prefill step: {err:#}"
                    ));
                }
                StepResult::Decode(_) => {
                    self.poisoned = true;
                    return Err(anyhow!(
                        "Kimi-K2 DP rank {rank} returned a decode result during prefill"
                    ));
                }
            }
        }

        for (dp_rank, (plan_opt, report)) in planned.into_iter().zip(reports).enumerate() {
            let Some(mut plan) = plan_opt else {
                continue;
            };
            if !plan.is_final {
                if let Err(err) = plan.kv.apply_prefill_chunk(&self.pools[dp_rank]) {
                    fail_or_retire(
                        plan.id,
                        format!("Kimi-K2 prefill chunk KV bookkeeping failed: {err:#}"),
                        ledger,
                    );
                    continue;
                }
                if ledger.is_aborted(plan.id) {
                    ledger.retire(plan.id);
                    continue;
                }
                self.ranks[dp_rank].slots[plan.slot] =
                    Some(SlotState::Prefilling(Box::new(PrefillState {
                        id: plan.id,
                        req: plan.req,
                        kv: plan.kv,
                    })));
                continue;
            }

            let token_id = report.local_next_token_global_id;
            if let Err(err) = plan.kv.apply_prefill(token_id, &self.pools[dp_rank]) {
                fail_or_retire(
                    plan.id,
                    format!("Kimi-K2 prefill KV bookkeeping failed: {err:#}"),
                    ledger,
                );
                continue;
            }
            if emit_generated_token(
                plan.id,
                token_id,
                report.logprob,
                &plan.req.stop_policy,
                &self.stop_token_ids,
                plan.req.max_tokens,
                ledger,
            ) {
                continue;
            }

            let options = row_options(&plan.req);
            self.ranks[dp_rank].slots[plan.slot] =
                Some(SlotState::Decoding(Box::new(RequestState {
                    id: plan.id,
                    prompt_len: plan.req.prompt_tokens.len(),
                    completion_tokens: ledger.completion_tokens(plan.id),
                    max_tokens: plan.req.max_tokens,
                    last_token: token_id,
                    stop_policy: plan.req.stop_policy,
                    options,
                    kv: plan.kv,
                })));
        }
        Ok(())
    }

    fn free_slot_lists(&self) -> Vec<Vec<usize>> {
        self.ranks.iter().map(DpRankState::free_slots).collect()
    }

    /// Run one lock-step collective prefill across all DP ranks. Ranks with a
    /// planned request process their uncached suffix; unassigned ranks forward
    /// one dummy token into their padding page at `slot = 0`, so a full or idle
    /// rank never blocks peer prefills.
    fn synchronized_prefill_batch(
        &mut self,
        planned: &[Option<PlannedPrefill>],
        ep_recv_tokens: usize,
    ) -> Result<()> {
        for (dp_rank, plan_opt) in planned.iter().enumerate() {
            let seed = self.next_step_seed();
            let cmd = if let Some(plan) = plan_opt {
                let chunk = &plan.req.prompt_tokens
                    [plan.cached_tokens..plan.cached_tokens + plan.chunk_tokens];
                StepCommand::Prefill {
                    input_ids: chunk.to_vec(),
                    slot: plan.slot,
                    decode_batch_size: MAX_BATCH_PER_DP,
                    cached_tokens: plan.cached_tokens,
                    ep_recv_tokens,
                    kv_pages: plan.kv_pages.clone(),
                    row: plan.is_final.then(|| row_options(&plan.req)),
                    seed,
                }
            } else {
                // All ranks run prefill so they traverse layers at the same
                // pace, making exactly one DeepEP dispatch/combine per MoE
                // layer. The dummy token's KV write lands on the padding page.
                let padding_page = self.pools[dp_rank].padding_block_id();
                StepCommand::Prefill {
                    input_ids: vec![0],
                    slot: 0,
                    decode_batch_size: MAX_BATCH_PER_DP,
                    cached_tokens: 0,
                    ep_recv_tokens,
                    kv_pages: KimiKvStepPages::single(vec![padding_page], padding_page),
                    row: None,
                    seed,
                }
            };
            self.send_step_command(dp_rank, "prefill", cmd)?;
        }
        Ok(())
    }

    fn synchronized_decode_admissions(
        &mut self,
        batch: Vec<Vec<DecodeAdmission>>,
        ledger: &mut RequestLedger,
    ) -> Result<()> {
        let mut rows_by_rank = Vec::with_capacity(self.dp_world);
        for (dp_rank, rank_batch) in batch.into_iter().enumerate().take(self.dp_world) {
            let seed = self.next_step_seed();
            let padding_page = self.pools[dp_rank].padding_block_id();
            let mut rows = self
                .schedule_active_decode_inputs(dp_rank, ledger)
                .into_iter()
                .map(DecodeBatchRow::Active)
                .collect::<Vec<_>>();
            rows.extend(
                rank_batch
                    .into_iter()
                    .map(|admission| DecodeBatchRow::Admission(Box::new(admission))),
            );
            if rows.len() > MAX_BATCH_PER_DP {
                let message = format!(
                    "Kimi-K2 DP rank {dp_rank} decode rows exceed arena capacity {MAX_BATCH_PER_DP}"
                );
                self.fail_decode_rows(dp_rank, rows, &message, ledger);
                self.send_step_command(
                    dp_rank,
                    "decode admission overflow padding",
                    build_padding_decode_command(seed, padding_page),
                )?;
                rows_by_rank.push(Vec::new());
                continue;
            }

            let cmd = if rows.is_empty() {
                build_padding_decode_command(seed, padding_page)
            } else {
                build_decode_command_from_rows(&rows, seed, padding_page)
            };
            self.send_step_command(dp_rank, "decode admission", cmd)?;
            rows_by_rank.push(rows);
        }

        let results = self.recv_all_results("decode admission")?;
        for (dp_rank, result) in results.into_iter().enumerate() {
            let reports = match result {
                StepResult::Decode(Ok(reports)) => reports,
                StepResult::Decode(Err(err)) => {
                    self.poisoned = true;
                    return Err(anyhow!(
                        "Kimi-K2 DP rank {dp_rank} poisoned the decode admission step: {err:#}"
                    ));
                }
                StepResult::Prefill(_) => {
                    self.poisoned = true;
                    return Err(anyhow!(
                        "Kimi-K2 DP rank {dp_rank} returned a prefill result during decode admission"
                    ));
                }
            };
            let rows = std::mem::take(&mut rows_by_rank[dp_rank]);
            if rows.is_empty() {
                continue;
            }
            ensure!(
                reports.len() == rows.len(),
                "Kimi-K2 DP rank {dp_rank} returned {} decode reports for {} rows",
                reports.len(),
                rows.len()
            );
            for (row, report) in rows.into_iter().zip(reports) {
                match row {
                    DecodeBatchRow::Active(input) => {
                        self.process_decode_report(dp_rank, input.slot, &report, ledger);
                    }
                    DecodeBatchRow::Admission(admission) => {
                        self.install_decode_admission_result(dp_rank, *admission, &report, ledger);
                    }
                }
            }
        }
        Ok(())
    }

    fn install_decode_admission_result(
        &mut self,
        dp_rank: usize,
        admission: DecodeAdmission,
        report: &KimiOneTokenForwardReport,
        ledger: &mut RequestLedger,
    ) {
        let DecodeAdmission {
            slot,
            id,
            prompt_len,
            max_tokens,
            stop_policy,
            options,
            mut kv,
            ..
        } = admission;
        let token_id = report.local_next_token_global_id;
        if let Err(err) = kv.apply_prefill(token_id, &self.pools[dp_rank]) {
            fail_or_retire(
                id,
                format!("Kimi-K2 admission KV bookkeeping failed: {err:#}"),
                ledger,
            );
            return;
        }
        if emit_generated_token(
            id,
            token_id,
            report.logprob.clone(),
            &stop_policy,
            &self.stop_token_ids,
            max_tokens,
            ledger,
        ) {
            return;
        }
        self.ranks[dp_rank].slots[slot] = Some(SlotState::Decoding(Box::new(RequestState {
            id,
            prompt_len,
            completion_tokens: ledger.completion_tokens(id),
            max_tokens,
            last_token: token_id,
            stop_policy,
            options,
            kv,
        })));
    }

    fn fail_decode_rows(
        &mut self,
        dp_rank: usize,
        rows: Vec<DecodeBatchRow>,
        message: &str,
        ledger: &mut RequestLedger,
    ) {
        for row in rows {
            match row {
                DecodeBatchRow::Active(input) => {
                    let state = self.ranks[dp_rank].slots[input.slot].take();
                    if let Some(state) = state {
                        fail_or_retire(state.id(), message.to_string(), ledger);
                    }
                }
                DecodeBatchRow::Admission(admission) => {
                    fail_or_retire(admission.id, message.to_string(), ledger);
                }
            }
        }
    }

    fn synchronized_decode_step(&mut self, ledger: &mut RequestLedger) -> Result<()> {
        for dp_rank in 0..self.dp_world {
            let seed = self.next_step_seed();
            let cmd = self.build_decode_command(dp_rank, seed, ledger);
            self.send_step_command(dp_rank, "decode", cmd)?;
        }

        let results = self.recv_all_results("decode")?;
        for (dp_rank, result) in results.into_iter().enumerate() {
            let reports = match result {
                StepResult::Decode(Ok(reports)) => reports,
                StepResult::Decode(Err(err)) => {
                    self.poisoned = true;
                    return Err(anyhow!(
                        "Kimi-K2 DP rank {dp_rank} poisoned the decode step: {err:#}"
                    ));
                }
                StepResult::Prefill(_) => {
                    self.poisoned = true;
                    return Err(anyhow!(
                        "Kimi-K2 DP rank {dp_rank} returned a prefill result during decode"
                    ));
                }
            };

            let active_slots = self.ranks[dp_rank]
                .slots
                .iter()
                .enumerate()
                .filter_map(|(slot, state)| {
                    matches!(state, Some(SlotState::Decoding(_))).then_some(slot)
                })
                .collect::<Vec<_>>();
            if active_slots.is_empty() {
                continue;
            }
            ensure!(
                reports.len() == active_slots.len(),
                "Kimi-K2 DP rank {dp_rank} returned {} decode reports for {} active slots",
                reports.len(),
                active_slots.len()
            );
            for (slot, report) in active_slots.into_iter().zip(reports) {
                self.process_decode_report(dp_rank, slot, &report, ledger);
            }
        }
        Ok(())
    }

    fn build_decode_command(
        &mut self,
        dp_rank: usize,
        seed: u64,
        ledger: &mut RequestLedger,
    ) -> StepCommand {
        let inputs = self.schedule_active_decode_inputs(dp_rank, ledger);
        if inputs.is_empty() {
            return build_padding_decode_command(seed, self.pools[dp_rank].padding_block_id());
        }
        build_decode_command_from_inputs(inputs, seed, self.pools[dp_rank].padding_block_id())
    }

    /// Allocate this step's KV pages for every active request on a rank and
    /// collect decode inputs. A failed allocation is failed in the ledger and
    /// dropped from the slot immediately, keeping the command's rows aligned
    /// with the slots a result will be paired with.
    fn schedule_active_decode_inputs(
        &mut self,
        dp_rank: usize,
        ledger: &mut RequestLedger,
    ) -> Vec<DecodeInput> {
        let mut inputs = Vec::new();
        for slot in 0..self.ranks[dp_rank].slots.len() {
            let Some(SlotState::Decoding(state)) = self.ranks[dp_rank].slots[slot].as_mut() else {
                continue;
            };
            match state.kv.schedule_decode(&self.pools[dp_rank]) {
                Ok(()) => inputs.push(DecodeInput {
                    slot,
                    token_id: state.last_token,
                    append_position: state.prompt_len + state.completion_tokens - 1,
                    options: KimiRowOptions {
                        step: state.completion_tokens as u64,
                        ..state.options
                    },
                    pages: state.kv.step_page_indices(1),
                }),
                Err(err) => {
                    let id = state.id;
                    let message = format!(
                        "Kimi-K2 decode KV block accounting violated full-lifetime reservation: {err}"
                    );
                    self.ranks[dp_rank].slots[slot] = None;
                    fail_or_retire(id, message, ledger);
                }
            }
        }
        inputs
    }

    fn process_decode_report(
        &mut self,
        dp_rank: usize,
        slot: usize,
        report: &KimiOneTokenForwardReport,
        ledger: &mut RequestLedger,
    ) {
        let Some(SlotState::Decoding(state)) = self.ranks[dp_rank].slots[slot].as_mut() else {
            return;
        };
        let token_id = report.local_next_token_global_id;
        if let Err(err) = state.kv.apply_decode(token_id, &self.pools[dp_rank]) {
            let id = state.id;
            let message = format!("Kimi-K2 decode KV bookkeeping failed: {err:#}");
            self.ranks[dp_rank].slots[slot] = None;
            fail_or_retire(id, message, ledger);
            return;
        }

        let finished = emit_generated_token(
            state.id,
            token_id,
            report.logprob.clone(),
            &state.stop_policy,
            &self.stop_token_ids,
            state.max_tokens,
            ledger,
        );
        if finished {
            self.ranks[dp_rank].slots[slot] = None;
        } else {
            state.completion_tokens = ledger.completion_tokens(state.id);
            state.last_token = token_id;
        }
    }

    fn send_step_command(
        &mut self,
        dp_rank: usize,
        phase: &str,
        command: StepCommand,
    ) -> Result<()> {
        if self.step_txs[dp_rank].send(command).is_err() {
            self.poisoned = true;
            return Err(anyhow!(
                "Kimi-K2 DP rank {dp_rank} forward thread dropped before {phase}"
            ));
        }
        Ok(())
    }

    /// Collect exactly one result per rank, indexed by rank, and fail fast on
    /// the first rank error. A failed rank may still be inside a device
    /// collective its peers need; blocking on those peers would hang, so the
    /// coordinator poisons itself and returns instead.
    fn recv_all_results(&mut self, phase: &str) -> Result<Vec<StepResult>> {
        let mut collected: Vec<Option<StepResult>> = (0..self.dp_world).map(|_| None).collect();
        let mut remaining = (0..self.dp_world).collect::<Vec<_>>();

        while !remaining.is_empty() {
            let (rank, result) = {
                let mut select = Select::new();
                for &rank in &remaining {
                    select.recv(&self.result_rxs[rank]);
                }
                let operation = select.select();
                let rank = remaining[operation.index()];
                (rank, operation.recv(&self.result_rxs[rank]))
            };
            remaining.retain(|&candidate| candidate != rank);

            match result {
                Ok(StepResult::Decode(Err(err)) | StepResult::Prefill(Err(err))) => {
                    self.poisoned = true;
                    return Err(anyhow!(
                        "Kimi-K2 DP rank {rank} poisoned the {phase} step: {err:#}"
                    ));
                }
                Ok(result) => {
                    collected[rank] = Some(result);
                }
                Err(err) => {
                    self.poisoned = true;
                    return Err(anyhow!(
                        "Kimi-K2 DP rank {rank} dropped its {phase} result: {err}"
                    ));
                }
            }
        }

        Ok(collected
            .into_iter()
            .map(|result| result.expect("every DP rank produced one result"))
            .collect())
    }
}

impl Drop for DpCoordinator {
    fn drop(&mut self) {
        if self.poisoned {
            error!(
                "Kimi-K2 DP coordinator poisoned: leaking rank threads rather than \
                 tearing down a DeepEP symmetric window under its peers"
            );
            std::mem::forget(std::mem::take(&mut self.step_txs));
            std::mem::forget(std::mem::take(&mut self.result_rxs));
            std::mem::forget(std::mem::take(&mut self.executors));
            std::mem::forget(std::mem::take(&mut self.handles));
            return;
        }

        for tx in &self.step_txs {
            let _ = tx.send(StepCommand::Shutdown);
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

impl Scheduler for DpCoordinator {
    fn submit(&mut self, request: QueuedRequest) {
        self.pending.push_back(request);
    }

    fn step(&mut self, ledger: &mut RequestLedger) -> Result<()> {
        self.prune_aborted_slots(ledger);
        self.sanitize_pending(ledger);

        if self.admit_decode_admissions(ledger)? {
            self.prune_aborted_slots(ledger);
            if self.has_prefilling() {
                self.admit_prefill_batch(ledger)?;
            }
            return Ok(());
        }
        self.admit_prefill_batch(ledger)?;

        self.prune_aborted_slots(ledger);
        if self.global_decoding_count() > 0 {
            self.synchronized_decode_step(ledger)?;
        }
        Ok(())
    }

    fn metrics(&self) -> SchedulerMetrics {
        let kv_total_blocks = self
            .pools
            .iter()
            .map(|pool| pool.total_blocks() as u64)
            .sum();
        let kv_used_blocks = self
            .pools
            .iter()
            .map(|pool| pool.total_blocks().saturating_sub(pool.available_blocks()) as u64)
            .sum();
        SchedulerMetrics {
            kv_total_blocks,
            kv_used_blocks,
            num_running_reqs: self.global_active_count() as u64,
            num_waiting_reqs: self.pending.len() as u64,
            spec_decode: None,
            prefix_cache: Some(self.prefix_cache),
        }
    }
}

impl DpRankState {
    fn active_count(&self) -> usize {
        self.slots.iter().filter(|slot| slot.is_some()).count()
    }

    fn decoding_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| matches!(slot, Some(SlotState::Decoding(_))))
            .count()
    }

    fn prefilling_slot(&self) -> Option<(usize, usize)> {
        self.slots.iter().enumerate().find_map(|(slot, state)| {
            let Some(SlotState::Prefilling(prefill)) = state else {
                return None;
            };
            Some((slot, prefill.remaining_tokens()))
        })
    }

    pub(in crate::runner) fn free_slot_count(&self) -> usize {
        self.slots.iter().filter(|slot| slot.is_none()).count()
    }

    pub(in crate::runner) fn has_free_slot(&self) -> bool {
        self.slots.iter().any(Option::is_none)
    }

    fn find_free_slot(&self) -> Option<usize> {
        self.slots.iter().position(Option::is_none)
    }

    fn free_slots(&self) -> Vec<usize> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(slot, state)| state.is_none().then_some(slot))
            .collect()
    }
}

/// Chunk size for an in-flight chunked prefill given the remaining uncached
/// prompt tokens and the per-rank token budget left in this collective step.
/// Final chunks take the exact remainder; non-final chunks round down to a
/// multiple of `block_size` so every committed chunk seals full KV blocks.
fn chunk_tokens_for_budget(
    remaining: usize,
    max_rank_tokens: usize,
    block_size: usize,
) -> Option<usize> {
    if remaining <= max_rank_tokens {
        Some(remaining)
    } else {
        let aligned = (max_rank_tokens / block_size) * block_size;
        (aligned > 0).then_some(aligned)
    }
}

/// Chunk size when admitting a new request from `pending`. Prompts whose
/// uncached suffix already fits in one unchunked DeepEP step
/// (`<= DEEPEP_MAX_DISPATCH_TOKENS`) are admitted whole rather than split into
/// extra chunks when a peer already consumed part of this step's budget.
fn new_request_chunk_tokens(
    remaining: usize,
    max_rank_tokens: usize,
    block_size: usize,
) -> Option<usize> {
    if remaining <= max_rank_tokens {
        Some(remaining)
    } else if remaining <= DEEPEP_MAX_DISPATCH_TOKENS {
        None
    } else {
        chunk_tokens_for_budget(remaining, max_rank_tokens, block_size)
    }
}

fn pick_decode_rank(
    free_slots: &[Vec<usize>],
    kv_budgets: &[usize],
    round_reserved: &[usize],
    blocks_needed: usize,
) -> Option<usize> {
    (0..free_slots.len())
        .filter(|&rank| {
            !free_slots[rank].is_empty()
                && kv_budgets[rank].saturating_sub(round_reserved[rank]) >= blocks_needed
        })
        .max_by_key(|&rank| {
            (
                free_slots[rank].len(),
                kv_budgets[rank].saturating_sub(round_reserved[rank]),
            )
        })
}

/// Padding command for idle ranks: one dummy token so the rank participates
/// in EP collectives without producing real output. The dummy KV write lands
/// on the rank's padding page.
fn build_padding_decode_command(seed: u64, padding_page: i32) -> StepCommand {
    StepCommand::Decode {
        token_ids: vec![0],
        positions: vec![0],
        decode_batch_size: 1,
        kv_pages: KimiKvStepPages::single(vec![padding_page], padding_page),
        rows: vec![KimiRowOptions::default()],
        seed,
    }
}

fn build_decode_command_from_rows(
    rows: &[DecodeBatchRow],
    seed: u64,
    padding_page: i32,
) -> StepCommand {
    StepCommand::Decode {
        token_ids: rows.iter().map(DecodeBatchRow::token_id).collect(),
        positions: rows.iter().map(DecodeBatchRow::append_position).collect(),
        decode_batch_size: rows.len(),
        kv_pages: KimiKvStepPages::new(
            rows.iter().map(DecodeBatchRow::pages).collect(),
            padding_page,
        ),
        rows: rows.iter().map(DecodeBatchRow::options).collect(),
        seed,
    }
}

fn build_decode_command_from_inputs(
    inputs: Vec<DecodeInput>,
    seed: u64,
    padding_page: i32,
) -> StepCommand {
    let decode_batch_size = inputs.len();
    StepCommand::Decode {
        token_ids: inputs.iter().map(|input| input.token_id).collect(),
        positions: inputs.iter().map(|input| input.append_position).collect(),
        decode_batch_size,
        rows: inputs.iter().map(|input| input.options).collect(),
        kv_pages: KimiKvStepPages::new(
            inputs.into_iter().map(|input| input.pages).collect(),
            padding_page,
        ),
        seed,
    }
}

fn rank_forward_loop(
    executor: Box<dyn ForwardExecutor + Send>,
    cmd_rx: Receiver<StepCommand>,
    res_tx: Sender<StepResult>,
) {
    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            StepCommand::Decode {
                token_ids,
                positions,
                decode_batch_size,
                kv_pages,
                rows,
                seed,
            } => {
                let result = executor.forward_decode_batch(
                    &token_ids,
                    &positions,
                    decode_batch_size,
                    &kv_pages,
                    &rows,
                    seed,
                );
                let _ = res_tx.send(StepResult::Decode(result));
            }
            StepCommand::Prefill {
                input_ids,
                slot,
                decode_batch_size,
                cached_tokens,
                ep_recv_tokens,
                kv_pages,
                row,
                seed,
            } => {
                let result = executor.forward_prefill(
                    &input_ids,
                    slot,
                    decode_batch_size,
                    cached_tokens,
                    ep_recv_tokens,
                    &kv_pages,
                    row,
                    seed,
                );
                let _ = res_tx.send(StepResult::Prefill(result));
            }
            StepCommand::Shutdown => break,
        }
    }
    drop(executor);
    drop(cmd_rx);
    drop(res_tx);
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
    use pegainfer_frontend::engine::LiveScheduler;
    use pegainfer_frontend::engine::RejectReason;
    use pegainfer_frontend::engine::RequestControl;
    use pegainfer_frontend::engine::RequestUpdate;
    use pegainfer_frontend::engine::StepReceiver;
    use pegainfer_frontend::engine::Terminal;
    use pegainfer_frontend::engine::spawn_scheduler;

    use super::*;
    use crate::runner::load_balancer::DpLoadBalancer;

    const WAIT: Duration = Duration::from_secs(5);

    #[derive(Clone, Debug, Eq, PartialEq)]
    enum ForwardCall {
        Prefill {
            rank: usize,
            input_ids: Vec<u32>,
            slot: usize,
            cached_tokens: usize,
            ep_recv_tokens: usize,
            compute_logits: bool,
            pages: Vec<i32>,
        },
        Decode {
            rank: usize,
            token_ids: Vec<u32>,
            decode_batch_size: usize,
            steps: Vec<u64>,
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
        rank: usize,
        calls: Arc<Mutex<Vec<ForwardCall>>>,
        decode_fail: AtomicBool,
        gate: Option<Arc<DecodeGate>>,
        prefill_gate: Option<Arc<DecodeGate>>,
    }

    impl TestExecutor {
        fn new(rank: usize, calls: Arc<Mutex<Vec<ForwardCall>>>) -> Self {
            Self {
                rank,
                calls,
                decode_fail: AtomicBool::new(false),
                gate: None,
                prefill_gate: None,
            }
        }

        fn with_gate(mut self, gate: Arc<DecodeGate>) -> Self {
            self.gate = Some(gate);
            self
        }

        fn with_prefill_gate(mut self, gate: Arc<DecodeGate>) -> Self {
            self.prefill_gate = Some(gate);
            self
        }

        fn with_decode_failure(self) -> Self {
            self.decode_fail.store(true, Ordering::SeqCst);
            self
        }
    }

    impl ForwardExecutor for TestExecutor {
        fn ensure_decode_batch(&self, _decode_batch_size: usize) -> Result<()> {
            Ok(())
        }

        fn forward_prefill(
            &self,
            input_ids: &[u32],
            slot: usize,
            _decode_batch_size: usize,
            cached_tokens: usize,
            ep_recv_tokens: usize,
            kv_pages: &KimiKvStepPages,
            row: Option<KimiRowOptions>,
            _seed: u64,
        ) -> Result<KimiOneTokenForwardReport> {
            self.calls
                .lock()
                .expect("calls")
                .push(ForwardCall::Prefill {
                    rank: self.rank,
                    input_ids: input_ids.to_vec(),
                    slot,
                    cached_tokens,
                    ep_recv_tokens,
                    compute_logits: row.is_some(),
                    pages: kv_pages.row(0).expect("prefill row").to_vec(),
                });
            if let Some(gate) = &self.prefill_gate {
                gate.wait();
            }
            Ok(report(self.rank, slot, 1))
        }

        fn forward_decode_batch(
            &self,
            token_ids: &[u32],
            _append_positions: &[usize],
            decode_batch_size: usize,
            _kv_pages: &KimiKvStepPages,
            rows: &[KimiRowOptions],
            _seed: u64,
        ) -> Result<Vec<KimiOneTokenForwardReport>> {
            self.calls.lock().expect("calls").push(ForwardCall::Decode {
                rank: self.rank,
                token_ids: token_ids.to_vec(),
                decode_batch_size,
                steps: rows.iter().map(|row| row.step).collect(),
            });
            if let Some(gate) = &self.gate {
                gate.wait();
            }
            if self.decode_fail.swap(false, Ordering::SeqCst) {
                return Err(anyhow!("injected decode failure on rank {}", self.rank));
            }
            Ok(token_ids
                .iter()
                .enumerate()
                .map(|(row, _)| report(self.rank, row, 2))
                .collect())
        }

        fn worker_count(&self) -> usize {
            1
        }

        fn gpu_weight_ready_count(&self) -> usize {
            1
        }
    }

    fn report(rank: usize, row: usize, token_id: u32) -> KimiOneTokenForwardReport {
        KimiOneTokenForwardReport {
            rank,
            batch_row: row,
            input_token_id: 0,
            local_next_token_id: token_id,
            local_next_token_global_id: token_id,
            local_top_logit_f32: 0.0,
            vocab_start: 0,
            vocab_rows: 1,
            dense_layers_executed: 0,
            moe_layers_executed: 0,
            logprob: None,
        }
    }

    fn test_pool() -> BlockPool {
        BlockPool::new(16, 32).expect("test pool")
    }

    fn dummy_kv(
        pool: &BlockPool,
        prompt_len: usize,
        completion_tokens: usize,
        max_tokens: usize,
        last_token: u32,
    ) -> RequestKv {
        let mut kv = pool.new_request(vec![last_token; prompt_len], max_tokens, None);
        kv.schedule_prefill(prompt_len, pool)
            .expect("prefill blocks");
        kv.apply_prefill(last_token, pool).expect("apply prefill");
        for _ in 1..completion_tokens {
            kv.schedule_decode(pool).expect("decode block");
            kv.apply_decode(last_token, pool).expect("apply decode");
        }
        kv
    }

    fn dummy_state(
        pool: &BlockPool,
        prompt_len: usize,
        completion_tokens: usize,
        max_tokens: usize,
        last_token: u32,
    ) -> RequestState {
        RequestState {
            id: RequestId::new(u64::from(last_token)),
            prompt_len,
            completion_tokens,
            max_tokens,
            last_token,
            stop_policy: StopPolicy::default(),
            options: KimiRowOptions::default(),
            kv: dummy_kv(pool, prompt_len, completion_tokens, max_tokens, last_token),
        }
    }

    fn request(prompt_tokens: Vec<u32>, max_tokens: usize) -> Request {
        Request {
            prompt_tokens,
            params: pegainfer_frontend::sampler::SamplingParams::default(),
            history_tokens: None,
            history_marks: Vec::new(),
            stop_policy: StopPolicy::default(),
            max_tokens,
            lora_adapter: None,
            kv_transfer_params: None,
            logprobs: None,
            prompt_logprobs: None,
            trace_parent: None,
            client_label: None,
        }
    }

    #[derive(Clone, Copy)]
    struct Pending {
        id: RequestId,
    }

    struct Harness {
        live: LiveScheduler,
        steps: StepCollector,
    }

    impl Harness {
        fn spawn(coordinator: DpCoordinator) -> Self {
            let mut live = spawn_scheduler("kimi-k2-dp-test", coordinator);
            let steps = StepCollector::new(
                live.handle
                    .take_steps()
                    .expect("a fresh scheduler yields its step stream once"),
            );
            Self { live, steps }
        }

        fn submit(&self, request: Request) -> (RequestControl, Pending) {
            let control = self.live.handle.submit(request);
            let id = control.id();
            (control, Pending { id })
        }

        fn collect(&mut self, pending: Pending) -> (Vec<u32>, Terminal) {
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

        fn collect(&mut self, pending: Pending) -> (Vec<u32>, Terminal) {
            let deadline = Instant::now() + WAIT;
            let mut tokens = Vec::new();
            loop {
                let update = self.next_for(pending, deadline);
                tokens.extend(update.tokens);
                if let Some(terminal) = update.terminal {
                    return (tokens, terminal);
                }
            }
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
    fn full_rank_does_not_block_prefill_on_another_rank() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let executors: Vec<Box<dyn ForwardExecutor + Send>> = vec![
            Box::new(TestExecutor::new(0, Arc::clone(&calls))),
            Box::new(TestExecutor::new(1, Arc::clone(&calls))),
        ];
        let pools = vec![test_pool(), test_pool()];
        let mut coordinator = DpCoordinator::new(
            executors,
            Vec::new(),
            7,
            pools,
            DpLoadBalancer::new(2),
            DEEPEP_MAX_DISPATCH_TOKENS,
        );

        let padding_page = coordinator.pools[0].padding_block_id();
        let states = (0..MAX_BATCH_PER_DP)
            .map(|slot| dummy_state(&coordinator.pools[0], 4, 1, 16, slot as u32))
            .collect::<Vec<_>>();
        for (slot, state) in states.into_iter().enumerate() {
            coordinator.ranks[0].slots[slot] = Some(SlotState::Decoding(Box::new(state)));
        }

        let req = request(vec![11, 12, 13], 4);
        let mut kv =
            coordinator.pools[1].new_request(req.prompt_tokens.clone(), req.max_tokens, None);
        kv.schedule_prefill(3, &coordinator.pools[1])
            .expect("owner prefill blocks");
        let pages = KimiKvStepPages::single(
            kv.step_page_indices(3),
            coordinator.pools[1].padding_block_id(),
        );

        let planned = vec![
            None,
            Some(PlannedPrefill {
                slot: 3,
                id: RequestId::new(1),
                req,
                cached_tokens: 0,
                chunk_tokens: 3,
                is_final: true,
                kv_pages: pages,
                kv,
            }),
        ];

        coordinator
            .synchronized_prefill_batch(&planned, 4)
            .expect("prefill commands");
        coordinator
            .recv_all_results("prefill")
            .expect("prefill results");

        let calls = calls.lock().expect("calls");
        let rank0 = calls
            .iter()
            .find(|call| matches!(call, ForwardCall::Prefill { rank: 0, .. }))
            .expect("rank 0 padding prefill");
        assert_eq!(
            rank0,
            &ForwardCall::Prefill {
                rank: 0,
                input_ids: vec![0],
                slot: 0,
                cached_tokens: 0,
                ep_recv_tokens: 4,
                compute_logits: false,
                pages: vec![padding_page],
            }
        );
        let rank1 = calls
            .iter()
            .find(|call| matches!(call, ForwardCall::Prefill { rank: 1, .. }))
            .expect("rank 1 owned prefill");
        assert_eq!(
            rank1,
            &ForwardCall::Prefill {
                rank: 1,
                input_ids: vec![11, 12, 13],
                slot: 3,
                cached_tokens: 0,
                ep_recv_tokens: 4,
                compute_logits: true,
                pages: vec![1],
            }
        );

        drop(calls);
        drop(coordinator);
    }

    #[test]
    fn load_balancer_skips_a_kv_exhausted_rank_with_more_slots() {
        let pool = test_pool();
        let mut rank0 = DpRankState {
            slots: (0..MAX_BATCH_PER_DP).map(|_| None).collect(),
        };
        let mut rank1 = DpRankState {
            slots: (0..MAX_BATCH_PER_DP).map(|_| None).collect(),
        };
        for slot in 0..2 {
            rank0.slots[slot] = Some(SlotState::Decoding(Box::new(dummy_state(
                &pool,
                4,
                1,
                16,
                slot as u32,
            ))));
        }
        for slot in 0..6 {
            rank1.slots[slot] = Some(SlotState::Decoding(Box::new(dummy_state(
                &pool,
                4,
                1,
                16,
                100 + slot as u32,
            ))));
        }

        let lb = DpLoadBalancer::new(2);
        assert_eq!(
            lb.pick_prefill_rank(&[rank0, rank1], &[1, 100], &[0, 0], &[false, false], 2),
            Some(1)
        );

        let mut rank0 = DpRankState {
            slots: (0..MAX_BATCH_PER_DP).map(|_| None).collect(),
        };
        let mut rank1 = DpRankState {
            slots: (0..MAX_BATCH_PER_DP).map(|_| None).collect(),
        };
        for slot in 0..2 {
            rank0.slots[slot] = Some(SlotState::Decoding(Box::new(dummy_state(
                &pool,
                4,
                1,
                16,
                slot as u32,
            ))));
        }
        for slot in 0..6 {
            rank1.slots[slot] = Some(SlotState::Decoding(Box::new(dummy_state(
                &pool,
                4,
                1,
                16,
                100 + slot as u32,
            ))));
        }
        assert_eq!(
            lb.pick_prefill_rank(&[rank0, rank1], &[100, 100], &[0, 0], &[false, false], 2),
            Some(0)
        );
    }

    #[test]
    fn load_balancer_prefers_prefix_hit_within_skew_and_spills_past_skew() {
        let pool = test_pool();
        let make_rank = |occupied: usize, base: u32| {
            let mut rank = DpRankState {
                slots: (0..MAX_BATCH_PER_DP).map(|_| None).collect(),
            };
            for slot in 0..occupied {
                rank.slots[slot] = Some(SlotState::Decoding(Box::new(dummy_state(
                    &pool,
                    4,
                    1,
                    16,
                    base + slot as u32,
                ))));
            }
            rank
        };
        let lb = DpLoadBalancer::new(2);

        // Rank 1 has 1 fewer free slot than rank 0 (skew == 1), so a warm
        // prefix hit on rank 1 still wins.
        let ranks_skew1 = [make_rank(0, 0), make_rank(1, 100)];
        assert_eq!(
            lb.pick_prefill_rank(&ranks_skew1, &[100, 100], &[0, 32], &[false, false], 2),
            Some(1)
        );
        // Once rank 1 is already assigned in the current prefill wave, pick rank 0.
        assert_eq!(
            lb.pick_prefill_rank(&ranks_skew1, &[100, 100], &[0, 32], &[false, true], 2),
            Some(0)
        );

        // Rank 1 has 2 fewer free slots than rank 0 (skew == 2 > 1), so
        // routing spills to the less loaded peer instead of hotspotting.
        let ranks_skew2 = [make_rank(0, 0), make_rank(2, 100)];
        assert_eq!(
            lb.pick_prefill_rank(&ranks_skew2, &[100, 100], &[0, 64], &[false, false], 2),
            Some(0)
        );
    }

    #[test]
    fn parallel_prefill_packs_distinct_ranks_into_one_collective_step() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let gate = Arc::new(DecodeGate::default());
        let executors: Vec<Box<dyn ForwardExecutor + Send>> = vec![
            Box::new(TestExecutor::new(0, Arc::clone(&calls)).with_gate(Arc::clone(&gate))),
            Box::new(TestExecutor::new(1, Arc::clone(&calls)).with_gate(Arc::clone(&gate))),
        ];
        let pools = vec![test_pool(), test_pool()];
        let coordinator = DpCoordinator::new(
            executors,
            Vec::new(),
            23,
            pools,
            DpLoadBalancer::new(2),
            DEEPEP_MAX_DISPATCH_TOKENS,
        );
        let mut harness = Harness::spawn(coordinator);

        // Hold the scheduler inside a decode step so both burst requests are
        // queued before the next step() drains them into `pending`.
        let (_w_ctrl, w) = harness.submit(request(vec![1, 2], 2));
        wait_until(|| decode_call_count(&calls) >= 2);
        calls.lock().expect("calls").clear();

        let (_a_ctrl, a) = harness.submit(request(vec![10, 11, 12, 13], 1));
        let (_b_ctrl, b) = harness.submit(request(vec![20, 21, 22, 23, 24], 3));
        gate.release();

        let (_, w_term) = harness.collect(w);
        assert!(matches!(w_term, Terminal::Finished { .. }));
        let (a_tokens, a_term) = harness.collect(a);
        assert_eq!(a_tokens, vec![1]);
        assert!(matches!(
            a_term,
            Terminal::Finished {
                completion_tokens: 1,
                ..
            }
        ));
        let (b_tokens, b_term) = harness.collect(b);
        assert_eq!(b_tokens, vec![1, 2, 2]);
        assert!(matches!(
            b_term,
            Terminal::Finished {
                completion_tokens: 3,
                ..
            }
        ));

        let prefill_calls: Vec<ForwardCall> = calls
            .lock()
            .expect("calls")
            .iter()
            .filter(|call| matches!(call, ForwardCall::Prefill { .. }))
            .cloned()
            .collect();
        assert_eq!(
            prefill_calls.len(),
            2,
            "both prompts must share one collective prefill step"
        );
        let mut seen_inputs: Vec<(Vec<u32>, usize)> = prefill_calls
            .iter()
            .map(|call| match call {
                ForwardCall::Prefill {
                    input_ids,
                    ep_recv_tokens,
                    ..
                } => (input_ids.clone(), *ep_recv_tokens),
                ForwardCall::Decode { .. } => unreachable!(),
            })
            .collect();
        seen_inputs.sort_by_key(|(ids, _)| ids.len());
        assert_eq!(
            seen_inputs,
            vec![(vec![10, 11, 12, 13], 9), (vec![20, 21, 22, 23, 24], 9)]
        );
        harness.shutdown();
    }

    #[test]
    fn parallel_prefill_splits_burst_at_fleet_recv_budget() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let gate = Arc::new(DecodeGate::default());
        let executors: Vec<Box<dyn ForwardExecutor + Send>> = vec![
            Box::new(TestExecutor::new(0, Arc::clone(&calls)).with_gate(Arc::clone(&gate))),
            Box::new(TestExecutor::new(1, Arc::clone(&calls)).with_gate(Arc::clone(&gate))),
        ];
        // 300 blocks * 16 tokens = 4800 tokens per rank, plenty for 2048-token prompts.
        let pools = vec![
            BlockPool::new(16, 300).expect("pool 0"),
            BlockPool::new(16, 300).expect("pool 1"),
        ];
        let coordinator = DpCoordinator::new(
            executors,
            Vec::new(),
            29,
            pools,
            DpLoadBalancer::new(2),
            DEEPEP_MAX_DISPATCH_TOKENS,
        );
        let mut harness = Harness::spawn(coordinator);

        // Two 1200-token prompts exceed DEEPEP_PREFILL_MAX_RECV_TOKENS (2055)
        // when combined (2400 > 2055), so they must split across two steps.
        let (_w_ctrl, w) = harness.submit(request(vec![1, 2], 2));
        wait_until(|| decode_call_count(&calls) >= 2);
        calls.lock().expect("calls").clear();

        let (_a_ctrl, a) = harness.submit(request((0..1200).collect(), 1));
        let (_b_ctrl, b) = harness.submit(request((5000..6200).collect(), 1));
        gate.release();

        let _ = harness.collect(w);
        let _ = harness.collect(a);
        let _ = harness.collect(b);

        {
            let recorded = calls.lock().expect("calls");
            let prefills: Vec<(usize, usize)> = recorded
                .iter()
                .filter_map(|call| match call {
                    ForwardCall::Prefill {
                        input_ids,
                        ep_recv_tokens,
                        ..
                    } => Some((input_ids.len(), *ep_recv_tokens)),
                    ForwardCall::Decode { .. } => None,
                })
                .collect();
            assert_eq!(
                prefills.len(),
                4,
                "two 1200-token prompts must span 2 steps"
            );
            let mut lens: Vec<usize> = prefills.iter().map(|(len, _)| *len).collect();
            lens.sort_unstable();
            assert_eq!(lens, vec![1, 1, 1200, 1200]);
            assert!(prefills.iter().all(|(_, cap)| *cap == 1201));
        }

        // A single 2048-token prompt still fits alone (2048 + 1 dummy = 2049 <= 2055).
        calls.lock().expect("calls").clear();
        let (_c_ctrl, c) = harness.submit(request(
            (10_000..10_000 + DEEPEP_MAX_DISPATCH_TOKENS as u32).collect(),
            1,
        ));
        let _ = harness.collect(c);

        let recorded = calls.lock().expect("calls");
        let prefills: Vec<(usize, usize)> = recorded
            .iter()
            .filter_map(|call| match call {
                ForwardCall::Prefill {
                    input_ids,
                    ep_recv_tokens,
                    ..
                } => Some((input_ids.len(), *ep_recv_tokens)),
                ForwardCall::Decode { .. } => None,
            })
            .collect();
        let mut lens: Vec<usize> = prefills.iter().map(|(len, _)| *len).collect();
        lens.sort_unstable();
        assert_eq!(lens, vec![1, DEEPEP_MAX_DISPATCH_TOKENS]);
        assert!(
            prefills
                .iter()
                .all(|(_, cap)| *cap == DEEPEP_MAX_DISPATCH_TOKENS + 1)
        );
        drop(recorded);
        harness.shutdown();
    }

    #[test]
    fn prefix_aware_routing_hits_warm_rank_in_inactive_pool() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let gate = Arc::new(DecodeGate::default());
        let executors: Vec<Box<dyn ForwardExecutor + Send>> = vec![
            Box::new(TestExecutor::new(0, Arc::clone(&calls)).with_gate(Arc::clone(&gate))),
            Box::new(TestExecutor::new(1, Arc::clone(&calls)).with_gate(Arc::clone(&gate))),
        ];
        let pools = vec![test_pool(), test_pool()];
        let coordinator = DpCoordinator::new(
            executors,
            Vec::new(),
            31,
            pools,
            DpLoadBalancer::new(2),
            DEEPEP_MAX_DISPATCH_TOKENS,
        );
        let mut harness = Harness::spawn(coordinator);

        // Hold one active request on the default tie-break rank (rank 1) while
        // turn 1 is admitted so turn 1 lands on rank 0 and populates rank 0's
        // inactive LRU pool.
        let (_w_ctrl, w) = harness.submit(request(vec![1, 2], 3));
        wait_until(|| decode_call_count(&calls) >= 2);

        let prefix: Vec<u32> = (10..42).collect();
        let mut turn1 = prefix.clone();
        turn1.extend(100..104);
        let (_t1_ctrl, t1) = harness.submit(request(turn1, 1));
        // Unblock W: decode #1 leaves W active on rank 1 (2/3 tokens), so the
        // next step routes turn 1 to rank 0; decode #2 then finishes W so both
        // ranks return to equal idle load.
        gate.release();
        let _ = harness.collect(t1);
        let _ = harness.collect(w);
        wait_until(|| harness.live.handle.metrics().num_running_reqs == 0);
        calls.lock().expect("calls").clear();

        // Turn 2 shares the 32-token prefix; both ranks now have identical free
        // slots (default tie-break would pick rank 1), so prefix-aware routing
        // must pick rank 0 and reuse all 32 tokens.
        let mut turn2 = prefix;
        turn2.extend(200..208);
        let (_t2_ctrl, t2) = harness.submit(request(turn2, 1));
        let _ = harness.collect(t2);

        let recorded = calls.lock().expect("calls");
        let real_prefill = recorded
            .iter()
            .find(|call| {
                matches!(
                    call,
                    ForwardCall::Prefill {
                        cached_tokens,
                        ..
                    } if *cached_tokens > 0
                )
            })
            .expect("turn 2 must hit rank 0's cached prefix");
        assert!(matches!(
            real_prefill,
            ForwardCall::Prefill {
                rank: 0,
                cached_tokens: 32,
                ep_recv_tokens: 9,
                input_ids,
                ..
            } if input_ids.len() == 8
        ));
        assert_eq!(
            harness
                .live
                .handle
                .metrics()
                .prefix_cache
                .expect("prefix cache metrics")
                .hits,
            32
        );
        drop(recorded);
        harness.shutdown();
    }

    #[test]
    fn poisoned_rank_fails_the_open_request_without_hanging() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        // Keep rank 0 blocked inside forward_decode_batch while rank 1 returns
        // an error immediately. If recv_all_results waited in rank order, this
        // test would deadlock before Terminal::Failed or driver exit.
        let rank0_block = Arc::new(DecodeGate::default());
        let executors: Vec<Box<dyn ForwardExecutor + Send>> = vec![
            Box::new(TestExecutor::new(0, Arc::clone(&calls)).with_gate(Arc::clone(&rank0_block))),
            Box::new(TestExecutor::new(1, Arc::clone(&calls)).with_decode_failure()),
        ];
        let pools = vec![test_pool(), test_pool()];
        let coordinator = DpCoordinator::new(
            executors,
            Vec::new(),
            11,
            pools,
            DpLoadBalancer::new(2),
            DEEPEP_MAX_DISPATCH_TOKENS,
        );
        let mut harness = Harness::spawn(coordinator);

        let (_control, pending) = harness.submit(request(vec![1, 2, 3], 4));
        let (_, terminal) = harness.collect(pending);
        match terminal {
            Terminal::Failed { message, .. } => assert!(
                message.contains("injected decode failure on rank 1"),
                "the write-off must carry the rank error: {message}"
            ),
            other => panic!("a poisoned rank must fail open requests, got {other:?}"),
        }
        assert_eq!(harness.live.health.phase(), EnginePhase::Failed);
        // Driver thread must exit cleanly before rank 0 is ever unblocked.
        harness.shutdown();
        rank0_block.release();
    }

    #[test]
    fn rank_kv_budget_reserves_remaining_lifetime_of_active_requests() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let executors: Vec<Box<dyn ForwardExecutor + Send>> =
            vec![Box::new(TestExecutor::new(0, Arc::clone(&calls)))];
        let pools = vec![test_pool()];
        let mut coordinator = DpCoordinator::new(
            executors,
            Vec::new(),
            17,
            pools,
            DpLoadBalancer::new(1),
            DEEPEP_MAX_DISPATCH_TOKENS,
        );
        let baseline_available = coordinator.pools[0].available_blocks();
        let baseline_budget = coordinator.rank_kv_budget(0);
        assert_eq!(baseline_budget, baseline_available);

        // prompt 16, max_tokens 100: peak lifetime draw is ceil(116/16) = 8 blocks.
        let lifetime = (16usize + 100).div_ceil(16);
        for completion in [1usize, 10, 16, 17, 99] {
            let mut state = dummy_state(
                &coordinator.pools[0],
                16,
                completion,
                100,
                completion as u32,
            );
            state.max_tokens = 100;
            coordinator.ranks[0].slots[0] = Some(SlotState::Decoding(Box::new(state)));

            let reserved = baseline_budget - coordinator.rank_kv_budget(0);
            let held = baseline_available - coordinator.pools[0].available_blocks();
            assert!(
                reserved >= lifetime,
                "completion={completion}: held {held} + future only covers \
                 {reserved} of the {lifetime}-block lifetime"
            );
            assert!(
                reserved <= lifetime + 2,
                "completion={completion}: reserving {reserved} blocks for a \
                 {lifetime}-block lifetime wastes the pool"
            );
            coordinator.ranks[0].slots[0] = None;
        }
        assert_eq!(coordinator.rank_kv_budget(0), baseline_budget);
    }

    #[test]
    fn dp_rejects_oversized_and_defers_until_budget_releases() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let gate = Arc::new(DecodeGate::default());
        let executors: Vec<Box<dyn ForwardExecutor + Send>> = vec![Box::new(
            TestExecutor::new(0, Arc::clone(&calls)).with_gate(Arc::clone(&gate)),
        )];
        // 5 pages total: 1 padding block leaves 4 usable blocks (64 lifetime tokens).
        let pool = BlockPool::new(16, 5).expect("tiny dp pool");
        let baseline = (pool.total_blocks() - pool.available_blocks()) as u64;
        let coordinator = DpCoordinator::new(
            executors,
            Vec::new(),
            19,
            vec![pool],
            DpLoadBalancer::new(1),
            DEEPEP_MAX_DISPATCH_TOKENS,
        );
        let mut harness = Harness::spawn(coordinator);

        // Default DP prompt cap: prompt > DEEPEP_MAX_DISPATCH_TOKENS (2048) rejected before forward.
        let (_c_cap, over_cap) = harness.submit(request(
            (0..=DEEPEP_MAX_DISPATCH_TOKENS).map(|i| i as u32).collect(),
            1,
        ));
        let (cap_tokens, cap_term) = harness.collect(over_cap);
        assert!(cap_tokens.is_empty());
        assert!(matches!(
            cap_term,
            Terminal::Rejected {
                reason: RejectReason::PrefillStepBudget {
                    prompt_tokens: 2049,
                    limit: 2048,
                },
                ..
            }
        ));

        // Page boundary: 64-token prompt + 1 output = 65 tokens -> ceil(65/16) = 5 > 4 blocks.
        let (_c_over, over) = harness.submit(request((0..64).collect(), 1));
        let (tokens, terminal) = harness.collect(over);
        assert!(tokens.is_empty());
        assert!(matches!(
            terminal,
            Terminal::Rejected {
                reason: RejectReason::KvBudget {
                    prompt_tokens: 64,
                    worst_case_tokens: 64,
                },
                ..
            }
        ));
        assert!(
            calls.lock().expect("calls").is_empty(),
            "rejected DP request must not reach forward"
        );

        // Request A: 33 prompt + 4 output = 37 tokens -> ceil(37/16) = 3 of 4 blocks.
        let (_a_control, a) = harness.submit(request((100..133).collect(), 4));
        wait_until(|| decode_call_count(&calls) >= 1);

        // Request B: 17 prompt + 1 output = 18 tokens -> ceil(18/16) = 2 blocks > 1 left.
        // Advance two decode steps so step 1 drains B into `pending`, defers it, and
        // publishes `num_waiting_reqs == 1` while A still holds its lifetime reservation.
        let (_b_control, b) = harness.submit(request((200..217).collect(), 1));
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
            "B must wait until A releases its DP lifetime reservation"
        );

        gate.release();
        let (a_tokens, a_term) = harness.collect(a);
        assert_eq!(a_tokens, vec![1, 2, 2, 2]);
        assert!(matches!(
            a_term,
            Terminal::Finished {
                reason: FinishReason::Length,
                completion_tokens: 4,
                ..
            }
        ));
        let (b_tokens, b_term) = harness.collect(b);
        assert_eq!(b_tokens, vec![1]);
        assert!(matches!(
            b_term,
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

    #[test]
    fn abort_retires_queued_and_active_requests_and_releases_kv() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let gate = Arc::new(DecodeGate::default());
        let executors: Vec<Box<dyn ForwardExecutor + Send>> = vec![
            Box::new(TestExecutor::new(0, Arc::clone(&calls)).with_gate(Arc::clone(&gate))),
            Box::new(TestExecutor::new(1, Arc::clone(&calls)).with_gate(Arc::clone(&gate))),
        ];
        let pools = vec![
            BlockPool::new(16, 32).expect("pool 0"),
            BlockPool::new(16, 32).expect("pool 1"),
        ];
        let baseline = pools
            .iter()
            .map(|pool| (pool.total_blocks() - pool.available_blocks()) as u64)
            .sum::<u64>();
        let coordinator = DpCoordinator::new(
            executors,
            Vec::new(),
            13,
            pools,
            DpLoadBalancer::new(2),
            DEEPEP_MAX_DISPATCH_TOKENS,
        );
        let harness = Harness::spawn(coordinator);

        let (a_control, _a) = harness.submit(request(vec![1, 2, 3, 4, 5], 8));
        wait_until(|| decode_call_count(&calls) >= 2);

        let (b_control, _b) = harness.submit(request(vec![11, 12, 13], 8));
        b_control.abort();
        gate.allow(2);

        wait_until(|| {
            decode_call_count(&calls) >= 4
                && harness.live.handle.metrics().kv_used_blocks > baseline
        });
        let occupied = harness.live.handle.metrics();
        assert_eq!(occupied.kv_total_blocks, 64);
        assert!(occupied.kv_used_blocks > baseline);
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
    fn decode_commands_pass_live_row_count_for_bucketed_arenas() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let gate = Arc::new(DecodeGate::default());
        let executors: Vec<Box<dyn ForwardExecutor + Send>> = vec![
            Box::new(TestExecutor::new(0, Arc::clone(&calls)).with_gate(Arc::clone(&gate))),
            Box::new(TestExecutor::new(1, Arc::clone(&calls)).with_gate(Arc::clone(&gate))),
        ];
        let pools = vec![test_pool(), test_pool()];
        let coordinator = DpCoordinator::new(
            executors,
            Vec::new(),
            37,
            pools,
            DpLoadBalancer::new(2),
            DEEPEP_MAX_DISPATCH_TOKENS,
        );
        let mut harness = Harness::spawn(coordinator);

        // One active request on one rank + padding on the idle rank: both must
        // request decode_batch_size = 1 (bucket 1), not MAX_BATCH_PER_DP (8).
        let (_a_ctrl, a) = harness.submit(request(vec![10, 11], 4));
        wait_until(|| decode_call_count(&calls) >= 2);
        {
            let recorded = calls.lock().expect("calls");
            let decodes: Vec<(usize, usize)> = recorded
                .iter()
                .filter_map(|call| match call {
                    ForwardCall::Decode {
                        token_ids,
                        decode_batch_size,
                        ..
                    } => Some((token_ids.len(), *decode_batch_size)),
                    ForwardCall::Prefill { .. } => None,
                })
                .collect();
            assert_eq!(decodes, vec![(1, 1), (1, 1)]);
        }

        // Submit 5 one-token requests while blocked so the next fused decode
        // admission packs 3 rows onto each rank (5 new + 1 active = 6 across 2 ranks).
        calls.lock().expect("calls").clear();
        let mut pending = Vec::new();
        for tok in 20..25 {
            let (_ctrl, p) = harness.submit(request(vec![tok], 2));
            pending.push(p);
        }
        gate.release();

        let _ = harness.collect(a);
        for p in pending {
            let _ = harness.collect(p);
        }

        let recorded = calls.lock().expect("calls");
        let mut saw_multi_row_bucket = false;
        for call in recorded.iter() {
            if let ForwardCall::Decode {
                token_ids,
                decode_batch_size,
                ..
            } = call
            {
                assert_eq!(
                    *decode_batch_size,
                    token_ids.len(),
                    "DP decode command must pass its live row count so workers pick the matching bucket"
                );
                if *decode_batch_size == 3 {
                    saw_multi_row_bucket = true;
                }
            }
        }
        assert!(
            saw_multi_row_bucket,
            "expected a 3-row rank decode step (mapping to exact bucket 3 instead of 8)"
        );
        drop(recorded);
        harness.shutdown();
    }

    /// A seeded row replays only if every token draws at its own step, whether
    /// the prompt was prefilled or admitted straight into a decode batch.
    #[test]
    fn decode_rows_carry_the_request_local_step() {
        for (prompt, expected) in [
            (vec![10, 11], vec![vec![1], vec![2], vec![3]]),
            (vec![10], vec![vec![0], vec![1], vec![2], vec![3]]),
        ] {
            let calls = Arc::new(Mutex::new(Vec::new()));
            let executors: Vec<Box<dyn ForwardExecutor + Send>> =
                vec![Box::new(TestExecutor::new(0, Arc::clone(&calls)))];
            let coordinator = DpCoordinator::new(
                executors,
                Vec::new(),
                37,
                vec![test_pool()],
                DpLoadBalancer::new(1),
                DEEPEP_MAX_DISPATCH_TOKENS,
            );
            let mut harness = Harness::spawn(coordinator);
            let (_ctrl, pending) = harness.submit(request(prompt, 4));
            let (tokens, _) = harness.collect(pending);
            assert_eq!(tokens.len(), 4);
            harness.shutdown();

            let steps: Vec<Vec<u64>> = calls
                .lock()
                .expect("calls")
                .iter()
                .filter_map(|call| match call {
                    ForwardCall::Decode { steps, .. } => Some(steps.clone()),
                    ForwardCall::Prefill { .. } => None,
                })
                .collect();
            assert_eq!(steps, expected);
        }
    }

    #[test]
    fn chunked_prefill_splits_long_prompt_skips_non_final_logits_and_reuses_prefix() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let executors: Vec<Box<dyn ForwardExecutor + Send>> = vec![
            Box::new(TestExecutor::new(0, Arc::clone(&calls))),
            Box::new(TestExecutor::new(1, Arc::clone(&calls))),
        ];
        // 600 pages * 16 = 9600 tokens/rank, enough for 8192-token requests.
        let pools = vec![
            BlockPool::new(16, 600).expect("pool 0"),
            BlockPool::new(16, 600).expect("pool 1"),
        ];
        let coordinator = DpCoordinator::new(
            executors,
            Vec::new(),
            41,
            pools,
            DpLoadBalancer::new(2),
            KIMI_MAX_REQUEST_TOKENS,
        );
        let mut harness = Harness::spawn(coordinator);

        // Context-length boundary: prompt > KIMI_MAX_REQUEST_TOKENS (8192) is
        // rejected with ContextLength even when the DP prompt cap is raised to 8192.
        let (_c_ctx, over_ctx) = harness.submit(request(
            (0..=KIMI_MAX_REQUEST_TOKENS).map(|i| i as u32).collect(),
            1,
        ));
        let (ctx_tokens, ctx_term) = harness.collect(over_ctx);
        assert!(ctx_tokens.is_empty());
        assert!(matches!(
            ctx_term,
            Terminal::Rejected {
                reason: RejectReason::ContextLength {
                    prompt_tokens: 8193,
                    max_tokens: 1,
                    limit: 8192,
                },
                ..
            }
        ));

        // Solo 5000-token prompt (max_tokens = 2) splits into 3 chunks:
        // 2048 (cached=0, non-final), 2048 (cached=2048, non-final), 904 (cached=4096, final).
        // With no active decoders, no all-padding decode steps run between chunks.
        let prompt: Vec<u32> = (1000..6000).collect();
        let (_ctrl1, rx1) = harness.submit(request(prompt.clone(), 2));
        let (tokens1, term1) = harness.collect(rx1);
        assert_eq!(tokens1, vec![1, 2]);
        assert!(matches!(term1, Terminal::Finished { .. }));

        {
            let recorded = calls.lock().expect("calls");
            let real_prefills: Vec<(usize, usize, usize, bool, usize)> = recorded
                .iter()
                .filter_map(|call| match call {
                    ForwardCall::Prefill {
                        rank,
                        input_ids,
                        cached_tokens,
                        ep_recv_tokens,
                        compute_logits,
                        ..
                    } if input_ids.len() > 1 => Some((
                        *rank,
                        input_ids.len(),
                        *cached_tokens,
                        *compute_logits,
                        *ep_recv_tokens,
                    )),
                    _ => None,
                })
                .collect();
            assert_eq!(real_prefills.len(), 3, "5000-token prompt needs 3 chunks");
            let owner = real_prefills[0].0;
            assert_eq!(
                real_prefills,
                vec![
                    (owner, 2048, 0, false, 2049),
                    (owner, 2048, 2048, false, 2049),
                    (owner, 904, 4096, true, 905),
                ]
            );
            // Padding ranks always skip lm_head.
            assert!(recorded.iter().all(|call| match call {
                ForwardCall::Prefill {
                    input_ids,
                    compute_logits,
                    ..
                } if input_ids.len() == 1 => !*compute_logits,
                _ => true,
            }));
            // Exactly 1 decode step (2 rank calls) for the 2nd token — zero wasted
            // all-padding decode steps between chunks 1, 2, and 3.
            let decode_calls = recorded
                .iter()
                .filter(|call| matches!(call, ForwardCall::Decode { .. }))
                .count();
            assert_eq!(decode_calls, 2);
        }

        // Turn 2 with the exact same 5000-token prompt routes to the warm rank
        // and finishes in 1 single step of 8 uncached suffix tokens (4992 cached).
        calls.lock().expect("calls").clear();
        let (_ctrl2, rx2) = harness.submit(request(prompt, 1));
        let (tokens2, term2) = harness.collect(rx2);
        assert_eq!(tokens2, vec![1]);
        assert!(matches!(term2, Terminal::Finished { .. }));

        let recorded = calls.lock().expect("calls");
        let turn2_prefills: Vec<(usize, usize, bool)> = recorded
            .iter()
            .filter_map(|call| match call {
                ForwardCall::Prefill {
                    input_ids,
                    cached_tokens,
                    compute_logits,
                    ..
                } if input_ids.len() > 1 => {
                    Some((input_ids.len(), *cached_tokens, *compute_logits))
                }
                _ => None,
            })
            .collect();
        assert_eq!(turn2_prefills, vec![(8, 4992, true)]);
        drop(recorded);
        harness.shutdown();
    }

    #[test]
    fn chunked_prefill_interleaves_active_decode_between_chunks() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let gate = Arc::new(DecodeGate::default());
        let executors: Vec<Box<dyn ForwardExecutor + Send>> = vec![
            Box::new(TestExecutor::new(0, Arc::clone(&calls)).with_gate(Arc::clone(&gate))),
            Box::new(TestExecutor::new(1, Arc::clone(&calls)).with_gate(Arc::clone(&gate))),
        ];
        let pools = vec![
            BlockPool::new(16, 600).expect("pool 0"),
            BlockPool::new(16, 600).expect("pool 1"),
        ];
        let coordinator = DpCoordinator::new(
            executors,
            Vec::new(),
            43,
            pools,
            DpLoadBalancer::new(2),
            KIMI_MAX_REQUEST_TOKENS,
        );
        let mut harness = Harness::spawn(coordinator);

        // Start an active decoding request (max_tokens = 6) and hold it on step 1.
        let (_d_ctrl, d_rx) = harness.submit(request(vec![10, 11], 6));
        wait_until(|| decode_call_count(&calls) >= 2);
        calls.lock().expect("calls").clear();

        // Submit a 4500-token prompt (3 chunks: 2048, 2048, 404) while decode is active.
        let (_p_ctrl, p_rx) = harness.submit(request((100..4600).collect(), 1));
        gate.release();

        let (d_tokens, _) = harness.collect(d_rx);
        let (p_tokens, _) = harness.collect(p_rx);
        assert_eq!(d_tokens.len(), 6);
        assert_eq!(p_tokens, vec![1]);

        // Verify decode steps ran between chunk 1->2 and chunk 2->3.
        let recorded = calls.lock().expect("calls");
        let events: Vec<&str> = recorded
            .iter()
            .filter_map(|call| match call {
                ForwardCall::Prefill {
                    input_ids,
                    compute_logits,
                    ..
                } if input_ids.len() > 1 => Some(if *compute_logits {
                    "prefill_final"
                } else {
                    "prefill_chunk"
                }),
                ForwardCall::Decode { token_ids, .. } if token_ids == &vec![2] => Some("decode"),
                _ => None,
            })
            .collect();
        let first_chunk = events
            .iter()
            .position(|&e| e == "prefill_chunk")
            .expect("chunk 1");
        let final_chunk = events
            .iter()
            .position(|&e| e == "prefill_final")
            .expect("final chunk");
        let decodes_between = events[first_chunk..final_chunk]
            .iter()
            .filter(|&&e| e == "decode")
            .count();
        assert!(
            decodes_between >= 2,
            "active decode must interleave between prefill chunks, got events: {events:?}"
        );
        drop(recorded);
        harness.shutdown();
    }

    #[test]
    fn chunked_prefill_mid_flight_abort_retires_and_releases_kv_blocks() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let prefill_gate = Arc::new(DecodeGate::default());
        let executors: Vec<Box<dyn ForwardExecutor + Send>> = vec![
            Box::new(
                TestExecutor::new(0, Arc::clone(&calls))
                    .with_prefill_gate(Arc::clone(&prefill_gate)),
            ),
            Box::new(
                TestExecutor::new(1, Arc::clone(&calls))
                    .with_prefill_gate(Arc::clone(&prefill_gate)),
            ),
        ];
        let pools = vec![
            BlockPool::new(16, 600).expect("pool 0"),
            BlockPool::new(16, 600).expect("pool 1"),
        ];
        let baseline: u64 = pools
            .iter()
            .map(|p| (p.total_blocks() - p.available_blocks()) as u64)
            .sum();
        let coordinator = DpCoordinator::new(
            executors,
            Vec::new(),
            47,
            pools,
            DpLoadBalancer::new(2),
            KIMI_MAX_REQUEST_TOKENS,
        );
        let harness = Harness::spawn(coordinator);

        // Submit a 5000-token prompt; it blocks inside chunk 1 on `prefill_gate`.
        let (ctrl, _rx) = harness.submit(request((1000..6000).collect(), 4));
        wait_until(|| {
            calls
                .lock()
                .expect("calls")
                .iter()
                .filter(|c| matches!(c, ForwardCall::Prefill { .. }))
                .count()
                >= 2
        });

        // Abort while chunk 1 is in flight, then release chunk 1.
        ctrl.abort();
        prefill_gate.release();

        wait_until(|| {
            let m = harness.live.handle.metrics();
            m.num_running_reqs == 0 && m.kv_used_blocks == baseline
        });

        // Only chunk 1 (2 rank calls) ever ran; chunk 2 and chunk 3 must never run.
        let prefill_calls = calls
            .lock()
            .expect("calls")
            .iter()
            .filter(|c| matches!(c, ForwardCall::Prefill { .. }))
            .count();
        assert_eq!(
            prefill_calls, 2,
            "aborted chunked prefill must not run chunk 2"
        );
        harness.shutdown();
    }

    #[test]
    fn chunked_prefill_packs_tail_chunk_with_next_long_prompt_within_fleet_cap() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let gate = Arc::new(DecodeGate::default());
        let executors: Vec<Box<dyn ForwardExecutor + Send>> = vec![
            Box::new(TestExecutor::new(0, Arc::clone(&calls)).with_gate(Arc::clone(&gate))),
            Box::new(TestExecutor::new(1, Arc::clone(&calls)).with_gate(Arc::clone(&gate))),
        ];
        let pools = vec![
            BlockPool::new(16, 600).expect("pool 0"),
            BlockPool::new(16, 600).expect("pool 1"),
        ];
        let coordinator = DpCoordinator::new(
            executors,
            Vec::new(),
            53,
            pools,
            DpLoadBalancer::new(2),
            KIMI_MAX_REQUEST_TOKENS,
        );
        let mut harness = Harness::spawn(coordinator);

        // Hold decode so both prompts land in `pending` before the first prefill step.
        let (_w_ctrl, w_rx) = harness.submit(request(vec![1, 2], 2));
        wait_until(|| decode_call_count(&calls) >= 2);
        calls.lock().expect("calls").clear();

        // A = 1200 tokens (fits whole), B = 4500 tokens (must chunk: > 2048).
        // Step 1 packs A (1200, final) + B chunk 1 (848, block-aligned non-final) = 2048 <= 2055.
        let (_a_ctrl, a_rx) = harness.submit(request((0..1200).collect(), 1));
        let (_b_ctrl, b_rx) = harness.submit(request((10_000..14_500).collect(), 1));
        gate.release();

        let _ = harness.collect(w_rx);
        let _ = harness.collect(a_rx);
        let _ = harness.collect(b_rx);

        let recorded = calls.lock().expect("calls");
        let prefills: Vec<(usize, usize, usize, bool)> = recorded
            .iter()
            .filter_map(|call| match call {
                ForwardCall::Prefill {
                    input_ids,
                    cached_tokens,
                    ep_recv_tokens,
                    compute_logits,
                    ..
                } => {
                    assert!(
                        input_ids.len() <= DEEPEP_MAX_DISPATCH_TOKENS,
                        "per-rank chunk {} exceeded {}",
                        input_ids.len(),
                        DEEPEP_MAX_DISPATCH_TOKENS
                    );
                    assert!(
                        *ep_recv_tokens <= DEEPEP_PREFILL_MAX_RECV_TOKENS,
                        "fleet tokens {} exceeded {}",
                        ep_recv_tokens,
                        DEEPEP_PREFILL_MAX_RECV_TOKENS
                    );
                    Some((
                        input_ids.len(),
                        *cached_tokens,
                        *ep_recv_tokens,
                        *compute_logits,
                    ))
                }
                ForwardCall::Decode { .. } => None,
            })
            .collect();
        // Step 1: 1200 (final) + 848 (chunk 1, aligned to 16) = 2048
        // Step 2: 2048 (chunk 2) + 1 dummy = 2049
        // Step 3: 1604 (final chunk 3, cached=2896) + 1 dummy = 1605
        assert_eq!(
            prefills.len(),
            6,
            "expected 3 collective steps (6 rank calls), got {prefills:?}"
        );
        assert!(prefills.contains(&(1200, 0, 2048, true)));
        assert!(prefills.contains(&(848, 0, 2048, false)));
        assert!(prefills.contains(&(2048, 848, 2049, false)));
        assert!(prefills.contains(&(1604, 2896, 1605, true)));
        drop(recorded);
        harness.shutdown();
    }

    #[test]
    fn chunked_prefill_continuation_is_not_starved_by_single_token_admissions() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let prefill_gate = Arc::new(DecodeGate::default());
        let decode_gate = Arc::new(DecodeGate::default());
        let executors: Vec<Box<dyn ForwardExecutor + Send>> = vec![
            Box::new(
                TestExecutor::new(0, Arc::clone(&calls))
                    .with_prefill_gate(Arc::clone(&prefill_gate))
                    .with_gate(Arc::clone(&decode_gate)),
            ),
            Box::new(
                TestExecutor::new(1, Arc::clone(&calls))
                    .with_prefill_gate(Arc::clone(&prefill_gate))
                    .with_gate(Arc::clone(&decode_gate)),
            ),
        ];
        let pools = vec![
            BlockPool::new(16, 600).expect("pool 0"),
            BlockPool::new(16, 600).expect("pool 1"),
        ];
        let coordinator = DpCoordinator::new(
            executors,
            Vec::new(),
            59,
            pools,
            DpLoadBalancer::new(2),
            KIMI_MAX_REQUEST_TOKENS,
        );
        let mut harness = Harness::spawn(coordinator);

        // Long 5000-token prompt (3 chunks: 2048, 2048, 904) parks in chunk 1.
        let (_long_ctrl, long_rx) = harness.submit(request((1000..6000).collect(), 1));
        wait_until(|| {
            calls
                .lock()
                .expect("calls")
                .iter()
                .filter(|c| matches!(c, ForwardCall::Prefill { .. }))
                .count()
                >= 2
        });

        // Queue a 1-token prompt (max_tokens = 1) while chunk 1 is parked, then
        // let chunk 1 finish so the next step runs a fused decode admission.
        let (_one1_ctrl, one1_rx) = harness.submit(request(vec![7], 1));
        prefill_gate.release();

        wait_until(|| decode_call_count(&calls) >= 2);

        // Queue a second 1-token prompt (max_tokens = 1) while the first fused
        // decode admission is parked. Advancing in-flight prefill continuations
        // after fused decode admissions ensures chunk 2 runs before the second
        // 1-token prompt instead of being starved indefinitely.
        let (_one2_ctrl, one2_rx) = harness.submit(request(vec![8], 1));
        decode_gate.release();

        let (one1_tokens, one1_term) = harness.collect(one1_rx);
        let (one2_tokens, one2_term) = harness.collect(one2_rx);
        let (long_tokens, long_term) = harness.collect(long_rx);
        assert_eq!(one1_tokens, vec![2]);
        assert!(matches!(one1_term, Terminal::Finished { .. }));
        assert_eq!(one2_tokens, vec![2]);
        assert!(matches!(one2_term, Terminal::Finished { .. }));
        assert_eq!(long_tokens, vec![1]);
        assert!(matches!(long_term, Terminal::Finished { .. }));

        let recorded = calls.lock().expect("calls");
        let events: Vec<&str> = recorded
            .iter()
            .filter_map(|call| match call {
                ForwardCall::Prefill {
                    input_ids,
                    cached_tokens,
                    compute_logits,
                    ..
                } if input_ids.len() > 1 => Some(match (*cached_tokens, *compute_logits) {
                    (0, false) => "prefill_chunk_1",
                    (2048, false) => "prefill_chunk_2",
                    (4096, true) => "prefill_final",
                    _ => "prefill_other",
                }),
                ForwardCall::Decode { token_ids, .. } if token_ids.as_slice() == [7] => {
                    Some("decode_1")
                }
                ForwardCall::Decode { token_ids, .. } if token_ids.as_slice() == [8] => {
                    Some("decode_2")
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            events,
            vec![
                "prefill_chunk_1",
                "decode_1",
                "prefill_chunk_2",
                "decode_2",
                "prefill_final",
            ],
            "in-flight prefill continuations must advance after fused 1-token decode admissions"
        );
        drop(recorded);
        harness.shutdown();
    }
}
