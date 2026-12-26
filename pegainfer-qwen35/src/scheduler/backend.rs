//! Qwen3.5 scheduler backend abstraction (single-GPU dual-cohort + TP single-cohort).

use pegainfer_frontend::engine::PrefixCacheCounters;
use pegainfer_kv_store::SaveClass;
use pegainfer_kv_store::SaveCursor;

use super::*;
use crate::logprobs::LogprobSnapshot;
use crate::offload::RankOffload;
use crate::offload::RestoredOffloadState;
use crate::prefill::PREFILL_CHUNK_LEN;
use crate::prefill::PrefillWorkspace;
use crate::tp_executor::TpBeginRequestError;

/// CUDA Graph state and free-slot pool for a single decode cohort.
struct CohortGraphState {
    graph_state: BatchDecodeGraphState,
    /// Free-slot stack (lowest slot index on top), popped on admission and returned on retirement/cancellation.
    free_slots: Vec<usize>,
}

impl CohortGraphState {
    fn new(graph_state: BatchDecodeGraphState) -> Self {
        let capacity = graph_state.slot_states.len();
        let free_slots = (0..capacity).rev().collect();
        Self {
            graph_state,
            free_slots,
        }
    }
}

pub(crate) struct SingleGpuBackend {
    // Drop `offload` BEFORE `model` (`KvBuffer`) so in-flight H2D/D2H DMAs
    // drain before GPU arenas are freed.
    pub(super) offload: Option<RankOffload>,
    offload_resolvers_drained: bool,
    pub(super) model: Qwen35Model,
    pub(super) kv_cache: Qwen35PrefixCache,
    recurrent_store: RecurrentStateStore,
    /// 1 or 2 64-row cohorts (A/B); `c <= decode_width` uses cohort A only.
    cohorts: Vec<CohortGraphState>,
    prefill_workspace: PrefillWorkspace,
    decode_width: usize,
    max_resident: usize,
    prefill_stream: Option<Arc<CudaStream>>,
}

impl Drop for SingleGpuBackend {
    fn drop(&mut self) {
        if let Some(offload) = self.offload.take() {
            let dma_drained = offload.shutdown_blocking();
            if self.offload_resolvers_drained && dma_drained {
                drop(offload);
            } else {
                log::error!(
                    "Qwen3.5 rank {} teardown: an unsettled offload resolver or detached \
                     DMA may still target this rank's registered GPU arenas; retaining \
                     KvBuffer and GdnStagingArena for the remainder of the process lifetime \
                     instead of freeing them under the copy",
                    offload.rank(),
                );
                std::mem::forget(self.model.kv_buffer().clone());
                std::mem::forget(offload);
            }
        }
    }
}

// One instance per scheduler; the size asymmetry costs nothing here.
#[allow(clippy::large_enum_variant)]
pub(super) enum SchedulerBackend {
    Single(SingleGpuBackend),
    Tp(TpSchedulerBackend),
}

impl Drop for SchedulerBackend {
    fn drop(&mut self) {
        self.log_prefix_cache_stats();
    }
}

pub(super) struct AsyncPrefillOutput {
    logits: Option<HiddenStates>,
    done: CudaEvent,
    stream: Arc<CudaStream>,
    completed: bool,
}

impl AsyncPrefillOutput {
    pub(super) fn is_ready(&mut self) -> bool {
        match unsafe { sys::cuEventQuery(self.done.cu_event()) } {
            sys::CUresult::CUDA_SUCCESS => {
                self.completed = true;
                true
            }
            sys::CUresult::CUDA_ERROR_NOT_READY => false,
            err => fatal_cuda_lifecycle(&format!(
                "query Qwen3.5 async prefill event failed: {err:?}"
            )),
        }
    }

    pub(super) fn into_logits(mut self) -> HiddenStates {
        if !self.completed {
            if let Err(err) = self.done.synchronize() {
                fatal_cuda_lifecycle(&format!("wait for Qwen3.5 async prefill failed: {err}"));
            }
            self.completed = true;
        }
        self.logits
            .take()
            .expect("async prefill logits must be consumed exactly once")
    }
}

impl Drop for AsyncPrefillOutput {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        if let Err(err) = self.stream.synchronize() {
            fatal_cuda_lifecycle(&format!(
                "drain Qwen3.5 async prefill during cleanup failed: {err}"
            ));
        }
    }
}

pub(super) fn fatal_cuda_lifecycle(message: &str) -> ! {
    log::error!("FATAL: {message}; aborting before CUDA-referenced state is released");
    std::process::abort();
}

/// Pair each sampled token with its host logprob row, where one was requested.
fn attached_logprobs(
    cpu_logits: Vec<Option<LogprobSnapshot>>,
    tokens: &[u32],
) -> Vec<Option<TokenLogprob>> {
    cpu_logits
        .into_iter()
        .zip(tokens)
        .map(|(row, &token)| {
            row.and_then(|(row, top_k)| {
                pegainfer_sample::token_logprob_from_row(&row, token, top_k)
            })
        })
        .collect()
}

pub(super) struct TpSchedulerBackend {
    pub(super) executor: Qwen35TpExecutor,
    next_request_id: u64,
    /// Slot move derived by the in-flight `take_active_request`; consumed by
    /// the paired `drop_active_state` so the workers apply the same move.
    pub(super) pending_compaction: Option<TpSlotCompaction>,
}

pub(super) enum AdmissionError {
    /// Logical `BlockPool` entitlement floor refused the request concurrently
    /// (for example due to an in-flight off-thread load); defer and retry.
    Busy,
    Recoverable(anyhow::Error),
    Fatal(anyhow::Error),
}

impl From<TpBeginRequestError> for AdmissionError {
    fn from(error: TpBeginRequestError) -> Self {
        match error {
            TpBeginRequestError::Recoverable(error) => Self::Recoverable(error),
            TpBeginRequestError::Fatal(error) => Self::Fatal(error),
        }
    }
}

/// Borrows disjoint `&mut RecurrentState` handles for distinct `(CohortId, slot_idx)` targets across one or two cohorts.
fn borrow_cohort_slots<'a>(
    cohorts: &'a mut [CohortGraphState],
    slots: &[(CohortId, usize)],
) -> Result<Vec<&'a mut RecurrentState>> {
    let mut seen = HashSet::with_capacity(slots.len());
    let mut ptrs = Vec::with_capacity(slots.len());
    for &(cohort, slot_idx) in slots {
        anyhow::ensure!(
            seen.insert((cohort, slot_idx)),
            "duplicate Qwen3.5 prefill cohort slot ({cohort:?}, {slot_idx})"
        );
        let cohort_state = cohorts
            .get_mut(cohort.index())
            .ok_or_else(|| anyhow::anyhow!("Qwen3.5 cohort {cohort:?} is not initialized"))?;
        let slot_cap = cohort_state.graph_state.slot_states.len();
        let slot = cohort_state
            .graph_state
            .slot_states
            .get_mut(slot_idx)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Qwen3.5 cohort {cohort:?} slot {slot_idx} exceeds capacity {slot_cap}"
                )
            })?;
        ptrs.push(std::ptr::from_mut(slot));
    }
    // SAFETY: `seen.insert` guarantees every `(cohort, slot_idx)` is distinct, and `cohorts`
    // is exclusively borrowed for `'a`, so every pointer targets a non-overlapping `RecurrentState`.
    Ok(ptrs.into_iter().map(|p| unsafe { &mut *p }).collect())
}

impl SingleGpuBackend {
    fn schedule_prefill_views(
        &self,
        kvs: &mut [Box<RequestKv>],
        windows: &[Vec<u32>],
    ) -> Result<Vec<KvView>> {
        debug_assert_eq!(kvs.len(), windows.len());
        for (scheduled, (kv, window)) in kvs.iter_mut().zip(windows).enumerate() {
            if let Err(error) = self.kv_cache.schedule_prefill(kv, window.len()) {
                self.kv_cache
                    .revert_scheduled_requests(kvs.iter_mut().take(scheduled).map(Box::as_mut));
                return Err(error);
            }
        }
        Ok(kvs
            .iter()
            .zip(windows)
            .map(|(kv, window)| self.kv_cache.prefill_view(kv, window.len()))
            .collect())
    }

    fn schedule_decode_views(&self, active: &mut [ActiveRequest35]) -> Result<Vec<KvView>> {
        for (scheduled, request) in active.iter_mut().enumerate() {
            let ActiveBackendState::Single { kv, .. } = &mut request.backend_state else {
                panic!("single-GPU decode received TP active state")
            };
            if let Err(error) = self.kv_cache.schedule_decode(kv) {
                self.kv_cache.revert_scheduled_requests(
                    active
                        .iter_mut()
                        .take(scheduled)
                        .filter_map(active_request_kv),
                );
                return Err(error);
            }
        }
        Ok(active
            .iter()
            .map(|request| match &request.backend_state {
                ActiveBackendState::Single { kv, .. } => self.kv_cache.decode_view(kv),
                ActiveBackendState::Tp { .. } => {
                    panic!("single-GPU decode received TP active state")
                }
            })
            .collect())
    }

    pub(super) fn apply_prefill(
        &mut self,
        chunk: &mut ScheduledChunk,
        tokens: &[u32],
    ) -> Result<()> {
        let ScheduledChunkBackendState::Single {
            kvs,
            slots,
            save_cursors,
        } = &mut chunk.backend_state
        else {
            anyhow::bail!("single-GPU commit received TP chunk state")
        };
        for (i, ((kv, &(cohort, slot_idx)), save_cursor)) in kvs
            .iter_mut()
            .zip(slots.iter())
            .zip(save_cursors.iter_mut())
            .enumerate()
        {
            let is_final = chunk.ends[i] == chunk.reqs[i].request.prompt_tokens.len();
            let boundary = self
                .kv_cache
                .apply_prefill(kv, is_final.then_some(tokens[i]))?;
            let rec = &self.cohorts[cohort.index()].graph_state.slot_states[slot_idx];
            anyhow::ensure!(
                rec.seq_len == boundary,
                "Qwen3.5 prefill apply position mismatch at ({cohort:?}, slot {slot_idx}): kv={boundary}, recurrent={}",
                rec.seq_len
            );
            if let Some(plan) = self.kv_cache.plan_reserve_snapshot(kv, boundary)? {
                if let Some(spill) = plan.spill() {
                    if let Err(error) = self.recurrent_store.spill_to_host(
                        self.model.device_ctx(),
                        spill.gpu_slot,
                        spill.host_slot,
                    ) {
                        self.kv_cache.abort_reserve_snapshot(&plan);
                        return Err(error);
                    }
                }
                let reservation = plan.reservation();
                self.kv_cache.commit_reserve_snapshot(&plan);
                if let Err(error) = self.recurrent_store.save(
                    self.model.device_ctx(),
                    reservation.recurrent_slot(),
                    rec,
                ) {
                    self.kv_cache.abort_snapshot(&reservation);
                    return Err(error);
                }
                self.kv_cache.publish_snapshot(reservation);
            }
            if let Some(offload) = self.offload.as_ref()
                && let Some(boundary_key) = Qwen35PrefixCache::boundary_key(kv, boundary)?
            {
                let lora_name = chunk.reqs[i].request.lora_adapter.as_deref();
                if let Err(error) = offload.save_boundary(
                    self.model.device_ctx(),
                    kv,
                    save_cursor,
                    rec,
                    boundary_key,
                    lora_name,
                    SaveClass::Cacheable,
                ) {
                    warn!(
                        "Qwen3.5 best-effort offload save at boundary {boundary} failed: {error:#}"
                    );
                }
            }
        }
        Ok(())
    }

    pub(super) fn apply_decode(
        &self,
        active: &mut [ActiveRequest35],
        tokens: &[u32],
    ) -> Result<()> {
        anyhow::ensure!(active.len() == tokens.len(), "decode apply row mismatch");
        for (req, &token) in active.iter_mut().zip(tokens) {
            let ActiveBackendState::Single { kv, .. } = &mut req.backend_state else {
                anyhow::bail!("single-GPU decode apply received TP state")
            };
            self.kv_cache.apply_decode(kv, token)?;
        }
        Ok(())
    }

    pub(super) fn log_prefix_cache_stats(&self) {
        let cache = &self.kv_cache;
        let stats = cache.stats();
        info!(
            "prefix cache summary: joint_hits={}, hit_tokens={}, host_hits={}, kv_only_fallbacks={}, snapshot_misses={}, inserts={}, spills={}, evictions={}, host_evictions={}, occupancy={}/{} host={}/{}",
            stats.joint_hits,
            stats.joint_hit_tokens,
            stats.host_hits,
            stats.kv_only_fallbacks,
            stats.snapshot_misses,
            stats.inserts,
            stats.spills,
            stats.evictions,
            stats.host_evictions,
            cache.snapshot_occupancy(),
            cache.snapshot_slots(),
            cache.snapshot_host_occupancy(),
            cache.snapshot_host_slots(),
        );
    }

    pub(super) fn prefix_cache_counters(&self) -> Option<PrefixCacheCounters> {
        if self.kv_cache.enabled() || self.offload.is_some() {
            Some(self.kv_cache.stats().counters())
        } else {
            None
        }
    }

    pub(crate) fn new(
        model: Qwen35Model,
        max_prefill_tokens: usize,
        decode_overlap: Qwen35DecodeOverlap,
        host_slot_count: usize,
    ) -> Result<Self> {
        anyhow::ensure!(
            max_prefill_tokens > 0,
            "Qwen3.5 max_prefill_tokens must be > 0"
        );
        let cap = *model.capacity();
        anyhow::ensure!(
            cap.cohort_count >= 1 && cap.cohort_count <= 2,
            "Qwen3.5 single-GPU expects 1 or 2 cohorts, got {}",
            cap.cohort_count
        );
        let kv_cache = Qwen35PrefixCache::new_with_host(
            model.kv_buffer().clone(),
            model.kv_buffer().num_blocks(),
            model.prefix_snapshot_slots(),
            host_slot_count,
        )?;
        let recurrent_store = RecurrentStateStore::new_with_host(
            model.device_ctx(),
            model.config(),
            model.geometry,
            model.prefix_snapshot_slots(),
            host_slot_count,
        )?;
        debug_assert_eq!(recurrent_store.len(), kv_cache.snapshot_slots());

        let padding_block_id = kv_cache.pool().padding_block_id();
        let padding_state = model.create_padding_recurrent_state()?;
        let mut cohorts = Vec::with_capacity(cap.cohort_count);
        for i in 0..cap.cohort_count {
            let width = cap.cohort_widths[i];
            let graph_state = model.create_batch_decode_graph_state_for_cohort(
                width,
                padding_block_id,
                Arc::clone(&padding_state),
            )?;
            cohorts.push(CohortGraphState::new(graph_state));
        }
        let prefill_workspace =
            model.create_prefill_workspace(max_prefill_tokens.min(PREFILL_CHUNK_LEN))?;

        let prefill_stream = match decode_overlap {
            Qwen35DecodeOverlap::Off => None,
            Qwen35DecodeOverlap::SharedSm => Some(
                model
                    .device_ctx()
                    .ctx
                    .new_stream()
                    .map_err(|err| anyhow::anyhow!("create Qwen3.5 prefill stream: {err}"))?,
            ),
        };
        Ok(Self {
            offload: None,
            offload_resolvers_drained: true,
            model,
            kv_cache,
            recurrent_store,
            cohorts,
            prefill_workspace,
            decode_width: cap.decode_width,
            max_resident: cap.max_resident,
            prefill_stream,
        })
    }

    pub(crate) fn attach_offload(&mut self, offload: RankOffload) {
        self.offload = Some(offload);
    }

    pub(crate) fn build_offload_rank_init(
        &self,
        rank: usize,
        staging_slots: usize,
        checkpoint_id: &str,
    ) -> Result<crate::offload::OffloadRankInit> {
        let ctx = self.model.device_ctx();
        let gdn_arena = crate::offload::GdnStagingArena::new(
            ctx,
            self.model.config(),
            self.model.geometry,
            staging_slots,
        )?;
        let gdn_arena_spec = gdn_arena.arena_spec(&ctx.stream);
        let kv_arena = crate::offload::kv_buffer_arena_spec(self.model.kv_buffer(), &ctx.stream);
        let kv_namespace = crate::offload::kv_namespace(
            self.model.config(),
            self.model.geometry,
            self.page_size(),
            checkpoint_id,
        );
        let gdn_namespace = crate::offload::gdn_namespace(
            self.model.config(),
            self.model.geometry,
            gdn_arena.layout(),
            checkpoint_id,
        );
        Ok(crate::offload::OffloadRankInit {
            rank,
            device_ordinal: ctx.device_ordinal,
            pool: self.kv_cache.pool_arc(),
            kv_arena,
            gdn_arena,
            gdn_arena_spec,
            kv_namespace,
            gdn_namespace,
        })
    }

    pub(super) fn offload(&self) -> Option<&RankOffload> {
        self.offload.as_ref()
    }

    pub(super) fn mark_offload_resolvers_incomplete(&mut self) {
        self.offload_resolvers_drained = false;
    }

    pub(super) fn retire_kv(&self, kv: RequestKv, save_cursor: SaveCursor) {
        if let Some(offload) = self.offload.as_ref() {
            offload.retire_kv(
                self.model.device_ctx(),
                kv,
                save_cursor,
                SaveClass::Cacheable,
            );
        }
    }

    pub(super) fn model(&self) -> &Qwen35Model {
        &self.model
    }

    pub(super) fn decode_width(&self) -> usize {
        self.decode_width
    }

    pub(super) fn max_resident(&self) -> usize {
        self.max_resident
    }

    pub(super) fn cohort_count(&self) -> usize {
        self.cohorts.len()
    }

    fn cohort_free_counts(&self) -> [usize; 2] {
        [
            self.cohorts.first().map_or(0, |c| c.free_slots.len()),
            self.cohorts.get(1).map_or(0, |c| c.free_slots.len()),
        ]
    }

    fn alloc_slot(&mut self) -> Option<(CohortId, usize)> {
        let cohort = assign_cohort(self.cohort_free_counts())?;
        let slot_idx = self.cohorts[cohort.index()].free_slots.pop()?;
        Some((cohort, slot_idx))
    }

    pub(super) fn release_slot(&mut self, cohort: CohortId, slot_idx: usize) {
        let cohort_state = &mut self.cohorts[cohort.index()];
        assert!(
            slot_idx < cohort_state.graph_state.slot_states.len(),
            "releasing out-of-range slot {slot_idx} in cohort {cohort:?}"
        );
        assert!(
            !cohort_state.free_slots.contains(&slot_idx),
            "double release of slot {slot_idx} in cohort {cohort:?}"
        );
        cohort_state.free_slots.push(slot_idx);
    }

    pub(super) fn release_chunk_slots(&mut self, chunk: &ScheduledChunk) {
        if let ScheduledChunkBackendState::Single { slots, .. } = &chunk.backend_state {
            for &(cohort, slot_idx) in slots {
                self.release_slot(cohort, slot_idx);
            }
        }
    }

    pub(super) fn release_active_slots(&mut self, active: &[ActiveRequest35]) {
        for req in active {
            if let ActiveBackendState::Single {
                cohort,
                graph_slot_idx,
                ..
            } = req.backend_state
            {
                self.release_slot(cohort, graph_slot_idx);
            }
        }
    }

    /// Moves every cohort-B decode request into a free cohort-A slot once both
    /// cohorts' survivors fit one decode width and A owns enough free slots, and
    /// retires cohort B's pool.
    ///
    /// Two survivors, one per cohort, alternate: the turn cursor runs one row on
    /// each step, so the interval between decoded tokens doubles for both. The
    /// packed pair runs both rows in one step. KV pages stay owned by the
    /// request across the move; only the recurrent/conv slots migrate. Unfinished
    /// prefills hold their A slot, so the move waits until they release it.
    pub(super) fn repack_survivors_into_cohort_a(
        &mut self,
        active_cohorts: &mut [Vec<ActiveRequest35>; 2],
    ) -> Result<()> {
        let active_counts = [active_cohorts[0].len(), active_cohorts[1].len()];
        if self.cohorts.len() < 2
            || !survivors_fit_one_cohort(
                active_counts,
                self.cohort_free_counts(),
                self.decode_width,
            )
        {
            return Ok(());
        }
        let ctx = self.model.device_ctx();
        let (first, rest) = self.cohorts.split_at_mut(1);
        let cohort_a = &mut first[0];
        let cohort_b = &mut rest[0];
        while let Some(req) = active_cohorts[CohortId::B.index()].pop() {
            let ActiveBackendState::Single {
                kv,
                cohort,
                graph_slot_idx,
                save_cursor,
            } = req.backend_state
            else {
                anyhow::bail!("a cohort B decode request must own a single-GPU state slot");
            };
            anyhow::ensure!(
                cohort == CohortId::B,
                "cohort B decode list holds a request from {cohort:?}"
            );
            let slot_idx = cohort_a.free_slots.pop().ok_or_else(|| {
                anyhow::anyhow!(
                    "cohort A has no free slot to repack cohort B slot {graph_slot_idx}"
                )
            })?;
            cohort_a.graph_state.slot_states[slot_idx]
                .copy_from(ctx, &cohort_b.graph_state.slot_states[graph_slot_idx])
                .map_err(|error| {
                    anyhow::anyhow!(
                        "repack cohort B slot {graph_slot_idx} into cohort A slot {slot_idx}: {error}"
                    )
                })?;
            cohort_b.free_slots.push(graph_slot_idx);
            active_cohorts[CohortId::A.index()].push(ActiveRequest35 {
                backend_state: ActiveBackendState::Single {
                    kv,
                    cohort: CohortId::A,
                    graph_slot_idx: slot_idx,
                    save_cursor,
                },
                ..req
            });
        }
        Ok(())
    }

    pub(super) fn debug_assert_slot_conservation(
        &self,
        active_cohorts: &[Vec<ActiveRequest35>; 2],
        prefilling: &[PrefillingRequest35],
        inflight_prefill: Option<&InflightPrefill>,
    ) {
        if !cfg!(debug_assertions) {
            return;
        }
        let free_total: usize = self.cohorts.iter().map(|c| c.free_slots.len()).sum();
        let active_total = active_cohorts[0].len() + active_cohorts[1].len();
        let inflight_total = inflight_prefill.map_or(0, |p| p.chunk.reqs.len());
        debug_assert_eq!(
            free_total + active_total + prefilling.len() + inflight_total,
            self.max_resident,
            "Qwen3.5 slot conservation violated: free={free_total} + active={active_total} + prefilling={} + inflight={inflight_total} != max_resident={}",
            prefilling.len(),
            self.max_resident
        );
    }

    pub(super) fn page_size(&self) -> usize {
        self.kv_cache.pool().block_size()
    }

    pub(super) fn available_pages(&self) -> usize {
        // `KvBlockGuard` pins already remove in-flight save pages from
        // `BlockPool::available_blocks()`, so do not subtract `pinned_blocks`
        // a second time.
        self.kv_cache.pool().available_blocks()
    }

    pub(super) fn active_joint_prefix_pages(&self, req: &Request) -> usize {
        self.kv_cache.active_joint_prefix_pages(
            &req.prompt_tokens,
            req.lora_adapter.as_deref(),
            req.history_tokens,
        )
    }

    pub(super) fn capacity_pages_for_requests(&self) -> usize {
        self.kv_cache.pool().max_request_blocks()
    }

    /// Served context ceiling: the checkpoint's `max_position_embeddings` or
    /// the smaller `--max-model-len` the launch resolved against it.
    pub(super) fn max_position_embeddings(&self) -> usize {
        self.model.capacity().max_model_len
    }

    pub(super) fn alloc_prefill_state(
        &mut self,
        req: &Request,
        restored_offload: Option<RestoredOffloadState>,
    ) -> Result<(PrefillBackendState, usize), AdmissionError> {
        let (cohort, slot_idx) = self.alloc_slot().ok_or_else(|| {
            AdmissionError::Recoverable(anyhow::anyhow!(
                "Qwen3.5 single-GPU state pool exhausted (max_resident={})",
                self.max_resident
            ))
        })?;
        if let Err(error) = self.cohorts[cohort.index()]
            .graph_state
            .reset_slot(self.model.device_ctx(), slot_idx)
        {
            self.release_slot(cohort, slot_idx);
            return Err(AdmissionError::Recoverable(error));
        }

        let local_pages = self.active_joint_prefix_pages(req);
        let local_tokens = local_pages * self.page_size();
        if let Some(restored) = restored_offload
            && restored.boundary_tokens > local_tokens
            && let Some(offload) = self.offload.as_ref()
        {
            let RestoredOffloadState {
                kv_prefix,
                gdn_slot,
                boundary_tokens,
            } = restored;
            let attached = match self.kv_cache.attach_restored_prefix(
                &req.prompt_tokens,
                req.max_tokens,
                req.lora_adapter.as_deref(),
                boundary_tokens,
            ) {
                Ok(attached) => attached,
                Err(error) => {
                    drop(kv_prefix);
                    drop(gdn_slot);
                    self.release_slot(cohort, slot_idx);
                    return Err(AdmissionError::Recoverable(error));
                }
            };
            // Release the anti-eviction hold now that `RequestKv` (if attached)
            // owns those blocks.
            drop(kv_prefix);
            if let Some(mut kv) = attached {
                if let Err(denied) = self.kv_cache.try_admit(&mut kv) {
                    let _ = self.kv_cache.release_request(&mut kv);
                    drop(gdn_slot);
                    self.release_slot(cohort, slot_idx);
                    return Err(match denied {
                        pegainfer_kv_store::Denied::Busy => AdmissionError::Busy,
                        pegainfer_kv_store::Denied::ExceedsPool { need, capacity } => {
                            AdmissionError::Recoverable(anyhow::anyhow!(
                                "request lifetime ({need} blocks) exceeds KV pool capacity ({capacity} blocks)"
                            ))
                        }
                    });
                }
                let rec = &mut self.cohorts[cohort.index()].graph_state.slot_states[slot_idx];
                if let Err(error) = offload.restore_gdn_into(
                    self.model.device_ctx(),
                    gdn_slot,
                    rec,
                    boundary_tokens,
                ) {
                    let _ = self.kv_cache.release_request(&mut kv);
                    self.release_slot(cohort, slot_idx);
                    return Err(AdmissionError::Recoverable(error));
                }
                self.kv_cache
                    .record_external_hit(req.prompt_tokens.len(), boundary_tokens);
                return Ok((
                    PrefillBackendState::Single {
                        kv: Box::new(kv),
                        cohort,
                        slot_idx,
                        save_cursor: SaveCursor::default(),
                    },
                    boundary_tokens,
                ));
            }
            // Fall through to local/cold admission if the prefix could not attach.
            drop(gdn_slot);
        }
        let (mut kv, restore) = match self.kv_cache.begin_request_admitted(
            &req.prompt_tokens,
            req.max_tokens,
            req.lora_adapter.as_deref(),
            req.history_tokens,
            true,
        ) {
            Ok(Ok(admitted)) => admitted,
            Ok(Err(denied)) => {
                self.release_slot(cohort, slot_idx);
                return Err(match denied {
                    pegainfer_kv_store::Denied::Busy => AdmissionError::Busy,
                    pegainfer_kv_store::Denied::ExceedsPool { need, capacity } => {
                        AdmissionError::Recoverable(anyhow::anyhow!(
                            "request lifetime ({need} blocks) exceeds KV pool capacity ({capacity} blocks)"
                        ))
                    }
                });
            }
            Err(error) => {
                self.release_slot(cohort, slot_idx);
                return Err(AdmissionError::Recoverable(error));
            }
        };
        if self.offload.is_some() {
            self.kv_cache.record_external_miss(req.prompt_tokens.len());
        }
        let cached_tokens = if let Some(restore) = restore {
            let ctx = self.model.device_ctx();
            let rec = &mut self.cohorts[cohort.index()].graph_state.slot_states[slot_idx];
            let restored = if restore.tier() == crate::prefix_cache::SnapshotTier::Host {
                match self
                    .recurrent_store
                    .restore_from_host(ctx, restore.recurrent_slot(), rec)
                {
                    Ok(()) => {
                        rec.seq_len = restore.boundary();
                        Ok(())
                    }
                    Err(error) => Err(error),
                }
            } else {
                self.recurrent_store
                    .restore(ctx, restore.recurrent_slot(), rec)
            };
            if let Err(error) = restored {
                let _ = self.kv_cache.release_request(&mut kv);
                self.release_slot(cohort, slot_idx);
                return Err(AdmissionError::Recoverable(error));
            }
            let seq_len = rec.seq_len;
            match self.kv_cache.finish_restore(&kv, restore, &[seq_len]) {
                Ok(tokens) => tokens,
                Err(error) => {
                    let _ = self.kv_cache.release_request(&mut kv);
                    self.release_slot(cohort, slot_idx);
                    return Err(AdmissionError::Recoverable(error));
                }
            }
        } else {
            0
        };
        Ok((
            PrefillBackendState::Single {
                kv: Box::new(kv),
                cohort,
                slot_idx,
                save_cursor: SaveCursor::default(),
            },
            cached_tokens,
        ))
    }

    pub(super) fn batch_prefill_logits(
        &mut self,
        chunk: &mut ScheduledChunk,
    ) -> Result<HiddenStates> {
        let window_refs: Vec<&[u32]> = chunk.windows.iter().map(Vec::as_slice).collect();
        let ScheduledChunkBackendState::Single { kvs, slots, .. } = &mut chunk.backend_state else {
            anyhow::bail!("single-GPU prefill received TP chunk state");
        };
        let views = self.schedule_prefill_views(kvs, &chunk.windows)?;
        let mut rec_refs = match borrow_cohort_slots(&mut self.cohorts, slots) {
            Ok(refs) => refs,
            Err(error) => {
                self.kv_cache
                    .revert_scheduled_requests(kvs.iter_mut().map(Box::as_mut));
                return Err(error);
            }
        };
        let result = self.model.batch_prefill_logits(
            &window_refs,
            &views,
            &mut rec_refs,
            self.kv_cache.buffer(),
            &mut self.prefill_workspace,
        );
        if result.is_err() {
            self.kv_cache
                .revert_scheduled_requests(kvs.iter_mut().map(Box::as_mut));
        }
        result
    }

    pub(super) fn overlap_enabled(&self) -> bool {
        self.prefill_stream.is_some()
    }

    pub(super) fn launch_async_prefill(
        &mut self,
        chunk: &mut ScheduledChunk,
    ) -> Result<AsyncPrefillOutput> {
        let prefill_stream = self
            .prefill_stream
            .clone()
            .ok_or_else(|| anyhow::anyhow!("Qwen3.5 decode overlap is disabled"))?;

        // Slot reset and KV setup are enqueued on the model stream; order the prefill stream after them.
        prefill_stream
            .join(&self.model.device_ctx().stream)
            .map_err(|err| anyhow::anyhow!("join Qwen3.5 prefill stream: {err}"))?;

        let window_refs: Vec<&[u32]> = chunk.windows.iter().map(Vec::as_slice).collect();
        let ScheduledChunkBackendState::Single { kvs, slots, .. } = &mut chunk.backend_state else {
            anyhow::bail!("single-GPU async prefill received TP chunk state");
        };
        let views = self.schedule_prefill_views(kvs, &chunk.windows)?;
        let mut rec_refs = match borrow_cohort_slots(&mut self.cohorts, slots) {
            Ok(refs) => refs,
            Err(error) => {
                self.kv_cache
                    .revert_scheduled_requests(kvs.iter_mut().map(Box::as_mut));
                return Err(error);
            }
        };
        let logits = match self.model.batch_prefill_logits_on_stream(
            Arc::clone(&prefill_stream),
            &window_refs,
            &views,
            self.kv_cache.buffer(),
            &mut rec_refs,
            &mut self.prefill_workspace,
        ) {
            Ok(logits) => logits,
            Err(err) => {
                if let Err(sync_err) = prefill_stream.synchronize() {
                    fatal_cuda_lifecycle(&format!(
                        "Qwen3.5 async prefill failed ({err}); stream drain failed: {sync_err}"
                    ));
                }
                self.kv_cache
                    .revert_scheduled_requests(kvs.iter_mut().map(Box::as_mut));
                return Err(err);
            }
        };
        let done = match prefill_stream.record_event(None) {
            Ok(done) => done,
            Err(err) => {
                if let Err(sync_err) = prefill_stream.synchronize() {
                    fatal_cuda_lifecycle(&format!(
                        "record Qwen3.5 async prefill event failed ({err}); stream drain failed: {sync_err}"
                    ));
                }
                self.kv_cache
                    .revert_scheduled_requests(kvs.iter_mut().map(Box::as_mut));
                return Err(anyhow::anyhow!("record Qwen3.5 async prefill event: {err}"));
            }
        };
        Ok(AsyncPrefillOutput {
            logits: Some(logits),
            done,
            stream: prefill_stream,
            completed: false,
        })
    }

    pub(super) fn unified_step(
        &mut self,
        chunk: &mut ScheduledChunk,
        decode_cohort: CohortId,
        active: &mut [ActiveRequest35],
    ) -> Result<crate::unified_forward::UnifiedStepOutput> {
        let prefill_logits = self.batch_prefill_logits(chunk)?;
        let decoded = if active.is_empty() {
            false
        } else {
            if let Err(error) = self.decode_graph(decode_cohort, active) {
                if let ScheduledChunkBackendState::Single { kvs, .. } = &mut chunk.backend_state {
                    self.kv_cache
                        .revert_scheduled_requests(kvs.iter_mut().map(Box::as_mut));
                }
                return Err(error);
            }
            true
        };
        Ok(crate::unified_forward::UnifiedStepOutput {
            prefill_logits: Some(prefill_logits),
            decoded,
        })
    }

    pub(super) fn decode_graph(
        &mut self,
        cohort: CohortId,
        active: &mut [ActiveRequest35],
    ) -> Result<()> {
        let token_ids: Vec<u32> = active.iter().map(|r| r.last_token).collect();
        let mut slot_indices = Vec::with_capacity(active.len());
        for req in active.iter() {
            match req.backend_state {
                ActiveBackendState::Single {
                    cohort: req_cohort,
                    graph_slot_idx,
                    ..
                } => {
                    anyhow::ensure!(
                        req_cohort == cohort,
                        "Qwen3.5 decode cohort mismatch: expected {cohort:?}, got {req_cohort:?}"
                    );
                    slot_indices.push(graph_slot_idx);
                }
                ActiveBackendState::Tp { .. } => {
                    anyhow::bail!("single-GPU decode received TP active state")
                }
            }
        }
        let views = self.schedule_decode_views(active)?;
        let graph_state = &mut self.cohorts[cohort.index()].graph_state;
        let result = self.model.batch_decode_graph(
            &token_ids,
            &views,
            &slot_indices,
            self.kv_cache.buffer(),
            graph_state,
            crate::batch_decode::DecodeGraphUse::Serve,
        );
        if result.is_err() {
            self.kv_cache
                .revert_scheduled_requests(active.iter_mut().filter_map(active_request_kv));
        }
        result
    }

    pub(super) fn sample_prefill_logits(
        &mut self,
        pending: &[QueuedRequest],
        logits: &HiddenStates,
        sample_seed: u64,
    ) -> Result<(Vec<u32>, Vec<Option<TokenLogprob>>)> {
        debug_assert_eq!(
            logits.seq_len,
            pending.len(),
            "Qwen3.5 prefill logits rows must preserve pending request order"
        );
        let requested_logprobs: Vec<Option<usize>> =
            pending.iter().map(|r| r.request.logprobs).collect();
        let cpu_logits =
            snapshot_requested_logprobs(self.model.device_ctx(), logits, &requested_logprobs)?;
        let params_refs: Vec<&SamplingParams> = pending.iter().map(|r| &r.request.params).collect();
        let tokens = self.model.select_tokens_from_logits_varied(
            logits,
            &mut self.cohorts[CohortId::A.index()].graph_state.buffers,
            &params_refs,
            sample_seed,
        )?;

        let logprobs = attached_logprobs(cpu_logits, &tokens);
        Ok((tokens, logprobs))
    }

    pub(super) fn sample_decode_logits(
        &mut self,
        cohort: CohortId,
        active: &[ActiveRequest35],
        sample_seed: u64,
        ledger: &RequestLedger,
    ) -> Result<(Vec<u32>, Vec<Option<TokenLogprob>>)> {
        let requested_logprobs: Vec<Option<usize>> = active.iter().map(|r| r.logprobs).collect();
        let buffers = &mut self.cohorts[cohort.index()].graph_state.buffers;
        let cpu_logits = snapshot_requested_logprobs(
            self.model.device_ctx(),
            &buffers.logits,
            &requested_logprobs,
        )?;
        let params_refs: Vec<&SamplingParams> = active.iter().map(|r| &r.params).collect();
        let steps = active.iter().map(|r| ledger.completion_tokens(r.id) as u64);
        let tokens =
            self.model
                .select_tokens_batch_varied(buffers, &params_refs, steps, sample_seed)?;

        let logprobs = attached_logprobs(cpu_logits, &tokens);
        Ok((tokens, logprobs))
    }

    pub(super) fn is_stop_token(&self, token: u32) -> bool {
        self.model.is_stop_token(token)
    }
}

impl TpSchedulerBackend {
    pub(super) fn alloc_prefill_state(
        &mut self,
        req: &Request,
    ) -> Result<(PrefillBackendState, usize), AdmissionError> {
        let request_id = self.alloc_request_id();
        let cached_tokens = self
            .executor
            .begin_request(
                request_id,
                &req.prompt_tokens,
                req.max_tokens,
                req.lora_adapter.as_deref(),
                req.history_tokens,
                true,
            )
            .map_err(AdmissionError::from)?;
        Ok((PrefillBackendState::Tp { request_id }, cached_tokens))
    }

    pub(super) fn active_joint_prefix_pages(&self, req: &Request) -> usize {
        self.executor.active_joint_prefix_pages(
            &req.prompt_tokens,
            req.lora_adapter.as_deref(),
            req.history_tokens,
        )
    }

    pub(super) fn new(
        model_path: &str,
        device_ordinals: &[usize],
        max_batch: usize,
        max_model_len: Option<usize>,
        max_prefill_tokens: usize,
        enable_cuda_graph: bool,
        prefix_snapshot_bytes: usize,
        host_snapshot_bytes: usize,
    ) -> Result<Self> {
        let executor = Qwen35TpExecutor::from_runtime_with_limits_and_prefix(
            model_path,
            enable_cuda_graph,
            device_ordinals,
            max_batch,
            max_model_len,
            max_prefill_tokens,
            prefix_snapshot_bytes,
            host_snapshot_bytes,
        )?;
        Ok(Self {
            executor,
            next_request_id: 1,
            pending_compaction: None,
        })
    }

    pub(super) fn alloc_request_id(&mut self) -> RequestId {
        let id = RequestId::new(self.next_request_id);
        self.next_request_id = self.next_request_id.wrapping_add(1).max(1);
        id
    }

    pub(super) fn max_batch(&self) -> usize {
        self.executor.max_batch()
    }

    pub(super) fn page_size(&self) -> usize {
        self.executor.page_size()
    }

    pub(super) fn capacity_pages_for_requests(&self) -> usize {
        self.executor.capacity_pages_for_requests()
    }

    pub(super) fn max_position_embeddings(&self) -> usize {
        self.executor.max_position_embeddings()
    }

    pub(super) fn is_stop_token(&self, token: u32) -> bool {
        self.executor.is_stop_token(token)
    }

    pub(super) fn available_pages(&self) -> usize {
        self.executor.available_pages()
    }

    pub(super) fn execute_prefill_chunk(
        &mut self,
        chunk: &ScheduledChunk,
        sample_seed: u64,
    ) -> Result<Vec<Option<PrefillArtifact>>> {
        let items = tp_prefill_items(chunk)?;
        let result = self
            .executor
            .execute_prefill_chunks_with_seed(&items, sample_seed)?;
        align_prefill_results(chunk, &result).map_err(|err| {
            self.executor
                .poison_after_mutation("prefill artifacts", &err)
        })
    }

    pub(super) fn execute_decode(
        &mut self,
        active: &[ActiveRequest35],
        sample_seed: u64,
        ledger: &RequestLedger,
    ) -> Result<Vec<DecodeArtifact>> {
        let items = tp_decode_items(active, ledger)?;
        let result = self.executor.execute_decode_items(&items, sample_seed)?;
        align_decode_results(active, &result).map_err(|err| {
            self.executor
                .poison_after_mutation("decode artifacts", &err)
        })
    }

    pub(super) fn execute_unified(
        &mut self,
        chunk: &ScheduledChunk,
        active: &[ActiveRequest35],
        decode_sample_seed: u64,
        prefill_sample_seed: u64,
        ledger: &RequestLedger,
    ) -> Result<AlignedUnifiedArtifacts> {
        let plan = TpUnifiedPlan {
            prefill: tp_prefill_items(chunk)?,
            decode: tp_decode_items(active, ledger)?,
            prefill_sample_seed,
            decode_sample_seed,
        };
        let result = self.executor.execute_unified(&plan)?;
        let prefill = align_prefill_results(chunk, &result.prefill).map_err(|err| {
            self.executor
                .poison_after_mutation("unified prefill artifacts", &err)
        })?;
        let decode = align_decode_results(active, &result.decode).map_err(|err| {
            self.executor
                .poison_after_mutation("unified decode artifacts", &err)
        })?;
        Ok(AlignedUnifiedArtifacts { prefill, decode })
    }

    pub(super) fn drop_request(
        &mut self,
        request_id: RequestId,
        expectation: DropExpectation,
    ) -> Result<()> {
        self.executor
            .drop_request_with_compaction(request_id, expectation, None)
    }

    /// Removes the TP request at `idx` via `swap_remove` and stashes slot compaction for the paired `drop_active_state`.
    pub(super) fn take_active_request(
        &mut self,
        active: &mut Vec<ActiveRequest35>,
        idx: usize,
    ) -> ActiveRequest35 {
        let compaction = compaction_after_retire(active.len(), idx);
        let removed = active.swap_remove(idx);

        self.pending_compaction = compaction.map(|compaction| {
            let moved = &mut active[idx];
            let ActiveBackendState::Tp {
                request_id,
                slot_idx,
            } = &mut moved.backend_state
            else {
                panic!("TP scheduler received single-GPU active state")
            };
            debug_assert_eq!(*slot_idx, compaction.moved_from);
            *slot_idx = compaction.moved_to;
            TpSlotCompaction {
                moved_request_id: *request_id,
                from: compaction.moved_from,
                to: compaction.moved_to,
            }
        });
        removed
    }
}

impl SchedulerBackend {
    /// The async prefill lane exists on the single-GPU backend only.
    pub(super) fn overlap_enabled(&self) -> bool {
        matches!(self, Self::Single(single) if single.overlap_enabled())
    }

    pub(super) fn prefix_cache_counters(&self) -> Option<PrefixCacheCounters> {
        match self {
            Self::Single(backend) => backend.prefix_cache_counters(),
            Self::Tp(backend) => backend.executor.prefix_cache_counters(),
        }
    }

    pub(super) fn log_prefix_cache_stats(&self) {
        match self {
            Self::Single(backend) if backend.kv_cache.enabled() || backend.offload.is_some() => {
                backend.log_prefix_cache_stats();
            }
            Self::Tp(backend) if backend.executor.prefix_cache_enabled() => {
                backend.executor.log_prefix_cache_stats();
            }
            _ => {}
        }
    }

    pub(super) fn offload(&self) -> Option<&RankOffload> {
        match self {
            Self::Single(backend) => backend.offload(),
            Self::Tp(_) => None,
        }
    }

    pub(super) fn mark_offload_resolvers_incomplete(&mut self) {
        if let Self::Single(backend) = self {
            backend.mark_offload_resolvers_incomplete();
        }
    }

    pub(super) fn active_joint_prefix_pages(&self, req: &Request) -> usize {
        match self {
            Self::Single(backend) => backend.active_joint_prefix_pages(req),
            Self::Tp(backend) => backend.active_joint_prefix_pages(req),
        }
    }

    pub(super) fn snapshot_stride(&self) -> Option<usize> {
        match self {
            Self::Single(backend) if backend.kv_cache.enabled() || backend.offload.is_some() => {
                Some(crate::prefix_cache::SNAPSHOT_STRIDE_TOKENS)
            }
            Self::Tp(backend) if backend.executor.prefix_cache_enabled() => {
                Some(crate::prefix_cache::SNAPSHOT_STRIDE_TOKENS)
            }
            Self::Single(_) | Self::Tp(_) => None,
        }
    }

    pub(super) fn decode_width(&self) -> usize {
        match self {
            Self::Single(backend) => backend.decode_width(),
            Self::Tp(backend) => backend.max_batch(),
        }
    }

    pub(super) fn max_resident(&self) -> usize {
        match self {
            Self::Single(backend) => backend.max_resident(),
            Self::Tp(backend) => backend.max_batch(),
        }
    }

    pub(super) fn cohort_count(&self) -> usize {
        match self {
            Self::Single(backend) => backend.cohort_count(),
            Self::Tp(_) => 1,
        }
    }

    pub(super) fn release_chunk_slots(&mut self, chunk: &ScheduledChunk) {
        if let Self::Single(backend) = self {
            backend.release_chunk_slots(chunk);
        }
    }

    pub(super) fn release_active_slots(&mut self, active: &[ActiveRequest35]) {
        if let Self::Single(backend) = self {
            backend.release_active_slots(active);
        }
    }

    pub(super) fn repack_survivors_into_cohort_a(
        &mut self,
        active_cohorts: &mut [Vec<ActiveRequest35>; 2],
    ) -> Result<()> {
        match self {
            Self::Single(backend) => backend.repack_survivors_into_cohort_a(active_cohorts),
            Self::Tp(_) => Ok(()),
        }
    }

    pub(super) fn debug_assert_slot_conservation(
        &self,
        active_cohorts: &[Vec<ActiveRequest35>; 2],
        prefilling: &[PrefillingRequest35],
        inflight_prefill: Option<&InflightPrefill>,
    ) {
        if let Self::Single(backend) = self {
            backend.debug_assert_slot_conservation(active_cohorts, prefilling, inflight_prefill);
        }
    }

    pub(super) fn page_size(&self) -> usize {
        match self {
            Self::Single(backend) => backend.page_size(),
            Self::Tp(backend) => backend.page_size(),
        }
    }

    pub(super) fn available_pages(&self) -> usize {
        match self {
            Self::Single(backend) => backend.available_pages(),
            Self::Tp(backend) => backend.available_pages(),
        }
    }

    pub(super) fn capacity_pages_for_requests(&self) -> usize {
        match self {
            Self::Single(backend) => backend.capacity_pages_for_requests(),
            Self::Tp(backend) => backend.capacity_pages_for_requests(),
        }
    }

    pub(super) fn max_position_embeddings(&self) -> usize {
        match self {
            Self::Single(backend) => backend.max_position_embeddings(),
            Self::Tp(backend) => backend.max_position_embeddings(),
        }
    }

    pub(super) fn alloc_prefill_state(
        &mut self,
        req: &Request,
        restored_offload: Option<RestoredOffloadState>,
    ) -> Result<(PrefillBackendState, usize), AdmissionError> {
        match self {
            Self::Single(backend) => backend.alloc_prefill_state(req, restored_offload),
            Self::Tp(backend) => backend.alloc_prefill_state(req),
        }
    }

    pub(super) fn is_stop_token(&self, token: u32) -> bool {
        match self {
            Self::Single(backend) => backend.is_stop_token(token),
            Self::Tp(backend) => backend.is_stop_token(token),
        }
    }
}
