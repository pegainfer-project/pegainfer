//! Batched decode for Qwen3.5: N requests, 1 token each, shared full-attn kernels
//! and per-request recurrent-state updates for linear attention.

use anyhow::Context;
use anyhow::Result;
use cudarc::driver::CudaSlice;
use cudarc::driver::DevicePtr;
use cudarc::driver::DevicePtrMut;
use pegainfer_core::kv_buffer::KvBuffer;
use pegainfer_core::kv_buffer::KvView;
use pegainfer_core::kv_pool::KvLayout;
use pegainfer_core::tensor::DeviceMatrix;
use pegainfer_core::tensor::HiddenStates;
use pegainfer_frontend::sampler::SamplingParams;

use super::batch_decode_graph::BATCH_BUCKETS;
use super::batch_decode_graph::BatchDecodeGraphState;
use super::batch_decode_graph::bucket_for;
use super::decode_buffers::BatchDecodeBuffers35;
use super::recurrent_state::LinearStatePointerTables;
use super::recurrent_state::RecurrentState;
use super::weights::FullAttentionLayer;
use super::weights::LayerKind;
use super::weights::LinearAttentionLayer;
use super::weights::Qwen35Model;
use super::weights::TransformerBlock35;
use crate::ops;

static LOG_UNCOMPILED_DECODE_ROUTE: std::sync::Once = std::sync::Once::new();

/// How a `batch_decode_graph` call interacts with the per-bucket CUDA graphs.
///
/// TP serving never captures lazily: a mid-serving capture on one rank while a
/// peer replays desyncs the recorded NCCL collectives, so tensor-parallel
/// decodes are replay-only after the startup pre-capture sweep.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DecodeGraphUse {
    /// Replay if captured, lazily capture otherwise (single-GPU serving).
    Serve,
    /// Record + instantiate + upload, no launch (the TP sweep's Capture phase).
    CaptureOnly,
    /// Replay only; error if never captured (TP serving, and the TP sweep's
    /// Launch phase that drains the captured collectives across ranks).
    Replay,
}

impl Qwen35Model {
    /// Pick each row's first generated token from prefill logits (decode step 0).
    pub(crate) fn select_tokens_from_logits_varied(
        &self,
        logits: &HiddenStates,
        bufs: &mut BatchDecodeBuffers35,
        params: &[&SamplingParams],
        sample_seed: u64,
    ) -> Result<Vec<u32>> {
        anyhow::ensure!(
            params.len() == logits.seq_len,
            "Qwen3.5 sampling params/logits row mismatch: params={}, logits_rows={}",
            params.len(),
            logits.seq_len
        );
        anyhow::ensure!(
            params.len() <= bufs.max_batch_size,
            "Qwen3.5 sampling batch {} exceeds scratch capacity {}",
            params.len(),
            bufs.max_batch_size
        );
        bufs.steps.clear();
        bufs.steps.resize(params.len(), 0);
        pegainfer_sample::select_batch(
            &self.ctx,
            logits,
            params,
            &bufs.steps,
            sample_seed,
            &mut bufs.sample,
        )
    }

    /// Pick each decode row's next token. `steps` yields the number of tokens
    /// each request has already generated.
    pub(crate) fn select_tokens_batch_varied(
        &self,
        bufs: &mut BatchDecodeBuffers35,
        params: &[&SamplingParams],
        steps: impl Iterator<Item = u64>,
        sample_seed: u64,
    ) -> Result<Vec<u32>> {
        anyhow::ensure!(
            !params.is_empty(),
            "Qwen3.5 decode sampling requires at least one request"
        );
        anyhow::ensure!(
            params.len() <= bufs.logits.seq_len,
            "Qwen3.5 decode sampling params/logits row mismatch: params={}, logits_rows={}",
            params.len(),
            bufs.logits.seq_len
        );
        anyhow::ensure!(
            params.len() <= bufs.max_batch_size,
            "Qwen3.5 decode sampling batch {} exceeds scratch capacity {}",
            params.len(),
            bufs.max_batch_size
        );
        bufs.steps.clear();
        bufs.steps.extend(steps);
        pegainfer_sample::select_batch(
            &self.ctx,
            &bufs.logits,
            params,
            &bufs.steps,
            sample_seed,
            &mut bufs.sample,
        )
    }

    fn batch_decode_full_attention(
        &self,
        attn: &FullAttentionLayer,
        kv_buffer: &cudarc::driver::CudaSlice<half::bf16>,
        layout: &KvLayout,
        layer_idx: usize,
        bs: usize,
        bufs: &mut BatchDecodeBuffers35,
    ) -> Result<()> {
        let eps = self.config.rms_norm_eps;
        let geom = self.geometry;
        let num_attention_heads = geom.local_num_attention_heads();
        let num_key_value_heads = geom.local_num_key_value_heads();

        ops::gemm_into(&self.ctx, &attn.q_proj, &bufs.normed, &mut bufs.q_full);
        ops::gemm_into(&self.ctx, &attn.k_proj, &bufs.normed, &mut bufs.k_attn);
        self.batch_decode_gemm(&attn.v_proj, &bufs.normed, &mut bufs.v_attn)?;

        ops::qk_norm_partial_rope_batched_decode_hd256_into(
            &self.ctx,
            &bufs.q_full,
            &mut bufs.q_attn,
            &mut bufs.k_attn,
            &attn.q_norm,
            &attn.k_norm,
            &self.cos_cache,
            &self.sin_cache,
            &bufs.positions_d,
            num_attention_heads,
            num_key_value_heads,
            self.config.rotary_dim,
            eps,
        );

        if bs <= bufs.split_decode_max_batch
            && num_attention_heads
                == num_key_value_heads * super::decode_buffers::SPLIT_DECODE_GQA_GROUP
        {
            ops::paged_attention_batch_decode_split_hd256_into(
                &self.ctx,
                &bufs.q_attn,
                &bufs.k_attn,
                &bufs.v_attn,
                kv_buffer,
                &layout.kernel_layout(),
                layer_idx,
                &bufs.page_indices_d,
                &bufs.page_indptr_d,
                &bufs.last_page_len_d,
                &bufs.positions_d,
                &bufs.request_indices_d,
                &bufs.kv_chunk_size_d,
                &mut bufs.split_partial_o,
                &mut bufs.split_partial_m,
                &mut bufs.split_partial_l,
                &mut bufs.attn_out_full,
                num_attention_heads,
                bs,
                super::decode_buffers::split_decode_splits(bs),
            )?;
        } else {
            ops::paged_attention_batch_decode_hd256_into(
                &self.ctx,
                &bufs.q_attn,
                &bufs.k_attn,
                &bufs.v_attn,
                kv_buffer,
                &layout.kernel_layout(),
                layer_idx,
                &bufs.page_indices_d,
                &bufs.page_indptr_d,
                &bufs.last_page_len_d,
                &bufs.positions_d,
                &bufs.request_indices_d,
                &bufs.kv_tile_indices_d,
                &bufs.kv_chunk_size_d,
                &mut bufs.attn_out_full,
                num_attention_heads,
                bs,
            )?;
        }

        unsafe {
            let (qf_ptr, _gqf) = bufs.q_full.data.device_ptr(&self.ctx.stream);
            let (out_ptr, _go) = bufs.attn_out_full.data.device_ptr_mut(&self.ctx.stream);
            crate::ffi::attention_gate_batch_hd256_cuda(
                qf_ptr as *const crate::ffi::Half,
                out_ptr as *mut crate::ffi::Half,
                num_attention_heads as i32,
                bs as i32,
                self.ctx.stream.cu_stream(),
            );
        }

        ops::gemm_into(
            &self.ctx,
            &attn.o_proj,
            &bufs.attn_out_full,
            &mut bufs.attn_results,
        );
        self.all_reduce_hidden(&mut bufs.attn_results)?;
        Ok(())
    }

    fn batch_decode_full_attention_via_prefill(
        &self,
        attn: &FullAttentionLayer,
        kv_buffer: &cudarc::driver::CudaSlice<half::bf16>,
        layout: &KvLayout,
        plan: &ops::PrefillPagedPlan,
        layer_idx: usize,
        bs: usize,
        bufs: &mut BatchDecodeBuffers35,
    ) -> Result<()> {
        let eps = self.config.rms_norm_eps;
        let geom = self.geometry;
        let num_attention_heads = geom.local_num_attention_heads();
        let num_key_value_heads = geom.local_num_key_value_heads();

        ops::gemm_into(&self.ctx, &attn.q_proj, &bufs.normed, &mut bufs.q_full);
        ops::gemm_into(&self.ctx, &attn.k_proj, &bufs.normed, &mut bufs.k_attn);
        self.batch_decode_gemm(&attn.v_proj, &bufs.normed, &mut bufs.v_attn)?;

        ops::qk_norm_partial_rope_batched_decode_hd256_into(
            &self.ctx,
            &bufs.q_full,
            &mut bufs.q_attn,
            &mut bufs.k_attn,
            &attn.q_norm,
            &attn.k_norm,
            &self.cos_cache,
            &self.sin_cache,
            &bufs.positions_d,
            num_attention_heads,
            num_key_value_heads,
            self.config.rotary_dim,
            eps,
        );

        ops::paged_attention_batch_decode_via_prefill_hd256_into(
            &self.ctx,
            &bufs.q_attn,
            &bufs.k_attn,
            &bufs.v_attn,
            kv_buffer,
            &layout.kernel_layout(),
            layer_idx,
            plan,
            &bufs.positions_d,
            &mut bufs.attn_out_full,
            num_attention_heads,
            bs,
        )?;

        unsafe {
            let (qf_ptr, _gqf) = bufs.q_full.data.device_ptr(&self.ctx.stream);
            let (out_ptr, _go) = bufs.attn_out_full.data.device_ptr_mut(&self.ctx.stream);
            crate::ffi::attention_gate_batch_hd256_cuda(
                qf_ptr as *const crate::ffi::Half,
                out_ptr as *mut crate::ffi::Half,
                num_attention_heads as i32,
                bs as i32,
                self.ctx.stream.cu_stream(),
            );
        }

        ops::gemm_into(
            &self.ctx,
            &attn.o_proj,
            &bufs.attn_out_full,
            &mut bufs.attn_results,
        );
        self.all_reduce_hidden(&mut bufs.attn_results)?;
        Ok(())
    }

    /// Eager batch decode step.
    ///
    /// Unlike `batch_decode_graph`, this does not pad to a CUDA Graph bucket and
    /// does not capture/replay. Recurrent state is supplied directly by the
    /// caller, which is the shape TP workers need for rank-local request state.
    pub(crate) fn batch_decode_eager_logits(
        &self,
        token_ids: &[u32],
        views: &[KvView],
        kv_buffer: &KvBuffer,
        recurrent_states: &mut [&mut RecurrentState],
        linear_pointer_tables: &LinearStatePointerTables,
        bufs: &mut BatchDecodeBuffers35,
    ) -> Result<()> {
        let bs = token_ids.len();
        anyhow::ensure!(
            bs > 0,
            "batch_decode_eager_logits requires at least one request"
        );
        anyhow::ensure!(bs == views.len(), "token_ids / KV views len mismatch");
        anyhow::ensure!(
            bs == recurrent_states.len(),
            "token_ids / recurrent_states len mismatch"
        );
        anyhow::ensure!(
            bs <= bufs.max_batch_size,
            "batch size {bs} exceeds eager decode buffer capacity {}",
            bufs.max_batch_size
        );
        linear_pointer_tables.validate_for(&self.config, bs, "Qwen3.5 eager decode")?;

        // KvView describes the post-step KV extent, so this decode token is
        // written at seq_len - 1. Recurrent state must start at that position.
        let mut positions = Vec::with_capacity(bs);
        for (i, view) in views.iter().enumerate() {
            let pos = view.seq_len().saturating_sub(1);
            anyhow::ensure!(
                recurrent_states[i].seq_len == pos,
                "Qwen3.5 eager decode position mismatch at row {i}: recurrent={}, view_pos={pos}",
                recurrent_states[i].seq_len
            );
            self.ensure_rope_cache_covers(pos + 1)?;
            recurrent_states[i].seq_len += 1;
            positions.push(pos as i32);
        }

        bufs.set_batch_size(bs);
        self.ctx
            .stream
            .memcpy_htod(token_ids, &mut bufs.token_ids_d)?;
        self.ctx
            .stream
            .memcpy_htod(&positions, &mut bufs.positions_d)?;

        bufs.sync_paged_views(&self.ctx, views, bs)?;

        // When this GQA group has no compiled batch-decode kernel, run full
        // attention through the paged-prefill kernel with a per-step plan.
        // Head sharding leaves the q-per-kv group size unchanged, so the
        // config-level predicate decides the per-rank route identically on
        // every rank; the reroute adds no collectives.
        let prefill_attn_plan = if self.config.decode_group_is_compiled() {
            None
        } else {
            let start_positions: Vec<usize> = positions.iter().map(|&p| p as usize).collect();
            Some(self.one_token_paged_plan(
                views,
                &start_positions,
                self.geometry.local_num_attention_heads(),
                self.geometry.local_num_key_value_heads(),
                "eager decode",
            )?)
        };

        self.batch_decode_kernels_graph(
            kv_buffer.buffer(),
            &self.decode_kv_layout,
            bs,
            prefill_attn_plan.as_ref(),
            &linear_pointer_tables.state_ptrs,
            &linear_pointer_tables.conv_state_ptrs,
            bufs,
        )
    }

    // =========================================================================
    // CUDA Graph batch decode
    // =========================================================================

    /// CUDA Graph batch decode step.
    ///
    /// Pads the batch to the nearest bucket size, fills padding positions with
    /// dummy KV metadata (pointing to the reserved padding page), then
    /// captures or replays a per-bucket CUDA Graph for the full kernel sequence.
    ///
    /// Recurrent state is owned by `graph_state.slot_states`: the caller must
    /// pack active requests into positions 0..batch_size before calling. After
    /// the call, `slot_states[i]` contains the updated state for request i.
    pub(crate) fn batch_decode_graph(
        &self,
        token_ids: &[u32],
        views: &[KvView],
        slot_indices: &[usize],
        kv_buffer: &KvBuffer,
        graph_state: &mut BatchDecodeGraphState,
        graph_use: DecodeGraphUse,
    ) -> Result<()> {
        let padded_bs = bucket_for(token_ids.len());
        self.batch_decode_graph_padded(
            token_ids,
            views,
            slot_indices,
            kv_buffer,
            graph_state,
            graph_use,
            padded_bs,
        )
    }

    /// `batch_decode_graph` with a caller-specified bucket; rows `bs..padded_bs`
    /// act as padding and ride the KV pool's reserved padding page and shared padding recurrent slot.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn batch_decode_graph_padded(
        &self,
        token_ids: &[u32],
        views: &[KvView],
        slot_indices: &[usize],
        kv_buffer: &KvBuffer,
        graph_state: &mut BatchDecodeGraphState,
        graph_use: DecodeGraphUse,
        padded_bs: usize,
    ) -> Result<()> {
        let bs = token_ids.len();
        anyhow::ensure!(bs > 0, "batch_decode_graph requires requests");
        anyhow::ensure!(bs == views.len(), "token_ids / KV views len mismatch");
        anyhow::ensure!(
            bs == slot_indices.len(),
            "token_ids / slot_indices len mismatch"
        );
        anyhow::ensure!(
            bs <= graph_state.slot_states.len(),
            "batch size {bs} exceeds decode capacity {}",
            graph_state.slot_states.len()
        );
        anyhow::ensure!(
            padded_bs >= bs && BATCH_BUCKETS.contains(&padded_bs),
            "padded batch {padded_bs} is not a decode bucket covering bs={bs}"
        );

        if !self.config.decode_group_is_compiled() {
            anyhow::ensure!(
                graph_use == DecodeGraphUse::Serve,
                "Qwen3.5 batched hybrid eager fallback only supports lazy serve-mode decode, got {graph_use:?}"
            );
            LOG_UNCOMPILED_DECODE_ROUTE.call_once(|| {
                let group = self.config.num_attention_heads / self.config.num_key_value_heads;
                log::info!(
                    "Qwen3.5 decode GQA group {group} has no compiled BatchDecode kernel; batched hybrid eager fallback active"
                );
            });
            // Paged-prefill attention stays eager; verify_graph records that
            // captured prefill attention under-reads growing decode KV.
            return self.batch_decode_batched_hybrid(
                token_ids,
                views,
                slot_indices,
                kv_buffer,
                graph_state,
            );
        }

        graph_state.linear_pointer_tables.validate_for(
            &self.config,
            padded_bs,
            "Qwen3.5 graph decode",
        )?;

        // Validate all slot indices and positions before mutating state or syncing pointer tables.
        let mut seen_slots = [false; crate::batch_decode_graph::MAX_BATCH];
        let mut positions = Vec::with_capacity(bs);
        for (row, (view, &slot_idx)) in views.iter().zip(slot_indices).enumerate() {
            anyhow::ensure!(
                slot_idx < graph_state.slot_states.len(),
                "Qwen3.5 decode slot index {slot_idx} out of range ({})",
                graph_state.slot_states.len()
            );
            anyhow::ensure!(
                !seen_slots[slot_idx],
                "Qwen3.5 decode received duplicate slot index {slot_idx} at row {row}"
            );
            seen_slots[slot_idx] = true;
            let pos = view.seq_len().saturating_sub(1);
            anyhow::ensure!(
                graph_state.slot_states[slot_idx].seq_len == pos,
                "Qwen3.5 decode position mismatch at row {row} (slot {slot_idx}): recurrent={}, view_pos={pos}",
                graph_state.slot_states[slot_idx].seq_len
            );
            self.ensure_rope_cache_covers(pos + 1)?;
            positions.push(pos as i32);
        }
        graph_state.sync_active_slots(&self.ctx, slot_indices, padded_bs)?;
        // KvView already includes the page reserved by schedule_decode; model
        // execution advances recurrent state but never logical RequestKv state.
        for &slot_idx in slot_indices {
            graph_state.slot_states[slot_idx].seq_len += 1;
        }

        graph_state.buffers.set_batch_size(padded_bs);

        // H2D: token_ids and positions — zero-padded to bucket size.
        let mut token_ids_padded = token_ids.to_vec();
        token_ids_padded.resize(padded_bs, 0);
        positions.resize(padded_bs, 0);
        self.ctx
            .stream
            .memcpy_htod(&token_ids_padded, &mut graph_state.buffers.token_ids_d)?;
        self.ctx
            .stream
            .memcpy_htod(&positions, &mut graph_state.buffers.positions_d)?;

        // H2D: paged KV metadata with padding slots pointing to padding_page_id.
        graph_state
            .buffers
            .sync_paged_views(&self.ctx, views, padded_bs)?;

        let bucket_idx = BATCH_BUCKETS.iter().position(|&b| b == padded_bs).unwrap();

        // Take graphs out of graph_state to avoid split-borrow in the closure.
        let mut graphs = std::mem::take(&mut graph_state.graphs);
        let linear_state_ptrs = &graph_state.linear_pointer_tables.state_ptrs;
        let linear_conv_state_ptrs = &graph_state.linear_pointer_tables.conv_state_ptrs;
        let result = match graph_use {
            DecodeGraphUse::Serve => graphs[bucket_idx].run_or_capture(&self.ctx, || {
                self.batch_decode_kernels_graph(
                    kv_buffer.buffer(),
                    &self.decode_kv_layout,
                    padded_bs,
                    None,
                    linear_state_ptrs,
                    linear_conv_state_ptrs,
                    &mut graph_state.buffers,
                )
            }),
            DecodeGraphUse::CaptureOnly => graphs[bucket_idx].capture_only(&self.ctx, || {
                self.batch_decode_kernels_graph(
                    kv_buffer.buffer(),
                    &self.decode_kv_layout,
                    padded_bs,
                    None,
                    linear_state_ptrs,
                    linear_conv_state_ptrs,
                    &mut graph_state.buffers,
                )
            }),
            // Replay is a pure enqueue: every bucket was recorded by the
            // startup pre-capture sweep, so a missing graph here means the
            // sweep was skipped or incomplete — fail loudly, never capture
            // mid-serving (a one-sided capture desyncs TP collectives).
            DecodeGraphUse::Replay => graphs[bucket_idx].launch_captured(&self.ctx),
        };
        graph_state.graphs = graphs;
        result
    }

    fn batch_decode_batched_hybrid(
        &self,
        token_ids: &[u32],
        views: &[KvView],
        slot_indices: &[usize],
        kv_buffer: &KvBuffer,
        graph_state: &mut BatchDecodeGraphState,
    ) -> Result<()> {
        let bs = token_ids.len();
        graph_state.linear_pointer_tables.validate_for(
            &self.config,
            bs,
            "Qwen3.5 hybrid decode",
        )?;
        let mut seen_slots = [false; crate::batch_decode_graph::MAX_BATCH];
        let mut positions_i32 = Vec::with_capacity(bs);
        let mut start_positions = Vec::with_capacity(bs);
        for (row, (view, &slot_idx)) in views.iter().zip(slot_indices).enumerate() {
            anyhow::ensure!(
                slot_idx < graph_state.slot_states.len(),
                "Qwen3.5 hybrid decode slot index {slot_idx} out of range ({})",
                graph_state.slot_states.len()
            );
            anyhow::ensure!(
                !seen_slots[slot_idx],
                "Qwen3.5 hybrid decode received duplicate slot index {slot_idx} at row {row}"
            );
            seen_slots[slot_idx] = true;
            let pos = view.seq_len().saturating_sub(1);
            anyhow::ensure!(
                graph_state.slot_states[slot_idx].seq_len == pos,
                "Qwen3.5 hybrid position mismatch at row {row} (slot {slot_idx}): recurrent={}, view_pos={pos}",
                graph_state.slot_states[slot_idx].seq_len
            );
            self.ensure_rope_cache_covers(pos + 1)
                .with_context(|| format!("hybrid decode rope pos={} slot={slot_idx}", pos + 1))?;
            positions_i32.push(pos as i32);
            start_positions.push(pos);
        }
        graph_state.sync_active_slots(&self.ctx, slot_indices, bs)?;
        for &slot_idx in slot_indices {
            graph_state.slot_states[slot_idx].seq_len += 1;
        }

        let bufs = &mut graph_state.buffers;
        bufs.set_batch_size(bs);
        self.ctx
            .stream
            .memcpy_htod(token_ids, &mut bufs.token_ids_d)?;
        self.ctx
            .stream
            .memcpy_htod(&positions_i32, &mut bufs.positions_d)?;

        let plan = self.one_token_paged_plan(
            views,
            &start_positions,
            self.geometry.local_num_attention_heads(),
            self.geometry.local_num_key_value_heads(),
            "hybrid decode",
        )?;

        anyhow::ensure!(
            self.decode_kv_layout.num_kv_heads == self.geometry.local_num_key_value_heads()
                && self.decode_kv_layout.head_dim == self.config.head_dim,
            "hybrid decode KV layout mismatch bs={bs}: layout kv_heads={}, head_dim={}; local kv_heads={}, config head_dim={}",
            self.decode_kv_layout.num_kv_heads,
            self.decode_kv_layout.head_dim,
            self.geometry.local_num_key_value_heads(),
            self.config.head_dim
        );
        self.batch_decode_batched_hybrid_kernels(
            kv_buffer.buffer(),
            &self.decode_kv_layout,
            &plan,
            bs,
            &graph_state.linear_pointer_tables.state_ptrs,
            &graph_state.linear_pointer_tables.conv_state_ptrs,
            bufs,
        )
    }

    /// Paged-prefill plan that runs one decode row per request through the
    /// prefill attention kernel; used when the GQA group has no compiled
    /// batch-decode kernel. `cta_tile_q` 0 = the kernel's own FA2 derivation;
    /// the hd256 FFI takes no override.
    fn one_token_paged_plan(
        &self,
        views: &[KvView],
        start_positions: &[usize],
        num_q_heads: usize,
        num_kv_heads: usize,
        label: &str,
    ) -> Result<ops::PrefillPagedPlan> {
        let bs = views.len();
        let page_indices = views
            .iter()
            .map(|view| view.page_indices().to_vec())
            .collect::<Vec<_>>();
        let last_page_lens = views.iter().map(KvView::last_page_len).collect::<Vec<_>>();
        let seq_lens = vec![1usize; bs];
        ops::PrefillPagedPlan::from_raw_batch_with_cta_tile_q(
            &self.ctx,
            &page_indices,
            &last_page_lens,
            start_positions,
            &seq_lens,
            num_q_heads,
            num_kv_heads,
            self.config.head_dim,
            0,
        )
        .with_context(|| {
            format!(
                "{label} build PrefillPagedPlan bs={bs}, pages={}, heads={num_q_heads}/{num_kv_heads}, head_dim={}",
                page_indices.iter().map(Vec::len).sum::<usize>(),
                self.config.head_dim
            )
        })
    }

    fn batch_decode_kernels_graph(
        &self,
        kv_buffer: &cudarc::driver::CudaSlice<half::bf16>,
        layout: &KvLayout,
        padded_bs: usize,
        prefill_attn_plan: Option<&ops::PrefillPagedPlan>,
        linear_state_ptrs: &[CudaSlice<u64>],
        linear_conv_state_ptrs: &[CudaSlice<u64>],
        bufs: &mut BatchDecodeBuffers35,
    ) -> Result<()> {
        let eps = self.config.rms_norm_eps;

        ops::embedding_batch(
            &self.ctx,
            &self.embed_tokens,
            &bufs.token_ids_d,
            &mut bufs.hidden,
        )?;

        let mut linear_idx = 0usize;
        let mut full_idx = 0usize;
        for layer in &self.layers {
            ops::rms_norm_batch_offset_into(
                &self.ctx,
                &bufs.hidden,
                &layer.input_layernorm,
                eps,
                &mut bufs.normed,
            )?;

            match &layer.attn {
                LayerKind::FullAttention(attn) => {
                    match prefill_attn_plan {
                        Some(plan) => self.batch_decode_full_attention_via_prefill(
                            attn, kv_buffer, layout, plan, full_idx, padded_bs, bufs,
                        )?,
                        None => self.batch_decode_full_attention(
                            attn, kv_buffer, layout, full_idx, padded_bs, bufs,
                        )?,
                    }
                    full_idx += 1;
                }
                LayerKind::LinearAttention(attn) => {
                    self.batch_decode_linear_attention_slots(
                        attn,
                        &linear_state_ptrs[linear_idx],
                        &linear_conv_state_ptrs[linear_idx],
                        padded_bs,
                        bufs,
                    )?;
                    linear_idx += 1;
                }
            }

            ops::add_batch_into(
                &self.ctx,
                &bufs.hidden,
                &bufs.attn_results,
                &mut bufs.hidden_mid,
            )?;

            ops::rms_norm_batch_offset_into(
                &self.ctx,
                &bufs.hidden_mid,
                &layer.post_attention_layernorm,
                eps,
                &mut bufs.normed,
            )?;

            ops::gemm_into(
                &self.ctx,
                &layer.mlp.gate_up_proj,
                &bufs.normed,
                &mut bufs.gate_up_out,
            );
            ops::silu_mul_fused_batch_into(&self.ctx, &bufs.gate_up_out, &mut bufs.act_out)?;
            self.batch_decode_gemm(&layer.mlp.down_proj, &bufs.act_out, &mut bufs.mlp_out)?;
            self.all_reduce_hidden(&mut bufs.mlp_out)?;

            ops::add_batch_into(&self.ctx, &bufs.hidden_mid, &bufs.mlp_out, &mut bufs.hidden)?;
        }

        ops::rms_norm_batch_offset_into(
            &self.ctx,
            &bufs.hidden,
            &self.norm,
            eps,
            &mut bufs.normed,
        )?;
        self.output_logits_into(&bufs.normed, &mut bufs.logits)?;
        debug_assert_eq!(bufs.logits.seq_len, padded_bs);

        Ok(())
    }

    fn batch_decode_batched_hybrid_kernels(
        &self,
        kv_buffer: &cudarc::driver::CudaSlice<half::bf16>,
        layout: &KvLayout,
        plan: &ops::PrefillPagedPlan,
        bs: usize,
        linear_state_ptrs: &[CudaSlice<u64>],
        linear_conv_state_ptrs: &[CudaSlice<u64>],
        bufs: &mut BatchDecodeBuffers35,
    ) -> Result<()> {
        let eps = self.config.rms_norm_eps;

        ops::embedding_batch(
            &self.ctx,
            &self.embed_tokens,
            &bufs.token_ids_d,
            &mut bufs.hidden,
        )?;

        let mut linear_idx = 0usize;
        let mut full_idx = 0usize;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            ops::rms_norm_batch_offset_into(
                &self.ctx,
                &bufs.hidden,
                &layer.input_layernorm,
                eps,
                &mut bufs.normed,
            )?;

            match &layer.attn {
                LayerKind::FullAttention(attn) => {
                    self.batch_decode_full_attention_via_prefill(
                        attn, kv_buffer, layout, plan, full_idx, bs, bufs,
                    )
                    .with_context(|| {
                        format!("hybrid decode full-attn layer_idx={layer_idx}, full_idx={full_idx}, bs={bs}")
                    })?;
                    full_idx += 1;
                }
                LayerKind::LinearAttention(attn) => {
                    self.batch_decode_linear_attention_slots(
                        attn,
                        &linear_state_ptrs[linear_idx],
                        &linear_conv_state_ptrs[linear_idx],
                        bs,
                        bufs,
                    )?;
                    linear_idx += 1;
                }
            }

            self.batch_decode_mlp_tail(layer, bufs, eps)
                .with_context(|| {
                    format!("hybrid decode MLP tail layer_idx={layer_idx}, bs={bs}")
                })?;
        }

        ops::rms_norm_batch_offset_into(
            &self.ctx,
            &bufs.hidden,
            &self.norm,
            eps,
            &mut bufs.normed,
        )?;
        self.output_logits_into(&bufs.normed, &mut bufs.logits)?;
        debug_assert_eq!(bufs.logits.seq_len, bs);
        Ok(())
    }

    fn batch_decode_mlp_tail(
        &self,
        layer: &TransformerBlock35,
        bufs: &mut BatchDecodeBuffers35,
        eps: f32,
    ) -> Result<()> {
        ops::add_batch_into(
            &self.ctx,
            &bufs.hidden,
            &bufs.attn_results,
            &mut bufs.hidden_mid,
        )?;

        ops::rms_norm_batch_offset_into(
            &self.ctx,
            &bufs.hidden_mid,
            &layer.post_attention_layernorm,
            eps,
            &mut bufs.normed,
        )?;

        ops::gemm_into(
            &self.ctx,
            &layer.mlp.gate_up_proj,
            &bufs.normed,
            &mut bufs.gate_up_out,
        );
        ops::silu_mul_fused_batch_into(&self.ctx, &bufs.gate_up_out, &mut bufs.act_out)?;
        self.batch_decode_gemm(&layer.mlp.down_proj, &bufs.act_out, &mut bufs.mlp_out)?;

        ops::add_batch_into(&self.ctx, &bufs.hidden_mid, &bufs.mlp_out, &mut bufs.hidden)
    }

    fn batch_decode_gemm(
        &self,
        weights: &DeviceMatrix,
        input: &HiddenStates,
        output: &mut HiddenStates,
    ) -> Result<()> {
        if let Some(recipe) = self.candidate_decode_recipe(weights, input.seq_len)? {
            return recipe.launch(&self.ctx, weights, input, output);
        }
        ops::gemm_into(&self.ctx, weights, input, output);
        Ok(())
    }

    /// Linear attention decode over slot-indexed recurrent state.
    ///
    /// Iterates 0..`padded_bs`. Real requests are in 0..real_bs; padding slots
    /// (real_bs..padded_bs) run but their output columns are ignored by the caller.
    /// All GPU addresses are stable per slot index, making this CUDA Graph safe.
    fn batch_decode_linear_attention_slots(
        &self,
        attn: &LinearAttentionLayer,
        state_ptrs: &CudaSlice<u64>,
        conv_state_ptrs: &CudaSlice<u64>,
        padded_bs: usize,
        bufs: &mut BatchDecodeBuffers35,
    ) -> Result<()> {
        let geom = self.geometry;
        let qkv_dim = geom.local_linear_qkv_dim();
        let z_dim = geom.local_linear_z_dim();
        let value_heads = geom.local_linear_num_value_heads();

        // One GEMM per fused group, then each consumer reads its own band. The
        // row order is the one the loader stacked the weights in.
        ops::gemm_into(&self.ctx, &attn.in_proj_qkvz, &bufs.normed, &mut bufs.qkvz);
        ops::gemm_into(&self.ctx, &attn.in_proj_ba, &bufs.normed, &mut bufs.ba);

        ops::conv1d_decode_batch_into(
            &self.ctx,
            bufs.qkvz.columns(0, qkv_dim),
            &attn.conv1d_weight,
            conv_state_ptrs,
            &mut bufs.qkv_conv,
            self.config.linear_conv_kernel_dim,
        );
        ops::gated_delta_rule_decode_batch_into(
            &self.ctx,
            &bufs.qkv_conv,
            bufs.ba.columns(0, value_heads),
            bufs.ba.columns(value_heads, value_heads),
            &attn.dt_bias,
            &attn.a_log,
            state_ptrs,
            &mut bufs.gdr_out,
            padded_bs,
            geom.local_linear_num_key_heads(),
            value_heads,
            self.config.linear_key_head_dim,
            self.config.linear_value_head_dim,
        );

        ops::rms_norm_gated_batch_into(
            &self.ctx,
            &bufs.gdr_out,
            &attn.norm_weight,
            bufs.qkvz.columns(qkv_dim, z_dim),
            &mut bufs.normed_gated,
            value_heads,
            self.config.linear_value_head_dim,
            self.config.rms_norm_eps,
            ops::GatedNormActivation::Silu,
        );
        ops::gemm_into(
            &self.ctx,
            &attn.out_proj,
            &bufs.normed_gated,
            &mut bufs.attn_results,
        );
        self.all_reduce_hidden(&mut bufs.attn_results)?;
        Ok(())
    }
}
