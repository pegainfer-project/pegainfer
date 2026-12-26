//! One buffer set reused by every prefill layer.
//!
//! A 61-layer Kimi-K2 prefill used to allocate each layer's MLA
//! intermediates, dense-MLP activations and MoE workspace fresh: 61 rounds of
//! prompt-width `cudaMalloc`/free that raised the transient peak and paid the
//! driver for mappings that lived a few hundred microseconds. This set is
//! allocated once per prefill pass, rewritten in place by every layer, and
//! dropped before the tail `final_norm` + `lm_head`, so it costs nothing once
//! decode starts. Same shape as `pegainfer-qwen35`'s `PrefillPassBuffers`
//! (#1240).
//!
//! Overwrite contract: every buffer below is fully written by the layer stage
//! that reads it, so no buffer needs clearing between layers. The two
//! exceptions are the Marlin expert outputs, whose GEMMs skip slots no token
//! routes to; `moe_nccl::forward_moe_layer_batch_into` clears them before each
//! GEMM, because `kimi_marlin_sum_topk_rows_f32` adds every slot. That
//! matches the decode path, which clears the same two buffers per layer.

use anyhow::Result;
use cudarc::driver::CudaSlice;
use pegainfer_kernels::ops::KIMI_K2_EXPERT_INTERMEDIATE;
use pegainfer_kernels::ops::KIMI_K2_HIDDEN;
use pegainfer_kernels::ops::KIMI_K2_MLA_KV_LORA_RANK;
use pegainfer_kernels::ops::KIMI_K2_MLA_Q_HEAD_DIM;
use pegainfer_kernels::ops::KIMI_K2_MLA_QKV_A_OUT;
use pegainfer_kernels::ops::KIMI_K2_MLA_ROPE_DIM;
use pegainfer_kernels::ops::KIMI_K2_MLA_V_HEAD_DIM;
use pegainfer_kernels::ops::KIMI_K2_Q_LORA_RANK;
use pegainfer_kernels::ops::KIMI_K2_ROUTED_EXPERTS;
use pegainfer_kernels::ops::KIMI_K2_TOPK;
use pegainfer_kernels::ops::KimiMarlinRouteWorkspace;
use pegainfer_kernels::ops::KimiMarlinWna16Workspace;
use pegainfer_kernels::tensor::DeviceContext;
use pegainfer_kernels::tensor::GpuTensor;
use pegainfer_kernels::tensor::HiddenStates;

use super::KimiMoeForwardCache;
use super::MARLIN_W13_OUT_DIM;
use super::kimi_marlin_block_size;
use crate::config::KimiLocalDims;
use crate::runner::moe_deepep::KimiMoeDeepEpPrefill;

/// Everything one prefill pass reuses across its layers.
///
/// Live range: created after the embedding all-reduce, dropped before the
/// last-row `lm_head`, so a decode step never sees it.
pub(crate) struct KimiPrefillPassBuffers {
    /// Attention `o_proj` output, layer-0 dense `down_proj` output, and MoE
    /// shared-expert output. The three never overlap: the dense MLP lives in
    /// layer 0 only, and inside a MoE layer the shared expert is the only
    /// writer. Fully overwritten by whichever stage owns it.
    pub(crate) projected: GpuTensor<KIMI_K2_HIDDEN>,
    pub(crate) mla: KimiPrefillMlaBuffers,
    /// Allocated on the first MoE layer, so the layer-0 dense MLP's own
    /// `gate_up`/`activated` never share the peak with it. Reused by the
    /// remaining 60 layers.
    pub(crate) moe: Option<KimiPrefillMoeBuffers>,
}

impl KimiPrefillPassBuffers {
    pub(crate) fn new(
        ctx: &DeviceContext,
        seq_len: usize,
        cached_tokens: usize,
        dims: &KimiLocalDims,
        kv_b_out: usize,
    ) -> Result<Self> {
        Ok(Self {
            projected: GpuTensor::zeros(ctx, seq_len)?,
            mla: KimiPrefillMlaBuffers::new(ctx, seq_len, cached_tokens, dims, kv_b_out)?,
            moe: None,
        })
    }
}

/// MLA-stage scratch for one prefill layer. Every field is rewritten from
/// scratch by the same layer that reads it; `k_cache`/`v_cache` rows are all
/// filled each layer (the cached prefix by `kimi_mla_assemble_cached_kv_rt`,
/// the suffix by `kimi_mla_rope_assemble_prefill_rt`) before FlashInfer reads
/// `kv_len` rows.
pub(crate) struct KimiPrefillMlaBuffers {
    pub(crate) qkv_a: GpuTensor<KIMI_K2_MLA_QKV_A_OUT>,
    pub(crate) q_a: GpuTensor<KIMI_K2_Q_LORA_RANK>,
    pub(crate) q_a_normed: GpuTensor<KIMI_K2_Q_LORA_RANK>,
    pub(crate) compressed_kv: GpuTensor<KIMI_K2_MLA_KV_LORA_RANK>,
    pub(crate) k_rope: GpuTensor<KIMI_K2_MLA_ROPE_DIM>,
    pub(crate) compressed_normed: GpuTensor<KIMI_K2_MLA_KV_LORA_RANK>,
    pub(crate) append_kpe: GpuTensor<KIMI_K2_MLA_ROPE_DIM>,
    pub(crate) q_proj: HiddenStates,
    pub(crate) kv_b: HiddenStates,
    /// `kv_len * local_heads * KIMI_K2_MLA_Q_HEAD_DIM` bf16.
    pub(crate) k_cache: CudaSlice<half::bf16>,
    /// `kv_len * local_heads * KIMI_K2_MLA_V_HEAD_DIM` bf16.
    pub(crate) v_cache: CudaSlice<half::bf16>,
    pub(crate) q_attn: HiddenStates,
    pub(crate) attn_out: HiddenStates,
    /// Prefix-cache hit only. A cold prefill leaves both `None` and pays no
    /// extra memory.
    pub(crate) cached_kv: Option<KimiPrefillCachedKvBuffers>,
}

impl KimiPrefillMlaBuffers {
    fn new(
        ctx: &DeviceContext,
        seq_len: usize,
        cached_tokens: usize,
        dims: &KimiLocalDims,
        kv_b_out: usize,
    ) -> Result<Self> {
        let kv_len = cached_tokens + seq_len;
        let cached_kv = if cached_tokens > 0 {
            Some(KimiPrefillCachedKvBuffers {
                ckv_gathered: GpuTensor::zeros(ctx, cached_tokens)?,
                kv_b_cached: HiddenStates::zeros(ctx, kv_b_out, cached_tokens)?,
            })
        } else {
            None
        };
        Ok(Self {
            qkv_a: GpuTensor::zeros(ctx, seq_len)?,
            q_a: GpuTensor::zeros(ctx, seq_len)?,
            q_a_normed: GpuTensor::zeros(ctx, seq_len)?,
            compressed_kv: GpuTensor::zeros(ctx, seq_len)?,
            k_rope: GpuTensor::zeros(ctx, seq_len)?,
            compressed_normed: GpuTensor::zeros(ctx, seq_len)?,
            append_kpe: GpuTensor::zeros(ctx, seq_len)?,
            q_proj: HiddenStates::zeros(ctx, dims.q_proj_out, seq_len)?,
            kv_b: HiddenStates::zeros(ctx, kv_b_out, seq_len)?,
            k_cache: ctx
                .stream
                .alloc_zeros(kv_len * dims.local_heads * KIMI_K2_MLA_Q_HEAD_DIM)?,
            v_cache: ctx
                .stream
                .alloc_zeros(kv_len * dims.local_heads * KIMI_K2_MLA_V_HEAD_DIM)?,
            q_attn: HiddenStates::zeros(ctx, dims.q_proj_out, seq_len)?,
            attn_out: HiddenStates::zeros(ctx, dims.o_proj_in, seq_len)?,
            cached_kv,
        })
    }
}

/// `gathered latent + decompressed kv_b` for the `cached_tokens` prefix, so a
/// prefix-cache hit decompresses the cached latent once per pass instead of
/// once per layer.
pub(crate) struct KimiPrefillCachedKvBuffers {
    pub(crate) ckv_gathered: GpuTensor<KIMI_K2_MLA_KV_LORA_RANK>,
    pub(crate) kv_b_cached: HiddenStates,
}

/// The two MoE backends keep different scratch: the NCCL path runs every
/// routed slot on every rank, DeepEP ships tokens through its own
/// per-rank prefill context.
pub(crate) enum KimiPrefillMoeBuffers {
    Nccl(Box<KimiPrefillNcclMoeBuffers>),
    DeepEp(Box<KimiPrefillDeepEpMoeBuffers>),
}

impl KimiPrefillMoeBuffers {
    /// First MoE layer (layer 1) allocates; every later MoE layer reuses.
    pub(crate) fn nccl<'a>(
        slot: &'a mut Option<Self>,
        ctx: &DeviceContext,
        seq_len: usize,
        moe: &KimiMoeForwardCache,
    ) -> Result<&'a mut KimiPrefillNcclMoeBuffers> {
        if slot.is_none() {
            *slot = Some(Self::Nccl(Box::new(KimiPrefillNcclMoeBuffers::new(
                ctx, seq_len, moe,
            )?)));
        }
        match slot {
            Some(Self::Nccl(buffers)) => Ok(buffers.as_mut()),
            Some(Self::DeepEp(_)) => {
                anyhow::bail!("Kimi TP8 prefill cannot reuse a DeepEP MoE buffer set")
            }
            None => unreachable!("MoE buffers were just allocated"),
        }
    }

    /// Same lazy contract as [`Self::nccl`], for the TP1/DP8 DeepEP path.
    pub(crate) fn deepep<'a>(
        slot: &'a mut Option<Self>,
        ctx: &DeviceContext,
        aux_ctx: &DeviceContext,
        seq_len: usize,
        ep_recv_tokens: usize,
        moe: &KimiMoeForwardCache,
    ) -> Result<&'a mut KimiPrefillDeepEpMoeBuffers> {
        if slot.is_none() {
            *slot = Some(Self::DeepEp(Box::new(KimiPrefillDeepEpMoeBuffers::new(
                ctx,
                aux_ctx,
                seq_len,
                ep_recv_tokens,
                moe,
            )?)));
        }
        match slot {
            Some(Self::DeepEp(buffers)) => Ok(buffers.as_mut()),
            Some(Self::Nccl(_)) => {
                anyhow::bail!("Kimi TP1 prefill cannot reuse an NCCL MoE buffer set")
            }
            None => unreachable!("MoE buffers were just allocated"),
        }
    }
}

/// TP8 MoE scratch: shared expert, router, Marlin routing/GEMM workspace and
/// the routed f32 sum buffer. Sizes come from the current rank's sharded
/// weights, so the TP8 and TP1 widths cannot be swapped silently.
pub(crate) struct KimiPrefillNcclMoeBuffers {
    pub(crate) shared_gate_up: HiddenStates,
    pub(crate) shared_activated: HiddenStates,
    pub(crate) router_logits: CudaSlice<f32>,
    pub(crate) router_topk_weight: CudaSlice<f32>,
    pub(crate) router_topk_idx: CudaSlice<i32>,
    pub(crate) route_workspace: KimiMarlinRouteWorkspace,
    pub(crate) marlin_workspace: KimiMarlinWna16Workspace,
    /// Cleared before every W13 GEMM: un-routed slots keep the previous
    /// layer's rows otherwise.
    pub(crate) w13_out: GpuTensor<MARLIN_W13_OUT_DIM>,
    pub(crate) activated: GpuTensor<KIMI_K2_EXPERT_INTERMEDIATE>,
    /// Cleared before every W2 GEMM, for the same reason as `w13_out`.
    pub(crate) expert_output: GpuTensor<KIMI_K2_HIDDEN>,
    pub(crate) routed_out_f32: CudaSlice<f32>,
}

impl KimiPrefillNcclMoeBuffers {
    fn new(ctx: &DeviceContext, seq_len: usize, moe: &KimiMoeForwardCache) -> Result<Self> {
        let route_elems = seq_len * KIMI_K2_TOPK;
        let marlin_block_size = kimi_marlin_block_size(seq_len);
        let route_workspace = KimiMarlinRouteWorkspace::new(ctx, seq_len, marlin_block_size)?;
        let marlin_workspace = KimiMarlinWna16Workspace::new(
            ctx,
            route_workspace.max_m_blocks,
            KIMI_K2_HIDDEN,
            marlin_block_size,
        )?;
        Ok(Self {
            shared_gate_up: HiddenStates::zeros(ctx, moe.shared_gate_up_proj.rows, seq_len)?,
            shared_activated: HiddenStates::zeros(ctx, moe.shared_down_proj.cols, seq_len)?,
            router_logits: ctx.stream.alloc_zeros(seq_len * KIMI_K2_ROUTED_EXPERTS)?,
            router_topk_weight: ctx.stream.alloc_zeros(seq_len * KIMI_K2_TOPK)?,
            router_topk_idx: ctx.stream.alloc_zeros(seq_len * KIMI_K2_TOPK)?,
            route_workspace,
            marlin_workspace,
            w13_out: GpuTensor::zeros(ctx, route_elems)?,
            activated: GpuTensor::zeros(ctx, route_elems)?,
            expert_output: GpuTensor::zeros(ctx, route_elems)?,
            routed_out_f32: ctx.stream.alloc_zeros(seq_len * KIMI_K2_HIDDEN)?,
        })
    }
}

/// TP1/DP8 MoE scratch: the shared expert and router buffers sit next to the
/// existing DeepEP prefill context, which owns the dispatch/combine buffers.
/// DeepEP only touches the tokens actually routed to this rank, so nothing
/// here needs clearing between layers.
pub(crate) struct KimiPrefillDeepEpMoeBuffers {
    pub(crate) shared_gate_up: HiddenStates,
    pub(crate) shared_activated: HiddenStates,
    pub(crate) router_logits: CudaSlice<f32>,
    pub(crate) router_topk_weight: CudaSlice<f32>,
    pub(crate) router_topk_idx: CudaSlice<i32>,
    pub(crate) deepep: KimiMoeDeepEpPrefill,
}

impl KimiPrefillDeepEpMoeBuffers {
    fn new(
        ctx: &DeviceContext,
        aux_ctx: &DeviceContext,
        seq_len: usize,
        ep_recv_tokens: usize,
        moe: &KimiMoeForwardCache,
    ) -> Result<Self> {
        Ok(Self {
            shared_gate_up: HiddenStates::zeros(ctx, moe.shared_gate_up_proj.rows, seq_len)?,
            shared_activated: HiddenStates::zeros(ctx, moe.shared_down_proj.cols, seq_len)?,
            // The router runs on the aux stream, so its buffers are allocated
            // there to keep the first use stream-ordered behind this alloc.
            router_logits: aux_ctx
                .stream
                .alloc_zeros(seq_len * KIMI_K2_ROUTED_EXPERTS)?,
            router_topk_weight: aux_ctx.stream.alloc_zeros(seq_len * KIMI_K2_TOPK)?,
            router_topk_idx: aux_ctx.stream.alloc_zeros(seq_len * KIMI_K2_TOPK)?,
            deepep: KimiMoeDeepEpPrefill::new(ctx, seq_len, ep_recv_tokens)?,
        })
    }
}
