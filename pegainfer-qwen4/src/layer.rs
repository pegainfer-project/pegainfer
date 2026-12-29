//! One decoder layer, stage by stage: the n-gram block on the one layer that
//! carries it, the attention hyper-connection mix, the token mixer (Gated
//! DeltaNet on the qwen35 kernels, or gated full attention on the qwen35 hd256
//! prefill), the scatter back into the stream, then the same around the MoE
//! block. A layer's state holds several sequences, one per slot: prefill walks
//! one sequence's prompt in its slot, whole or in chunks, and decode advances a
//! batch of slots by one token each.

use std::collections::BTreeSet;

use anyhow::Result;
use anyhow::bail;
use anyhow::ensure;
use cudarc::driver::CudaSlice;
use cudarc::driver::DevicePtrMut;
use cudarc::driver::sys::CUdevice_attribute;
use half::bf16;
use pegainfer_core::rope::RopeTableSpec;
use pegainfer_core::rope::precompute_rope;
use pegainfer_kernels::ops::GatedNormActivation;
use pegainfer_kernels::ops::GdrChunkwiseScratch35;
use pegainfer_kernels::ops::HcMixScratch;
use pegainfer_kernels::ops::Hd256Prefill;
use pegainfer_kernels::ops::PrefillPagedPlan;
use pegainfer_kernels::ops::add_batch_into;
use pegainfer_kernels::ops::attention_decode_via_prefill_hd256_into;
use pegainfer_kernels::ops::attention_prefill_hd256_into;
use pegainfer_kernels::ops::conv1d_decode_batch_into;
use pegainfer_kernels::ops::conv1d_prefill_batch_into;
use pegainfer_kernels::ops::copy_hidden_token_range_into;
use pegainfer_kernels::ops::gated_delta_rule_decode_batch_into;
use pegainfer_kernels::ops::gated_delta_rule_prefill_chunkwise_into;
use pegainfer_kernels::ops::gemm_into_checked;
use pegainfer_kernels::ops::hc_mix_into;
use pegainfer_kernels::ops::hc_scatter_add_into;
use pegainfer_kernels::ops::ple_block_into;
use pegainfer_kernels::ops::qsa_indexer_block_scores_into;
use pegainfer_kernels::ops::qsa_indexer_select_into;
use pegainfer_kernels::ops::qsa_sparse_attention_into;
use pegainfer_kernels::ops::rms_norm_gated_batch_into;
use pegainfer_kernels::paged_kv::PagedKvLayout;
use pegainfer_kernels::tensor::DeviceContext;
use pegainfer_kernels::tensor::DeviceVec;
use pegainfer_kernels::tensor::HiddenStates;

use crate::moe::MoeTrace;
use crate::moe::moe_prefill;
use crate::weights::DecoderLayer;
use crate::weights::FullAttention;
use crate::weights::GatedDeltaNet;
use crate::weights::Geometry;
use crate::weights::HyperConnection;
use crate::weights::Mixer;
use crate::weights::PleBlock;

/// Tokens per page of the attention layers' K/V, the size every FlashInfer
/// caller in the tree uses.
const KV_PAGE: usize = 16;

/// The attention layers' cos/sin tables, `[positions * rotary_dim]` half split,
/// frequencies spaced over the rotated dims as the reference spaces them.
pub struct Rope {
    pub cos: DeviceVec,
    pub sin: DeviceVec,
}

impl Rope {
    pub fn new(ctx: &DeviceContext, g: &Geometry, positions: usize) -> Result<Self> {
        let (cos, sin) = precompute_rope(
            ctx,
            &RopeTableSpec {
                rotary_dim: g.rotary_dim,
                frequency_dim: g.rotary_dim,
                max_seq_len: positions,
                theta: g.rope_theta,
            },
        )?;
        Ok(Self { cos, sin })
    }
}

/// What a Gated DeltaNet layer carries from one token to the next.
pub struct GdnState {
    /// The previous `conv_kernel - 1` inputs per channel, oldest first.
    pub conv: DeviceVec,
    /// `[value_heads, key_dim, value_dim]` f32.
    pub recurrent: CudaSlice<f32>,
}

/// The K/V of every slot in one paged pool, in the one layer format the hd256
/// kernels read, so one plan covers a batch: a slot owns `capacity` tokens'
/// worth of pages, starting at [`Self::first_page`].
pub struct KvPool {
    pub pool: CudaSlice<bf16>,
    pub layout: PagedKvLayout,
    /// Tokens one slot holds.
    pub capacity: usize,
    /// Tokens written so far per slot; a slot's next token lands at its length.
    pub lens: Vec<usize>,
    /// Every token's fused indexer projection per slot, `[capacity,
    /// indexer_width]`: past the dense range the indexer pools and scores the
    /// keys from token 0 on every pass.
    pub indexer: Vec<HiddenStates>,
    /// The card's SM count, which the indexer's score pass splits its grid by.
    pub sms: usize,
}

impl KvPool {
    pub fn first_page(&self, slot: usize) -> usize {
        slot * self.capacity.div_ceil(KV_PAGE).max(1)
    }

    /// The pages holding the first `kv_len` tokens of `slot`.
    fn pages(&self, slot: usize, kv_len: usize) -> Result<Vec<i32>> {
        let first = self.first_page(slot);
        Ok((first..first + kv_len.div_ceil(KV_PAGE))
            .map(i32::try_from)
            .collect::<Result<_, _>>()?)
    }
}

/// The token mixer's state for every slot, zeroed.
pub enum MixerState {
    Linear(Vec<GdnState>),
    Full(KvPool),
}

impl MixerState {
    pub fn new(
        ctx: &DeviceContext,
        g: &Geometry,
        mixer: &Mixer,
        slots: usize,
        capacity: usize,
    ) -> Result<Self> {
        Ok(match mixer {
            Mixer::Linear(_) => Self::Linear(
                (0..slots)
                    .map(|_| -> Result<GdnState> {
                        Ok(GdnState {
                            conv: DeviceVec::zeros(ctx, g.qkv_width() * (g.conv_kernel - 1))?,
                            recurrent: ctx
                                .stream
                                .alloc_zeros(g.value_heads * g.key_dim * g.value_dim)?,
                        })
                    })
                    .collect::<Result<_>>()?,
            ),
            Mixer::Full(_) => {
                let layout = PagedKvLayout::new(1, g.kv_heads, g.head_dim, KV_PAGE);
                let pages = slots * capacity.div_ceil(KV_PAGE).max(1);
                let sms = ctx
                    .ctx
                    .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
                Self::Full(KvPool {
                    pool: ctx.stream.alloc_zeros(pages * layout.page_stride)?,
                    layout,
                    capacity,
                    lens: vec![0; slots],
                    indexer: (0..slots)
                        .map(|_| HiddenStates::zeros(ctx, g.indexer_width(), capacity))
                        .collect::<Result<_>>()?,
                    sms: usize::try_from(sms)?,
                })
            }
        })
    }

    fn slots(&self) -> usize {
        match self {
            Self::Linear(states) => states.len(),
            Self::Full(kv) => kv.lens.len(),
        }
    }
}

/// What the n-gram block carries from one token to the next: the tokens its
/// hash still looks back at, and the block inputs of the rows its dilated conv
/// still reads. The conv kernel takes a whole sequence with a zero state in
/// front of it, so a pass recomputes those rows from their inputs and keeps
/// the output rows after them; the block is a per row map before the conv, so
/// the recomputed rows are the rows the conv saw.
pub struct PleState {
    /// The last `context` tokens, oldest first.
    pub history: Vec<i64>,
    /// The last `conv_state` rows' stream, key and value inputs, oldest first;
    /// `rows` of them are live.
    pub stream: HiddenStates,
    pub key: HiddenStates,
    pub value: HiddenStates,
    pub rows: usize,
}

impl PleState {
    fn new(ctx: &DeviceContext, g: &Geometry, ple: &PleBlock) -> Result<Self> {
        let rows = ple.geometry.conv_state();
        Ok(Self {
            history: Vec::new(),
            stream: HiddenStates::zeros(ctx, g.stream_width(), rows)?,
            key: HiddenStates::zeros(ctx, g.stream_width(), rows)?,
            value: HiddenStates::zeros(ctx, g.hidden, rows)?,
            rows: 0,
        })
    }
}

/// One layer's state for `slots` sequences, each `capacity` tokens at most.
pub struct LayerState {
    pub mixer: MixerState,
    /// Per slot, on the layer that carries the n-gram block.
    pub ple: Option<Vec<PleState>>,
}

impl LayerState {
    pub fn new(
        ctx: &DeviceContext,
        g: &Geometry,
        layer: &DecoderLayer,
        slots: usize,
        capacity: usize,
    ) -> Result<Self> {
        let ple = layer
            .ple
            .as_ref()
            .map(|ple| {
                (0..slots)
                    .map(|_| PleState::new(ctx, g, ple))
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?;
        Ok(Self {
            mixer: MixerState::new(ctx, g, &layer.mixer, slots, capacity)?,
            ple,
        })
    }

    /// Return `slot` to the fresh state a prompt starts from, for the next
    /// sequence that takes it.
    pub fn reset(&mut self, ctx: &DeviceContext, slot: usize) -> Result<()> {
        self.check_slots(&[slot])?;
        match &mut self.mixer {
            MixerState::Linear(states) => {
                let state = &mut states[slot];
                ctx.stream.memset_zeros(&mut state.conv.data)?;
                ctx.stream.memset_zeros(&mut state.recurrent)?;
            }
            MixerState::Full(kv) => kv.lens[slot] = 0,
        }
        if let Some(states) = &mut self.ple {
            states[slot].history.clear();
            states[slot].rows = 0;
        }
        Ok(())
    }

    /// `slots` must be distinct slots of this state.
    pub(crate) fn check_slots(&self, slots: &[usize]) -> Result<()> {
        let held = self.mixer.slots();
        ensure!(
            slots.iter().all(|&slot| slot < held),
            "slots {slots:?} reach past the {held} the state holds"
        );
        ensure!(
            slots.iter().collect::<BTreeSet<_>>().len() == slots.len(),
            "slots {slots:?} repeat"
        );
        Ok(())
    }
}

pub struct GdnTrace {
    pub qkv: HiddenStates,
    pub z: HiddenStates,
    pub b: HiddenStates,
    pub a: HiddenStates,
    pub core: HiddenStates,
    pub normed: HiddenStates,
}

pub struct AttentionTrace {
    pub q_proj: HiddenStates,
    pub k_proj: HiddenStates,
    pub v_proj: HiddenStates,
    /// Q after the `(1 + w)` norm and the partial RoPE, `[rows, heads * head_dim]`.
    pub q_prepped: HiddenStates,
    /// The attention output times the sigmoid gate, `o_proj`'s input.
    pub gated: HiddenStates,
    /// The indexer's fused projection, its query heads and then its key head.
    pub indexer_qk: HiddenStates,
}

impl AttentionTrace {
    pub(crate) fn new(ctx: &DeviceContext, g: &Geometry, rows: usize) -> Result<Self> {
        Ok(Self {
            q_proj: HiddenStates::uninit(ctx, g.q_width(), rows)?,
            k_proj: HiddenStates::uninit(ctx, g.kv_width(), rows)?,
            v_proj: HiddenStates::uninit(ctx, g.kv_width(), rows)?,
            q_prepped: HiddenStates::uninit(ctx, g.attn_width(), rows)?,
            gated: HiddenStates::uninit(ctx, g.attn_width(), rows)?,
            indexer_qk: HiddenStates::uninit(ctx, g.indexer_width(), rows)?,
        })
    }
}

pub enum MixerTrace {
    Linear(GdnTrace),
    Full(AttentionTrace),
}

pub struct PleTrace {
    /// The gathered n-gram rows, `[rows, ple_embed]`.
    pub embeds: HiddenStates,
    pub key: HiddenStates,
    pub value: HiddenStates,
    /// The block's output, added onto the stream.
    pub out: HiddenStates,
    /// The stream after the addition, what the attention mix reads.
    pub stream: HiddenStates,
}

/// Every stage of one layer forward, kept for the reference gate.
pub struct LayerTrace {
    pub ple: Option<PleTrace>,
    pub attn_mixed: HiddenStates,
    pub attn_inject: HiddenStates,
    pub mixer: MixerTrace,
    pub attn_out: HiddenStates,
    pub stream_after_attn: HiddenStates,
    pub mlp_mixed: HiddenStates,
    pub mlp_inject: HiddenStates,
    pub moe: MoeTrace,
    pub stream_out: HiddenStates,
}

pub(crate) fn mix(
    ctx: &DeviceContext,
    g: &Geometry,
    hc: &HyperConnection,
    stream: &HiddenStates,
) -> Result<(HiddenStates, HiddenStates)> {
    let rows = stream.seq_len;
    let mut scratch = HcMixScratch::new(ctx, rows, g.hidden, g.hc_count, g.hc_lowrank, true)?;
    let mut mixed = HiddenStates::uninit(ctx, g.hidden, rows)?;
    let mut inject = HiddenStates::uninit(ctx, g.hc_count, rows)?;
    hc_mix_into(
        ctx,
        &hc.norm,
        &hc.down,
        &hc.up,
        hc.inject.as_ref(),
        stream,
        g.hc_count,
        g.rms_eps,
        &mut scratch,
        &mut mixed,
        Some(&mut inject),
    )?;
    Ok((mixed, inject))
}

/// The n-gram rows of `ids` gathered on the host and their two projections.
fn ple_project(
    ctx: &DeviceContext,
    g: &Geometry,
    ple: &PleBlock,
    row_ids: &[i64],
    rows: usize,
) -> Result<(HiddenStates, HiddenStates, HiddenStates)> {
    let gathered = ple.rows.gather(row_ids)?;
    let embeds = HiddenStates::from_host(ctx, &gathered, g.ple_embed, rows)?;
    let mut key = HiddenStates::uninit(ctx, g.stream_width(), rows)?;
    gemm_into_checked(ctx, &ple.key_proj, &embeds, &mut key)?;
    let mut value = HiddenStates::uninit(ctx, g.hidden, rows)?;
    gemm_into_checked(ctx, &ple.value_proj, &embeds, &mut value)?;
    Ok((embeds, key, value))
}

/// The block over `rows` rows whose inputs are given, with the zero conv state
/// in front; returns the block output.
fn ple_block(
    ctx: &DeviceContext,
    g: &Geometry,
    ple: &PleBlock,
    stream: &HiddenStates,
    key: &HiddenStates,
    value: &HiddenStates,
    rows: usize,
) -> Result<HiddenStates> {
    let mut out = HiddenStates::uninit(ctx, g.stream_width(), rows)?;
    let mut workspace: CudaSlice<bf16> = ctx.alloc_uninit(ple.geometry.workspace_len(rows))?;
    ple_block_into(
        ctx,
        &ple.geometry,
        &stream.data,
        &key.data,
        &value.data,
        &ple.norm_key.data,
        &ple.norm_query.data,
        &ple.norm_conv.data,
        &ple.conv_weight.data,
        rows,
        &mut out.data,
        &mut workspace,
    )?;
    Ok(out)
}

/// Keep the last `conv_state` rows of the block inputs and the last `context`
/// tokens for the next step.
fn ple_remember(
    ctx: &DeviceContext,
    ple: &PleBlock,
    state: &mut PleState,
    ids: &[i64],
    stream: &HiddenStates,
    key: &HiddenStates,
    value: &HiddenStates,
) -> Result<()> {
    let rows = stream.seq_len;
    let keep = rows.min(ple.geometry.conv_state());
    copy_hidden_token_range_into(ctx, stream, rows - keep, &mut state.stream, 0, keep)?;
    copy_hidden_token_range_into(ctx, key, rows - keep, &mut state.key, 0, keep)?;
    copy_hidden_token_range_into(ctx, value, rows - keep, &mut state.value, 0, keep)?;
    state.rows = keep;
    let context = ple.hasher.context();
    state.history = ids[ids.len().saturating_sub(context)..].to_vec();
    Ok(())
}

/// The n-gram block over the next tokens of each `(slot, tokens)` run on the
/// slot's carried state, the runs' rows stacked in order: the hash sees the
/// slot's remembered tokens, the rows of every run are gathered and projected
/// together, and the block runs per slot over the remembered rows plus the new
/// ones, keeping the new output rows. Returns the block's stages and the
/// stream with the block added.
fn ple_forward(
    ctx: &DeviceContext,
    g: &Geometry,
    ple: &PleBlock,
    states: &mut [PleState],
    runs: &[(usize, &[u32])],
    stream_in: &HiddenStates,
) -> Result<PleTrace> {
    let rows = stream_in.seq_len;
    let heads = ple.hasher.heads();
    let mut histories = Vec::with_capacity(runs.len());
    let mut row_ids = Vec::with_capacity(rows * heads);
    for &(slot, ids) in runs {
        let mut history = states[slot].history.clone();
        let carried = history.len();
        history.extend(ids.iter().map(|&id| i64::from(id)));
        row_ids.extend_from_slice(&ple.hasher.ids(&history)[carried * heads..]);
        histories.push(history);
    }
    let (embeds, key, value) = ple_project(ctx, g, ple, &row_ids, rows)?;
    let mut out = HiddenStates::uninit(ctx, g.stream_width(), rows)?;
    let mut row = 0;
    for (&(slot, ids), history) in runs.iter().zip(&histories) {
        let state = &mut states[slot];
        let (carried, new) = (state.rows, ids.len());
        let total = carried + new;
        let mut all_stream = HiddenStates::uninit(ctx, g.stream_width(), total)?;
        let mut all_key = HiddenStates::uninit(ctx, g.stream_width(), total)?;
        let mut all_value = HiddenStates::uninit(ctx, g.hidden, total)?;
        // A fresh slot carries nothing, and the copy refuses zero rows.
        if carried > 0 {
            copy_hidden_token_range_into(ctx, &state.stream, 0, &mut all_stream, 0, carried)?;
            copy_hidden_token_range_into(ctx, &state.key, 0, &mut all_key, 0, carried)?;
            copy_hidden_token_range_into(ctx, &state.value, 0, &mut all_value, 0, carried)?;
        }
        copy_hidden_token_range_into(ctx, stream_in, row, &mut all_stream, carried, new)?;
        copy_hidden_token_range_into(ctx, &key, row, &mut all_key, carried, new)?;
        copy_hidden_token_range_into(ctx, &value, row, &mut all_value, carried, new)?;
        let all_out = ple_block(ctx, g, ple, &all_stream, &all_key, &all_value, total)?;
        copy_hidden_token_range_into(ctx, &all_out, carried, &mut out, row, new)?;
        ple_remember(ctx, ple, state, history, &all_stream, &all_key, &all_value)?;
        row += new;
    }
    let mut stream = HiddenStates::uninit(ctx, g.stream_width(), rows)?;
    add_batch_into(ctx, stream_in, &out, &mut stream)?;
    Ok(PleTrace {
        embeds,
        key,
        value,
        out,
        stream,
    })
}

/// The n-gram block of a decode step, on the layer that carries it: one token
/// in each of `slots`.
pub(crate) fn ple_decode(
    ctx: &DeviceContext,
    g: &Geometry,
    w: &DecoderLayer,
    state: &mut LayerState,
    slots: &[usize],
    ids: &[u32],
    stream_in: &HiddenStates,
) -> Result<Option<PleTrace>> {
    match (&w.ple, state.ple.as_mut()) {
        (Some(ple), Some(states)) => {
            let runs: Vec<(usize, &[u32])> = slots.iter().copied().zip(ids.chunks(1)).collect();
            ple_forward(ctx, g, ple, states, &runs, stream_in).map(Some)
        }
        (None, None) => Ok(None),
        _ => bail!("the layer state was built for the other PLE shape"),
    }
}

/// The four GDN projections of one block input.
fn gdn_project(
    ctx: &DeviceContext,
    g: &Geometry,
    w: &GatedDeltaNet,
    mixed: &HiddenStates,
) -> Result<(HiddenStates, HiddenStates, HiddenStates, HiddenStates)> {
    let rows = mixed.seq_len;
    let mut qkv = HiddenStates::uninit(ctx, g.qkv_width(), rows)?;
    gemm_into_checked(ctx, &w.in_proj_qkv, mixed, &mut qkv)?;
    let mut z_proj = HiddenStates::uninit(ctx, g.value_width(), rows)?;
    gemm_into_checked(ctx, &w.in_proj_z, mixed, &mut z_proj)?;
    let mut b_proj = HiddenStates::uninit(ctx, g.value_heads, rows)?;
    gemm_into_checked(ctx, &w.in_proj_b, mixed, &mut b_proj)?;
    let mut a_proj = HiddenStates::uninit(ctx, g.value_heads, rows)?;
    gemm_into_checked(ctx, &w.in_proj_a, mixed, &mut a_proj)?;
    Ok((qkv, z_proj, b_proj, a_proj))
}

/// The gated norm and `out_proj` that close the GDN block.
fn gdn_finish(
    ctx: &DeviceContext,
    g: &Geometry,
    w: &GatedDeltaNet,
    core: &HiddenStates,
    z_proj: &HiddenStates,
) -> Result<(HiddenStates, HiddenStates)> {
    let rows = core.seq_len;
    let mut normed = HiddenStates::uninit(ctx, g.value_width(), rows)?;
    rms_norm_gated_batch_into(
        ctx,
        core,
        &w.norm_weight,
        z_proj,
        &mut normed,
        g.value_heads,
        g.value_dim,
        g.rms_eps,
        GatedNormActivation::Sigmoid,
    );
    let mut out = HiddenStates::uninit(ctx, g.hidden, rows)?;
    gemm_into_checked(ctx, &w.out_proj, &normed, &mut out)?;
    Ok((normed, out))
}

/// The Gated DeltaNet block over a prompt, reading and leaving the state;
/// returns its stages and the `out_proj` output.
fn gdn_prefill(
    ctx: &DeviceContext,
    g: &Geometry,
    w: &GatedDeltaNet,
    state: &mut GdnState,
    mixed: &HiddenStates,
) -> Result<(GdnTrace, HiddenStates)> {
    let rows = mixed.seq_len;
    let (qkv, z_proj, b_proj, a_proj) = gdn_project(ctx, g, w, mixed)?;
    let mut qkv_conv = HiddenStates::uninit(ctx, g.qkv_width(), rows)?;
    conv1d_prefill_batch_into(
        ctx,
        &qkv,
        &w.conv_weight,
        &mut state.conv.data,
        &mut qkv_conv,
        g.conv_kernel,
    );
    let mut scratch =
        GdrChunkwiseScratch35::from_dims(ctx, g.value_heads, g.key_dim, g.value_dim, rows)?;
    let mut core = HiddenStates::uninit(ctx, g.value_width(), rows)?;
    gated_delta_rule_prefill_chunkwise_into(
        ctx,
        &qkv_conv,
        &b_proj,
        &a_proj,
        &w.dt_bias,
        &w.a_log,
        &mut state.recurrent,
        &mut scratch,
        &mut core,
        g.key_heads,
        g.value_heads,
        g.key_dim,
        g.value_dim,
    )?;
    let (normed, out) = gdn_finish(ctx, g, w, &core, &z_proj)?;
    Ok((
        GdnTrace {
            qkv,
            z: z_proj,
            b: b_proj,
            a: a_proj,
            core,
            normed,
        },
        out,
    ))
}

/// The addresses of a decode batch's GDN states, one row per slot, as the
/// decode kernels read them.
pub(crate) struct GdnPointers {
    conv: CudaSlice<u64>,
    recurrent: CudaSlice<u64>,
}

impl GdnPointers {
    pub(crate) fn new(ctx: &DeviceContext, batch: usize) -> Result<Self> {
        Ok(Self {
            conv: ctx.alloc_uninit(batch)?,
            recurrent: ctx.alloc_uninit(batch)?,
        })
    }

    pub(crate) fn point_at(
        &mut self,
        ctx: &DeviceContext,
        states: &mut [GdnState],
        slots: &[usize],
    ) -> Result<()> {
        let mut conv = Vec::with_capacity(slots.len());
        let mut recurrent = Vec::with_capacity(slots.len());
        for &slot in slots {
            let state = &mut states[slot];
            conv.push(state.conv.data.device_ptr_mut(&ctx.stream).0);
            recurrent.push(state.recurrent.device_ptr_mut(&ctx.stream).0);
        }
        ctx.stream.memcpy_htod(&conv, &mut self.conv)?;
        ctx.stream.memcpy_htod(&recurrent, &mut self.recurrent)?;
        Ok(())
    }
}

/// The Gated DeltaNet block for one token in each slot `states` points at, on
/// its carried state: the decode kernels take one row per request and reach its
/// state through a pointer per request.
pub(crate) fn gdn_decode(
    ctx: &DeviceContext,
    g: &Geometry,
    w: &GatedDeltaNet,
    states: &GdnPointers,
    mixed: &HiddenStates,
) -> Result<(GdnTrace, HiddenStates)> {
    let batch = mixed.seq_len;
    let (qkv, z_proj, b_proj, a_proj) = gdn_project(ctx, g, w, mixed)?;
    let mut qkv_conv = HiddenStates::uninit(ctx, g.qkv_width(), batch)?;
    conv1d_decode_batch_into(
        ctx,
        &qkv,
        &w.conv_weight,
        &states.conv,
        &mut qkv_conv,
        g.conv_kernel,
    );
    let mut core = HiddenStates::uninit(ctx, g.value_width(), batch)?;
    gated_delta_rule_decode_batch_into(
        ctx,
        &qkv_conv,
        &b_proj,
        &a_proj,
        &w.dt_bias,
        &w.a_log,
        &states.recurrent,
        &mut core,
        batch,
        g.key_heads,
        g.value_heads,
        g.key_dim,
        g.value_dim,
    );
    let (normed, out) = gdn_finish(ctx, g, w, &core, &z_proj)?;
    Ok((
        GdnTrace {
            qkv,
            z: z_proj,
            b: b_proj,
            a: a_proj,
            core,
            normed,
        },
        out,
    ))
}

/// Dense causal attention stands in for the reference's QSA, whose selection
/// keeps every causal key while the visible prefix fits its budget, so it
/// equals it up to that length and no further.
fn check_reach(g: &Geometry, kv: &KvPool, rope: &Rope, kv_len: usize) -> Result<()> {
    ensure!(
        kv_len <= kv.capacity,
        "a K/V slot holds {} tokens, the sequence reaches {kv_len}",
        kv.capacity
    );
    let covered = rope.cos.len / g.rotary_dim;
    ensure!(
        kv_len <= covered,
        "the RoPE table covers {covered} positions, the sequence reaches {kv_len}"
    );
    Ok(())
}

/// The attention's projections of `mixed`, and the indexer's fused one.
fn attention_project(
    ctx: &DeviceContext,
    w: &FullAttention,
    mixed: &HiddenStates,
    out: &mut AttentionTrace,
) -> Result<()> {
    gemm_into_checked(ctx, &w.q_proj, mixed, &mut out.q_proj)?;
    gemm_into_checked(ctx, &w.k_proj, mixed, &mut out.k_proj)?;
    gemm_into_checked(ctx, &w.v_proj, mixed, &mut out.v_proj)?;
    gemm_into_checked(ctx, &w.indexer.qk_proj, mixed, &mut out.indexer_qk)
}

/// `o_proj` of the gated attention output, which closes the attention block.
pub(crate) fn attention_finish(
    ctx: &DeviceContext,
    g: &Geometry,
    w: &FullAttention,
    gated: &HiddenStates,
) -> Result<HiddenStates> {
    let mut out = HiddenStates::uninit(ctx, g.hidden, gated.seq_len)?;
    gemm_into_checked(ctx, &w.o_proj, gated, &mut out)?;
    Ok(out)
}

/// Rows past the dense range whose selection runs at once, which bounds the
/// score and mask buffers of a long prompt.
const SPARSE_CHUNK: usize = 256;

/// Run QSA for positions `first..end` in `slot`, writing to `gated` starting
/// at `row`. The slot's indexer and K/V caches must hold every token before `end`.
#[allow(clippy::too_many_arguments)]
fn attention_sparse(
    ctx: &DeviceContext,
    g: &Geometry,
    w: &FullAttention,
    rope: &Rope,
    kv: &KvPool,
    slot: usize,
    row: usize,
    (first, end): (usize, usize),
    q_proj: &HiddenStates,
    q_prepped: &HiddenStates,
    gated: &mut HiddenStates,
) -> Result<()> {
    let mut at = first;
    while at < end {
        let stop = (at + SPARSE_CHUNK).min(end);
        let rows = stop - at;
        let selection = qsa_select(ctx, g, w, rope, &kv.indexer[slot], kv.sms, at, stop)?;
        qsa_sparse_attention_into(
            ctx,
            q_proj,
            q_prepped,
            row + (at - first),
            rows,
            at,
            &kv.pool,
            &kv.layout,
            kv.first_page(slot),
            &selection.mask,
            stop,
            g.heads,
            g.kv_heads,
            gated,
        )?;
        at = stop;
    }
    Ok(())
}

/// The indexer's choice for the rows at positions `first..end` of one sequence.
pub struct Selection {
    /// `[end - first, end]` bytes, 1 where a row keeps a token.
    pub mask: CudaSlice<u8>,
    /// `[end - first, blocks]` block scores; a row's entries past its own
    /// complete blocks are unwritten.
    pub scores: CudaSlice<f32>,
    pub blocks: usize,
}

/// What the indexer selects for the rows at positions `first..end` of the
/// sequence whose fused indexer projection, from token 0, is `fused`. `sms` is
/// the card's SM count.
#[allow(clippy::too_many_arguments)]
pub fn qsa_select(
    ctx: &DeviceContext,
    g: &Geometry,
    w: &FullAttention,
    rope: &Rope,
    fused: &HiddenStates,
    sms: usize,
    first: usize,
    end: usize,
) -> Result<Selection> {
    ensure!(
        first < end && end <= fused.seq_len && fused.hidden_dim == g.indexer_width(),
        "the indexer selects rows {first}..{end} over {} rows of {} wide projections",
        fused.seq_len,
        fused.hidden_dim
    );
    let rows = end - first;
    let positions: Vec<i32> = (first..end).map(i32::try_from).collect::<Result<_, _>>()?;
    let visible: Vec<i32> = (first + 1..=end)
        .map(i32::try_from)
        .collect::<Result<_, _>>()?;
    let positions: CudaSlice<i32> = ctx.stream.clone_htod(&positions)?;
    let visible: CudaSlice<i32> = ctx.stream.clone_htod(&visible)?;
    let blocks = end / g.indexer_compress_ratio;
    let mut scores = ctx.alloc_uninit::<f32>(rows * blocks)?;
    let mut pooled = ctx.alloc_uninit::<bf16>(blocks * g.indexer_head_dim)?;
    qsa_indexer_block_scores_into(
        ctx,
        &fused.data,
        &w.indexer.q_norm.data,
        &w.indexer.k_norm.data,
        &rope.cos,
        &rope.sin,
        &positions,
        &visible,
        end,
        sms,
        &mut scores,
        blocks,
        &mut pooled,
        g.rms_eps,
    )?;
    let mut mask = ctx.alloc_uninit::<u8>(rows * end)?;
    qsa_indexer_select_into(
        ctx,
        &scores,
        blocks,
        &positions,
        g.indexer_budget,
        end,
        &mut mask,
    )?;
    Ok(Selection {
        mask,
        scores,
        blocks,
    })
}

/// Append the whole chunk to the slot's K/V cache. Dense attention fills
/// the output while all causal keys fit the QSA budget, and QSA fills the tail.
fn attention_prefill(
    ctx: &DeviceContext,
    g: &Geometry,
    w: &FullAttention,
    rope: &Rope,
    kv: &mut KvPool,
    slot: usize,
    mixed: &HiddenStates,
) -> Result<(AttentionTrace, HiddenStates)> {
    let rows = mixed.seq_len;
    let start = kv.lens[slot];
    let kv_len = start + rows;
    let dense_rows = g.dense_attention_rows().saturating_sub(start).min(rows);
    check_reach(g, kv, rope, kv_len)?;
    let mut trace = AttentionTrace::new(ctx, g, rows)?;
    attention_project(ctx, w, mixed, &mut trace)?;
    copy_hidden_token_range_into(
        ctx,
        &trace.indexer_qk,
        0,
        &mut kv.indexer[slot],
        start,
        rows,
    )?;
    let pages = kv.pages(slot, kv_len)?;
    attention_prefill_hd256_into(
        ctx,
        &trace.q_proj,
        &trace.k_proj,
        &trace.v_proj,
        &w.q_norm,
        &w.k_norm,
        &rope.cos,
        &rope.sin,
        &kv.pool,
        &kv.layout,
        0,
        Hd256Prefill::DensePrefix {
            pages: &pages,
            rows: dense_rows,
        },
        start,
        g.rotary_dim,
        g.rms_eps,
        &mut trace.q_prepped,
        &mut trace.gated,
    )?;
    kv.lens[slot] = kv_len;
    if dense_rows < rows {
        attention_sparse(
            ctx,
            g,
            w,
            rope,
            kv,
            slot,
            dense_rows,
            (start + dense_rows, kv_len),
            &trace.q_proj,
            &trace.q_prepped,
            &mut trace.gated,
        )?;
    }
    let out = attention_finish(ctx, g, w, &trace.gated)?;
    Ok((trace, out))
}

/// The paged plan of a decode step of `batch` slots, filled by [`plan_decode`].
/// Every attention layer lays its slots out alike, so one plan serves them all.
pub(crate) fn new_decode_plan(
    ctx: &DeviceContext,
    kv: &KvPool,
    batch: usize,
) -> Result<PrefillPagedPlan> {
    let pages = batch * kv.first_page(1);
    PrefillPagedPlan::new_preallocated(ctx, batch, pages, batch, batch)
}

/// Point `plan` at the next token of each of `slots`.
pub(crate) fn plan_decode(
    ctx: &DeviceContext,
    g: &Geometry,
    rope: &Rope,
    kv: &KvPool,
    slots: &[usize],
    plan: &mut PrefillPagedPlan,
) -> Result<()> {
    let batch = slots.len();
    let mut pages = Vec::with_capacity(batch);
    let mut last_page_lens = Vec::with_capacity(batch);
    let mut starts = Vec::with_capacity(batch);
    for &slot in slots {
        let start = kv.lens[slot];
        let kv_len = start + 1;
        check_reach(g, kv, rope, kv_len)?;
        let slot_pages = kv.pages(slot, kv_len)?;
        last_page_lens.push(kv_len - KV_PAGE * (slot_pages.len() - 1));
        pages.push(slot_pages);
        starts.push(start);
    }
    plan.update_batch_with_cta_tile_q(
        ctx,
        &pages,
        &last_page_lens,
        &starts,
        &vec![1; batch],
        g.heads,
        g.kv_heads,
        g.head_dim,
        0,
    )
}

/// Gated full attention for one token in each slot of `plan`, appended at the
/// slot's length: the batched hd256 decode entry, which runs FlashInfer's
/// paged prefill with one query row per slot, the route Qwen3.5 takes for a GQA
/// group the batch decode kernels do not compile. [`attention_decode_tail`]
/// has to follow before the output is read.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_decode(
    ctx: &DeviceContext,
    g: &Geometry,
    w: &FullAttention,
    rope: &Rope,
    kv: &KvPool,
    plan: &PrefillPagedPlan,
    mixed: &HiddenStates,
    out: &mut AttentionTrace,
) -> Result<()> {
    let batch = mixed.seq_len;
    attention_project(ctx, w, mixed, out)?;
    // The entry norms and rotates K in place; the trace keeps the projection.
    let mut k = HiddenStates::uninit(ctx, g.kv_width(), batch)?;
    copy_hidden_token_range_into(ctx, &out.k_proj, 0, &mut k, 0, batch)?;
    attention_decode_via_prefill_hd256_into(
        ctx,
        &out.q_proj,
        &mut k,
        &out.v_proj,
        &w.q_norm,
        &w.k_norm,
        &rope.cos,
        &rope.sin,
        &kv.pool,
        &kv.layout,
        0,
        plan,
        g.rotary_dim,
        g.rms_eps,
        &mut out.q_prepped,
        &mut out.gated,
    )
}

/// The part of a decode step whose launches depend on each slot's length: the
/// token's indexer projection goes into the slot's cache, the slot grows by the
/// token, and QSA replaces the dense output of the rows past the dense range.
pub(crate) fn attention_decode_tail(
    ctx: &DeviceContext,
    g: &Geometry,
    w: &FullAttention,
    rope: &Rope,
    kv: &mut KvPool,
    slots: &[usize],
    out: &mut AttentionTrace,
) -> Result<()> {
    for (row, &slot) in slots.iter().enumerate() {
        let start = kv.lens[slot];
        copy_hidden_token_range_into(ctx, &out.indexer_qk, row, &mut kv.indexer[slot], start, 1)?;
        kv.lens[slot] += 1;
        if start >= g.dense_attention_rows() {
            attention_sparse(
                ctx,
                g,
                w,
                rope,
                kv,
                slot,
                row,
                (start, start + 1),
                &out.q_proj,
                &out.q_prepped,
                &mut out.gated,
            )?;
        }
    }
    Ok(())
}

/// What a layer computes after its mixer.
pub(crate) struct MlpStages {
    stream_after_attn: HiddenStates,
    mlp_mixed: HiddenStates,
    mlp_inject: HiddenStates,
    moe: MoeTrace,
    pub(crate) stream_out: HiddenStates,
}

/// The scatter after the mixer, the second mix, the MoE block and the scatter
/// out. `stream` is the stream the first mix read.
pub(crate) fn mlp_stages(
    ctx: &DeviceContext,
    g: &Geometry,
    w: &DecoderLayer,
    stream: &HiddenStates,
    attn_inject: &HiddenStates,
    attn_out: &HiddenStates,
) -> Result<MlpStages> {
    let rows = stream.seq_len;
    let mut stream_after_attn = HiddenStates::uninit(ctx, g.stream_width(), rows)?;
    hc_scatter_add_into(ctx, attn_out, attn_inject, stream, &mut stream_after_attn)?;
    let (mlp_mixed, mlp_inject) = mix(ctx, g, &w.mlp_hc, &stream_after_attn)?;
    let moe = moe_prefill(ctx, g, &w.moe, &mlp_mixed)?;
    let mut stream_out = HiddenStates::uninit(ctx, g.stream_width(), rows)?;
    hc_scatter_add_into(
        ctx,
        &moe.out,
        &mlp_inject,
        &stream_after_attn,
        &mut stream_out,
    )?;
    Ok(MlpStages {
        stream_after_attn,
        mlp_mixed,
        mlp_inject,
        moe,
        stream_out,
    })
}

/// [`mlp_stages`], with the layer's earlier stages gathered into its trace.
#[allow(clippy::too_many_arguments)]
fn finish_layer(
    ctx: &DeviceContext,
    g: &Geometry,
    w: &DecoderLayer,
    stream_in: &HiddenStates,
    ple: Option<PleTrace>,
    attn_mixed: HiddenStates,
    attn_inject: HiddenStates,
    mixer: MixerTrace,
    attn_out: HiddenStates,
) -> Result<LayerTrace> {
    // The scatter adds onto the stream the mix read: with the n-gram block,
    // the stream with its output added.
    let base = ple.as_ref().map_or(stream_in, |p| &p.stream);
    let MlpStages {
        stream_after_attn,
        mlp_mixed,
        mlp_inject,
        moe,
        stream_out,
    } = mlp_stages(ctx, g, w, base, &attn_inject, &attn_out)?;
    Ok(LayerTrace {
        ple,
        attn_mixed,
        attn_inject,
        mixer,
        attn_out,
        stream_after_attn,
        mlp_mixed,
        mlp_inject,
        moe,
        stream_out,
    })
}

fn check_stream(g: &Geometry, ids: &[u32], stream_in: &HiddenStates) -> Result<()> {
    ensure!(stream_in.seq_len > 0, "the prompt is empty");
    ensure!(
        stream_in.hidden_dim == g.stream_width(),
        "stream is {} wide, the geometry has {}",
        stream_in.hidden_dim,
        g.stream_width()
    );
    ensure!(
        ids.len() == stream_in.seq_len,
        "{} token ids for {} stream rows",
        ids.len(),
        stream_in.seq_len
    );
    Ok(())
}

/// The next tokens of one sequence's prompt in `slot`, on the state its earlier
/// tokens left ([`LayerState::reset`] before the first). `ids` are those
/// tokens, which only the n-gram block reads.
#[allow(clippy::too_many_arguments)]
pub fn layer_prefill(
    ctx: &DeviceContext,
    g: &Geometry,
    w: &DecoderLayer,
    rope: &Rope,
    state: &mut LayerState,
    slot: usize,
    ids: &[u32],
    stream_in: &HiddenStates,
) -> Result<LayerTrace> {
    check_stream(g, ids, stream_in)?;
    state.check_slots(&[slot])?;
    let ple = match (&w.ple, state.ple.as_mut()) {
        (Some(ple), Some(states)) => {
            Some(ple_forward(ctx, g, ple, states, &[(slot, ids)], stream_in)?)
        }
        (None, None) => None,
        _ => bail!("the layer state was built for the other PLE shape"),
    };
    let (attn_mixed, attn_inject) = mix(
        ctx,
        g,
        &w.attn_hc,
        ple.as_ref().map_or(stream_in, |p| &p.stream),
    )?;
    let (mixer, attn_out) = match (&w.mixer, &mut state.mixer) {
        (Mixer::Linear(gdn), MixerState::Linear(states)) => {
            let (trace, out) = gdn_prefill(ctx, g, gdn, &mut states[slot], &attn_mixed)?;
            (MixerTrace::Linear(trace), out)
        }
        (Mixer::Full(attn), MixerState::Full(kv)) => {
            let (trace, out) = attention_prefill(ctx, g, attn, rope, kv, slot, &attn_mixed)?;
            (MixerTrace::Full(trace), out)
        }
        _ => bail!("the mixer state was built for the other layer kind"),
    };
    finish_layer(
        ctx,
        g,
        w,
        stream_in,
        ple,
        attn_mixed,
        attn_inject,
        mixer,
        attn_out,
    )
}

/// One token in each of `slots` through the layer on the carried state, as one
/// batch: row `i` of `stream_in` and `ids[i]` belong to `slots[i]`.
#[allow(clippy::too_many_arguments)]
pub fn layer_decode(
    ctx: &DeviceContext,
    g: &Geometry,
    w: &DecoderLayer,
    rope: &Rope,
    state: &mut LayerState,
    slots: &[usize],
    ids: &[u32],
    stream_in: &HiddenStates,
) -> Result<LayerTrace> {
    check_stream(g, ids, stream_in)?;
    ensure!(
        slots.len() == ids.len(),
        "{} slots for {} tokens",
        slots.len(),
        ids.len()
    );
    state.check_slots(slots)?;
    let ple = ple_decode(ctx, g, w, state, slots, ids, stream_in)?;
    let (attn_mixed, attn_inject) = mix(
        ctx,
        g,
        &w.attn_hc,
        ple.as_ref().map_or(stream_in, |p| &p.stream),
    )?;
    let (mixer, attn_out) = match (&w.mixer, &mut state.mixer) {
        (Mixer::Linear(gdn), MixerState::Linear(states)) => {
            let mut pointers = GdnPointers::new(ctx, slots.len())?;
            pointers.point_at(ctx, states, slots)?;
            let (trace, out) = gdn_decode(ctx, g, gdn, &pointers, &attn_mixed)?;
            (MixerTrace::Linear(trace), out)
        }
        (Mixer::Full(attn), MixerState::Full(kv)) => {
            let mut plan = new_decode_plan(ctx, kv, slots.len())?;
            plan_decode(ctx, g, rope, kv, slots, &mut plan)?;
            let mut trace = AttentionTrace::new(ctx, g, slots.len())?;
            attention_decode(ctx, g, attn, rope, kv, &plan, &attn_mixed, &mut trace)?;
            attention_decode_tail(ctx, g, attn, rope, kv, slots, &mut trace)?;
            let out = attention_finish(ctx, g, attn, &trace.gated)?;
            (MixerTrace::Full(trace), out)
        }
        _ => bail!("the mixer state was built for the other layer kind"),
    };
    finish_layer(
        ctx,
        g,
        w,
        stream_in,
        ple,
        attn_mixed,
        attn_inject,
        mixer,
        attn_out,
    )
}
