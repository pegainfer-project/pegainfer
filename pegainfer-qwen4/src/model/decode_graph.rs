//! The decode step of one batch size as CUDA Graphs. Two parts of a step launch
//! by what the host knows about each slot and stay outside: the n-gram block,
//! whose rows are gathered on the host, and an attention layer's tail. The
//! layers between two such cuts are one graph, captured on the first step of
//! the batch size and replayed after it.
//!
//! A graph keeps the addresses it was captured with, so what it reads from
//! outside lives in [`DecodeGraph`] or in the model's weights and state. The
//! buffers a layer allocates on the way are allocated and freed by the graphs.

use anyhow::Context as _;
use anyhow::Result;
use anyhow::bail;
use anyhow::ensure;
use pegainfer_core::cuda_graph::CudaGraphState;
use pegainfer_kernels::ops::PrefillPagedPlan;
use pegainfer_kernels::ops::copy_hidden_token_range_into;
use pegainfer_kernels::tensor::DeviceContext;
use pegainfer_kernels::tensor::HiddenStates;

use super::Model;
use crate::layer::AttentionTrace;
use crate::layer::GdnPointers;
use crate::layer::LayerState;
use crate::layer::MixerState;
use crate::layer::attention_decode;
use crate::layer::attention_decode_tail;
use crate::layer::attention_finish;
use crate::layer::gdn_decode;
use crate::layer::mix;
use crate::layer::mlp_stages;
use crate::layer::new_decode_plan;
use crate::layer::plan_decode;
use crate::layer::ple_decode;
use crate::weights::Mixer;

/// A run of launches one graph holds, by position among the loaded layers.
#[derive(Clone, Copy)]
enum Piece {
    /// The first mix and the mixer; a GDN layer runs to its end.
    Open(usize),
    /// An attention layer from its output projection to its end.
    Close(usize),
}

/// What runs outside the graphs after a segment.
#[derive(Clone, Copy)]
enum Cut {
    Ple(usize),
    AttentionTail(usize),
    End,
}

struct Segment {
    pieces: Vec<Piece>,
    cut: Cut,
    graph: CudaGraphState,
}

/// What one segment leaves for the next while they are captured; the graphs
/// themselves pass it on at replay.
#[derive(Default)]
struct Carry {
    /// The stream so far, when it is not in [`DecodeGraph::stream`].
    stream: Option<HiddenStates>,
    attn_inject: Option<HiddenStates>,
}

pub(super) struct DecodeGraph {
    segments: Vec<Segment>,
    /// The stream the step starts from, and at every cut that reads it.
    stream: HiddenStates,
    /// The stages of the attention layer being run, which its tail reads.
    attention: AttentionTrace,
    /// Per loaded layer, for the GDN ones.
    pointers: Vec<Option<GdnPointers>>,
    /// The slots `pointers` point at.
    slots: Vec<usize>,
    /// None without an attention layer.
    plan: Option<PrefillPagedPlan>,
}

impl DecodeGraph {
    pub(super) fn new(
        ctx: &DeviceContext,
        model: &Model,
        state: &[LayerState],
        batch: usize,
    ) -> Result<Self> {
        let mut segments = Vec::new();
        let mut pieces = Vec::new();
        let mut cut = |pieces: &mut Vec<Piece>, cut| {
            segments.push(Segment {
                pieces: std::mem::take(pieces),
                cut,
                graph: CudaGraphState::new(),
            });
        };
        for (at, (_, layer)) in model.layers.iter().enumerate() {
            if layer.ple.is_some() {
                cut(&mut pieces, Cut::Ple(at));
            }
            pieces.push(Piece::Open(at));
            if matches!(layer.mixer, Mixer::Full(_)) {
                cut(&mut pieces, Cut::AttentionTail(at));
                pieces.push(Piece::Close(at));
            }
        }
        cut(&mut pieces, Cut::End);
        let mut pointers = Vec::with_capacity(state.len());
        let mut plan = None;
        for layer in state {
            pointers.push(match &layer.mixer {
                MixerState::Linear(_) => Some(GdnPointers::new(ctx, batch)?),
                MixerState::Full(kv) => {
                    if plan.is_none() {
                        plan = Some(new_decode_plan(ctx, kv, batch)?);
                    }
                    None
                }
            });
        }
        Ok(Self {
            segments,
            stream: HiddenStates::uninit(ctx, model.g.stream_width(), batch)?,
            attention: AttentionTrace::new(ctx, &model.g, batch)?,
            pointers,
            slots: Vec::new(),
            plan,
        })
    }

    /// One token in each of `slots`: the stream the loaded layers leave after
    /// `stream_in`, which embeds `ids`.
    pub(super) fn run(
        &mut self,
        ctx: &DeviceContext,
        model: &Model,
        state: &mut [LayerState],
        slots: &[usize],
        ids: &[u32],
        stream_in: &HiddenStates,
    ) -> Result<HiddenStates> {
        let batch = self.stream.seq_len;
        ensure!(
            slots.len() == batch && ids.len() == batch && stream_in.seq_len == batch,
            "{} slots, {} tokens and {} stream rows for a decode graph of {batch}",
            slots.len(),
            ids.len(),
            stream_in.seq_len
        );
        self.point_at(ctx, model, state, slots)?;
        copy_hidden_token_range_into(ctx, stream_in, 0, &mut self.stream, 0, batch)?;
        let mut segments = std::mem::take(&mut self.segments);
        let mut carry = Carry::default();
        for Segment { pieces, cut, graph } in &mut segments {
            if !pieces.is_empty() {
                graph.run_or_capture(ctx, || {
                    for &piece in pieces.iter() {
                        self.launch(ctx, model, state, piece, &mut carry)?;
                    }
                    if matches!(cut, Cut::Ple(_) | Cut::End)
                        && let Some(stream) = carry.stream.take()
                    {
                        copy_hidden_token_range_into(ctx, &stream, 0, &mut self.stream, 0, batch)?;
                    }
                    Ok(())
                })?;
            }
            self.launch_cut(ctx, model, state, slots, ids, *cut)?;
        }
        self.segments = segments;
        let mut out = HiddenStates::uninit(ctx, self.stream.hidden_dim, batch)?;
        copy_hidden_token_range_into(ctx, &self.stream, 0, &mut out, 0, batch)?;
        Ok(out)
    }

    /// Write what the graphs read about this step's slots.
    fn point_at(
        &mut self,
        ctx: &DeviceContext,
        model: &Model,
        state: &mut [LayerState],
        slots: &[usize],
    ) -> Result<()> {
        if let Some(layer) = state.first() {
            layer.check_slots(slots)?;
        }
        if let Some(plan) = &mut self.plan {
            let kv = state.iter().find_map(|layer| match &layer.mixer {
                MixerState::Full(kv) => Some(kv),
                MixerState::Linear(_) => None,
            });
            let kv = kv.context("a decode plan without an attention layer")?;
            plan_decode(ctx, &model.g, &model.rope, kv, slots, plan)?;
        }
        if self.slots != slots {
            for (layer, pointers) in state.iter_mut().zip(&mut self.pointers) {
                if let (MixerState::Linear(states), Some(pointers)) = (&mut layer.mixer, pointers) {
                    pointers.point_at(ctx, states, slots)?;
                }
            }
            self.slots = slots.to_vec();
        }
        Ok(())
    }

    /// The launches of `piece`, under capture.
    fn launch(
        &mut self,
        ctx: &DeviceContext,
        model: &Model,
        state: &[LayerState],
        piece: Piece,
        carry: &mut Carry,
    ) -> Result<()> {
        let g = &model.g;
        let taken = carry.stream.take();
        let stream = taken.as_ref().unwrap_or(&self.stream);
        let stages = match piece {
            Piece::Open(at) => {
                let layer = &model.layers[at].1;
                let (mixed, inject) = mix(ctx, g, &layer.attn_hc, stream)?;
                match (&layer.mixer, &state[at].mixer, &self.pointers[at]) {
                    (Mixer::Linear(gdn), _, Some(pointers)) => {
                        let (_, out) = gdn_decode(ctx, g, gdn, pointers, &mixed)?;
                        mlp_stages(ctx, g, layer, stream, &inject, &out)?
                    }
                    (Mixer::Full(attn), MixerState::Full(kv), _) => {
                        let plan = self.plan.as_ref().context("no plan for attention")?;
                        let trace = &mut self.attention;
                        attention_decode(ctx, g, attn, &model.rope, kv, plan, &mixed, trace)?;
                        carry.attn_inject = Some(inject);
                        carry.stream = taken;
                        return Ok(());
                    }
                    _ => bail!("the mixer state was built for the other layer kind"),
                }
            }
            Piece::Close(at) => {
                let layer = &model.layers[at].1;
                let Mixer::Full(attn) = &layer.mixer else {
                    bail!("only an attention layer closes");
                };
                let inject = carry.attn_inject.take().context("no open attention")?;
                let out = attention_finish(ctx, g, attn, &self.attention.gated)?;
                mlp_stages(ctx, g, layer, stream, &inject, &out)?
            }
        };
        carry.stream = Some(stages.stream_out);
        Ok(())
    }

    fn launch_cut(
        &mut self,
        ctx: &DeviceContext,
        model: &Model,
        state: &mut [LayerState],
        slots: &[usize],
        ids: &[u32],
        cut: Cut,
    ) -> Result<()> {
        let g = &model.g;
        match cut {
            Cut::Ple(at) => {
                let layer = &model.layers[at].1;
                let ple = ple_decode(ctx, g, layer, &mut state[at], slots, ids, &self.stream)?
                    .context("the layer carries no n-gram block")?;
                copy_hidden_token_range_into(ctx, &ple.stream, 0, &mut self.stream, 0, slots.len())
            }
            Cut::AttentionTail(at) => {
                let (Mixer::Full(attn), MixerState::Full(kv)) =
                    (&model.layers[at].1.mixer, &mut state[at].mixer)
                else {
                    bail!("the mixer state was built for the other layer kind");
                };
                attention_decode_tail(ctx, g, attn, &model.rope, kv, slots, &mut self.attention)
            }
            Cut::End => Ok(()),
        }
    }
}
