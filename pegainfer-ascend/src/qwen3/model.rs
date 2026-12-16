use std::collections::HashMap;
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use anyhow::ensure;
use half::bf16;

use super::config::Config;
use crate::device::Buffer;
use crate::device::Device;
use crate::ops;
use crate::ops::AttentionShape;

type Weight = Arc<Buffer<bf16>>;
type GateUpParts = HashMap<usize, (Option<Vec<u8>>, Option<Vec<u8>>)>;

/// Reject a checkpoint tensor name seen before. Names are tracked in their
/// original (pre-fusion) form, so a shard that repeats a gate/up pair is caught
/// even after the pair has been replaced by `...gate_up.weight` in `weights`.
fn mark_seen(seen: &mut HashSet<String>, name: &str) -> Result<()> {
    ensure!(seen.insert(name.to_string()), "duplicate tensor {name}");
    Ok(())
}

struct Layer {
    input_norm: Weight,
    post_norm: Weight,
    q: Weight,
    k: Weight,
    v: Weight,
    o: Weight,
    q_norm: Weight,
    k_norm: Weight,
    gate_up: Weight,
    down: Weight,
    keys: Buffer<bf16>,
    values: Buffer<bf16>,
}
#[derive(Clone, Copy, Debug)]
pub struct ModelOptions {
    pub device: usize,
    pub max_context: usize,
    pub slots: usize,
    pub chunk_size: usize,
}
#[derive(Clone, Copy, Debug)]
pub struct TokenInput {
    pub token: u32,
    pub slot: usize,
    pub position: usize,
}
struct Scratch {
    ids: Buffer<u32>,
    slots: Buffer<i32>,
    positions: Buffer<i32>,
    selection: Buffer<u32>,
    hidden: Buffer<bf16>,
    norm: Buffer<bf16>,
    residual: Buffer<bf16>,
    projected: Buffer<bf16>,
    q: Buffer<bf16>,
    qn: Buffer<bf16>,
    k: Buffer<bf16>,
    kn: Buffer<bf16>,
    v: Buffer<bf16>,
    attn: Buffer<bf16>,
    gate_up: Buffer<bf16>,
    activation: Buffer<bf16>,
    selected: Buffer<bf16>,
    logits: Buffer<bf16>,
    predictions: Buffer<u32>,
}
pub struct Model {
    device: Device,
    config: Config,
    options: ModelOptions,
    layers: Vec<Layer>,
    embedding: Weight,
    head: Weight,
    final_norm: Weight,
    cos: Arc<Buffer<bf16>>,
    sin: Arc<Buffer<bf16>>,
    /// Causal mask for PromptFlashAttentionV3, fixed `[2048, 2048]` int8
    /// (the compressed mask sparse_mode=3 requires, valid for any context).
    mask: Buffer<i8>,
    scratch: Scratch,
    lengths: Vec<usize>,
    last_output_rows: usize,
    poisoned: bool,
}
fn product(values: &[usize]) -> Result<usize> {
    values.iter().try_fold(1usize, |a, &b| {
        a.checked_mul(b).context("model size overflow")
    })
}
fn sum(values: &[usize]) -> Result<usize> {
    values.iter().try_fold(0usize, |a, &b| {
        a.checked_add(b).context("model size overflow")
    })
}
/// Weight matrices are stored `[out, in]` in the checkpoint; ACLNN MatMul wants
/// `[in, out]`, so transpose while the host copy is still hot.
fn is_linear(name: &str) -> bool {
    [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "lm_head",
    ]
    .iter()
    .any(|s| name.ends_with(&format!("{s}.weight")))
}
/// Transpose the first `rows` rows of a `[_, cols]` matrix into `[cols, rows]`.
/// `rows` is the full height for linear weights, or the decodable-vocabulary
/// prefix for the language head (which is packed with a shorter row stride).
fn transpose(bytes: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows * cols * 2];
    for r in 0..rows {
        for c in 0..cols {
            let src = (r * cols + c) * 2;
            let dst = (c * rows + r) * 2;
            out[dst..dst + 2].copy_from_slice(&bytes[src..src + 2]);
        }
    }
    out
}
/// Pack a row-major BF16 `[k, n]` matrix into FRACTAL_NZ storage
/// `[1, ceil(n/16), ceil(k/16)*16, 16]`, matching aclnnMatmulWeightNz.
fn pack_nz(bytes: &[u8], k: usize, n: usize) -> Vec<u8> {
    let nblocks = n.div_ceil(16);
    let kpad = k.div_ceil(16) * 16;
    let mut out = vec![0u8; nblocks * kpad * 16 * 2];
    for nb in 0..nblocks {
        for kk in 0..kpad {
            for j in 0..16 {
                let col = nb * 16 + j;
                let dst = ((nb * kpad + kk) * 16 + j) * 2;
                if kk < k && col < n {
                    let src = (kk * n + col) * 2;
                    out[dst..dst + 2].copy_from_slice(&bytes[src..src + 2]);
                }
            }
        }
    }
    out
}

fn rotary_tables(
    device: &Device,
    context: usize,
    dim: usize,
    theta: f32,
) -> Result<(Buffer<bf16>, Buffer<bf16>)> {
    let mut cos = vec![bf16::ZERO; context * dim];
    let mut sin = vec![bf16::ZERO; context * dim];
    for pos in 0..context {
        for d in 0..dim / 2 {
            let freq = 1.0 / (theta as f64).powf((2 * d) as f64 / dim as f64);
            let angle = pos as f64 * freq;
            let c = bf16::from_f32(angle.cos() as f32);
            let s = bf16::from_f32(angle.sin() as f32);
            cos[pos * dim + d] = c;
            cos[pos * dim + d + dim / 2] = c;
            sin[pos * dim + d] = s;
            sin[pos * dim + d + dim / 2] = s;
        }
    }
    Ok((device.from_slice(&cos)?, device.from_slice(&sin)?))
}
impl Model {
    pub fn load(path: impl AsRef<Path>, options: ModelOptions) -> Result<Self> {
        let path = path.as_ref();
        let path_str = path.to_str().context("non-UTF8 model path")?;
        let raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
        super::config::probe_config_json(&raw)?;
        super::config::refuse_unsupported_variants(&raw)?;
        ensure!(
            !raw.get("attention_bias")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
            "attention bias is not supported"
        );
        ensure!(
            !raw.get("use_sliding_window")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
            "sliding attention is not supported"
        );
        ensure!(
            raw.get("layer_types").is_none_or(|x| x.is_null()
                || x.as_array()
                    .is_some_and(|a| a.iter().all(|v| v.as_str() == Some("full_attention")))),
            "only full_attention layers are supported"
        );
        ensure!(
            raw.get("hidden_act")
                .and_then(serde_json::Value::as_str)
                .is_none_or(|x| x == "silu"),
            "only SiLU is supported"
        );
        let mut c = Config::from_file(path_str)?;
        for v in [
            c.hidden_size,
            c.intermediate_size,
            c.num_hidden_layers,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.head_dim,
            c.vocab_size,
        ] {
            ensure!(v > 0 && i32::try_from(v).is_ok(), "invalid model dimension");
        }
        ensure!(
            c.head_dim == 128,
            "Ascend first release supports Qwen3 head_dim=128"
        );
        ensure!(
            c.rope_theta.is_finite()
                && c.rope_theta > 0.
                && c.rms_norm_eps.is_finite()
                && c.rms_norm_eps > 0.,
            "invalid Qwen3 numerical config"
        );
        ensure!(
            (1..=16).contains(&options.slots) && (1..=512).contains(&options.chunk_size),
            "slots must be 1..16, chunk size 1..512"
        );
        ensure!(
            (1..=8192).contains(&options.max_context)
                && options.max_context <= c.max_position_embeddings,
            "context exceeds the backend/checkpoint limit"
        );
        c.decodable_vocab =
            pegainfer_frontend::decodable_vocab::decodable_vocab_width(path_str)?.min(c.vocab_size);
        ensure!(c.decodable_vocab > 0, "empty decodable vocabulary");
        let (h, i, q, k) = (
            c.hidden_size,
            c.intermediate_size,
            product(&[c.num_attention_heads, c.head_dim])?,
            product(&[c.num_key_value_heads, c.head_dim])?,
        );
        ensure!(
            i32::try_from(q).is_ok() && i32::try_from(k).is_ok(),
            "projection dimension exceeds HIP ABI"
        );
        let mut specs = HashMap::<String, Vec<usize>>::new();
        specs.insert("model.embed_tokens.weight".into(), vec![c.vocab_size, h]);
        specs.insert("model.norm.weight".into(), vec![h]);
        if !c.tie_word_embeddings {
            specs.insert("lm_head.weight".into(), vec![c.vocab_size, h]);
        }
        for layer in 0..c.num_hidden_layers {
            for (name, shape) in [
                ("input_layernorm", vec![h]),
                ("post_attention_layernorm", vec![h]),
                ("self_attn.q_proj", vec![q, h]),
                ("self_attn.k_proj", vec![k, h]),
                ("self_attn.v_proj", vec![k, h]),
                ("self_attn.o_proj", vec![h, q]),
                ("self_attn.q_norm", vec![c.head_dim]),
                ("self_attn.k_norm", vec![c.head_dim]),
                ("mlp.gate_proj", vec![i, h]),
                ("mlp.up_proj", vec![i, h]),
                ("mlp.down_proj", vec![h, i]),
            ] {
                specs.insert(format!("model.layers.{layer}.{name}.weight"), shape);
            }
        }
        let device = Device::new(options.device)?;
        let info = device.info()?;
        log::info!("Ascend Qwen3: SoC {} device {}", info.soc, info.device_id);
        let weight_bytes = specs
            .values()
            .try_fold(0usize, |s, d| sum(&[s, product(&[product(d)?, 2])?]))?;
        let kv_elements = product(&[options.slots, options.max_context, k])?;
        let max_rows = options.chunk_size.max(options.slots);
        let scratch_bytes = product(&[
            max_rows,
            sum(&[
                product(&[6, h])?,
                product(&[3, q])?,
                product(&[3, k])?,
                product(&[3, i])?,
                c.decodable_vocab,
            ])?,
            2,
        ])?;
        let budget = sum(&[
            weight_bytes,
            product(&[kv_elements, 4, c.num_hidden_layers])?,
            scratch_bytes,
            512 << 20,
        ])?;
        log::info!(
            "Ascend Qwen3: SoC {} device {} slots={} context={} chunk={} estimated_bytes={budget}",
            info.soc,
            info.device_id,
            options.slots,
            options.max_context,
            options.chunk_size
        );
        let mut files = std::fs::read_dir(path)?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect::<Vec<_>>();
        files.sort();
        ensure!(
            !files.is_empty(),
            "no safetensors weights in {}",
            path.display()
        );
        let mut weights = HashMap::<String, Weight>::new();
        let mut gate_up_parts = GateUpParts::new();
        let mut seen_original = HashSet::<String>::new();
        let mut tied_head: Option<Vec<u8>> = None;
        // Fuse, upload and release completed gate/up pairs as soon as both
        // halves are seen, so at most one layer's parts stay on the host at
        // any time instead of the whole model's (several GiB on 4B+).
        let fuse_ready_pairs =
            |weights: &mut HashMap<String, Weight>, parts: &mut GateUpParts| -> Result<()> {
                let ready = parts
                    .iter()
                    .filter(|(_, (g, u))| g.is_some() && u.is_some())
                    .map(|(l, _)| *l)
                    .collect::<Vec<_>>();
                for l in ready {
                    let (gate, up) = parts
                        .remove(&l)
                        .with_context(|| format!("missing gate/up for layer {l}"))?;
                    let gate = gate.with_context(|| format!("missing gate for layer {l}"))?;
                    let up = up.with_context(|| format!("missing up for layer {l}"))?;
                    ensure!(
                        gate.len() == h * i * 2 && up.len() == h * i * 2,
                        "gate/up size for layer {l}"
                    );
                    let mut combined = Vec::with_capacity(2 * h * i * 2);
                    for row in 0..h {
                        let range = row * i * 2..(row + 1) * i * 2;
                        combined.extend_from_slice(&gate[range.clone()]);
                        combined.extend_from_slice(&up[range]);
                    }
                    drop(gate);
                    drop(up);
                    weights.insert(
                        format!("model.layers.{l}.mlp.gate_up.weight"),
                        Arc::new(device.from_bytes(&pack_nz(&combined, h, 2 * i))?),
                    );
                }
                Ok(())
            };
        for file in files {
            let handle = std::fs::File::open(&file)?;
            // Checkpoints must remain immutable for the lifetime of this mapping.
            let map = unsafe { memmap2::MmapOptions::new().map(&handle)? };
            let tensors = safetensors::SafeTensors::deserialize(&map)?;
            for name in tensors.names() {
                if let Some(shape) = specs.get(name) {
                    mark_seen(&mut seen_original, name)?;
                    let t = tensors.tensor(name)?;
                    ensure!(
                        t.shape() == shape && t.dtype() == safetensors::Dtype::BF16,
                        "tensor {name}: expected BF16 {shape:?}, got {:?} {:?}",
                        t.dtype(),
                        t.shape()
                    );
                    let gate_or_up = name.ends_with(".mlp.gate_proj.weight")
                        || name.ends_with(".mlp.up_proj.weight");
                    let data = if gate_or_up {
                        // Keep raw [h, i] so gate/up can be concatenated
                        // before packing.
                        transpose(t.data(), shape[0], shape[1])
                    } else if name == "lm_head.weight" {
                        let raw = transpose(t.data(), c.decodable_vocab, h);
                        pack_nz(&raw, h, c.decodable_vocab)
                    } else if is_linear(name) {
                        let raw = transpose(t.data(), shape[0], shape[1]);
                        pack_nz(&raw, shape[1], shape[0])
                    } else {
                        t.data().to_vec()
                    };
                    if name == "model.embed_tokens.weight" && c.tie_word_embeddings {
                        let raw = transpose(t.data(), c.decodable_vocab, h);
                        tied_head = Some(pack_nz(&raw, h, c.decodable_vocab));
                    }
                    if gate_or_up {
                        let layer = name
                            .split('.')
                            .nth(2)
                            .and_then(|value| value.parse::<usize>().ok())
                            .context("gate/up layer index")?;
                        let entry = gate_up_parts.entry(layer).or_default();
                        if name.ends_with("gate_proj.weight") {
                            ensure!(entry.0.is_none(), "duplicate gate {name}");
                            entry.0 = Some(data);
                        } else {
                            ensure!(entry.1.is_none(), "duplicate up {name}");
                            entry.1 = Some(data);
                        }
                        continue;
                    }
                    weights.insert(
                        name.to_string(),
                        Arc::new(
                            device
                                .from_bytes(&data)
                                .with_context(|| format!("upload {name}"))?,
                        ),
                    );
                }
            }
            // Drain pairs completed by this shard before reading the next one.
            fuse_ready_pairs(&mut weights, &mut gate_up_parts)?;
        }
        for name in specs.keys() {
            if name.ends_with(".mlp.gate_proj.weight") || name.ends_with(".mlp.up_proj.weight") {
                continue;
            }
            ensure!(weights.contains_key(name), "missing tensor {name}");
        }
        // Whatever the shards left incomplete (gate/up split across files).
        fuse_ready_pairs(&mut weights, &mut gate_up_parts)?;
        for l in 0..c.num_hidden_layers {
            if !weights.contains_key(&format!("model.layers.{l}.mlp.gate_up.weight")) {
                bail!("missing gate/up for layer {l}");
            }
        }
        let embedding = weights.remove("model.embed_tokens.weight").unwrap();
        let head = if c.tie_word_embeddings {
            Arc::new(
                device
                    .from_bytes(
                        tied_head
                            .as_deref()
                            .context("missing tied embedding head")?,
                    )
                    .context("upload tied head")?,
            )
        } else {
            weights.remove("lm_head.weight").unwrap()
        };
        let final_norm = weights.remove("model.norm.weight").unwrap();
        let mut layers = Vec::new();
        for l in 0..c.num_hidden_layers {
            let mut take = |name: &str| {
                weights
                    .remove(&format!("model.layers.{l}.{name}.weight"))
                    .unwrap()
            };
            layers.push(Layer {
                input_norm: take("input_layernorm"),
                post_norm: take("post_attention_layernorm"),
                q: take("self_attn.q_proj"),
                k: take("self_attn.k_proj"),
                v: take("self_attn.v_proj"),
                o: take("self_attn.o_proj"),
                q_norm: take("self_attn.q_norm"),
                k_norm: take("self_attn.k_norm"),
                gate_up: take("mlp.gate_up"),
                down: take("mlp.down_proj"),
                keys: device.alloc(kv_elements)?,
                values: device.alloc(kv_elements)?,
            });
        }
        let scratch = Scratch {
            ids: device.alloc(max_rows)?,
            slots: device.alloc(max_rows)?,
            positions: device.alloc(max_rows)?,
            selection: device.alloc(max_rows)?,
            hidden: device.alloc(max_rows * h)?,
            norm: device.alloc(max_rows * h)?,
            residual: device.alloc(max_rows * h)?,
            projected: device.alloc(max_rows * h)?,
            q: device.alloc(max_rows * q)?,
            qn: device.alloc(max_rows * q)?,
            k: device.alloc(max_rows * k)?,
            kn: device.alloc(max_rows * k)?,
            v: device.alloc(max_rows * k)?,
            attn: device.alloc(max_rows * q)?,
            gate_up: device.alloc(max_rows * 2 * i)?,
            activation: device.alloc(max_rows * i)?,
            selected: device.alloc(max_rows * h)?,
            logits: device.alloc(max_rows * c.decodable_vocab)?,
            predictions: device.alloc(max_rows)?,
        };
        let (cos, sin) = rotary_tables(&device, options.max_context, c.head_dim, c.rope_theta)?;
        // PFA V3 sparse_mode=3 requires the fixed compressed [2048, 2048]
        // causal mask: any other side fails ACLNN mask validation with
        // 561103 (validated in aclnn-smoke: [4096, 4096] is rejected even for
        // short queries). The compressed mask covers any context length.
        let mask_dim = 2048;
        let mut causal = vec![0i8; mask_dim * mask_dim];
        for i in 0..mask_dim {
            let row = i * mask_dim;
            for j in (i + 1)..mask_dim {
                causal[row + j] = 1;
            }
        }
        let mask = device.from_slice(&causal)?;
        device.synchronize()?;
        Ok(Self {
            device,
            config: c,
            options,
            layers,
            embedding,
            head,
            final_norm,
            cos: Arc::new(cos),
            sin: Arc::new(sin),
            mask,
            scratch,
            lengths: vec![0; options.slots],
            last_output_rows: 0,
            poisoned: false,
        })
    }
    pub fn options(&self) -> ModelOptions {
        self.options
    }
    pub fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }
    pub fn output_vocab_size(&self) -> usize {
        self.config.decodable_vocab
    }
    pub fn eos_ids(&self) -> &[u32] {
        &self.config.stop_token_ids
    }
    pub fn reset_slot(&mut self, slot: usize) -> Result<()> {
        ensure!(
            !self.poisoned,
            "model has a failed GPU step; reload it before reuse"
        );
        ensure!(slot < self.options.slots, "slot out of range");
        self.device.synchronize()?;
        self.lengths[slot] = 0;
        Ok(())
    }
    /// Append a ragged batch; every slot's positions must extend its current prefix.
    /// `outputs` selects rows whose next-token logits the caller needs.
    pub fn forward(&mut self, input: &[TokenInput], outputs: &[usize]) -> Result<Vec<u32>> {
        ensure!(
            !self.poisoned,
            "model has a failed GPU step; reload it before reuse"
        );
        let rows = input.len();
        ensure!(
            rows > 0 && rows <= self.options.chunk_size.max(self.options.slots),
            "forward exceeds row capacity"
        );
        ensure!(
            !outputs.is_empty() && outputs.len() <= rows && outputs.iter().all(|&r| r < rows),
            "invalid output row selection"
        );
        let mut next = self.lengths.clone();
        for t in input {
            ensure!(
                t.slot < self.options.slots
                    && t.position < self.options.max_context
                    && (t.token as usize) < self.config.vocab_size,
                "token/slot/position out of bounds"
            );
            ensure!(
                t.position == next[t.slot],
                "noncontiguous KV append for slot {}: got {}, expected {}",
                t.slot,
                t.position,
                next[t.slot]
            );
            next[t.slot] += 1;
        }
        // Any subsequent error may leave partially written KV. Validation errors
        // above are recoverable; GPU execution errors require a fresh model.
        self.poisoned = true;
        self.last_output_rows = 0;
        let s = &mut self.scratch;
        let c = &self.config;
        let d = &self.device;
        let cos = Arc::clone(&self.cos);
        let sin = Arc::clone(&self.sin);
        let mask = &self.mask;
        s.ids
            .write(&input.iter().map(|t| t.token).collect::<Vec<_>>())?;
        s.slots
            .write(&input.iter().map(|t| t.slot as i32).collect::<Vec<_>>())?;
        s.positions
            .write(&input.iter().map(|t| t.position as i32).collect::<Vec<_>>())?;
        s.selection
            .write(&outputs.iter().map(|&r| r as u32).collect::<Vec<_>>())?;
        let host_slots = input.iter().map(|t| t.slot as i32).collect::<Vec<_>>();
        let host_positions = input.iter().map(|t| t.position as i32).collect::<Vec<_>>();
        let (h, i, q, k) = (
            c.hidden_size,
            c.intermediate_size,
            c.num_attention_heads * c.head_dim,
            c.num_key_value_heads * c.head_dim,
        );
        let shape = AttentionShape {
            rows,
            heads: c.num_attention_heads,
            kv_heads: c.num_key_value_heads,
            dim: c.head_dim,
            context: self.options.max_context,
            capacity: self.options.slots,
        };
        ops::embedding(
            d,
            &self.embedding,
            &s.ids,
            &mut s.hidden,
            rows,
            h,
            c.vocab_size,
        )?;
        for (idx, layer) in self.layers.iter_mut().enumerate() {
            let step = || -> Result<()> {
                // The MLP residual of the previous layer is still in
                // s.residual / s.projected. Fuse its add with this layer's
                // input norm; layer 0 takes the embedding hidden state.
                if idx == 0 {
                    ops::norm(
                        d,
                        &s.hidden,
                        &layer.input_norm,
                        &mut s.norm,
                        rows,
                        h,
                        c.rms_norm_eps,
                    )?;
                } else {
                    ops::add_norm(
                        d,
                        &s.residual,
                        &s.projected,
                        &layer.input_norm,
                        &mut s.hidden,
                        &mut s.norm,
                        rows,
                        h,
                        c.rms_norm_eps,
                    )?;
                }
                ops::gemm_nz(d, &layer.q, &s.norm, &mut s.q, rows, q, h)?;
                ops::gemm_nz(d, &layer.k, &s.norm, &mut s.k, rows, k, h)?;
                ops::gemm_nz(d, &layer.v, &s.norm, &mut s.v, rows, k, h)?;
                ops::norm(
                    d,
                    &s.q,
                    &layer.q_norm,
                    &mut s.qn,
                    rows * c.num_attention_heads,
                    c.head_dim,
                    c.rms_norm_eps,
                )?;
                ops::norm(
                    d,
                    &s.k,
                    &layer.k_norm,
                    &mut s.kn,
                    rows * c.num_key_value_heads,
                    c.head_dim,
                    c.rms_norm_eps,
                )?;
                ops::rope(
                    d,
                    &mut s.qn,
                    &mut s.kn,
                    &s.positions,
                    &cos,
                    &sin,
                    rows,
                    c.num_attention_heads,
                    c.num_key_value_heads,
                    c.head_dim,
                    self.options.max_context,
                )?;
                ops::cache(
                    d,
                    &s.kn,
                    &s.v,
                    &mut layer.keys,
                    &mut layer.values,
                    &host_slots,
                    &s.positions,
                    shape,
                )?;
                ops::attention_grouped(
                    d,
                    &s.qn,
                    &layer.keys,
                    &layer.values,
                    &mut s.attn,
                    &host_slots,
                    &host_positions,
                    shape,
                    mask,
                )?;
                ops::gemm_nz(d, &layer.o, &s.attn, &mut s.projected, rows, h, q)?;
                ops::add_norm(
                    d,
                    &s.hidden,
                    &s.projected,
                    &layer.post_norm,
                    &mut s.residual,
                    &mut s.norm,
                    rows,
                    h,
                    c.rms_norm_eps,
                )?;
                ops::gemm_nz(d, &layer.gate_up, &s.norm, &mut s.gate_up, rows, 2 * i, h)?;
                ops::swiglu(d, &s.gate_up, &mut s.activation, rows, i)?;
                ops::gemm_nz(d, &layer.down, &s.activation, &mut s.projected, rows, h, i)?;
                // Leave residual+projected for the next layer's AddRmsNorm,
                // or for the final AddRmsNorm after the loop.
                Ok(())
            };
            let mut step = step;
            step().with_context(|| format!("Ascend Qwen3 layer {idx}"))?;
        }
        ops::add_norm(
            d,
            &s.residual,
            &s.projected,
            &self.final_norm,
            &mut s.hidden,
            &mut s.norm,
            rows,
            h,
            c.rms_norm_eps,
        )?;
        ops::embedding(
            d,
            &s.norm,
            &s.selection,
            &mut s.selected,
            outputs.len(),
            h,
            rows,
        )?;
        ops::gemm_nz(
            d,
            &self.head,
            &s.selected,
            &mut s.logits,
            outputs.len(),
            c.decodable_vocab,
            h,
        )?;
        ops::top1(
            d,
            &s.logits,
            &mut s.predictions,
            outputs.len(),
            c.decodable_vocab,
        )?;
        // `Buffer::read` synchronizes the stream and releases the deferred
        // descriptors at the sampling boundary — one sync per forward, not two.
        let ids = s.predictions.read(outputs.len())?;
        self.lengths = next;
        self.last_output_rows = outputs.len();
        self.poisoned = false;
        Ok(ids)
    }
    pub fn logits(&self) -> Result<Vec<Vec<f32>>> {
        ensure!(!self.poisoned, "logits unavailable after a failed GPU step");
        let width = self.config.decodable_vocab;
        let values = self.scratch.logits.read(self.last_output_rows * width)?;
        Ok(values
            .chunks(width)
            .map(|row| row.iter().map(|x| x.to_f32()).collect())
            .collect())
    }
}

#[cfg(test)]
mod loader_name_tests {
    use std::collections::HashSet;

    use super::mark_seen;

    #[test]
    fn duplicate_original_names_across_shards_are_rejected() {
        let mut seen = HashSet::new();
        // First shard: both halves of layer 3's gate/up pair.
        mark_seen(&mut seen, "model.layers.3.mlp.gate_proj.weight").unwrap();
        mark_seen(&mut seen, "model.layers.3.mlp.up_proj.weight").unwrap();
        // A later shard repeats the same pair. It must be rejected even though
        // the fused `...gate_up.weight` name already replaced them in `weights`.
        assert!(mark_seen(&mut seen, "model.layers.3.mlp.gate_proj.weight").is_err());
        assert!(mark_seen(&mut seen, "model.layers.6.mlp.up_proj.weight").is_ok());
    }
}
