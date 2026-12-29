//! The PLE block at both compiled stream widths.
//!
//! `csrc/qwen4/qwen4_ple_block.cu` instantiates one kernel pair per
//! `(hidden_size, hc_count)`: (2560, 4) for Qwen3.8-Flash-Next and (2048, 4) for
//! Qwen4-35B-A3B-FP8. The oracle walks the same five stages the wrapper
//! composes — the two grouped `(1 + w)` norms, the per-branch gate with its
//! double rounding and signed sqrt, the conv's own norm and the dilated causal
//! conv with its silu — rounding where the kernels round.
//!
//!   cargo test --release -p pegainfer-kernels --features qwen4 \
//!     --test qwen4_ple_block_geometries -- --nocapture

#![cfg(feature = "qwen4")]

mod common;

use half::bf16;
use pegainfer_kernels::ops::COMPILED_PLE_GEOMETRIES;
use pegainfer_kernels::ops::PleBlockGeometry;
use pegainfer_kernels::ops::ple_block_into;
use pegainfer_kernels::tensor::HiddenStates;

const ROWS: usize = 12;
const CONV_KERNEL: usize = 4;
const DILATION: usize = 3;

fn round_bf16(value: f32) -> f32 {
    f32::from(bf16::from_f32(value))
}

/// The grouped `(1 + w)` RMSNorm: one reduction per `group` channels of a row,
/// the reciprocal root in f32, then `x * rms_rcp * (1 + w)` rounded once.
fn grouped_norm(
    input: &[bf16],
    weight: &[bf16],
    width: usize,
    group: usize,
    eps: f32,
) -> Vec<bf16> {
    let mut out = vec![bf16::ZERO; input.len()];
    for row in 0..input.len() / width {
        for g in 0..width / group {
            let at = row * width + g * group;
            let mut sum = 0f32;
            for j in 0..group {
                let value = f32::from(input[at + j]);
                sum += value * value;
            }
            let rms_rcp = (sum / group as f32 + eps).sqrt().recip();
            // The weight is one vector per group of the row, shared by every row.
            let weight_at = g * group;
            for j in 0..group {
                let value = f32::from(input[at + j]);
                out[at + j] =
                    bf16::from_f32(value * rms_rcp * (1.0 + f32::from(weight[weight_at + j])));
            }
        }
    }
    out
}

fn torch_sign(value: f32) -> f32 {
    if value > 0.0 {
        1.0
    } else if value < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// One gate scalar per (row, branch) and the value broadcast over its channels.
fn gate(
    key_normed: &[bf16],
    query_normed: &[bf16],
    value: &[bf16],
    hidden: usize,
    hc_count: usize,
    sqrt_hidden: f32,
) -> Vec<bf16> {
    let width = hidden * hc_count;
    let mut out = vec![bf16::ZERO; key_normed.len()];
    for row in 0..key_normed.len() / width {
        for branch in 0..hc_count {
            let first = row * width + branch * hidden;
            let mut dot = 0f32;
            for j in 0..hidden {
                let k = f32::from(key_normed[first + j]);
                let q = f32::from(query_normed[first + j]);
                dot += round_bf16(k * q);
            }
            let pre_gate = round_bf16(round_bf16(dot) / sqrt_hidden);
            let magnitude = round_bf16(pre_gate.abs().max(1.0e-6));
            let root = round_bf16(magnitude.sqrt());
            let gate = round_bf16(root * torch_sign(pre_gate));
            let weight = round_bf16(1.0 / (1.0 + (-gate).exp()));
            for j in 0..hidden {
                out[first + j] = bf16::from_f32(weight * f32::from(value[row * hidden + j]));
            }
        }
    }
    out
}

/// The dilated causal depthwise conv, its silu, and the residual add.
fn conv_residual(
    conv_in: &[bf16],
    gated: &[bf16],
    conv_weight: &[bf16],
    width: usize,
    dilation: usize,
) -> Vec<bf16> {
    let mut out = vec![bf16::ZERO; conv_in.len()];
    for index in 0..conv_in.len() {
        let row = index / width;
        let channel = index % width;
        let mut acc = 0f32;
        for t in 0..CONV_KERNEL {
            let source = row as i64 - ((CONV_KERNEL - 1 - t) * dilation) as i64;
            if source >= 0 {
                acc += f32::from(conv_in[source as usize * width + channel])
                    * f32::from(conv_weight[channel * CONV_KERNEL + t]);
            }
        }
        let convolved = round_bf16(acc);
        let activated = round_bf16(convolved / (1.0 + (-convolved).exp()));
        out[index] = bf16::from_f32(f32::from(gated[index]) + activated);
    }
    out
}

/// One geometry's host-side inputs, so the control can rewrite one of them.
struct Case {
    geometry: PleBlockGeometry,
    stream: Vec<bf16>,
    key: Vec<bf16>,
    value: Vec<bf16>,
    norm_key: Vec<bf16>,
    norm_query: Vec<bf16>,
    norm_conv: Vec<bf16>,
    conv_weight: Vec<bf16>,
}

impl Case {
    fn width(&self) -> usize {
        self.geometry.width()
    }

    fn oracle(&self) -> Vec<f64> {
        let hidden = self.geometry.hidden;
        let width = self.width();
        let query_normed = grouped_norm(
            &self.stream,
            &self.norm_query,
            width,
            hidden,
            self.geometry.rms_eps,
        );
        let key_normed = grouped_norm(
            &self.key,
            &self.norm_key,
            width,
            hidden,
            self.geometry.rms_eps,
        );
        let gated = gate(
            &key_normed,
            &query_normed,
            &self.value,
            hidden,
            self.geometry.hc_count,
            self.geometry.sqrt_hidden(),
        );
        let conv_in = grouped_norm(
            &gated,
            &self.norm_conv,
            width,
            hidden,
            self.geometry.rms_eps,
        );
        conv_residual(
            &conv_in,
            &gated,
            &self.conv_weight,
            width,
            self.geometry.dilation,
        )
        .iter()
        .map(|v| f64::from(f32::from(*v)))
        .collect()
    }
}

fn case_for(hidden: usize, hc_count: usize) -> Case {
    let width = hidden * hc_count;
    let mut rng = common::Lcg(0x0F1E_2D3C_4B5A_6978);
    let fill = |rng: &mut common::Lcg, len: usize| -> Vec<bf16> {
        (0..len)
            .map(|_| bf16::from_f32(rng.unit() * 2.0 - 1.0))
            .collect()
    };
    Case {
        geometry: PleBlockGeometry {
            hidden,
            hc_count,
            conv_kernel: CONV_KERNEL,
            dilation: DILATION,
            rms_eps: 1.0e-6,
        },
        stream: fill(&mut rng, ROWS * width),
        key: fill(&mut rng, ROWS * width),
        value: fill(&mut rng, ROWS * hidden),
        norm_key: fill(&mut rng, width),
        norm_query: fill(&mut rng, width),
        norm_conv: fill(&mut rng, width),
        conv_weight: fill(&mut rng, width * CONV_KERNEL),
    }
}

fn run_block(ctx: &pegainfer_kernels::tensor::DeviceContext, case: &Case) -> Vec<f64> {
    let hidden = case.geometry.hidden;
    let width = case.width();
    let upload = |source: &[bf16]| {
        let mut slice = ctx.stream.alloc_zeros::<bf16>(source.len()).expect("alloc");
        ctx.stream.memcpy_htod(source, &mut slice).expect("upload");
        slice
    };
    let mut stream_device = HiddenStates::zeros(ctx, width, ROWS).expect("stream");
    ctx.stream
        .memcpy_htod(&case.stream, &mut stream_device.data)
        .expect("upload stream");
    let mut key_device = HiddenStates::zeros(ctx, width, ROWS).expect("key");
    ctx.stream
        .memcpy_htod(&case.key, &mut key_device.data)
        .expect("upload key");
    let mut value_device = HiddenStates::zeros(ctx, hidden, ROWS).expect("value");
    ctx.stream
        .memcpy_htod(&case.value, &mut value_device.data)
        .expect("upload value");
    let norm_key = upload(&case.norm_key);
    let norm_query = upload(&case.norm_query);
    let norm_conv = upload(&case.norm_conv);
    let conv_weight = upload(&case.conv_weight);
    let mut out = HiddenStates::zeros(ctx, width, ROWS).expect("out");
    let mut workspace = ctx
        .stream
        .alloc_zeros::<bf16>(case.geometry.workspace_len(ROWS))
        .expect("workspace");
    ple_block_into(
        ctx,
        &case.geometry,
        &stream_device.data,
        &key_device.data,
        &value_device.data,
        &norm_key,
        &norm_query,
        &norm_conv,
        &conv_weight,
        ROWS,
        &mut out.data,
        &mut workspace,
    )
    .expect("PLE block");
    ctx.sync().expect("sync");
    let got: Vec<bf16> = ctx.stream.clone_dtoh(&out.data).expect("download");
    got.iter().map(|v| f64::from(f32::from(*v))).collect()
}

fn bound(peak: f64) -> f64 {
    // The gate's own double rounding moves it by a bf16 step, which the block
    // multiplies through; a structural fault (wrong branch window, wrong
    // dilation, a conv weight read the wrong way round) is orders larger.
    peak * 2e-2 + 2e-3
}

#[test]
fn every_compiled_ple_geometry_matches_the_reference() {
    let Some(ctx) = common::device_or_skip() else {
        return;
    };
    for &(hidden, hc_count) in COMPILED_PLE_GEOMETRIES {
        let case = case_for(hidden, hc_count);
        case.geometry.validate().expect("compiled PLE geometry");
        let got = run_block(&ctx, &case);
        let want = case.oracle();
        let (diff, peak) = common::worst(&got, &want);
        println!(
            "{hidden}/{hc_count}: max |got - want| = {diff:.3e} over {peak:.3e} (bound {:.3e})",
            bound(peak)
        );
        assert!(
            diff <= bound(peak),
            "{hidden}/{hc_count}: {diff:.3e} > {:.3e}",
            bound(peak)
        );
    }
}

/// The conv weight is `[width, 1, 4]` and the kernel transposes it in registers.
/// Laying the same numbers out tap-major is that transpose left undone, which
/// mixes taps across channels; the reference keeps the true layout, so the
/// deviation must leave the bound.
#[test]
fn a_tap_major_conv_weight_leaves_the_bound() {
    let Some(ctx) = common::device_or_skip() else {
        return;
    };
    for &(hidden, hc_count) in COMPILED_PLE_GEOMETRIES {
        let mut case = case_for(hidden, hc_count);
        let width = case.width();
        let tap_major: Vec<bf16> = (0..width * CONV_KERNEL)
            .map(|at| {
                let (tap, channel) = (at % CONV_KERNEL, at / CONV_KERNEL);
                case.conv_weight[tap * width + channel]
            })
            .collect();
        let want = case.oracle();
        case.conv_weight = tap_major;
        let got = run_block(&ctx, &case);
        let (diff, peak) = common::worst(&got, &want);
        println!("{hidden}/{hc_count} (control): max |got - want| = {diff:.3e} over {peak:.3e}");
        assert!(
            diff > bound(peak),
            "{hidden}/{hc_count}: the control stayed inside {:.3e}",
            bound(peak)
        );
    }
}

#[test]
fn an_uncompiled_ple_geometry_is_refused() {
    let geometry = PleBlockGeometry {
        hidden: 1280,
        hc_count: 4,
        conv_kernel: CONV_KERNEL,
        dilation: DILATION,
        rms_eps: 1.0e-6,
    };
    let err = geometry.validate().unwrap_err().to_string();
    assert!(err.contains("compiled for"), "{err}");
}
