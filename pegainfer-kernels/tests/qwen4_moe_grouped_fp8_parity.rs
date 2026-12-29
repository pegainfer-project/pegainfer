//! The fp8 grouped expert GEMM against a host oracle, at the Qwen4-35B-A3B-FP8
//! leg shapes.
//!
//! The kernel keeps the routed experts in e4m3 and dequantizes each tile with
//! its 128x128 block scale, so the gate here is that its output equals a GEMM
//! over the *dequantized* bank: `bf16(f32(e4m3) * f32(scale))` per weight,
//! f32 accumulation, one bf16 rounding at the end. That is what upstream's
//! `Fp8Dequantize` under `dequantize=True` hands the model. The oracle does the
//! same in f64, so the only freedom left is the kernel's accumulation order —
//! the same freedom the bf16 grouped path carries against the per-expert
//! cuBLAS loop.
//!
//! Both legs of the MoE block are covered at their real widths (gate_up is
//! `[2 * 512, 2048]` and down is `[2048, 512]`), at two batch densities so both
//! of the kernel's tile shapes run: a decode-sized batch (~17 routed rows per
//! expert, the 16-row tile) and a prefill-sized one (~36 rows per expert, the
//! 32-row prefetched tile). The expert distribution leaves experts empty,
//! crosses a tile boundary and leaves partial tiles. A negative control swaps
//! two experts' scale grids and must leave the bound.
//!
//!   cargo test --release -p pegainfer-kernels --features qwen4 \
//!     --test qwen4_moe_grouped_fp8_parity -- --nocapture

#![cfg(feature = "qwen4")]

mod common;

use half::bf16;
use pegainfer_kernels::ops::FP8_SCALE_BLOCK;
use pegainfer_kernels::ops::Qwen4Fp8Experts;
use pegainfer_kernels::ops::Qwen4GroupedFp8Scratch;
use pegainfer_kernels::ops::Qwen4MoeGeometry;
use pegainfer_kernels::ops::qwen4_moe_grouped_fp8_gemm_into;
use pegainfer_kernels::tensor::DeviceContext;
use pegainfer_kernels::tensor::HiddenStates;

/// The expert count is the checkpoint's routing geometry's, reduced so the host
/// oracle stays a unit test; the widths are the real ones.
const EXPERTS: usize = 8;

/// e4m3 (OCP FP8) to f32, the same decode the model crate's n-gram gather uses.
fn e4m3_to_f32(byte: u8) -> f32 {
    let sign = if byte & 0x80 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((byte >> 3) & 0x0f);
    let mantissa = f32::from(byte & 0x07);
    let magnitude = if exponent == 0 {
        mantissa * (1.0 / 512.0)
    } else if exponent == 15 && byte & 0x07 == 7 {
        return f32::NAN;
    } else {
        (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7)
    };
    sign * magnitude
}

/// Deterministic junk, distinct per element.
struct Case {
    name: String,
    n: usize,
    k: usize,
    /// Rows per expert; the sum is the pair count.
    rows: Vec<usize>,
}

fn cases() -> Vec<Case> {
    // 140 pairs -> 17 rows per expert (the 16-row tile); 287 -> 35 (the 64-row
    // tile). Both leave experts empty and mix whole and partial tiles.
    let small = vec![3, 0, 70, 1, 64, 0, 0, 2];
    let large = vec![130, 0, 90, 1, 64, 0, 0, 2];
    let mut cases = Vec::new();
    for (label, rows) in [("decode-sized", small), ("prefill-sized", large)] {
        for (leg, n, k) in [("gate_up leg", 2 * 512, 2048), ("down leg", 2048, 512)] {
            cases.push(Case {
                name: format!("{leg} ({label} batch)"),
                n,
                k,
                rows: rows.clone(),
            });
        }
    }
    cases
}

fn indptr(rows: &[usize]) -> Vec<i32> {
    let mut at = 0i32;
    let mut out = vec![0i32];
    for &count in rows {
        at += count as i32;
        out.push(at);
    }
    out
}

/// The oracle: dequantize each used expert to bf16 and accumulate in f64.
fn oracle(case: &Case, weight: &[u8], scale: &[f32], x: &[bf16], indptr: &[i32]) -> Vec<f64> {
    let pairs = *indptr.last().unwrap() as usize;
    let scale_cols = case.k.div_ceil(FP8_SCALE_BLOCK);
    let mut out = vec![0f64; pairs * case.n];
    for (expert, &rows) in case.rows.iter().enumerate() {
        let first = indptr[expert] as usize;
        if rows == 0 {
            continue;
        }
        let slab = &weight[expert * case.n * case.k..(expert + 1) * case.n * case.k];
        let scales = &scale[expert * case.n.div_ceil(FP8_SCALE_BLOCK) * scale_cols..];
        let mut dequant = vec![0f32; case.n * case.k];
        for row in 0..case.n {
            let s_row = &scales[(row / FP8_SCALE_BLOCK) * scale_cols..];
            for col in 0..case.k {
                let byte = slab[row * case.k + col];
                dequant[row * case.k + col] = f32::from(bf16::from_f32(
                    e4m3_to_f32(byte) * s_row[col / FP8_SCALE_BLOCK],
                ));
            }
        }
        for m in 0..rows {
            let x_row = &x[(first + m) * case.k..(first + m + 1) * case.k];
            for row in 0..case.n {
                let w_row = &dequant[row * case.k..(row + 1) * case.k];
                let mut acc = 0f64;
                for col in 0..case.k {
                    acc += f64::from(f32::from(x_row[col])) * f64::from(w_row[col]);
                }
                out[(first + m) * case.n + row] = acc;
            }
        }
    }
    out
}

/// Run one case; `swap` exchanges the scale grids of two experts that both
/// carry rows, which is the negative control.
fn run(ctx: &DeviceContext, case: &Case, swap: bool) -> (Vec<f64>, Vec<f64>) {
    let pairs: usize = case.rows.iter().sum();
    let mut rng = common::Lcg(0x2545_F491_4F6C_DD1D);

    let mut weight = vec![0u8; EXPERTS * case.n * case.k];
    for byte in &mut weight {
        // Any byte but the two NaN encodings.
        let mut value = (rng.next() & 0xff) as u8;
        if value & 0x7f == 0x7f {
            value &= 0x7e;
        }
        *byte = value;
    }
    let scale_rows = case.n.div_ceil(FP8_SCALE_BLOCK);
    let scale_cols = case.k.div_ceil(FP8_SCALE_BLOCK);
    let mut scale = vec![0f32; EXPERTS * scale_rows * scale_cols];
    for value in &mut scale {
        *value = 0.02 + 0.38 * rng.unit();
    }
    let mut x = vec![bf16::ZERO; pairs * case.k];
    for value in &mut x {
        *value = bf16::from_f32(rng.unit() * 2.0 - 1.0);
    }

    let indptr_host = indptr(&case.rows);
    // The oracle is always the correct bank; only the device sees the control's
    // swapped scale grids.
    let want = oracle(case, &weight, &scale, &x, &indptr_host);
    if swap {
        let (a, b) = (2usize, 0usize);
        let len = scale_rows * scale_cols;
        for i in 0..len {
            scale.swap(a * len + i, b * len + i);
        }
    }
    let mut x_device = HiddenStates::zeros(ctx, case.k, pairs).expect("x");
    ctx.stream
        .memcpy_htod(&x, &mut x_device.data)
        .expect("upload x");
    let mut indptr = ctx.stream.alloc_zeros::<i32>(EXPERTS + 1).expect("indptr");
    ctx.stream
        .memcpy_htod(&indptr_host, &mut indptr)
        .expect("upload indptr");
    let mut weight_device = ctx.stream.alloc_zeros::<u8>(weight.len()).expect("bank");
    ctx.stream
        .memcpy_htod(&weight, &mut weight_device)
        .expect("upload bank");
    let mut scale_device = ctx.stream.alloc_zeros::<f32>(scale.len()).expect("scales");
    ctx.stream
        .memcpy_htod(&scale, &mut scale_device)
        .expect("upload scales");

    let geometry = Qwen4MoeGeometry {
        hidden: case.k,
        experts: EXPERTS,
        top_k: 1,
        shared_intermediate: 1,
    };
    let mut scratch = Qwen4GroupedFp8Scratch::new(ctx, &geometry).expect("scratch");
    let mut out = HiddenStates::zeros(ctx, case.n, pairs).expect("out");
    qwen4_moe_grouped_fp8_gemm_into(
        ctx,
        &geometry,
        &x_device,
        &Qwen4Fp8Experts {
            weight: weight_device,
            scale: scale_device,
        },
        case.n,
        &indptr,
        &mut scratch,
        &mut out,
    )
    .expect("fp8 grouped GEMM");
    ctx.sync().expect("sync");
    let got: Vec<bf16> = ctx.stream.clone_dtoh(&out.data).expect("download out");
    let got: Vec<f64> = got.iter().map(|v| f64::from(f32::from(*v))).collect();
    (got, want)
}

#[test]
fn the_fp8_grouped_gemm_matches_the_dequantized_bank() {
    let Some(ctx) = common::device_or_skip() else {
        return;
    };
    for case in cases() {
        let (got, want) = run(&ctx, &case, false);
        let (diff, peak) = common::worst(&got, &want);
        // One bf16 rounding of the true sum is 2^-9 of it; the kernel's f32
        // accumulation adds a few orders less.
        let bound = peak * 4e-3 + 1e-3;
        println!(
            "{}: max |got - want| = {diff:.3e} over a peak of {peak:.3e} (bound {bound:.3e})",
            case.name
        );
        assert!(diff <= bound, "{}: {diff:.3e} > {bound:.3e}", case.name);
    }
}

#[test]
fn a_swapped_scale_grid_leaves_the_bound() {
    let Some(ctx) = common::device_or_skip() else {
        return;
    };
    for case in cases() {
        let (got, want) = run(&ctx, &case, true);
        let (diff, peak) = common::worst(&got, &want);
        let bound = peak * 4e-3 + 1e-3;
        println!(
            "{} (control): max |got - want| = {diff:.3e} over a peak of {peak:.3e}",
            case.name
        );
        assert!(
            diff > bound,
            "{}: the control stayed inside {bound:.3e}",
            case.name
        );
    }
}
