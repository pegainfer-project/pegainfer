//! The MoE router at both compiled geometries.
//!
//! `csrc/qwen4/qwen4_moe_route.cu` instantiates one kernel per
//! `(experts, top_k)` pair — (512, 10) for Qwen3.8-Flash-Next and (256, 8) for
//! Qwen4-35B-A3B-FP8 — and the launcher refuses anything else, so each pair
//! needs its own gate. The oracle is the reference's own sequence: an fp32
//! softmax over the stored bf16 logits, `top_k` passes in the canonical order
//! (descending probability, ascending expert index inside a tie), and the
//! `norm_topk_prob` renormalization over the selected sum accumulated in that
//! same order.
//!
//!   cargo test --release -p pegainfer-kernels --features qwen4 \
//!     --test qwen4_moe_route_geometries -- --nocapture

#![cfg(feature = "qwen4")]

mod common;

use half::bf16;
use pegainfer_kernels::ops::COMPILED_ROUTE_GEOMETRIES;
use pegainfer_kernels::ops::Qwen4MoeGeometry;
use pegainfer_kernels::ops::qwen4_moe_route_into;
use pegainfer_kernels::tensor::HiddenStates;

/// Rows per case: one token, a short prompt, and a batch that spans many
/// blocks.
const ROWS: &[usize] = &[1, 7, 300];

fn logits(rows: usize, experts: usize, seed: u64) -> Vec<bf16> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..rows * experts)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = (state >> 40) as f32 / (1u32 << 24) as f32;
            bf16::from_f32(unit * 8.0 - 4.0)
        })
        .collect()
}

/// The reference's routing for one row, in the kernel's order and rounding.
fn route_row(row: &[bf16], top_k: usize, renorm: bool) -> (Vec<bf16>, Vec<i32>) {
    let values: Vec<f32> = row.iter().map(|v| f32::from(*v)).collect();
    let peak = values.iter().fold(f32::NEG_INFINITY, |acc, v| acc.max(*v));
    let exps: Vec<f32> = values.iter().map(|v| (*v - peak).exp()).collect();
    let total: f32 = exps.iter().sum();
    let mut probs: Vec<f32> = exps.iter().map(|v| v / total).collect();
    let mut picks = Vec::with_capacity(top_k);
    let mut ids = Vec::with_capacity(top_k);
    let mut selected_sum = 0f32;
    for _ in 0..top_k {
        let mut best = 0usize;
        for expert in 1..probs.len() {
            if probs[expert] > probs[best] {
                best = expert;
            }
        }
        selected_sum += probs[best];
        picks.push(probs[best]);
        ids.push(best as i32);
        probs[best] = f32::NEG_INFINITY;
    }
    let weights = picks
        .into_iter()
        .map(|value| bf16::from_f32(if renorm { value / selected_sum } else { value }))
        .collect();
    (weights, ids)
}

#[test]
fn every_compiled_route_geometry_matches_the_reference() {
    let Some(ctx) = common::device_or_skip() else {
        return;
    };
    for &(experts, top_k) in COMPILED_ROUTE_GEOMETRIES {
        for &rows in ROWS {
            for renorm in [true, false] {
                let values = logits(rows, experts, (experts * 31 + rows) as u64);
                let geometry = Qwen4MoeGeometry {
                    hidden: 8,
                    experts,
                    top_k,
                    shared_intermediate: 8,
                };
                let mut input = HiddenStates::zeros(&ctx, experts, rows).expect("logits");
                ctx.stream
                    .memcpy_htod(&values, &mut input.data)
                    .expect("upload logits");
                let pairs = rows * top_k;
                let mut weights = ctx.stream.alloc_zeros::<bf16>(pairs).expect("weights");
                let mut ids = ctx.stream.alloc_zeros::<i32>(pairs).expect("ids");
                qwen4_moe_route_into(&ctx, &geometry, renorm, &input, &mut weights, &mut ids)
                    .expect("route");
                ctx.sync().expect("sync");
                let got_weights: Vec<bf16> = ctx.stream.clone_dtoh(&weights).expect("weights");
                let got_ids: Vec<i32> = ctx.stream.clone_dtoh(&ids).expect("ids");
                for row in 0..rows {
                    let (want_weights, want_ids) =
                        route_row(&values[row * experts..(row + 1) * experts], top_k, renorm);
                    assert_eq!(
                        &got_ids[row * top_k..(row + 1) * top_k],
                        want_ids.as_slice(),
                        "{experts}/{top_k} row {row} renorm {renorm}: ids"
                    );
                    for k in 0..top_k {
                        let got = f32::from(got_weights[row * top_k + k]);
                        let want = f32::from(want_weights[k]);
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "{experts}/{top_k} row {row} renorm {renorm} slot {k}: {got} vs {want}"
                        );
                    }
                }
                println!("{experts} experts top-{top_k}, {rows} rows, renorm {renorm}: bitwise");
            }
        }
    }
}

#[test]
fn an_uncompiled_route_geometry_is_refused() {
    let geometry = Qwen4MoeGeometry {
        hidden: 8,
        experts: 128,
        top_k: 4,
        shared_intermediate: 8,
    };
    let err = geometry.validate().unwrap_err().to_string();
    assert!(err.contains("compiled for"), "{err}");
}
