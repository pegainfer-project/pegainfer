//! Gated QSA sparse attention at both compiled head geometries.
//!
//! `csrc/qwen4/qwen4_qsa_sparse_attention.cu` instantiates one kernel per
//! `(query heads, K/V heads)` pair — (24, 2) for Qwen3.8-Flash-Next and (16, 2)
//! for Qwen4-35B-A3B-FP8 — so each needs its own gate. The oracle walks the
//! row's kept tokens in ascending order, scores them with the row's own query
//! head against its K/V head, runs the softmax and the output gate, and rounds
//! where the kernel rounds: the attention is stored bf16 before the gate
//! multiplies it.
//!
//!   cargo test --release -p pegainfer-kernels --features qwen4 \
//!     --test qwen4_qsa_sparse_attention_geometries -- --nocapture

#![cfg(feature = "qwen4")]

mod common;

use half::bf16;
use pegainfer_kernels::ops::COMPILED_QSA_GEOMETRIES;
use pegainfer_kernels::ops::qsa_sparse_attention_into;
use pegainfer_kernels::paged_kv::PagedKvLayout;
use pegainfer_kernels::tensor::HiddenStates;

const HEAD_DIM: usize = 256;
const PAGE: usize = 16;
/// Tokens in the sequence; three query rows sit at its tail.
const TOKENS: usize = 40;
const ROWS: usize = 3;

/// One case's host-side buffers, so the control can reuse them with a bent mask.
struct Case {
    q_full: Vec<bf16>,
    q_prepped: Vec<bf16>,
    pool: Vec<bf16>,
    mask: Vec<u8>,
    layout: PagedKvLayout,
}

fn build(heads: usize, kv_heads: usize) -> Case {
    let mut rng = common::Lcg(0x1234_5678_9ABC_DEF1);
    let layout = PagedKvLayout::new(1, kv_heads, HEAD_DIM, PAGE);
    let pages = TOKENS.div_ceil(PAGE);
    let mut pool = vec![bf16::ZERO; pages * layout.page_stride];
    for value in pool.iter_mut() {
        *value = bf16::from_f32(rng.unit() * 2.0 - 1.0);
    }
    let mut q_full = vec![bf16::ZERO; ROWS * heads * 2 * HEAD_DIM];
    for value in q_full.iter_mut() {
        *value = bf16::from_f32(rng.unit() * 2.0 - 1.0);
    }
    let mut q_prepped = vec![bf16::ZERO; ROWS * heads * HEAD_DIM];
    for value in q_prepped.iter_mut() {
        *value = bf16::from_f32(rng.unit() * 2.0 - 1.0);
    }
    // Each row keeps its own causal prefix minus a few dropped tokens, so the
    // kept set differs per row and the tail is incomplete.
    let first = TOKENS - ROWS;
    let mut mask = vec![0u8; ROWS * TOKENS];
    for row in 0..ROWS {
        let position = first + row;
        for token in 0..=position {
            mask[row * TOKENS + token] = u8::from((token * 7 + row) % 5 != 0 || token == position);
        }
    }
    Case {
        q_full,
        q_prepped,
        pool,
        mask,
        layout,
    }
}

fn oracle(case: &Case, heads: usize, kv_heads: usize) -> Vec<f64> {
    let group = heads / kv_heads;
    let first = TOKENS - ROWS;
    let scale = 1.0 / (HEAD_DIM as f64).sqrt();
    let mut out = vec![0f64; ROWS * heads * HEAD_DIM];
    for row in 0..ROWS {
        let position = first + row;
        let kept: Vec<usize> = (0..=position)
            .filter(|&token| case.mask[row * TOKENS + token] != 0)
            .collect();
        for head in 0..heads {
            let kv_head = head / group;
            let q = &case.q_prepped[row * heads * HEAD_DIM + head * HEAD_DIM..][..HEAD_DIM];
            let gate = &case.q_full[row * heads * 2 * HEAD_DIM + head * 2 * HEAD_DIM + HEAD_DIM..]
                [..HEAD_DIM];
            let mut scores = Vec::with_capacity(kept.len());
            for &token in &kept {
                let page = token / PAGE;
                let at = page * case.layout.page_stride
                    + (token % PAGE) * kv_heads * HEAD_DIM
                    + kv_head * HEAD_DIM;
                let k = &case.pool[at..at + HEAD_DIM];
                let dot: f64 = q
                    .iter()
                    .zip(k)
                    .map(|(a, b)| f64::from(f32::from(*a)) * f64::from(f32::from(*b)))
                    .sum();
                scores.push(dot * scale);
            }
            let peak = scores.iter().fold(f64::NEG_INFINITY, |acc, v| acc.max(*v));
            let weights: Vec<f64> = scores.iter().map(|s| (s - peak).exp()).collect();
            let total: f64 = weights.iter().sum();
            for d in 0..HEAD_DIM {
                let mut acc = 0f64;
                for (weight, &token) in weights.iter().zip(&kept) {
                    let page = token / PAGE;
                    let at = page * case.layout.page_stride
                        + (token % PAGE) * kv_heads * HEAD_DIM
                        + kv_head * HEAD_DIM
                        + case.layout.kv_block_len
                        + d;
                    acc += weight * f64::from(f32::from(case.pool[at]));
                }
                // The kernel stores the attention in bf16 before the gate.
                let attention = f64::from(f32::from(bf16::from_f32((acc / total) as f32)));
                let sigmoid = 1.0 / (1.0 + (-f64::from(f32::from(gate[d]))).exp());
                out[row * heads * HEAD_DIM + head * HEAD_DIM + d] = attention * sigmoid;
            }
        }
    }
    out
}

fn run(
    ctx: &pegainfer_kernels::tensor::DeviceContext,
    case: &Case,
    heads: usize,
    kv_heads: usize,
) -> Vec<f64> {
    let mut q_full = HiddenStates::zeros(ctx, heads * 2 * HEAD_DIM, ROWS).expect("q_full");
    ctx.stream
        .memcpy_htod(&case.q_full, &mut q_full.data)
        .expect("upload q_full");
    let mut q_prepped = HiddenStates::zeros(ctx, heads * HEAD_DIM, ROWS).expect("q_prepped");
    ctx.stream
        .memcpy_htod(&case.q_prepped, &mut q_prepped.data)
        .expect("upload q_prepped");
    let mut pool = ctx
        .stream
        .alloc_zeros::<bf16>(case.pool.len())
        .expect("pool");
    ctx.stream
        .memcpy_htod(&case.pool, &mut pool)
        .expect("upload pool");
    let mut mask = ctx.stream.alloc_zeros::<u8>(case.mask.len()).expect("mask");
    ctx.stream
        .memcpy_htod(&case.mask, &mut mask)
        .expect("upload mask");
    let mut out = HiddenStates::zeros(ctx, heads * HEAD_DIM, ROWS).expect("out");
    qsa_sparse_attention_into(
        ctx,
        &q_full,
        &q_prepped,
        0,
        ROWS,
        TOKENS - ROWS,
        &pool,
        &case.layout,
        0,
        &mask,
        TOKENS,
        heads,
        kv_heads,
        &mut out,
    )
    .expect("sparse attention");
    ctx.sync().expect("sync");
    let got: Vec<bf16> = ctx.stream.clone_dtoh(&out.data).expect("download out");
    got.iter().map(|v| f64::from(f32::from(*v))).collect()
}

#[test]
fn every_compiled_head_geometry_matches_the_reference() {
    let Some(ctx) = common::device_or_skip() else {
        return;
    };
    for &(heads, kv_heads) in COMPILED_QSA_GEOMETRIES {
        let case = build(heads, kv_heads);
        let want = oracle(&case, heads, kv_heads);
        let got = run(&ctx, &case, heads, kv_heads);
        let (diff, peak) = common::worst(&got, &want);
        let bound = peak * 6e-3 + 2e-3;
        println!(
            "{heads}/{kv_heads}: max |got - want| = {diff:.3e} over {peak:.3e} (bound {bound:.3e})"
        );
        assert!(
            diff <= bound,
            "{heads}/{kv_heads}: {diff:.3e} > {bound:.3e}"
        );
    }
}

#[test]
fn a_bent_mask_leaves_the_bound() {
    let Some(ctx) = common::device_or_skip() else {
        return;
    };
    for &(heads, kv_heads) in COMPILED_QSA_GEOMETRIES {
        let mut case = build(heads, kv_heads);
        let want = oracle(&case, heads, kv_heads);
        // Drop the last row's newest kept token, which is the one only that row
        // can see.
        let last = TOKENS - 1;
        case.mask[(ROWS - 1) * TOKENS + last] = 0;
        let got = run(&ctx, &case, heads, kv_heads);
        let (diff, peak) = common::worst(&got, &want);
        let bound = peak * 6e-3 + 2e-3;
        println!("{heads}/{kv_heads} (control): max |got - want| = {diff:.3e}");
        assert!(
            diff > bound,
            "{heads}/{kv_heads}: the control stayed inside {bound:.3e}"
        );
    }
}
