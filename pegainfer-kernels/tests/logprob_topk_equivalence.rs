//! Equivalence and batch-invariance gate for `logprob_topk_batch_bf16_into`.
//!
//! Compares the vectorized / single-pass top-K CUDA kernel against a pure CPU
//! `f64` oracle across aligned and odd/unaligned vocabulary widths, every
//! compile-time capacity tier (`CAP = 0, 1, 8, 20` and the `k_max > 20`
//! multi-pass fallback), heavy-tie / degenerate rows, and `alone` vs `packed`
//! batch-composition invariance.
//!
//! Note on floating-point reduction order: vectorized 8-element `uint4` loads
//! and warp-shuffle + 8-warp reductions change the `double` summation order
//! relative to a scalar stride-256 scan. `row_max`, `picked_rank`, and
//! `topk_ids` are mathematically exact; `picked_lp` and `topk_vals` are
//! bounded within 1 ULP of the `f64` oracle (and are strictly bit-identical
//! across batch compositions for any fixed tensor width and alignment).
//!
//! Run on a GPU box with:
//!
//! ```text
//! PEGAINFER_REQUIRE_GPU=1 cargo test --release -p pegainfer-kernels \
//!     --test logprob_topk_equivalence
//! ```

mod common;

use half::bf16;
use pegainfer_kernels::ops::logprob_topk_batch_bf16_into;
use pegainfer_kernels::tensor::DeviceContext;
use pegainfer_kernels::tensor::HiddenStates;

struct OracleRow {
    picked_lp: f32,
    picked_rank: i32,
    topk_vals: Vec<f32>,
    topk_ids: Vec<i32>,
}

fn oracle_row(row: &[bf16], picked: usize, k: usize) -> OracleRow {
    let mut row_max = f32::NEG_INFINITY;
    let picked_val = row[picked].to_f32();
    let mut picked_rank = 0i32;

    for &raw in row {
        let v = raw.to_f32();
        if v > row_max {
            row_max = v;
        }
        if v >= picked_val {
            picked_rank += 1;
        }
    }

    let mut sum = 0.0f64;
    for &raw in row {
        let v = raw.to_f32();
        sum += f64::from((v - row_max).exp());
    }
    let lse = row_max + (sum.ln() as f32);
    let picked_lp = picked_val - lse;

    let mut pairs: Vec<(f32, i32)> = row
        .iter()
        .enumerate()
        .map(|(i, raw)| (raw.to_f32(), i as i32))
        .collect();
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let topk_vals = pairs.iter().take(k).map(|&(v, _)| v - lse).collect();
    let topk_ids = pairs.iter().take(k).map(|&(_, id)| id).collect();

    OracleRow {
        picked_lp,
        picked_rank,
        topk_vals,
        topk_ids,
    }
}

fn ulp_diff(a: f32, b: f32) -> u32 {
    if a.is_nan() && b.is_nan() {
        return 0;
    }
    if a.is_infinite() && b.is_infinite() && a.signum() == b.signum() {
        return 0;
    }
    a.to_bits().abs_diff(b.to_bits())
}

#[allow(clippy::too_many_arguments)]
fn run_gpu(
    ctx: &DeviceContext,
    logits_host: &[bf16],
    seq_len: usize,
    vocab: usize,
    row_indices: &[i32],
    picked: &[i32],
    top_k: &[i32],
    k_max: usize,
) -> (Vec<f32>, Vec<i32>, Vec<f32>, Vec<i32>) {
    let rows = row_indices.len();
    let logits = HiddenStates::from_host(ctx, logits_host, vocab, seq_len).expect("upload logits");
    let d_rows = ctx.stream.clone_htod(row_indices).expect("upload rows");
    let d_picked = ctx.stream.clone_htod(picked).expect("upload picked");
    let d_topk = ctx.stream.clone_htod(top_k).expect("upload top_k");

    let mut d_lp = ctx.stream.alloc_zeros::<f32>(rows).expect("alloc lp");
    let mut d_rank = ctx.stream.alloc_zeros::<i32>(rows).expect("alloc rank");
    let topk_len = (rows * k_max).max(1);
    let mut d_vals = ctx.stream.alloc_zeros::<f32>(topk_len).expect("alloc vals");
    let mut d_ids = ctx.stream.alloc_zeros::<i32>(topk_len).expect("alloc ids");

    unsafe {
        logprob_topk_batch_bf16_into(
            ctx,
            logits.as_ref(),
            &d_rows,
            &d_picked,
            &d_topk,
            rows,
            k_max,
            &mut d_lp,
            &mut d_rank,
            &mut d_vals,
            &mut d_ids,
        )
        .expect("logprob_topk_batch_bf16_into");
    }
    ctx.sync().expect("sync");

    (
        ctx.stream.clone_dtoh(&d_lp).expect("dtoh lp"),
        ctx.stream.clone_dtoh(&d_rank).expect("dtoh rank"),
        ctx.stream.clone_dtoh(&d_vals).expect("dtoh vals"),
        ctx.stream.clone_dtoh(&d_ids).expect("dtoh ids"),
    )
}

fn make_scaled_logits(seed: u64, rows: usize, vocab: usize, scale: f32) -> Vec<bf16> {
    common::fill(seed, rows * vocab)
        .into_iter()
        .map(|v| bf16::from_f32(v.to_f32() * scale))
        .collect()
}

#[test]
fn oracle_equivalence_across_shapes_and_k_paths() {
    let Some(ctx) = common::device_or_skip() else {
        return;
    };

    let cases: &[(usize, &[i32], usize)] = &[
        (4_096, &[0, 0], 0),
        (4_096, &[1, 1], 1),
        (4_096, &[0, 1, 5, 8], 8),
        (4_096, &[0, 1, 5, 20], 20),
        (4_096, &[25, 13], 25),
        (137, &[0, 1, 5, 20], 20),
        (137, &[25, 7], 25),
        (151_936, &[0, 1, 5, 20], 20),
        (151_937, &[5, 20], 20),
        (248_320, &[5, 20], 20),
    ];

    for (case_idx, &(vocab, top_k, k_max)) in cases.iter().enumerate() {
        let rows = top_k.len();
        let logits = make_scaled_logits(0x1298_0000 + case_idx as u64, rows, vocab, 8.0);
        let row_indices: Vec<i32> = (0..rows as i32).collect();
        let picked: Vec<i32> = (0..rows).map(|r| ((r * 997 + 13) % vocab) as i32).collect();

        let (lp, rank, vals, ids) = run_gpu(
            &ctx,
            &logits,
            rows,
            vocab,
            &row_indices,
            &picked,
            top_k,
            k_max,
        );

        for r in 0..rows {
            let k = top_k[r] as usize;
            let oracle = oracle_row(&logits[r * vocab..(r + 1) * vocab], picked[r] as usize, k);
            assert_eq!(rank[r], oracle.picked_rank, "vocab={vocab} row={r} rank");
            let lp_ulp = ulp_diff(lp[r], oracle.picked_lp);
            assert!(
                lp_ulp <= 1,
                "vocab={vocab} row={r} picked_lp={} oracle={} ulp={lp_ulp}",
                lp[r],
                oracle.picked_lp
            );
            for j in 0..k {
                let off = r * k_max + j;
                assert_eq!(
                    ids[off], oracle.topk_ids[j],
                    "vocab={vocab} row={r} j={j} id"
                );
                let v_ulp = ulp_diff(vals[off], oracle.topk_vals[j]);
                assert!(
                    v_ulp <= 1,
                    "vocab={vocab} row={r} j={j} val={} oracle={} ulp={v_ulp}",
                    vals[off],
                    oracle.topk_vals[j]
                );
            }
        }
    }
}

#[test]
fn edge_cases_ties_equal_and_neg_inf() {
    let Some(ctx) = common::device_or_skip() else {
        return;
    };

    let vocab = 1024;
    let mut logits = Vec::with_capacity(3 * vocab);

    // Row 0: heavy ties (only 4 distinct values)
    let palette = [
        bf16::from_f32(-2.0),
        bf16::from_f32(0.5),
        bf16::from_f32(3.0),
        bf16::from_f32(3.0),
    ];
    for i in 0..vocab {
        logits.push(palette[i % palette.len()]);
    }
    // Row 1: all equal
    logits.extend(std::iter::repeat_n(bf16::from_f32(1.25), vocab));
    // Row 2: all -inf
    logits.extend(std::iter::repeat_n(
        bf16::from_f32(f32::NEG_INFINITY),
        vocab,
    ));

    let row_indices = [0i32, 1, 2];
    let picked = [17i32, 512, 0];

    for &k_max in &[8usize, 20, 25] {
        let top_k = [k_max as i32; 3];
        let (lp, rank, vals, ids) = run_gpu(
            &ctx,
            &logits,
            3,
            vocab,
            &row_indices,
            &picked,
            &top_k,
            k_max,
        );

        for r in 0..3 {
            let oracle = oracle_row(
                &logits[r * vocab..(r + 1) * vocab],
                picked[r] as usize,
                k_max,
            );
            assert_eq!(
                rank[r], oracle.picked_rank,
                "edge row={r} k_max={k_max} rank"
            );
            if r < 2 {
                assert!(ulp_diff(lp[r], oracle.picked_lp) <= 1);
            }
            for j in 0..k_max {
                let off = r * k_max + j;
                assert_eq!(
                    ids[off], oracle.topk_ids[j],
                    "edge row={r} k_max={k_max} j={j} id"
                );
                if r < 2 {
                    assert!(ulp_diff(vals[off], oracle.topk_vals[j]) <= 1);
                }
            }
        }
    }
}

#[test]
fn batch_composition_bitwise_invariance() {
    let Some(ctx) = common::device_or_skip() else {
        return;
    };

    for &vocab in &[151_936usize, 137] {
        let seq_len = 8;
        let logits = make_scaled_logits(0xBEEF_0000 + vocab as u64, seq_len, vocab, 6.0);
        let target_row = 5i32;
        let target_picked = (vocab / 3) as i32;

        // Alone: rows=1, k_max=5 (CAP=8)
        let (lp_a, rank_a, vals_a, ids_a) = run_gpu(
            &ctx,
            &logits,
            seq_len,
            vocab,
            &[target_row],
            &[target_picked],
            &[5],
            5,
        );

        // Packed: rows=8, k_max=20 (CAP=20), target_row placed at slot 3
        let packed_rows = [7, 2, 0, target_row, 4, 1, 6, 3];
        let packed_picked = [1, 2, 3, target_picked, 5, 6, 7, 8];
        let packed_topk = [20, 0, 1, 5, 12, 20, 3, 0];
        let (lp_p, rank_p, vals_p, ids_p) = run_gpu(
            &ctx,
            &logits,
            seq_len,
            vocab,
            &packed_rows,
            &packed_picked,
            &packed_topk,
            20,
        );

        let slot = 3;
        assert_eq!(rank_a[0], rank_p[slot], "vocab={vocab} rank invariance");
        assert_eq!(
            lp_a[0].to_bits(),
            lp_p[slot].to_bits(),
            "vocab={vocab} picked_lp bitwise invariance"
        );
        for j in 0..5 {
            assert_eq!(
                ids_a[j],
                ids_p[slot * 20 + j],
                "vocab={vocab} j={j} id invariance"
            );
            assert_eq!(
                vals_a[j].to_bits(),
                vals_p[slot * 20 + j].to_bits(),
                "vocab={vocab} j={j} val bitwise invariance"
            );
        }
    }
}
