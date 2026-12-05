//! DFlash2's context window is fixed at the anchor for the entire draft block.
//! Every query sees that context and all draft slots, including future slots.
//! The dense range kernel is the reference; the paged split path must agree
//! with it, including a window start that falls mid-page.

mod common;

use half::bf16;
use pegainfer_kernels::ops::PrefillPagedPlan;
use pegainfer_kernels::ops::paged_prefill_noncausal_split_into;
use pegainfer_kernels::ops::single_prefill_nhd_noncausal_range_into;
use pegainfer_kernels::tensor::HiddenStates;

#[test]
fn anchor_window_and_full_draft_block_match_reference() {
    let Some(ctx) = common::device_or_skip() else {
        return;
    };
    let q_heads = 4;
    let kv_heads = 2;
    let head_dim = 128;
    let query_rows = 3;
    let capacity = 10;
    let q_width = q_heads * head_dim;
    let kv_width = kv_heads * head_dim;
    let q = HiddenStates::zeros(&ctx, q_width, query_rows + 2).unwrap();
    let k = HiddenStates::zeros(&ctx, kv_width, capacity).unwrap();
    // Zero Q/K makes softmax uniform: the oracle is the mean of visible V.
    // Large values outside the live range catch offset/extent mistakes.
    let row_values = [
        128.0, 128.0, 128.0, 4.0, 8.0, 16.0, 32.0, 64.0, 256.0, 256.0,
    ];
    let values: Vec<bf16> = (0..capacity * kv_width)
        .map(|i| {
            let row = i / kv_width;
            let head = (i % kv_width) / head_dim;
            let dim = i % head_dim;
            bf16::from_f32(row_values[row] + head as f32 * 128.0 + dim as f32 / 128.0)
        })
        .collect();
    let v = HiddenStates::from_host(&ctx, &values, kv_width, capacity).unwrap();
    for kv_start in [0, 3, 5] {
        let mut output = HiddenStates::from_host(
            &ctx,
            &vec![bf16::from_f32(-32.0); (query_rows + 2) * q_width],
            q_width,
            query_rows + 2,
        )
        .unwrap();
        single_prefill_nhd_noncausal_range_into(
            &ctx,
            &q,
            1,
            query_rows,
            &k,
            &v,
            &mut output,
            q_heads,
            kv_heads,
            head_dim,
            kv_start..8,
        )
        .unwrap();
        let actual = output.to_host(&ctx).unwrap();
        for row in 0..query_rows + 2 {
            for head in 0..q_heads {
                for dim in 0..head_dim {
                    let expected = if row == 0 || row == query_rows + 1 {
                        -32.0
                    } else {
                        (kv_start..8)
                            .map(|kv| values[kv * kv_width + (head / 2) * head_dim + dim].to_f32())
                            .sum::<f32>()
                            / (8 - kv_start) as f32
                    };
                    let got = actual[row * q_width + head * head_dim + dim];
                    assert!(
                        (got - expected).abs() <= expected.abs().max(1.0) / 128.0,
                        "start={kv_start} row={row} head={head} dim={dim}: {got} != {expected}"
                    );
                }
            }
        }
    }
}

/// The paged split path must reproduce the dense range semantics: one fixed
/// window start shared by every query of a request's block, addressed through
/// the page table, with a start that falls mid-page.
///
/// Zero Q/K make softmax uniform, so the oracle is the mean of the visible V
/// rows. Two requests share pages and have different committed lengths, and
/// the logical→physical page map is a permutation so a kernel that ignores the
/// table cannot pass.
#[test]
fn paged_split_matches_dense_window_at_a_mid_page_start() {
    const Q_HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 128;
    const PAGE: usize = 4;
    const BLOCK: usize = 3;
    const POOL_PAGES: usize = 3;
    const A_COMMITTED: usize = 5;
    const B_COMMITTED: usize = 9;
    let Some(ctx) = common::device_or_skip() else {
        return;
    };
    let group = Q_HEADS / KV_HEADS;
    let q_width = Q_HEADS * HEAD_DIM;
    let kv_width = KV_HEADS * HEAD_DIM;
    let slots = POOL_PAGES * PAGE;

    // Logical position -> value, distinct per row so the window extent shows.
    let value = |pos: usize, kv_head: usize, dim: usize| {
        bf16::from_f32(((pos + 1) as f32) * 64.0 + kv_head as f32 * 512.0 + dim as f32 / 128.0)
    };
    // Physical pages: 2 holds logical 0..3, 0 holds 4..7, 1 holds 8..11.
    let logical_of = |slot: usize| match slot / PAGE {
        2 => slot % PAGE,
        0 => PAGE + slot % PAGE,
        _ => 2 * PAGE + slot % PAGE,
    };
    let values: Vec<bf16> = (0..slots * kv_width)
        .map(|i| {
            let slot = i / kv_width;
            let kv_head = (i % kv_width) / HEAD_DIM;
            let dim = i % HEAD_DIM;
            value(logical_of(slot), kv_head, dim)
        })
        .collect();
    let v_pool = HiddenStates::from_host(&ctx, &values, kv_width, slots).unwrap();
    let k_pool = HiddenStates::zeros(&ctx, kv_width, slots).unwrap();
    let q_rows = 2 * BLOCK;
    let q = HiddenStates::zeros(&ctx, q_width, q_rows).unwrap();
    let mut output = HiddenStates::zeros(&ctx, q_width, q_rows).unwrap();

    let page_maps = vec![vec![2, 0], vec![2, 0, 1]];
    let starts = [A_COMMITTED, B_COMMITTED];
    let ends = [A_COMMITTED + BLOCK, B_COMMITTED + BLOCK];
    let last_lens = [4usize, 4];
    let lens = [BLOCK, BLOCK];
    // One Q tile per request keeps the window start exact (the production
    // sliding-window path forces the same tile).
    let plan = PrefillPagedPlan::new_batch_with_cta_tile_q(
        &ctx, &page_maps, &last_lens, &starts, &lens, Q_HEADS, KV_HEADS, HEAD_DIM, 64,
    )
    .unwrap();
    assert_eq!(plan.num_tiles(), 2);

    for window_left in [-1, 0, 2, 9] {
        paged_prefill_noncausal_split_into(
            &ctx,
            &q,
            &k_pool,
            &v_pool,
            &plan,
            &mut output,
            PAGE,
            Q_HEADS,
            KV_HEADS,
            HEAD_DIM,
            window_left,
        )
        .unwrap();
        let actual = output.to_host(&ctx).unwrap();
        for (request, (&start, &end)) in starts.iter().zip(ends.iter()).enumerate() {
            let visible_start = if window_left < 0 {
                0
            } else {
                start.saturating_sub(window_left as usize)
            };
            for row in 0..BLOCK {
                for head in 0..Q_HEADS {
                    for dim in 0..HEAD_DIM {
                        let expected: f32 = (visible_start..end)
                            .map(|kv| value(kv, head / group, dim).to_f32())
                            .sum::<f32>()
                            / (end - visible_start) as f32;
                        let got = actual[(request * BLOCK + row) * q_width + head * HEAD_DIM + dim];
                        assert!(
                            (got - expected).abs() <= expected.abs().max(1.0) / 128.0,
                            "window_left={window_left} request={request} row={row} head={head} \
                             dim={dim}: {got} != {expected} (visible [{visible_start}, {end}))"
                        );
                    }
                }
            }
        }
    }
}
