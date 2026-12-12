//! Device gate for the paged draft K/V row copies in
//! csrc/shared/draft_kv.cu: scatter writes a row to the slot the target's page
//! table names, gather reads it back, and one launch covers every buffer of the
//! drafter's K/V set.
//!
//! Manual gate: CI compiles this but never runs it. Run on a GPU box with
//! PEGAINFER_REQUIRE_GPU=1, which turns a missing device into a failure rather
//! than a skip.

mod common;

use cudarc::driver::CudaSlice;
use half::bf16;
use pegainfer_kernels::ops::draft_kv_gather_into;
use pegainfer_kernels::ops::draft_kv_scatter_into;
use pegainfer_kernels::tensor::DeviceContext;
use pegainfer_kernels::tensor::HiddenStates;

/// Deterministic buffer/row/column patterns. Expectations use the same bf16
/// conversion, so the copy checks need no numerical tolerance.
fn host_rows(buffer: usize, rows: usize, hidden: usize) -> Vec<bf16> {
    (0..rows * hidden)
        .map(|i| {
            let row = i / hidden;
            let col = i % hidden;
            bf16::from_f32((buffer * 32 + row * 16 + col % 16) as f32)
        })
        .collect()
}

fn pairs<'a>(
    srcs: &'a [HiddenStates],
    dsts: &'a mut [HiddenStates],
) -> Vec<(&'a HiddenStates, &'a mut HiddenStates)> {
    srcs.iter().zip(dsts.iter_mut()).collect()
}

/// Scatter every buffer into a permutation of the slots, then gather them back
/// in the reverse order. `hidden` selects the 16-byte path when it is a
/// multiple of eight and the element path otherwise.
///
/// Compare the copied values exactly against the bf16 source rows.
#[allow(clippy::float_cmp)]
fn roundtrip(
    ctx: &DeviceContext,
    hidden: usize,
    rows: usize,
    buffers: usize,
    source_row_offset: usize,
) {
    const SLOTS: usize = 8;
    assert!(rows < SLOTS, "leave an unused slot for the tail check");

    let source_rows = source_row_offset + rows + 1;
    let src_hosts: Vec<Vec<bf16>> = (0..buffers)
        .map(|b| host_rows(b, source_rows, hidden))
        .collect();
    let srcs: Vec<HiddenStates> = src_hosts
        .iter()
        .map(|host| HiddenStates::from_host(ctx, host, hidden, source_rows).expect("src H2D"))
        .collect();
    let mut pools: Vec<HiddenStates> = (0..buffers)
        .map(|_| HiddenStates::zeros(ctx, hidden, SLOTS).expect("pool alloc"))
        .collect();

    // Row i lands on slot `rows - 1 - i`; the two trailing entries are valid
    // slots the kernel must not consume, so a launch that walks past `rows`
    // becomes visible as a written slot below.
    let mut locs_host: Vec<i32> = (0..rows).map(|i| (rows - 1 - i) as i32).collect();
    locs_host.push((SLOTS - 1) as i32);
    locs_host.push((SLOTS - 2) as i32);
    let locs: CudaSlice<i32> = ctx.stream.clone_htod(&locs_host).expect("locs H2D");

    draft_kv_scatter_into(
        ctx,
        &mut pairs(&srcs, &mut pools),
        source_row_offset,
        &locs,
        /*locs_row_offset*/ 0,
        rows,
    )
    .expect("scatter launch");

    for (buffer, pool) in pools.iter().enumerate() {
        let pool_host = pool.to_host(ctx).expect("pool D2H");
        for slot in 0..SLOTS {
            let written = (0..rows).find(|&i| locs_host[i] as usize == slot);
            for col in 0..hidden {
                let expected = written.map_or(0.0, |row| {
                    src_hosts[buffer][(source_row_offset + row) * hidden + col].to_f32()
                });
                let got = pool_host[slot * hidden + col];
                assert_eq!(
                    got, expected,
                    "scatter hidden={hidden} rows={rows} buffers={buffers}: \
                     buffer {buffer} slot {slot} col {col} (source row \
                     {written:?}) got {got}, expected {expected}"
                );
            }
        }
    }

    // Gather back through a reversed permutation so a kernel that copies row i
    // to row i instead of through `locs` cannot pass.
    let gather_locs_host: Vec<i32> = (0..rows).map(|j| locs_host[rows - 1 - j]).collect();
    let gather_locs: CudaSlice<i32> = ctx
        .stream
        .clone_htod(&gather_locs_host)
        .expect("gather locs H2D");
    let mut mirrors: Vec<HiddenStates> = (0..buffers)
        .map(|_| HiddenStates::zeros(ctx, hidden, rows).expect("mirror alloc"))
        .collect();

    draft_kv_gather_into(ctx, &mut pairs(&pools, &mut mirrors), &gather_locs, rows)
        .expect("gather launch");

    for (buffer, mirror) in mirrors.iter().enumerate() {
        let mirror_host = mirror.to_host(ctx).expect("mirror D2H");
        for j in 0..rows {
            let source_row = source_row_offset + rows - 1 - j;
            for col in 0..hidden {
                let expected = src_hosts[buffer][source_row * hidden + col].to_f32();
                let got = mirror_host[j * hidden + col];
                assert_eq!(
                    got, expected,
                    "gather hidden={hidden} rows={rows} buffers={buffers}: \
                     buffer {buffer} row {j} col {col} (slot {}) got {got}, \
                     expected {expected}",
                    gather_locs_host[j]
                );
            }
        }
    }
}

#[test]
fn scatter_and_gather_vector_path() {
    let Some(ctx) = common::device_or_skip() else {
        return;
    };
    // The drafter's kv_dim (heads x head_dim) is a multiple of eight.
    roundtrip(&ctx, 1024, 5, 1, 0);
    roundtrip(&ctx, 1024, 1, 1, 0);
    roundtrip(&ctx, 8, 7, 1, 0);
    // Verify materialization appends after an existing prefix, not from row 0.
    roundtrip(&ctx, 1024, 5, 1, 3);
}

#[test]
fn scatter_and_gather_element_path() {
    let Some(ctx) = common::device_or_skip() else {
        return;
    };
    // A stride that is not a multiple of eight has no 16-byte-aligned rows.
    roundtrip(&ctx, 12, 5, 1, 0);
    roundtrip(&ctx, 7, 3, 1, 2);
}

#[test]
fn one_launch_covers_every_draft_buffer() {
    let Some(ctx) = common::device_or_skip() else {
        return;
    };
    // Five layers x (K, V) is the drafter's whole set in one launch.
    roundtrip(&ctx, 1024, 4, 10, 3);
    roundtrip(&ctx, 12, 3, 5, 0);
}

#[test]
fn zero_rows_is_a_no_op() {
    let Some(ctx) = common::device_or_skip() else {
        return;
    };
    let mut src = HiddenStates::zeros(&ctx, 1024, 4).expect("src alloc");
    let mut pool = HiddenStates::zeros(&ctx, 1024, 4).expect("pool alloc");
    let locs: CudaSlice<i32> = ctx.stream.clone_htod(&[0i32, 1, 2, 3]).expect("locs H2D");
    draft_kv_scatter_into(&ctx, &mut [(&src, &mut pool)], 0, &locs, 0, 0).expect("empty scatter");
    draft_kv_gather_into(&ctx, &mut [(&pool, &mut src)], &locs, 0).expect("empty gather");
}

/// The locs pointer is offset per request: a batch shares one slot list, and
/// request `i` reads its own `block_size` entries.
#[test]
#[allow(clippy::float_cmp)]
fn locs_row_offset_selects_the_request() {
    const HIDDEN: usize = 16;
    const ROWS: usize = 4;
    const SLOTS: usize = 8;
    const PREFIX: usize = 3;
    let Some(ctx) = common::device_or_skip() else {
        return;
    };

    let src_host = host_rows(0, ROWS, HIDDEN);
    let src = HiddenStates::from_host(&ctx, &src_host, HIDDEN, ROWS).expect("src H2D");
    let mut pool = HiddenStates::zeros(&ctx, HIDDEN, SLOTS).expect("pool alloc");

    // Three leading entries that must never be consumed, then a permutation of
    // the real slots.
    let mut locs_host = vec![(SLOTS - 1) as i32, (SLOTS - 2) as i32, (SLOTS - 3) as i32];
    let permutation: Vec<i32> = (0..ROWS).map(|i| (ROWS - 1 - i) as i32).collect();
    locs_host.extend_from_slice(&permutation);
    let locs: CudaSlice<i32> = ctx.stream.clone_htod(&locs_host).expect("locs H2D");

    draft_kv_scatter_into(
        &ctx,
        &mut [(&src, &mut pool)],
        0,
        &locs,
        /*locs_row_offset*/ PREFIX,
        ROWS,
    )
    .expect("offset scatter");

    let pool_host = pool.to_host(&ctx).expect("pool D2H");
    for slot in 0..SLOTS {
        let written = permutation.iter().position(|&loc| loc as usize == slot);
        for col in 0..HIDDEN {
            let expected = written.map_or(0.0, |row| src_host[row * HIDDEN + col].to_f32());
            assert_eq!(
                pool_host[slot * HIDDEN + col],
                expected,
                "offset scatter wrote slot {slot} col {col} from {written:?}"
            );
        }
    }
}
