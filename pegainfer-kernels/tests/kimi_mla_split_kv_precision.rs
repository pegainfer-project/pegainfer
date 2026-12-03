#![cfg(feature = "kimi-k2")]

#[allow(dead_code)]
mod common;

use cudarc::driver::CudaSlice;
use cudarc::driver::CudaStream;
use cudarc::driver::DevicePtr;
use cudarc::driver::DevicePtrMut;
use cudarc::driver::SyncOnDrop;
use cudarc::driver::sys::CUgraphInstantiate_flags;
use cudarc::driver::sys::CUstream;
use cudarc::driver::sys::CUstreamCaptureMode;
use half::bf16;
use pegainfer_kernels::ffi;
use pegainfer_kernels::ffi::Half;
use pegainfer_kernels::ops::KIMI_K2_MLA_KV_LORA_RANK;
use pegainfer_kernels::ops::KIMI_K2_MLA_ROPE_DIM;
use pegainfer_kernels::tensor::DeviceContext;
use pegainfer_kernels::tensor::HiddenStates;

const PAGE_SIZE: usize = 16;
const KV_DIM: usize = KIMI_K2_MLA_KV_LORA_RANK;
const KPE_DIM: usize = KIMI_K2_MLA_ROPE_DIM;
const TILE_FLOOR: usize = 256;
const SM_SCALE: f32 = 1.0 / 24.0;
/// One BF16 step at magnitude `m` is at most `m * 2^-8` (BF16 keeps 7 explicit
/// mantissa bits), so storing a row in BF16 moves it by at most half a step.
const BF16_EPSILON: f32 = 1.0 / 256.0;
/// Heads per rank when the model's 64 heads are split over 8 tensor-parallel
/// ranks: the geometry the serving A/B was measured in.
const HEADS_TP8: usize = 8;
/// Heads per rank on the data-parallel path (TP1), where one rank serves all 64.
const HEADS_DP8: usize = 64;

/// One decode step's tiling: how long a tile is, which launch row serves which
/// batch row, and the window each batch row's partial rows occupy.
///
/// This mirrors `plan_decode_kv_tiles` in `pegainfer-kimi-k2`, which the kernel
/// crate cannot depend on. The production plan's own shape is covered by that
/// crate's unit tests; here the plan is a fixture whose geometry the launcher
/// and the merge consume.
struct Plan {
    tile_tokens: i32,
    row_indptr: Vec<i32>,
    row_batch: Vec<i32>,
    row_tiles: Vec<i32>,
    row_valid: Vec<u8>,
    rows: usize,
}

fn tile_plan(batch: usize, tiles: usize, kv: &[usize]) -> Plan {
    let longest = kv.iter().copied().max().unwrap_or(0);
    let tile_tokens = longest.div_ceil(tiles).max(TILE_FLOOR);
    let rows = batch * tiles;
    let mut row_indptr = vec![0i32; rows + 1];
    let mut row_batch = vec![0i32; rows];
    let mut row_tiles = vec![0i32; rows];
    let mut row_valid = vec![0u8; rows];
    let mut used = 0usize;
    for (row, &tokens) in kv.iter().enumerate() {
        let live = tokens.div_ceil(tile_tokens).min(tiles);
        for tile in 0..live {
            row_batch[used + tile] = row as i32;
            row_tiles[used + tile] = tile as i32;
            row_valid[used + tile] = 1;
        }
        used += live;
        row_indptr[row + 1] = used as i32;
    }
    for entry in row_indptr.iter_mut().skip(batch + 1) {
        *entry = used as i32;
    }
    Plan {
        tile_tokens: tile_tokens as i32,
        row_indptr,
        row_batch,
        row_tiles,
        row_valid,
        rows,
    }
}

/// Everything one shape needs on the device. The plan arrays keep a fixed
/// length for the life of the case, so a captured graph can be replayed after
/// the contents are rewritten in place.
struct Device {
    q_nope: CudaSlice<bf16>,
    q_pe: CudaSlice<bf16>,
    ckv: CudaSlice<bf16>,
    kpe: CudaSlice<bf16>,
    page_indices: CudaSlice<i32>,
    page_indptr: CudaSlice<i32>,
    last_page_len: CudaSlice<i32>,
    identity: CudaSlice<i32>,
    zero_tiles: CudaSlice<i32>,
    chunk: CudaSlice<i32>,
    out: HiddenStates,
    row_indptr: CudaSlice<i32>,
    row_batch: CudaSlice<i32>,
    row_tiles: CudaSlice<i32>,
    row_valid: CudaSlice<u8>,
    tile_tokens: CudaSlice<i32>,
    partial_ckv: CudaSlice<bf16>,
    partial_lse: CudaSlice<f32>,
    heads: usize,
    batch: usize,
    tiles: usize,
    rows: usize,
    max_pages: usize,
    seed: u64,
}

impl Device {
    fn new(
        ctx: &DeviceContext,
        heads: usize,
        batch: usize,
        tiles: usize,
        max_pages: usize,
        seed: u64,
    ) -> Self {
        let rows = batch * tiles;
        let pool_pages = max_pages + 1;
        let zeros_i32 = |len: usize| ctx.stream.alloc_zeros::<i32>(len).expect("zeros");
        let mut d = Self {
            q_nope: ctx
                .stream
                .clone_htod(&common::fill(seed ^ 0x51, batch * heads * KV_DIM))
                .expect("q_nope"),
            q_pe: ctx
                .stream
                .clone_htod(&common::fill(seed ^ 0x52, batch * heads * KPE_DIM))
                .expect("q_pe"),
            ckv: ctx
                .stream
                .clone_htod(&common::fill(seed ^ 0x53, pool_pages * PAGE_SIZE * KV_DIM))
                .expect("ckv"),
            kpe: ctx
                .stream
                .clone_htod(&common::fill(seed ^ 0x54, pool_pages * PAGE_SIZE * KPE_DIM))
                .expect("kpe"),
            page_indices: zeros_i32(max_pages),
            page_indptr: zeros_i32(batch + 1),
            last_page_len: zeros_i32(batch),
            identity: ctx
                .stream
                .clone_htod(&(0..batch as i32).collect::<Vec<_>>())
                .expect("identity"),
            zero_tiles: zeros_i32(batch),
            chunk: ctx
                .stream
                .clone_htod(&[TILE_FLOOR as i32])
                .expect("chunk size"),
            out: HiddenStates::zeros(ctx, heads * KV_DIM, batch).expect("output"),
            row_indptr: zeros_i32(rows + 1),
            row_batch: zeros_i32(rows),
            row_tiles: zeros_i32(rows),
            row_valid: ctx.stream.alloc_zeros::<u8>(rows).expect("row valid"),
            tile_tokens: zeros_i32(1),
            partial_ckv: ctx
                .stream
                .alloc_zeros::<bf16>(rows * heads * KV_DIM)
                .expect("partial ckv"),
            partial_lse: ctx
                .stream
                .alloc_zeros::<f32>(rows * heads)
                .expect("partial lse"),
            heads,
            batch,
            tiles,
            rows,
            max_pages,
            seed,
        };
        let kv = vec![PAGE_SIZE; batch];
        d.upload(ctx, &kv);
        d
    }

    /// Rewrite the page table and the tile plan in place for a new set of KV
    /// lengths. Every buffer keeps its length, so pointers captured by a CUDA
    /// graph stay valid.
    fn upload(&mut self, ctx: &DeviceContext, kv: &[usize]) {
        assert_eq!(kv.len(), self.batch, "one KV length per batch row");
        let padding = self.max_pages as i32;
        let mut pages = 0usize;
        let mut indptr = Vec::with_capacity(self.batch + 1);
        let mut last_page_len = Vec::with_capacity(self.batch);
        indptr.push(0i32);
        for &tokens in kv {
            assert!(tokens > 0, "every row needs KV tokens");
            let needed = tokens.div_ceil(PAGE_SIZE);
            pages += needed;
            indptr.push(pages as i32);
            last_page_len.push((((tokens - 1) % PAGE_SIZE) + 1) as i32);
        }
        assert!(
            pages <= self.max_pages,
            "case needs {pages} pages, sized for {}",
            self.max_pages
        );
        let mut ids = scattered_pages(pages, self.max_pages, self.seed);
        ids.resize(self.max_pages, padding);

        let plan = tile_plan(self.batch, self.tiles, kv);
        assert_eq!(plan.rows, self.rows);
        let stream = &ctx.stream;
        stream
            .memcpy_htod(&ids, &mut self.page_indices)
            .expect("page indices");
        stream
            .memcpy_htod(&indptr, &mut self.page_indptr)
            .expect("page indptr");
        stream
            .memcpy_htod(&last_page_len, &mut self.last_page_len)
            .expect("last page len");
        stream
            .memcpy_htod(&plan.row_indptr, &mut self.row_indptr)
            .expect("row indptr");
        stream
            .memcpy_htod(&plan.row_batch, &mut self.row_batch)
            .expect("row batch");
        stream
            .memcpy_htod(&plan.row_tiles, &mut self.row_tiles)
            .expect("row tiles");
        stream
            .memcpy_htod(&plan.row_valid, &mut self.row_valid)
            .expect("row valid");
        stream
            .memcpy_htod(&[plan.tile_tokens], &mut self.tile_tokens)
            .expect("tile tokens");
    }
}

/// Raw launch arguments. They stay valid while the guards returned alongside
/// them are alive.
struct Args {
    q_nope: u64,
    q_pe: u64,
    out: u64,
    ckv: u64,
    kpe: u64,
    page_indices: u64,
    page_indptr: u64,
    last_page_len: u64,
    request_indices: u64,
    kv_tile_indices: u64,
    kv_chunk_size: u64,
    row_indptr: u64,
    row_valid: u64,
    partial_ckv: u64,
    partial_lse: u64,
    batch: i32,
    rows: i32,
    heads: i32,
    stream: CUstream,
}

fn issue(args: &Args) -> i32 {
    // SAFETY: every pointer names a live allocation on this stream that outlives
    // the launch, and the guards taken alongside the arguments keep the stream
    // synchronization the driver expects.
    unsafe {
        ffi::kimi_flashinfer_batch_decode_mla_cuda(
            args.q_nope as *const Half,
            args.q_pe as *const Half,
            args.out as *mut Half,
            args.ckv as *const Half,
            args.kpe as *const Half,
            args.page_indices as *const i32,
            args.page_indptr as *const i32,
            args.last_page_len as *const i32,
            args.request_indices as *const i32,
            args.kv_tile_indices as *const i32,
            args.kv_chunk_size as *const i32,
            args.row_indptr as *const i32,
            args.row_valid as *const u8,
            args.partial_ckv as *mut Half,
            args.partial_lse as *mut f32,
            args.heads,
            (PAGE_SIZE * KV_DIM) as i64,
            KV_DIM as i64,
            (PAGE_SIZE * KPE_DIM) as i64,
            KPE_DIM as i64,
            PAGE_SIZE as i32,
            args.batch,
            args.rows,
            SM_SCALE,
            args.stream,
        )
    }
}

fn split_args<'a>(d: &'a mut Device, stream: &'a CudaStream) -> (Args, Vec<SyncOnDrop<'a>>) {
    let mut guards = Vec::with_capacity(15);
    let mut take = |ptr: u64, guard: SyncOnDrop<'a>| {
        guards.push(guard);
        ptr
    };
    let (q_nope, g) = d.q_nope.device_ptr(stream);
    let q_nope = take(q_nope, g);
    let (q_pe, g) = d.q_pe.device_ptr(stream);
    let q_pe = take(q_pe, g);
    let (out, g) = d.out.data.device_ptr_mut(stream);
    let out = take(out, g);
    let (ckv, g) = d.ckv.device_ptr(stream);
    let ckv = take(ckv, g);
    let (kpe, g) = d.kpe.device_ptr(stream);
    let kpe = take(kpe, g);
    let (page_indices, g) = d.page_indices.device_ptr(stream);
    let page_indices = take(page_indices, g);
    let (page_indptr, g) = d.page_indptr.device_ptr(stream);
    let page_indptr = take(page_indptr, g);
    let (last_page_len, g) = d.last_page_len.device_ptr(stream);
    let last_page_len = take(last_page_len, g);
    let (request_indices, g) = d.row_batch.device_ptr(stream);
    let request_indices = take(request_indices, g);
    let (kv_tile_indices, g) = d.row_tiles.device_ptr(stream);
    let kv_tile_indices = take(kv_tile_indices, g);
    let (kv_chunk_size, g) = d.tile_tokens.device_ptr(stream);
    let kv_chunk_size = take(kv_chunk_size, g);
    let (row_indptr, g) = d.row_indptr.device_ptr(stream);
    let row_indptr = take(row_indptr, g);
    let (row_valid, g) = d.row_valid.device_ptr(stream);
    let row_valid = take(row_valid, g);
    let (partial_ckv, g) = d.partial_ckv.device_ptr_mut(stream);
    let partial_ckv = take(partial_ckv, g);
    let (partial_lse, g) = d.partial_lse.device_ptr_mut(stream);
    let partial_lse = take(partial_lse, g);
    let args = Args {
        q_nope,
        q_pe,
        out,
        ckv,
        kpe,
        page_indices,
        page_indptr,
        last_page_len,
        request_indices,
        kv_tile_indices,
        kv_chunk_size,
        row_indptr,
        row_valid,
        partial_ckv,
        partial_lse,
        batch: d.batch as i32,
        rows: d.rows as i32,
        heads: d.heads as i32,
        stream: stream.cu_stream(),
    };
    (args, guards)
}

fn unsplit_args<'a>(d: &'a mut Device, stream: &'a CudaStream) -> (Args, Vec<SyncOnDrop<'a>>) {
    let mut guards = Vec::with_capacity(12);
    let mut take = |ptr: u64, guard: SyncOnDrop<'a>| {
        guards.push(guard);
        ptr
    };
    let (q_nope, g) = d.q_nope.device_ptr(stream);
    let q_nope = take(q_nope, g);
    let (q_pe, g) = d.q_pe.device_ptr(stream);
    let q_pe = take(q_pe, g);
    let (out, g) = d.out.data.device_ptr_mut(stream);
    let out = take(out, g);
    let (ckv, g) = d.ckv.device_ptr(stream);
    let ckv = take(ckv, g);
    let (kpe, g) = d.kpe.device_ptr(stream);
    let kpe = take(kpe, g);
    let (page_indices, g) = d.page_indices.device_ptr(stream);
    let page_indices = take(page_indices, g);
    let (page_indptr, g) = d.page_indptr.device_ptr(stream);
    let page_indptr = take(page_indptr, g);
    let (last_page_len, g) = d.last_page_len.device_ptr(stream);
    let last_page_len = take(last_page_len, g);
    let (request_indices, g) = d.identity.device_ptr(stream);
    let request_indices = take(request_indices, g);
    let (kv_tile_indices, g) = d.zero_tiles.device_ptr(stream);
    let kv_tile_indices = take(kv_tile_indices, g);
    let (kv_chunk_size, g) = d.chunk.device_ptr(stream);
    let kv_chunk_size = take(kv_chunk_size, g);
    let args = Args {
        q_nope,
        q_pe,
        out,
        ckv,
        kpe,
        page_indices,
        page_indptr,
        last_page_len,
        request_indices,
        kv_tile_indices,
        kv_chunk_size,
        row_indptr: 0,
        row_valid: 0,
        partial_ckv: 0,
        partial_lse: 0,
        batch: d.batch as i32,
        rows: d.batch as i32,
        heads: d.heads as i32,
        stream: stream.cu_stream(),
    };
    (args, guards)
}

fn run(ctx: &DeviceContext, d: &mut Device, split: bool) -> Vec<f32> {
    let rc = if split {
        let (args, guards) = split_args(d, &ctx.stream);
        let rc = issue(&args);
        drop(guards);
        rc
    } else {
        let (args, guards) = unsplit_args(d, &ctx.stream);
        let rc = issue(&args);
        drop(guards);
        rc
    };
    assert_eq!(rc, 0, "Kimi decode MLA launch failed: {rc}");
    d.out.to_host(ctx).expect("output")
}

#[derive(Debug)]
struct Delta {
    peak: f32,
    worst_abs: f32,
    worst_index: usize,
    mean_abs: f32,
    changed: usize,
    elements: usize,
}

impl Delta {
    fn steps(&self) -> f32 {
        if self.peak == 0.0 {
            0.0
        } else {
            self.worst_abs / (self.peak * BF16_EPSILON)
        }
    }

    fn mean_steps(&self) -> f32 {
        if self.peak == 0.0 {
            0.0
        } else {
            self.mean_abs / (self.peak * BF16_EPSILON)
        }
    }
}

fn compare(reference: &[f32], merged: &[f32]) -> Delta {
    assert_eq!(reference.len(), merged.len());
    let peak = reference.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
    let mut worst_abs = 0.0f32;
    let mut worst_index = 0usize;
    let mut sum_abs = 0.0f64;
    let mut changed = 0usize;
    for (index, (want, got)) in reference.iter().zip(merged).enumerate() {
        let delta = (want - got).abs();
        if delta > 0.0 {
            changed += 1;
        }
        sum_abs += f64::from(delta);
        if delta > worst_abs {
            worst_abs = delta;
            worst_index = index;
        }
    }
    Delta {
        peak,
        worst_abs,
        worst_index,
        mean_abs: (sum_abs / reference.len() as f64) as f32,
        changed,
        elements: reference.len(),
    }
}

fn scattered_pages(count: usize, pool: usize, seed: u64) -> Vec<i32> {
    let mut pages: Vec<i32> = (0..pool as i32).collect();
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1);
    for index in (1..count).rev() {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let pick = ((state >> 33) as usize) % (index + 1);
        pages.swap(index, pick);
    }
    pages.truncate(count);
    pages
}

fn check(ctx: &DeviceContext, heads: usize, batch: usize, kv: &[usize], tiles: usize) {
    let pages = kv.iter().map(|t| t.div_ceil(PAGE_SIZE)).sum::<usize>();
    let mut d = Device::new(ctx, heads, batch, tiles, pages, 0x1234);
    d.upload(ctx, kv);
    let reference = run(ctx, &mut d, false);
    let merged = run(ctx, &mut d, true);
    let delta = compare(&reference, &merged);
    println!(
        "heads {heads} batch {batch} tiles {tiles} kv {kv:?} rows {}: max |delta| {:.4e} ({:.2} BF16 steps of peak {:.4e}) at {}, mean {:.2e} ({:.2} steps), {}/{} changed",
        d.rows,
        delta.worst_abs,
        delta.steps(),
        delta.peak,
        delta.worst_index,
        delta.mean_abs,
        delta.mean_steps(),
        delta.changed,
        delta.elements
    );
    if tiles == 1 {
        assert_eq!(
            delta.changed, 0,
            "a single tile per row must reproduce the unsplit rows exactly"
        );
        return;
    }
    assert!(
        delta.worst_abs <= 3.0 * delta.peak * BF16_EPSILON,
        "split attention moved a row by {:.2e}, above three BF16 steps of the row peak {:.2e}",
        delta.worst_abs,
        delta.peak
    );
    assert!(
        delta.mean_abs <= 0.5 * delta.peak * BF16_EPSILON,
        "split attention moved the mean by {:.2e}, above half a BF16 step of the row peak {:.2e}",
        delta.mean_abs,
        delta.peak
    );
}

#[test]
fn split_kv_decode_mla_matches_the_unsplit_launch() {
    let Some(ctx) = common::device_or_skip() else {
        return;
    };

    // TP8: eight heads per rank, one head block per launch.
    for &heads in &[HEADS_TP8] {
        for &batch in &[1usize, 2, 4] {
            let tiles = (64 / batch).max(1);
            for &kv in &[128usize, 255, 256, 257, 511, 512, 1024, 4096] {
                check(&ctx, heads, batch, &vec![kv; batch], tiles);
            }
        }
        check(&ctx, heads, 2, &[4096, 200], 32);
        check(&ctx, heads, 4, &[4096, 4096, 4096, 200], 16);
    }

    // DP8: one rank serves all 64 heads, so the launch grid gains a head axis
    // (four head blocks instead of one).
    for &batch in &[1usize, 2, 4] {
        let tiles = (64 / batch).max(1);
        for &kv in &[256usize, 257, 1024, 4096] {
            check(&ctx, HEADS_DP8, batch, &vec![kv; batch], tiles);
        }
    }
    check(&ctx, HEADS_DP8, 2, &[4096, 200], 32);

    // One tile per row must reproduce the unsplit rows bit for bit, heads or not.
    check(&ctx, HEADS_TP8, 1, &[4096], 1);
    check(&ctx, HEADS_DP8, 2, &[4096, 4096], 1);
}

#[test]
fn split_kv_decode_mla_replays_a_captured_graph_after_replanning() {
    let Some(ctx) = common::device_or_skip() else {
        return;
    };

    // DP8 geometry: 64 heads per rank and a two-row batch, so the captured
    // launch spans a head axis, a tile axis and a merge with two windows.
    let batch = 2usize;
    let tiles = 32usize;
    let (first, second) = ([4096usize, 300], [300usize, 4096]);
    let pages = first.iter().map(|t| t.div_ceil(PAGE_SIZE)).sum::<usize>();
    let mut d = Device::new(&ctx, HEADS_DP8, batch, tiles, pages, 0x4321);
    d.upload(&ctx, &first);

    let unsplit_first = run(&ctx, &mut d, false);
    let split_first = run(&ctx, &mut d, true);
    let delta = compare(&unsplit_first, &split_first);
    println!(
        "graph case, first plan: max |delta| {:.4e} ({:.2} BF16 steps), {}/{} changed",
        delta.worst_abs,
        delta.steps(),
        delta.changed,
        delta.elements
    );
    assert!(delta.worst_abs <= 3.0 * delta.peak * BF16_EPSILON);

    // Capture the split launch on its own: no allocation, no synchronization,
    // exactly what a decode step issues.
    let (args, guards) = split_args(&mut d, &ctx.stream);
    ctx.stream
        .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .expect("begin capture");
    let rc = issue(&args);
    let graph = ctx
        .stream
        .end_capture(CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
        .expect("end capture")
        .expect("capture produced a graph");
    drop(guards);
    assert_eq!(rc, 0, "captured launch returned {rc}");

    // Replay the captured plan: identical work, identical rows.
    graph.launch().expect("graph launch");
    ctx.stream.synchronize().expect("sync");
    let replay_first = d.out.to_host(&ctx).expect("output");
    assert_eq!(
        replay_first, split_first,
        "replaying the captured graph moved rows relative to the eager launch"
    );

    // Rewrite the plan in place and replay again: the graph now reads the new
    // tile windows and the new page table through the same pointers.
    d.upload(&ctx, &second);
    let unsplit_second = run(&ctx, &mut d, false);
    let split_second = run(&ctx, &mut d, true);
    graph.launch().expect("graph launch");
    ctx.stream.synchronize().expect("sync");
    let replay_second = d.out.to_host(&ctx).expect("output");
    assert_eq!(
        replay_second, split_second,
        "after replanning, the captured graph must read the new plan and page table"
    );
    let delta = compare(&unsplit_second, &replay_second);
    println!(
        "graph case, second plan: max |delta| {:.4e} ({:.2} BF16 steps), {}/{} changed",
        delta.worst_abs,
        delta.steps(),
        delta.changed,
        delta.elements
    );
    assert!(delta.worst_abs <= 3.0 * delta.peak * BF16_EPSILON);

    // And back to the first plan, to show the update is not one-way.
    d.upload(&ctx, &first);
    graph.launch().expect("graph launch");
    ctx.stream.synchronize().expect("sync");
    let replay_first_again = d.out.to_host(&ctx).expect("output");
    assert_eq!(
        replay_first_again, split_first,
        "replaying the first plan again must reproduce its rows"
    );
}
