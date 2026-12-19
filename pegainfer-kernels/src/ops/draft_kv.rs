//! Scatter whole rows from the drafter's staging buffers into the paged draft
//! pool. The page table decides each row's slot, and one launch covers every
//! buffer a call names.

use anyhow::Result;
use cudarc::driver::CudaSlice;
use cudarc::driver::DevicePtr;
use cudarc::driver::DevicePtrMut;

use super::attention::checked_row_offset;
use crate::ffi;
use crate::tensor::DeviceContext;
use crate::tensor::HiddenStates;

/// Buffers one launch can copy; the pair table travels in the kernel
/// parameters.
const MAX_PAIRS: usize = 32;

const OP: &str = "draft_kv_scatter_into";

fn validate(
    op: &str,
    pairs: &[(&HiddenStates, &mut HiddenStates)],
    locs: &CudaSlice<i32>,
    rows: usize,
) -> usize {
    assert!(!pairs.is_empty(), "{op} needs at least one buffer pair");
    assert!(
        pairs.len() <= MAX_PAIRS,
        "{op} got {} buffer pairs, the kernel takes {MAX_PAIRS}",
        pairs.len()
    );
    let hidden = pairs[0].0.hidden_dim;
    for (src, dst) in pairs {
        assert_eq!(
            src.hidden_dim, dst.hidden_dim,
            "{op} hidden_dim mismatch: src {}, dst {}",
            src.hidden_dim, dst.hidden_dim
        );
        assert_eq!(
            hidden, src.hidden_dim,
            "{op} buffer pairs disagree on hidden_dim"
        );
    }
    assert!(
        locs.len() >= rows,
        "{op} locations has {} entries for {rows} rows",
        locs.len()
    );
    hidden
}

fn launch(
    ctx: &DeviceContext,
    pairs: &mut [(&HiddenStates, &mut HiddenStates)],
    source_row_offset: usize,
    locs: &CudaSlice<i32>,
    rows: usize,
) -> Result<()> {
    if rows == 0 {
        return Ok(());
    }
    let hidden = validate(OP, pairs, locs, rows);
    let pair_count = pairs.len();

    let mut srcs = [std::ptr::null::<ffi::Half>(); MAX_PAIRS];
    let mut dsts = [std::ptr::null_mut::<ffi::Half>(); MAX_PAIRS];
    let mut guards = Vec::with_capacity(2 * pair_count);
    for (i, (src, dst)) in pairs.iter_mut().enumerate() {
        let source_byte_offset = checked_row_offset(src, source_row_offset, rows, OP)?;
        let (src_ptr, src_guard) = src.data.device_ptr(&ctx.stream);
        let (dst_ptr, dst_guard) = dst.data.device_ptr_mut(&ctx.stream);
        srcs[i] = (src_ptr + source_byte_offset) as *const ffi::Half;
        dsts[i] = dst_ptr as *mut ffi::Half;
        guards.push(src_guard);
        guards.push(dst_guard);
    }

    let (locs_ptr, locs_guard) = locs.device_ptr(&ctx.stream);
    let result = unsafe {
        ffi::draft_kv_scatter_cuda(
            srcs.as_ptr(),
            dsts.as_ptr(),
            pair_count as i32,
            locs_ptr as *const i32,
            rows as i32,
            hidden as i32,
            crate::tensor::active_cu_stream(ctx),
        )
    };
    result.result()?;
    drop(guards);
    drop(locs_guard);
    Ok(())
}

/// Write `rows` rows starting at `source_row_offset` in each source into the
/// slots `locs[0..rows]` names in the matching destination. Every location must
/// index a destination row; the caller validates the page table.
pub fn draft_kv_scatter_into(
    ctx: &DeviceContext,
    pairs: &mut [(&HiddenStates, &mut HiddenStates)],
    source_row_offset: usize,
    locs: &CudaSlice<i32>,
    rows: usize,
) -> Result<()> {
    launch(ctx, pairs, source_row_offset, locs, rows)
}
