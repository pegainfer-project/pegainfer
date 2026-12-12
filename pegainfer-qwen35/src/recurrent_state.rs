//! Recurrent state for Qwen3.5 linear attention layers.
//!
//! Each linear attention layer maintains:
//! - Recurrent state: `[local_value_heads, key_head_dim, value_head_dim]` f32,
//!   V contiguous (`[H, K, V]`)
//! - Conv state: `[local_qkv_dim * (conv_kernel_dim - 1)]` bf16
//!
//! All linear layers for one request are packed into a single contiguous device
//! slab (`[state_0..state_{L-1} | pad | conv_0..conv_{L-1} | pad]`) whose
//! internal section offsets and total stride are 512-byte aligned (on top of
//! `cuMemAlloc`'s >=256-byte base alignment). Packing per-request state into
//! one allocation reduces allocation count from `2 * L` to `1`, collapses D2D
//! slot moves and pinned-host spill/restore into a single transfer, and gives
//! future RDMA/peer-copy transports one contiguous byte range per request.
//!
//! Under TP, value heads (and fused qkv channels) are sharded across ranks, so
//! every rank owns its own recurrent/conv state; these states are never
//! all-reduced.

use std::mem::size_of;
use std::ops::Range;

use anyhow::Result;
use cudarc::driver::CudaSlice;
#[cfg(test)]
use cudarc::driver::CudaView;
use cudarc::driver::CudaViewMut;
use cudarc::driver::DevicePtr;
use cudarc::driver::DevicePtrMut;
use half::bf16;
use pegainfer_core::tensor::DeviceContext;

use super::config::Config35;
use super::config::LocalGeometry;

/// Byte alignment of the slab's internal section boundaries and total stride.
///
/// The backing device allocation inherits `cuMemAlloc`'s >=256-byte base
/// alignment, while 512-byte section/stride alignment satisfies 128-byte cache
/// lines and 512-byte direct-I/O / RDMA transfer alignment (and preserves
/// 512-byte slot alignment inside multi-slot pinned host slabs) while adding
/// zero padding bytes for all standard Qwen3.5 model geometries.
pub(crate) const SLAB_ALIGN_BYTES: usize = 512;

const fn align_up(bytes: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    (bytes + mask) & !mask
}

/// Deterministic byte layout of one request's packed recurrent/conv slab.
///
/// Layout inside the contiguous byte buffer:
/// - `[0 .. num_linear_layers * state_bytes_per_layer)`: per-layer `f32`
///   recurrent states, tightly packed by layer index.
/// - `[conv_section_offset_bytes .. conv_section_offset_bytes + num_linear_layers * conv_bytes_per_layer)`:
///   per-layer `bf16` causal conv1d states, starting on a `SLAB_ALIGN_BYTES`
///   boundary.
/// - Trailing padding (if any) rounds `total_bytes` up to `SLAB_ALIGN_BYTES`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RecurrentStateLayout {
    pub(crate) num_linear_layers: usize,
    pub(crate) state_elems_per_layer: usize,
    pub(crate) conv_elems_per_layer: usize,
    pub(crate) state_bytes_per_layer: usize,
    pub(crate) conv_bytes_per_layer: usize,
    pub(crate) conv_section_offset_bytes: usize,
    pub(crate) total_bytes: usize,
}

impl RecurrentStateLayout {
    pub(crate) fn from_dims(
        num_linear_layers: usize,
        state_elems_per_layer: usize,
        conv_elems_per_layer: usize,
    ) -> Self {
        assert!(
            num_linear_layers > 0,
            "Qwen3.5 recurrent state layout requires at least one linear layer"
        );
        let state_bytes_per_layer = state_elems_per_layer
            .checked_mul(size_of::<f32>())
            .expect("recurrent state per-layer byte count overflow");
        let conv_bytes_per_layer = conv_elems_per_layer
            .checked_mul(size_of::<bf16>())
            .expect("conv state per-layer byte count overflow");
        let state_section_bytes = num_linear_layers
            .checked_mul(state_bytes_per_layer)
            .expect("recurrent state section byte count overflow");
        let conv_section_offset_bytes = align_up(state_section_bytes, SLAB_ALIGN_BYTES);
        let conv_section_bytes = num_linear_layers
            .checked_mul(conv_bytes_per_layer)
            .expect("conv state section byte count overflow");
        let total_unaligned = conv_section_offset_bytes
            .checked_add(conv_section_bytes)
            .expect("recurrent slab total byte count overflow");
        let total_bytes = align_up(total_unaligned, SLAB_ALIGN_BYTES);

        Self {
            num_linear_layers,
            state_elems_per_layer,
            conv_elems_per_layer,
            state_bytes_per_layer,
            conv_bytes_per_layer,
            conv_section_offset_bytes,
            total_bytes,
        }
    }

    pub(crate) fn new(config: &Config35, geometry: LocalGeometry) -> Self {
        let num_linear_layers = config.num_hidden_layers - config.num_full_attention_layers();
        let state_elems_per_layer = geometry.local_linear_num_value_heads()
            * config.linear_key_head_dim
            * config.linear_value_head_dim;
        let conv_elems_per_layer =
            geometry.local_linear_qkv_dim() * (config.linear_conv_kernel_dim - 1);
        Self::from_dims(
            num_linear_layers,
            state_elems_per_layer,
            conv_elems_per_layer,
        )
    }

    pub(crate) fn state_byte_offset(&self, layer: usize) -> usize {
        assert!(
            layer < self.num_linear_layers,
            "linear layer index {layer} out of range (num_linear_layers={})",
            self.num_linear_layers
        );
        layer * self.state_bytes_per_layer
    }

    pub(crate) fn conv_byte_offset(&self, layer: usize) -> usize {
        assert!(
            layer < self.num_linear_layers,
            "linear layer index {layer} out of range (num_linear_layers={})",
            self.num_linear_layers
        );
        self.conv_section_offset_bytes + layer * self.conv_bytes_per_layer
    }

    pub(crate) fn state_byte_range(&self, layer: usize) -> Range<usize> {
        let start = self.state_byte_offset(layer);
        start..start + self.state_bytes_per_layer
    }

    pub(crate) fn conv_byte_range(&self, layer: usize) -> Range<usize> {
        let start = self.conv_byte_offset(layer);
        start..start + self.conv_bytes_per_layer
    }
}

/// Recurrent and conv1d state for all linear attention layers of one request,
/// backed by a single contiguous device allocation.
pub(crate) struct RecurrentState {
    data: CudaSlice<u8>,
    layout: RecurrentStateLayout,
    /// Number of tokens processed so far (for prefill/decode tracking).
    pub(crate) seq_len: usize,
}

/// Device-side tables of per-slot recurrent-state pointers.
///
/// Batched linear decode kernels take a device array of pointers per linear
/// layer. The underlying `CudaSlice` allocation inside each `RecurrentState`
/// stays at a fixed device address for the request lifetime, so these tables
/// should be built once per slot/request and then reused across decode tokens.
///
/// Where the row set changes between steps (eager TP decode), allocate once at
/// capacity with `with_capacity` and `refill_from_recurrent_refs` the live
/// rows each step: H2D copies into the existing tables, no per-step allocation.
pub(crate) struct LinearStatePointerTables {
    pub(crate) state_ptrs: Vec<CudaSlice<u64>>,
    pub(crate) conv_state_ptrs: Vec<CudaSlice<u64>>,
    capacity: usize,
    /// Last `(active_slots, padded_bs)` synced to GPU to avoid redundant H2D during steady decode.
    last_active_slots: Vec<usize>,
    last_padded_bs: usize,
}

impl RecurrentState {
    /// Allocate one zeroed contiguous recurrent/conv slab for all linear layers.
    pub(crate) fn new(
        ctx: &DeviceContext,
        config: &Config35,
        geometry: LocalGeometry,
    ) -> Result<Self> {
        let layout = RecurrentStateLayout::new(config, geometry);
        let data = ctx
            .stream
            .alloc_zeros::<u8>(layout.total_bytes)
            .map_err(|e| anyhow::anyhow!("Alloc recurrent state slab failed: {e}"))?;

        Ok(Self {
            data,
            layout,
            seq_len: 0,
        })
    }

    pub(crate) fn layout(&self) -> RecurrentStateLayout {
        self.layout
    }

    pub(crate) fn as_bytes(&self) -> &CudaSlice<u8> {
        &self.data
    }

    pub(crate) fn as_bytes_mut(&mut self) -> &mut CudaSlice<u8> {
        &mut self.data
    }

    /// Borrow one layer's `f32` recurrent state slice for read-only inspection.
    #[cfg(test)]
    pub(crate) fn layer_state_view(&self, layer: usize) -> CudaView<'_, f32> {
        let range = self.layout.state_byte_range(layer);
        // SAFETY: `self.data` comes from `cuMemAlloc` (>=256B aligned), every
        // `state_byte_offset` is a multiple of `size_of::<f32>()`, and the
        // byte range length equals `state_elems_per_layer * size_of::<f32>()`.
        unsafe {
            self.data
                .slice(range)
                .transmute::<f32>(self.layout.state_elems_per_layer)
        }
        .expect("recurrent state layer byte slice must match f32 element count")
    }

    /// Borrow one layer's `bf16` conv1d state slice for read-only inspection.
    #[cfg(test)]
    pub(crate) fn layer_conv_view(&self, layer: usize) -> CudaView<'_, bf16> {
        let range = self.layout.conv_byte_range(layer);
        // SAFETY: `self.data` comes from `cuMemAlloc` (>=256B aligned),
        // `conv_section_offset_bytes` is 512B-aligned, every
        // `conv_byte_offset` is a multiple of `size_of::<bf16>()`, and the
        // byte range length equals `conv_elems_per_layer * size_of::<bf16>()`.
        unsafe {
            self.data
                .slice(range)
                .transmute::<bf16>(self.layout.conv_elems_per_layer)
        }
        .expect("conv state layer byte slice must match bf16 element count")
    }

    /// Run `f` with a mutable `f32` device view of one layer's recurrent state.
    pub(crate) fn with_layer_state_mut<R>(
        &mut self,
        layer: usize,
        f: impl FnOnce(&mut CudaViewMut<'_, f32>) -> R,
    ) -> R {
        let range = self.layout.state_byte_range(layer);
        let mut bytes = self.data.slice_mut(range);
        // SAFETY: `self.data` comes from `cuMemAlloc` (>=256B aligned), every
        // `state_byte_offset` is a multiple of `size_of::<f32>()`, and `bytes`
        // spans exactly `state_elems_per_layer * size_of::<f32>()` bytes.
        let mut view = unsafe { bytes.transmute_mut::<f32>(self.layout.state_elems_per_layer) }
            .expect("recurrent state layer byte slice must match f32 element count");
        f(&mut view)
    }

    /// Run `f` with a mutable `bf16` device view of one layer's conv1d state.
    pub(crate) fn with_layer_conv_mut<R>(
        &mut self,
        layer: usize,
        f: impl FnOnce(&mut CudaViewMut<'_, bf16>) -> R,
    ) -> R {
        let range = self.layout.conv_byte_range(layer);
        let mut bytes = self.data.slice_mut(range);
        // SAFETY: `self.data` comes from `cuMemAlloc` (>=256B aligned),
        // `conv_section_offset_bytes` is 512B-aligned, every
        // `conv_byte_offset` is a multiple of `size_of::<bf16>()`, and `bytes`
        // spans exactly `conv_elems_per_layer * size_of::<bf16>()` bytes.
        let mut view = unsafe { bytes.transmute_mut::<bf16>(self.layout.conv_elems_per_layer) }
            .expect("conv state layer byte slice must match bf16 element count");
        f(&mut view)
    }

    /// Zeros recurrent/conv state in place on GPU before reusing a returned slot (no reallocation).
    pub(crate) fn reset(&mut self, ctx: &DeviceContext) -> Result<()> {
        ctx.stream
            .memset_zeros(&mut self.data)
            .map_err(|e| anyhow::anyhow!("reset recurrent state slab: {e}"))?;
        self.seq_len = 0;
        Ok(())
    }

    /// Returns the fixed device pointers `(state_ptrs, conv_state_ptrs)` across all linear layers for this slot.
    pub(crate) fn layer_device_ptrs(&self, ctx: &DeviceContext) -> (Vec<u64>, Vec<u64>) {
        let num_linear_layers = self.layout.num_linear_layers;
        let mut state_ptrs = Vec::with_capacity(num_linear_layers);
        let mut conv_ptrs = Vec::with_capacity(num_linear_layers);
        let (base_ptr, _guard) = self.data.device_ptr(&ctx.stream);
        for layer in 0..num_linear_layers {
            state_ptrs.push(base_ptr + self.layout.state_byte_offset(layer) as u64);
            conv_ptrs.push(base_ptr + self.layout.conv_byte_offset(layer) as u64);
        }
        (state_ptrs, conv_ptrs)
    }

    /// Copy one complete target-model recurrent state into this slab in a single
    /// D2D transfer.
    pub(crate) fn copy_from(&mut self, ctx: &DeviceContext, src: &Self) -> Result<()> {
        anyhow::ensure!(
            self.layout == src.layout,
            "Qwen3.5 recurrent copy layout mismatch: dst={:?}, src={:?}",
            self.layout,
            src.layout
        );
        ctx.stream
            .memcpy_dtod(&src.data, &mut self.data)
            .map_err(|e| anyhow::anyhow!("copy recurrent state slab: {e}"))?;
        self.seq_len = src.seq_len;
        Ok(())
    }

    pub(crate) fn allocation_bytes(config: &Config35, geometry: LocalGeometry) -> usize {
        bytes_per_request(config, geometry)
    }
}

impl LinearStatePointerTables {
    /// Estimates GPU memory (bytes) for the linear-layer pointer tables.
    pub(crate) fn estimate_bytes(config: &Config35, capacity: usize) -> usize {
        let num_linear_layers = config.num_hidden_layers - config.num_full_attention_layers();
        num_linear_layers * capacity * 2 * std::mem::size_of::<u64>()
    }

    /// Allocate zeroed per-layer tables with room for `capacity` rows. Rows
    /// carry no pointers until `refill_from_recurrent_refs` writes them.
    pub(crate) fn with_capacity(
        ctx: &DeviceContext,
        config: &Config35,
        capacity: usize,
        label: &str,
    ) -> Result<Self> {
        let num_linear_layers = config.num_hidden_layers - config.num_full_attention_layers();
        let mut state_ptrs = Vec::with_capacity(num_linear_layers);
        let mut conv_state_ptrs = Vec::with_capacity(num_linear_layers);
        for layer_idx in 0..num_linear_layers {
            state_ptrs.push(ctx.stream.alloc_zeros::<u64>(capacity).map_err(|e| {
                anyhow::anyhow!("alloc {label} linear state pointer table {layer_idx}: {e}")
            })?);
            conv_state_ptrs.push(ctx.stream.alloc_zeros::<u64>(capacity).map_err(|e| {
                anyhow::anyhow!("alloc {label} conv state pointer table {layer_idx}: {e}")
            })?);
        }
        Ok(Self {
            state_ptrs,
            conv_state_ptrs,
            capacity,
            last_active_slots: Vec::new(),
            last_padded_bs: 0,
        })
    }

    /// Tables sized exactly to `batch_size` rows, filled once.
    pub(crate) fn from_recurrent_refs(
        ctx: &DeviceContext,
        config: &Config35,
        recurrent_states: &mut [&mut RecurrentState],
        batch_size: usize,
        label: &str,
    ) -> Result<Self> {
        let mut tables = Self::with_capacity(ctx, config, batch_size, label)?;
        tables.refill_from_recurrent_refs(ctx, recurrent_states, batch_size, label)?;
        Ok(tables)
    }

    /// Overwrite rows `0..batch_size` of every layer table with the current
    /// state addresses of `recurrent_states`. Copies into the existing
    /// allocations only; rows past `batch_size` keep whatever they held and
    /// must stay unaddressed (the kernels are handed `batch_size`).
    pub(crate) fn refill_from_recurrent_refs(
        &mut self,
        ctx: &DeviceContext,
        recurrent_states: &mut [&mut RecurrentState],
        batch_size: usize,
        label: &str,
    ) -> Result<()> {
        anyhow::ensure!(
            batch_size <= recurrent_states.len(),
            "{label} pointer table batch {batch_size} exceeds recurrent refs {}",
            recurrent_states.len()
        );
        anyhow::ensure!(
            batch_size <= self.capacity,
            "{label} pointer table batch {batch_size} exceeds capacity {}",
            self.capacity
        );
        let num_linear_layers = self.state_ptrs.len();
        let mut expected_layout: Option<RecurrentStateLayout> = None;
        let mut slot_bases = Vec::with_capacity(batch_size);
        for (slot_idx, slot) in recurrent_states.iter_mut().take(batch_size).enumerate() {
            anyhow::ensure!(
                slot.layout.num_linear_layers == num_linear_layers,
                "{label} pointer table slot {slot_idx} layer count mismatch: slot={}, expected={num_linear_layers}",
                slot.layout.num_linear_layers
            );
            if let Some(expected) = expected_layout {
                anyhow::ensure!(
                    slot.layout == expected,
                    "{label} pointer table slot {slot_idx} layout mismatch: slot={:?}, expected={:?}",
                    slot.layout,
                    expected
                );
            } else {
                expected_layout = Some(slot.layout);
            }
            let base_ptr = {
                let (ptr, _guard) = slot.data.device_ptr_mut(&ctx.stream);
                ptr
            };
            slot_bases.push((base_ptr, slot.layout));
        }

        let mut state_ptrs = Vec::with_capacity(batch_size);
        let mut conv_state_ptrs = Vec::with_capacity(batch_size);
        let tables = self
            .state_ptrs
            .iter_mut()
            .zip(self.conv_state_ptrs.iter_mut());
        for (layer_idx, (state_table, conv_table)) in tables.enumerate() {
            state_ptrs.clear();
            conv_state_ptrs.clear();
            for &(base_ptr, layout) in &slot_bases {
                state_ptrs.push(base_ptr + layout.state_byte_offset(layer_idx) as u64);
                conv_state_ptrs.push(base_ptr + layout.conv_byte_offset(layer_idx) as u64);
            }
            ctx.stream
                .memcpy_htod(state_ptrs.as_slice(), state_table)
                .map_err(|e| {
                    anyhow::anyhow!("copy {label} linear state pointer table {layer_idx}: {e}")
                })?;
            ctx.stream
                .memcpy_htod(conv_state_ptrs.as_slice(), conv_table)
                .map_err(|e| {
                    anyhow::anyhow!("copy {label} conv state pointer table {layer_idx}: {e}")
                })?;
        }
        self.last_active_slots.clear();
        self.last_padded_bs = 0;
        Ok(())
    }

    /// Refreshes the fixed-address pointer tables for the cohort's active slots:
    /// - `0..active_slots.len()` point to the active request slots;
    /// - `active_slots.len()..padded_bs` point to the shared padding state so decode padding
    ///   never overwrites slots currently undergoing prefill in the same cohort.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sync_slots(
        &mut self,
        ctx: &DeviceContext,
        slot_state_ptrs: &[Vec<u64>],
        slot_conv_ptrs: &[Vec<u64>],
        active_slots: &[usize],
        padding_state_ptrs: &[u64],
        padding_conv_ptrs: &[u64],
        padded_bs: usize,
        label: &str,
    ) -> Result<()> {
        anyhow::ensure!(
            active_slots.len() <= padded_bs,
            "{label} active_slots {} exceeds padded_bs {padded_bs}",
            active_slots.len()
        );
        anyhow::ensure!(
            padded_bs <= self.capacity,
            "{label} padded_bs {padded_bs} exceeds pointer table capacity {}",
            self.capacity
        );
        if self.last_padded_bs == padded_bs && self.last_active_slots == active_slots {
            return Ok(());
        }

        let num_linear_layers = self.state_ptrs.len();
        let mut host_state = Vec::with_capacity(padded_bs);
        let mut host_conv = Vec::with_capacity(padded_bs);
        for layer_idx in 0..num_linear_layers {
            host_state.clear();
            host_conv.clear();
            for &slot_idx in active_slots {
                anyhow::ensure!(
                    slot_idx < slot_state_ptrs.len(),
                    "{label} slot_idx {slot_idx} out of range ({})",
                    slot_state_ptrs.len()
                );
                host_state.push(slot_state_ptrs[slot_idx][layer_idx]);
                host_conv.push(slot_conv_ptrs[slot_idx][layer_idx]);
            }
            for _ in active_slots.len()..padded_bs {
                host_state.push(padding_state_ptrs[layer_idx]);
                host_conv.push(padding_conv_ptrs[layer_idx]);
            }
            ctx.stream
                .memcpy_htod(
                    host_state.as_slice(),
                    &mut self.state_ptrs[layer_idx].slice_mut(0..padded_bs),
                )
                .map_err(|e| {
                    anyhow::anyhow!("sync {label} linear state pointer table {layer_idx}: {e}")
                })?;
            ctx.stream
                .memcpy_htod(
                    host_conv.as_slice(),
                    &mut self.conv_state_ptrs[layer_idx].slice_mut(0..padded_bs),
                )
                .map_err(|e| {
                    anyhow::anyhow!("sync {label} conv state pointer table {layer_idx}: {e}")
                })?;
        }
        self.last_active_slots.clear();
        self.last_active_slots.extend_from_slice(active_slots);
        self.last_padded_bs = padded_bs;
        Ok(())
    }

    pub(crate) fn validate_for(
        &self,
        config: &Config35,
        batch_size: usize,
        label: &str,
    ) -> Result<()> {
        let num_linear_layers = config.num_hidden_layers - config.num_full_attention_layers();
        anyhow::ensure!(
            self.capacity >= batch_size,
            "{label} pointer table capacity {} is smaller than batch {batch_size}",
            self.capacity
        );
        anyhow::ensure!(
            self.state_ptrs.len() == num_linear_layers
                && self.conv_state_ptrs.len() == num_linear_layers,
            "{label} pointer table layer count mismatch: state={}, conv={}, expected={num_linear_layers}",
            self.state_ptrs.len(),
            self.conv_state_ptrs.len()
        );
        Ok(())
    }
}

/// Device bytes of one request's packed recurrent/conv slab.
pub(crate) fn bytes_per_request(config: &Config35, geometry: LocalGeometry) -> usize {
    RecurrentStateLayout::new(config, geometry).total_bytes
}

/// Whole host snapshot slots that fit in `host_bytes`; zero disables the tier.
pub(crate) fn host_snapshot_slots(host_bytes: usize, bytes_per_slot: usize) -> Result<usize> {
    anyhow::ensure!(
        host_bytes == 0 || host_bytes >= bytes_per_slot,
        "Qwen3.5 host snapshot budget is {} MiB, but one recurrent/conv snapshot requires {:.3} MiB",
        host_bytes / (1024 * 1024),
        bytes_per_slot as f64 / 1024.0 / 1024.0,
    );
    Ok(host_bytes / bytes_per_slot)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_layout_invariants(layout: RecurrentStateLayout) {
        assert_eq!(layout.conv_section_offset_bytes % SLAB_ALIGN_BYTES, 0);
        assert_eq!(layout.total_bytes % SLAB_ALIGN_BYTES, 0);
        assert!(
            layout.conv_section_offset_bytes
                >= layout.num_linear_layers * layout.state_bytes_per_layer
        );
        assert!(
            layout.total_bytes
                >= layout.conv_section_offset_bytes
                    + layout.num_linear_layers * layout.conv_bytes_per_layer
        );

        let mut prev_state_end = 0;
        for layer in 0..layout.num_linear_layers {
            let r = layout.state_byte_range(layer);
            assert_eq!(r.start, prev_state_end);
            assert_eq!(r.start % size_of::<f32>(), 0);
            assert_eq!(r.len(), layout.state_bytes_per_layer);
            assert!(r.end <= layout.conv_section_offset_bytes);
            prev_state_end = r.end;
        }

        let mut prev_conv_end = layout.conv_section_offset_bytes;
        for layer in 0..layout.num_linear_layers {
            let r = layout.conv_byte_range(layer);
            assert_eq!(r.start, prev_conv_end);
            assert_eq!(r.start % size_of::<bf16>(), 0);
            assert_eq!(r.len(), layout.conv_bytes_per_layer);
            assert!(r.end <= layout.total_bytes);
            prev_conv_end = r.end;
        }
    }

    #[test]
    fn qwen35_4b_recurrent_allocation_is_49_125_mib_with_zero_padding() {
        let layout = RecurrentStateLayout::from_dims(24, 32 * 128 * 128, 8192 * 3);
        assert_layout_invariants(layout);
        let raw_bytes = 24 * (32 * 128 * 128 * size_of::<f32>() + 8192 * 3 * size_of::<bf16>());
        assert_eq!(raw_bytes, 49 * 1024 * 1024 + 128 * 1024);
        assert_eq!(layout.total_bytes, raw_bytes);
    }

    #[test]
    fn qwen35_27b_tp1_and_tp2_layouts_have_zero_padding() {
        // Qwen3.5-27B: 48 linear layers, 48 value heads, 10240 qkv dim (TP1)
        let tp1 = RecurrentStateLayout::from_dims(48, 48 * 128 * 128, 10240 * 3);
        assert_layout_invariants(tp1);
        let raw_tp1 = 48 * (48 * 128 * 128 * size_of::<f32>() + 10240 * 3 * size_of::<bf16>());
        assert_eq!(tp1.total_bytes, raw_tp1);

        // TP2 per rank: 24 value heads, 5120 qkv dim
        let tp2 = RecurrentStateLayout::from_dims(48, 24 * 128 * 128, 5120 * 3);
        assert_layout_invariants(tp2);
        assert_eq!(tp2.total_bytes * 2, tp1.total_bytes);
    }

    #[test]
    fn small_unaligned_dims_pad_sections_to_512_bytes() {
        let layout = RecurrentStateLayout::from_dims(3, 5, 7);
        assert_layout_invariants(layout);
        // 3 * 5 * 4 = 60 -> padded to 512
        assert_eq!(layout.conv_section_offset_bytes, 512);
        // 512 + 3 * 7 * 2 = 554 -> padded to 1024
        assert_eq!(layout.total_bytes, 1024);
    }

    #[test]
    fn contiguous_slab_round_trips_views_copy_and_pointer_tables() -> Result<()> {
        let ctx = DeviceContext::new()?;
        let dir = tempfile::tempdir()?;
        std::fs::write(
            dir.path().join("config.json"),
            r#"{
  "max_position_embeddings": 4096,
  "tie_word_embeddings": true,
  "text_config": {
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "vocab_size": 1024,
    "rms_norm_eps": 1e-6,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 1,
    "linear_num_value_heads": 2,
    "linear_value_head_dim": 128,
    "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 0.25 },
    "eos_token_id": 1
  }
}"#,
        )?;
        let config = Config35::from_file(dir.path().to_str().expect("utf8 tempdir"))?;
        let geometry =
            LocalGeometry::try_new(&config, crate::config::TensorParallelConfig::default())?;
        let layout = RecurrentStateLayout::new(&config, geometry);
        assert_layout_invariants(layout);
        assert_eq!(layout.num_linear_layers, 3);

        let mut src = RecurrentState::new(&ctx, &config, geometry)?;
        src.seq_len = 37;
        for layer in 0..layout.num_linear_layers {
            let host_state: Vec<f32> = (0..layout.state_elems_per_layer)
                .map(|i| (layer * 1000 + i) as f32 * 0.25 - 1.5)
                .collect();
            let host_conv: Vec<bf16> = (0..layout.conv_elems_per_layer)
                .map(|i| bf16::from_f32((layer * 100 + i) as f32 * 0.5 - 2.0))
                .collect();
            src.with_layer_state_mut(layer, |view| ctx.stream.memcpy_htod(&host_state, view))?;
            src.with_layer_conv_mut(layer, |view| ctx.stream.memcpy_htod(&host_conv, view))?;
        }

        let mut dst = RecurrentState::new(&ctx, &config, geometry)?;
        dst.copy_from(&ctx, &src)?;
        assert_eq!(dst.seq_len, 37);

        let raw_bytes = ctx.stream.clone_dtoh(dst.as_bytes())?;
        assert_eq!(raw_bytes.len(), layout.total_bytes);

        for layer in 0..layout.num_linear_layers {
            let expected_state: Vec<f32> = (0..layout.state_elems_per_layer)
                .map(|i| (layer * 1000 + i) as f32 * 0.25 - 1.5)
                .collect();
            let expected_conv: Vec<bf16> = (0..layout.conv_elems_per_layer)
                .map(|i| bf16::from_f32((layer * 100 + i) as f32 * 0.5 - 2.0))
                .collect();

            let actual_state = ctx.stream.clone_dtoh(&dst.layer_state_view(layer))?;
            let actual_conv = ctx.stream.clone_dtoh(&dst.layer_conv_view(layer))?;
            assert_eq!(actual_state, expected_state, "state layer {layer}");
            assert_eq!(actual_conv, expected_conv, "conv layer {layer}");

            let expected_state_bytes: Vec<u8> = expected_state
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect();
            let expected_conv_bytes: Vec<u8> = expected_conv
                .iter()
                .flat_map(|v| v.to_bits().to_ne_bytes())
                .collect();
            assert_eq!(
                &raw_bytes[layout.state_byte_range(layer)],
                expected_state_bytes.as_slice(),
                "raw slab state bytes layer {layer}"
            );
            assert_eq!(
                &raw_bytes[layout.conv_byte_range(layer)],
                expected_conv_bytes.as_slice(),
                "raw slab conv bytes layer {layer}"
            );
        }

        let src_base = {
            let (ptr, _guard) = src.as_bytes_mut().device_ptr_mut(&ctx.stream);
            ptr
        };
        let dst_base = {
            let (ptr, _guard) = dst.as_bytes_mut().device_ptr_mut(&ctx.stream);
            ptr
        };
        let mut refs = [&mut src, &mut dst];
        let tables = LinearStatePointerTables::from_recurrent_refs(
            &ctx,
            &config,
            &mut refs,
            2,
            "slab-test",
        )?;
        for layer in 0..layout.num_linear_layers {
            let state_ptrs = ctx.stream.clone_dtoh(&tables.state_ptrs[layer])?;
            let conv_ptrs = ctx.stream.clone_dtoh(&tables.conv_state_ptrs[layer])?;
            assert_eq!(
                state_ptrs,
                vec![
                    src_base + layout.state_byte_offset(layer) as u64,
                    dst_base + layout.state_byte_offset(layer) as u64,
                ]
            );
            assert_eq!(
                conv_ptrs,
                vec![
                    src_base + layout.conv_byte_offset(layer) as u64,
                    dst_base + layout.conv_byte_offset(layer) as u64,
                ]
            );
        }
        Ok(())
    }
}
