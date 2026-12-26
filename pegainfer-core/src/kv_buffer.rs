//! KV memory for models whose pages are handed out elsewhere: the device
//! buffer, and the page list one forward pass reads. Which pages a request
//! holds is decided by `pegainfer_kv_store::BlockPool`.

use std::sync::Arc;

use cudarc::driver::CudaSlice;
use cudarc::driver::CudaStream;
use cudarc::driver::DevicePtr;
use half::bf16;

use crate::kv_pool::KvLayout;

struct Inner {
    buffer: CudaSlice<bf16>,
    layout: KvLayout,
    num_blocks: usize,
}

/// GPU KV cache buffer without an allocator.
///
/// Owns the device memory and layout geometry but delegates block
/// allocation to the logical pool.
#[derive(Clone)]
pub struct KvBuffer {
    inner: Arc<Inner>,
}

impl KvBuffer {
    pub fn new(
        stream: &Arc<CudaStream>,
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        page_size: usize,
        num_blocks: usize,
    ) -> anyhow::Result<Self> {
        let layout = KvLayout::new(num_layers, num_kv_heads, head_dim, page_size)?;
        // The allocator multiplies by the element size unchecked, so the byte
        // count is what has to fit.
        let total_elements = num_blocks
            .checked_mul(layout.page_stride)
            .filter(|n| n.checked_mul(std::mem::size_of::<bf16>()).is_some())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "KvBuffer size overflows usize: {num_blocks} blocks x {} elements",
                    layout.page_stride
                )
            })?;
        let buffer: CudaSlice<bf16> = stream
            .alloc_zeros(total_elements)
            .map_err(|e| anyhow::anyhow!("KvBuffer alloc failed: {e}"))?;
        Ok(Self {
            inner: Arc::new(Inner {
                buffer,
                layout,
                num_blocks,
            }),
        })
    }

    pub fn layout(&self) -> &KvLayout {
        &self.inner.layout
    }

    pub fn buffer(&self) -> &CudaSlice<bf16> {
        &self.inner.buffer
    }

    /// Base device address of the fused KV buffer.
    ///
    /// Stable for the buffer's lifetime — cudarc allocations don't move — so
    /// the KV-offload connector registers this once with pegaflow and the
    /// page-first [`KvLayout`] strides reach every (layer, block, K/V) segment
    /// from it. The returned address outlives the transient stream-ordering
    /// guard precisely because the `Arc<Inner>` keeps the slice alive.
    pub fn device_ptr(&self, stream: &CudaStream) -> u64 {
        let (ptr, _guard) = self.inner.buffer.device_ptr(stream);
        ptr
    }

    pub fn num_blocks(&self) -> usize {
        self.inner.num_blocks
    }

    /// Stream-ordered device-to-device copy of one whole page (every layer's
    /// K/V for `page_size` tokens — one contiguous `page_stride` range in the
    /// page-first layout). Both pages must lie inside the buffer; scratch
    /// pages past the pool's block count are valid targets.
    pub fn copy_page(
        &self,
        stream: &CudaStream,
        src_page: usize,
        dst_page: usize,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            src_page < self.inner.num_blocks && dst_page < self.inner.num_blocks,
            "KV page copy out of range: {src_page} -> {dst_page} of {}",
            self.inner.num_blocks
        );
        if src_page == dst_page {
            return Ok(());
        }
        let stride = self.inner.layout.page_stride;
        let elem = std::mem::size_of::<bf16>();
        let (base, _guard) = self.inner.buffer.device_ptr(stream);
        let src = base + (src_page * stride * elem) as u64;
        let dst = base + (dst_page * stride * elem) as u64;
        unsafe {
            cudarc::driver::result::memcpy_dtod_async(dst, src, stride * elem, stream.cu_stream())
        }
        .map_err(|e| anyhow::anyhow!("KV page copy failed: {e}"))
    }
}

/// Lightweight, non-owning view of a request's KV state.
///
/// Built from the request's assigned block ids before each forward pass.
#[derive(Clone)]
pub struct KvView {
    page_indices: Vec<i32>,
    seq_len: usize,
    page_size: usize,
}

impl KvView {
    /// `page_indices` must cover `seq_len` exactly: attention kernels derive
    /// the sequence length as `(num_pages - 1) * page_size + last_page_len`,
    /// so a surplus page makes them read garbage K/V past the sequence and a
    /// missing page makes them read out of bounds (#291).
    pub fn new(page_indices: Vec<i32>, seq_len: usize, page_size: usize) -> Self {
        assert_eq!(
            page_indices.len(),
            seq_len.div_ceil(page_size),
            "KvView pages must exactly cover seq_len={seq_len} (page_size={page_size})"
        );
        Self {
            page_indices,
            seq_len,
            page_size,
        }
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn num_pages(&self) -> usize {
        self.page_indices.len()
    }

    pub fn last_page_len(&self) -> usize {
        if self.seq_len == 0 {
            0
        } else {
            let rem = self.seq_len % self.page_size;
            if rem == 0 { self.page_size } else { rem }
        }
    }

    pub fn page_indices(&self) -> &[i32] {
        &self.page_indices
    }
}
