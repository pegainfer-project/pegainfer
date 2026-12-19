//! Paged draft KV, addressed by the target KV's block IDs.
//!
//! The target radix cache decides which blocks survive; the draft pool uses the
//! same block IDs, so a target prefix hit also carries the draft K/V for that
//! prefix. A block is materialized before it is registered, so every matchable
//! block has all of its rows written; the executor keeps a per-block content tag
//! to reject blocks whose rows were never materialized (a request that ran
//! without a drafter state).

use anyhow::Result;
use pegainfer_core::tensor::DeviceContext;
use pegainfer_core::tensor::HiddenStates;

pub(crate) struct DFlashDraftKvPool {
    /// One `[kv_dim, (total_blocks + scratch_pages) * block_size]` tensor per
    /// draft layer. Rows past `total_blocks` are the per-decode-slot in-fill
    /// pages: they hold the unverified draft block and are never registered in
    /// the prefix cache.
    pub(crate) k: Vec<HiddenStates>,
    pub(crate) v: Vec<HiddenStates>,
    pub(crate) block_size: usize,
    pub(crate) total_blocks: usize,
    pub(crate) scratch_pages: usize,
}

impl DFlashDraftKvPool {
    pub(crate) fn new(
        ctx: &DeviceContext,
        layers: usize,
        kv_dim: usize,
        total_blocks: usize,
        scratch_pages: usize,
        block_size: usize,
    ) -> Result<Self> {
        anyhow::ensure!(
            layers > 0 && kv_dim > 0 && total_blocks > 0 && block_size > 0,
            "DFlash draft KV pool needs positive geometry"
        );
        let pages = total_blocks
            .checked_add(scratch_pages)
            .ok_or_else(|| anyhow::anyhow!("DFlash draft KV pool page count overflow"))?;
        let slots = pages
            .checked_mul(block_size)
            .ok_or_else(|| anyhow::anyhow!("DFlash draft KV pool slot count overflow"))?;
        let mut k = Vec::with_capacity(layers);
        let mut v = Vec::with_capacity(layers);
        for _ in 0..layers {
            k.push(HiddenStates::zeros(ctx, kv_dim, slots)?);
            v.push(HiddenStates::zeros(ctx, kv_dim, slots)?);
        }
        Ok(Self {
            k,
            v,
            block_size,
            total_blocks,
            scratch_pages,
        })
    }

    pub(crate) fn slots(&self) -> usize {
        (self.total_blocks + self.scratch_pages) * self.block_size
    }

    /// The in-fill page for decode slot `slot`; `slot < scratch_pages`.
    pub(crate) fn scratch_page(&self, slot: usize) -> i32 {
        debug_assert!(slot < self.scratch_pages);
        (self.total_blocks + slot) as i32
    }
}
