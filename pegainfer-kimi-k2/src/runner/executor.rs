mod tp1_dp8;
mod tp8_dp1;

use anyhow::Result;
pub(super) use tp1_dp8::Tp1Dp8ForwardExecutor;
pub(super) use tp8_dp1::Tp8Dp1ForwardExecutor;
pub(super) use tp8_dp1::tp8_row_refusal;

use super::worker::KimiKvStepPages;
use super::worker::KimiOneTokenForwardReport;
use super::worker::KimiRowOptions;

pub(super) const DP_MAX_BATCH_PER_RANK: usize = 8;

pub(super) trait ForwardExecutor {
    /// Ensure `slot < decode_batch_size` is valid for following prefill/decode calls.
    fn ensure_decode_batch(&self, decode_batch_size: usize) -> Result<()>;

    /// Forward one prompt (or prompt chunk) into `slot` inside a stable arena
    /// of `decode_batch_size` rows. `input_ids` is the uncached chunk;
    /// `cached_tokens` counts the prefix already present in the slot's pool
    /// pages (prefix cache hit or prior chunks), so `kv_pages` covers
    /// `cached_tokens + input_ids.len()` tokens in one CSR row. `Some(row)`
    /// projects logits and selects the next token (final chunk); `None`
    /// populates KV only and skips `lm_head` and sampling (non-final chunk or
    /// padding rank).
    #[allow(clippy::too_many_arguments)]
    fn forward_prefill(
        &self,
        input_ids: &[u32],
        slot: usize,
        decode_batch_size: usize,
        cached_tokens: usize,
        ep_recv_tokens: usize,
        kv_pages: &KimiKvStepPages,
        row: Option<KimiRowOptions>,
        seed: u64,
    ) -> Result<KimiOneTokenForwardReport>;

    /// Return exactly one report per input row, in the same order. The batch is
    /// row-indexed: input row `r` is the request's row in the decode arena
    /// (query, page-table row and KV tiles all live at `r`).
    /// `kv_pages` carries one CSR row per input row, covering that request's
    /// KV including this step's append.
    #[allow(clippy::too_many_arguments)]
    fn forward_decode_batch(
        &self,
        token_ids: &[u32],
        append_positions: &[usize],
        decode_batch_size: usize,
        kv_pages: &KimiKvStepPages,
        rows: &[KimiRowOptions],
        seed: u64,
    ) -> Result<Vec<KimiOneTokenForwardReport>>;

    fn worker_count(&self) -> usize;

    fn gpu_weight_ready_count(&self) -> usize;
}
