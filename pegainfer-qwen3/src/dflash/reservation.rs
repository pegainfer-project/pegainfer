use anyhow::Result;

use super::selector::SelectorHead;
use crate::config::DFlashConfig;
use crate::dspark::MarkovHead;
use crate::sizing;

/// GPU memory DFlash needs on top of the target KV pool, derived from the draft
/// config so the KV budget can reserve it *before* the draft model loads (the
/// draft buffers live outside the paged `KvCacheManager`). Split by how it scales:
///
/// - `kv_bytes_per_token` scales with the KV pool (billed by shrinking the target
///   block count): the one paged draft K/V copy per target token slot.
/// - `fixed_bytes` does not scale with the pool (billed via the memory margin):
///   the draft weights, lane-level draft/materialize scratch, and the
///   per-decode-slot in-fill pages.
pub(crate) struct DFlashMemoryReservation {
    pub(crate) kv_bytes_per_token: usize,
    /// The subset of [`Self::kv_bytes_per_token`] each *request* owns. The paged
    /// draft K/V is shared and a request carries only its host-side page list,
    /// so this is 0.
    pub(crate) request_state_bytes_per_token: usize,
    pub(crate) fixed_bytes: usize,
    /// Drafter block size, surfaced so startup budgets (hedge scratch pages,
    /// verify-plan metadata) can share the config read.
    pub(crate) block_size: usize,
    /// Whether the drafter has a Markov head: a plain DFlash checkpoint can
    /// never hedge, so startup must not reserve hedge scratch for it even
    /// under a nonzero hedge env.
    pub(crate) uses_markov_head: bool,
}

impl DFlashMemoryReservation {
    pub(crate) fn from_path(
        draft_path: &str,
        logits_rows: usize,
        max_decode_batch_size: usize,
        max_prefill_tokens: usize,
        page_size: usize,
    ) -> Result<Self> {
        let mut config = DFlashConfig::from_file(draft_path)?;
        config.logits_rows = logits_rows;
        Self::from_config(
            &config,
            max_decode_batch_size,
            max_prefill_tokens,
            page_size,
        )
    }

    pub(crate) fn from_config(
        config: &DFlashConfig,
        max_decode_batch_size: usize,
        max_prefill_tokens: usize,
        page_size: usize,
    ) -> Result<Self> {
        const BF16: usize = 2;
        let hidden = config.hidden_size;
        let kv_dim = sizing::product(&[config.num_key_value_heads, config.head_dim])?;
        let q_dim = sizing::product(&[config.num_attention_heads, config.head_dim])?;
        let inter = config.intermediate_size;
        let capture_layers = config.target_layer_ids.len();

        // Per-sequence-token, pool-scaling: one paged draft K/V copy per target
        // token slot. The in-fill pages are a fixed per-batch cost below.
        let draft_kv = sizing::product(&[config.num_hidden_layers, 2, kv_dim, BF16])?;
        let kv_bytes_per_token = draft_kv;
        // A request owns only its host-side page list now; its draft K/V is
        // read from the shared paged pool.
        let request_state_bytes_per_token = 0usize;

        // Lane-level batched dense scratch: every dense buffer is sized for the
        // whole decode batch (`max_batch * block_size` rows), allocated once.
        // Same total magnitude as the old per-request scratch summed over the
        // batch, but now one contiguous allocation.
        let dense_scratch_per_block_row = sizing::product(&[
            BF16,
            sizing::sum(&[
                config.logits_rows,
                sizing::product(&[5, hidden])?,
                sizing::product(&[2, q_dim])?,
                sizing::product(&[3, inter])?,
                sizing::product(&[2, kv_dim])?, // K/V staging before the page scatter
            ])?,
        ])?;
        let scratch_rows = sizing::product(&[config.block_size, max_decode_batch_size])?;
        let scratch_total = sizing::sum(&[
            sizing::product(&[dense_scratch_per_block_row, scratch_rows])?,
            sizing::product(&[scratch_rows, 4])?, // in-fill pool slot list
        ])?;

        // Draft weights (5 transformer layers + the context projection), +10% slack
        // for norms, rope caches, and allocator alignment.
        let per_layer = sizing::product(&[
            BF16,
            sizing::sum(&[
                sizing::product(&[
                    hidden,
                    sizing::sum(&[q_dim, sizing::product(&[2, kv_dim])?])?,
                ])?, // qkv_proj
                sizing::product(&[q_dim, hidden])?,    // o_proj
                sizing::product(&[hidden, 2, inter])?, // gate_up_proj
                sizing::product(&[inter, hidden])?,    // down_proj
            ])?,
        ])?;
        // context projection
        let fc = sizing::product(&[BF16, hidden, hidden, capture_layers])?;
        let weights = sizing::sum(&[sizing::product(&[per_layer, config.num_hidden_layers])?, fc])?;
        let weights = sizing::sum(&[weights, weights / 10])?;

        // Per-decode-slot in-fill pages appended to the draft pool.
        let pool_scratch = sizing::product(&[
            config.num_hidden_layers,
            2, // K + V
            max_decode_batch_size,
            page_size,
            kv_dim,
            BF16,
        ])?;

        let native = if let Some(conv) = &config.conv {
            let dynamic_width = sizing::product(&[2, conv.taps, hidden / conv.group_size])?;
            let conv_weights = sizing::product(&[
                config.num_hidden_layers,
                2,
                BF16,
                hidden,
                sizing::sum(&[2 * conv.taps, dynamic_width])?,
            ])?;
            let conv_scratch = sizing::product(&[
                max_decode_batch_size,
                config.block_size,
                BF16,
                sizing::sum(&[hidden, dynamic_width])?,
            ])?;
            sizing::sum(&[conv_weights, conv_scratch])?
        } else {
            0
        };

        // Lane-level materialize scratch: captured rows, the fused context, a
        // dummy query window, and the slot index list. Sized
        // for the largest prefill chunk (or one draft block), allocated once.
        let materialize_rows = max_prefill_tokens.max(config.block_size.saturating_add(1));
        let capture_dim = sizing::product(&[hidden, capture_layers])?;
        let materialize = sizing::sum(&[
            sizing::product(&[capture_dim, materialize_rows, BF16])?,
            sizing::product(&[2 * hidden, materialize_rows, BF16])?,
            sizing::product(&[q_dim, materialize_rows, BF16])?,
            sizing::product(&[2 * kv_dim, materialize_rows, BF16])?, // K/V staging
            sizing::product(&[materialize_rows, 4])?,
        ])?;

        // DSpark Markov head: weights (2 × vocab × rank) + sample scratch (the
        // per-step bias is the dominant term). Zero for plain DFlash drafters.
        let markov = MarkovHead::reservation_bytes(config, max_decode_batch_size)?;
        let selector = SelectorHead::reservation_bytes(config, max_decode_batch_size)?;
        let sampling = if config.selector_rank > 0 {
            pegainfer_kernels::ops::SparseVerifyScratch::reservation_bytes(
                max_decode_batch_size,
                config.block_size,
            )
        } else {
            0
        };
        Ok(Self {
            kv_bytes_per_token,
            request_state_bytes_per_token,
            fixed_bytes: sizing::sum(&[
                weights,
                scratch_total,
                pool_scratch,
                materialize,
                markov,
                native,
                selector,
                sampling,
            ])?,
            block_size: config.block_size,
            uses_markov_head: config.uses_markov_head(),
        })
    }
}
