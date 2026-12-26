use super::scheduler::dp::DpRankState;

/// Maximum free-slot lead another rank may hold before prefix affinity yields
/// to load balancing. Keeps multi-turn follow-ups pinned to their warm rank
/// while preventing shared-prefix arrival bursts from piling onto one GPU and
/// starving decode parallelism.
pub(super) const PREFIX_AFFINITY_MAX_SLOT_SKEW: usize = 1;

#[derive(Clone, Copy)]
pub(super) struct DpLoadBalancer {
    dp_world: usize,
}

impl DpLoadBalancer {
    pub(super) fn new(dp_world: usize) -> Self {
        Self { dp_world }
    }

    /// Pick an unassigned rank with both a free slot and enough KV budget.
    ///
    /// Ranks within [`PREFIX_AFFINITY_MAX_SLOT_SKEW`] of the highest eligible
    /// free-slot count compete on cached prefix tokens first (then free slots,
    /// then KV budget). When no candidate has a prefix hit, this reduces to
    /// `(free_slot_count, kv_budget)`.
    pub(super) fn pick_prefill_rank(
        self,
        ranks: &[DpRankState],
        kv_budgets: &[usize],
        prefix_hit_tokens: &[usize],
        assigned: &[bool],
        blocks_needed: usize,
    ) -> Option<usize> {
        debug_assert_eq!(ranks.len(), self.dp_world);
        debug_assert_eq!(kv_budgets.len(), ranks.len());
        debug_assert_eq!(prefix_hit_tokens.len(), ranks.len());
        debug_assert_eq!(assigned.len(), ranks.len());

        let eligible = |index: usize| {
            !assigned[index] && ranks[index].has_free_slot() && kv_budgets[index] >= blocks_needed
        };

        let max_free = (0..ranks.len())
            .filter(|&index| eligible(index))
            .map(|index| ranks[index].free_slot_count())
            .max()?;

        (0..ranks.len())
            .filter(|&index| eligible(index))
            .max_by_key(|&index| {
                let free = ranks[index].free_slot_count();
                let affinity_hit = if max_free - free <= PREFIX_AFFINITY_MAX_SLOT_SKEW {
                    prefix_hit_tokens[index]
                } else {
                    0
                };
                (affinity_hit, free, kv_budgets[index])
            })
    }
}
