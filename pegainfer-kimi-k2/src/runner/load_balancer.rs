use super::scheduler::dp::DpRankState;

#[derive(Clone, Copy)]
pub(super) struct DpLoadBalancer {
    dp_world: usize,
}

impl DpLoadBalancer {
    pub(super) fn new(dp_world: usize) -> Self {
        Self { dp_world }
    }

    /// Pick the rank with both a free slot and enough KV budget, preferring
    /// the most free slots and breaking ties on the larger KV budget.
    pub(super) fn pick_rank(
        self,
        ranks: &[DpRankState],
        kv_budgets: &[usize],
        blocks_needed: usize,
    ) -> Option<usize> {
        debug_assert_eq!(ranks.len(), self.dp_world);
        debug_assert_eq!(kv_budgets.len(), ranks.len());
        ranks
            .iter()
            .zip(kv_budgets)
            .enumerate()
            .filter(|(_, (rank, budget))| rank.has_free_slot() && **budget >= blocks_needed)
            .max_by_key(|(_, (rank, budget))| (rank.free_slot_count(), **budget))
            .map(|(index, _)| index)
    }
}
