//! Bounded mutable-state store: fixed-slot GPU staging slabs orchestrated over
//! the same [`PegaflowHost`] tier (local pinned RAM, SSD, and cross-node RDMA
//! P2P) as [`crate::KvStore`].
//!
//! Paged attention KV grows append-only by token and seals pages in place;
//! bounded mutable state (Qwen3.5 GDN recurrent + conv1d slabs, sliding-window
//! rings) is mutated in place every token and therefore seals by copy
//! (`docs/subsystems/kv-cache/design.md`).
//!
//! Callers preallocate a fixed pool of contiguous GPU staging slots registered
//! as one or more [`crate::ArenaSpec`]s indexed by `0..num_slots`, and coordinate them
//! through [`SlotPool`]:
//! - **Save (P-side handoff or prefix spill)**: acquire a [`SlotGuard`] from
//!   [`SlotPool::try_acquire`], D2D-copy the active state into that slot and
//!   synchronize the compute stream, then hand the guard to
//!   [`BoundedStore::save_slot`]. The guard keeps the slot pinned until the
//!   async D2H settles; [`BoundedStore::flush_saves`] establishes peer
//!   visibility.
//! - **Resolve (D-side handoff or host restore)**: call
//!   [`BoundedStore::resolve_slot`] off the scheduler thread. It queries the
//!   host/P2P tier, acquires a staging slot (dropping the host lease while
//!   waiting out slot pressure), runs the uncancellable H2D inside a tracked
//!   task, and returns a [`ResolvedSlot`] whose private [`SlotGuard`] keeps the
//!   restored bytes pinned until the scheduler copies them into an active slot.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::time::Duration;

use tokio::sync::Notify;
use tokio::sync::oneshot;
use tokio::time::Instant;
use tokio_util::task::TaskTracker;

use crate::CancelProbe;
use crate::DegradeReason;
use crate::KvStoreStats;
use crate::OffloadRankSpec;
use crate::PegaflowHost;
use crate::SaveClass;
use crate::builder::DEFAULT_REQUERY_INTERVAL;
use crate::builder::DEFAULT_RESOLVE_DEADLINE;
use crate::tier::HostTier;
use crate::tier::LeasedBlocks;
use crate::tier::PegaflowTier;
use crate::tier::TierQuery;

/// Monotonic per-process sequence scoping every [`BoundedStore::resolve_slot`]
/// invocation so pegaflow's per-`req_id` prefetch tracker can never collide
/// across DP ranks or concurrent callers sharing the same external `req_id`.
static NEXT_BOUNDED_RESOLVE_ID: AtomicU64 = AtomicU64::new(1);

/// Thread-safe allocator over `0..num_slots` fixed-size GPU staging slots.
///
/// Owns no GPU memory: the physical slab allocation lives with the model and is
/// indexed by the slot ids this pool hands out. Slots return automatically when
/// their [`SlotGuard`] drops.
pub struct SlotPool {
    inner: Arc<SlotPoolInner>,
}

struct SlotPoolInner {
    num_slots: usize,
    slot_bytes: usize,
    free: Mutex<Vec<usize>>,
    available: Notify,
}

impl SlotPool {
    /// Create a pool managing `num_slots` fixed-size slots of `slot_bytes` each.
    ///
    /// # Panics
    ///
    /// Panics if `num_slots == 0` or `slot_bytes == 0`.
    #[must_use]
    pub fn new(num_slots: usize, slot_bytes: usize) -> Self {
        assert!(num_slots > 0, "SlotPool requires at least one slot");
        assert!(slot_bytes > 0, "SlotPool requires non-zero slot_bytes");
        // Reverse order so the first acquisitions pop 0, 1, 2, ...
        let free = (0..num_slots).rev().collect();
        Self {
            inner: Arc::new(SlotPoolInner {
                num_slots,
                slot_bytes,
                free: Mutex::new(free),
                available: Notify::new(),
            }),
        }
    }

    /// Acquire one free staging slot, returning `None` if every slot is pinned.
    #[must_use]
    pub fn try_acquire(&self) -> Option<SlotGuard> {
        let slot_id = self.inner.free.lock().expect("slot pool poisoned").pop()?;
        Some(SlotGuard {
            slot_id,
            pool: Arc::clone(&self.inner),
        })
    }

    pub fn available_slots(&self) -> usize {
        self.inner.free.lock().expect("slot pool poisoned").len()
    }

    pub fn total_slots(&self) -> usize {
        self.inner.num_slots
    }

    pub fn slot_bytes(&self) -> usize {
        self.inner.slot_bytes
    }

    fn notified(&self) -> tokio::sync::futures::Notified<'_> {
        self.inner.available.notified()
    }
}

/// RAII pin on one staging slot in a [`SlotPool`]. Dropping returns the slot to
/// the free list and wakes one async waiter.
#[derive(Debug)]
pub struct SlotGuard {
    slot_id: usize,
    pool: Arc<SlotPoolInner>,
}

impl SlotGuard {
    pub fn slot_id(&self) -> usize {
        self.slot_id
    }

    fn belongs_to(&self, pool: &SlotPool) -> bool {
        Arc::ptr_eq(&self.pool, &pool.inner)
    }
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        self.pool
            .free
            .lock()
            .expect("slot pool poisoned")
            .push(self.slot_id);
        self.pool.available.notify_one();
    }
}

impl std::fmt::Debug for SlotPoolInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlotPool")
            .field("num_slots", &self.num_slots)
            .field("slot_bytes", &self.slot_bytes)
            .finish_non_exhaustive()
    }
}

/// A resolved bounded state landed in GPU staging slot [`Self::slot_id`] on
/// [`Self::rank`]. Keeps that slot pinned until dropped (after the scheduler
/// copies it into an active decode slot, or on cancellation/rejection).
#[derive(Debug)]
pub struct ResolvedSlot {
    rank: usize,
    guard: SlotGuard,
}

impl ResolvedSlot {
    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn slot_id(&self) -> usize {
        self.guard.slot_id()
    }
}

/// Completion handle for a submitted [`BoundedStore::save_slot`] D2H transfer.
///
/// Dropping it detaches only the observer — the D2H still runs to settlement
/// and holds its [`SlotGuard`] until it lands. Handoff callers await
/// [`Self::wait`] before [`BoundedStore::flush_saves`] so D2H failures surface
/// explicitly instead of publishing a missing checkpoint.
pub struct BoundedSaveHandle {
    rx: oneshot::Receiver<anyhow::Result<()>>,
}

impl BoundedSaveHandle {
    pub async fn wait(self) -> anyhow::Result<()> {
        self.rx
            .await
            .map_err(|_| anyhow::anyhow!("bounded-store save task dropped its completion signal"))?
    }
}

type BoundedRankDecl = (usize, Arc<SlotPool>, Arc<dyn HostTier>);

/// Builds a [`BoundedStore`]. The rank table freezes at [`Self::build`] so
/// read/write paths take no map lock.
pub struct BoundedStoreBuilder {
    runtime: tokio::runtime::Handle,
    requery_interval: Duration,
    resolve_deadline: Duration,
    ranks: Vec<BoundedRankDecl>,
}

impl BoundedStoreBuilder {
    #[must_use]
    pub fn new(runtime: tokio::runtime::Handle) -> Self {
        Self {
            runtime,
            requery_interval: DEFAULT_REQUERY_INTERVAL,
            resolve_deadline: DEFAULT_RESOLVE_DEADLINE,
            ranks: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_requery_interval(mut self, interval: Duration) -> Self {
        self.requery_interval = interval;
        self
    }

    #[must_use]
    pub fn with_resolve_deadline(mut self, deadline: Duration) -> Self {
        self.resolve_deadline = deadline;
        self
    }

    /// Register `rank`'s bounded-state GPU slab arena(s) with `host`.
    ///
    /// Validates that every registered arena covers `pool.total_slots()` slots
    /// and that the per-slot byte extent across the rank's arenas matches
    /// `pool.slot_bytes()` before registering with `host`.
    pub fn rank_with_offload(
        mut self,
        rank: usize,
        pool: Arc<SlotPool>,
        host: &Arc<PegaflowHost>,
        spec: OffloadRankSpec,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            !self.ranks.iter().any(|(r, _, _)| *r == rank),
            "bounded-store rank {rank} already registered"
        );
        anyhow::ensure!(
            !spec.arenas.is_empty(),
            "bounded-store rank {rank} requires at least one arena"
        );
        let mut slot_bytes = 0usize;
        for arena in &spec.arenas {
            anyhow::ensure!(
                arena.num_blocks >= pool.total_slots(),
                "bounded-store rank {rank} arena {:?} has num_blocks={} < SlotPool total_slots={}",
                arena.name,
                arena.num_blocks,
                pool.total_slots()
            );
            let arena_slot_bytes =
                arena
                    .segment_bytes
                    .checked_mul(arena.segments)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "bounded-store rank {rank} arena {:?} byte size overflow",
                            arena.name
                        )
                    })?;
            slot_bytes = slot_bytes.checked_add(arena_slot_bytes).ok_or_else(|| {
                anyhow::anyhow!("bounded-store rank {rank} total slot bytes overflow")
            })?;
        }
        anyhow::ensure!(
            slot_bytes == pool.slot_bytes(),
            "bounded-store rank {rank} arena slot bytes ({slot_bytes}) != SlotPool slot_bytes ({})",
            pool.slot_bytes()
        );
        let tier = Arc::new(PegaflowTier::register(host, spec).map_err(anyhow::Error::new)?);
        self.ranks.push((rank, pool, tier));
        Ok(self)
    }

    #[must_use]
    pub fn build(self) -> BoundedStore {
        let ranks = self
            .ranks
            .into_iter()
            .map(|(rank, pool, tier)| {
                (
                    rank,
                    BoundedRankState {
                        pool,
                        tier,
                        pinned: Arc::new(AtomicUsize::new(0)),
                        loads: TaskTracker::new(),
                    },
                )
            })
            .collect();
        BoundedStore {
            runtime: self.runtime,
            requery_interval: self.requery_interval,
            resolve_deadline: self.resolve_deadline,
            ranks,
            stats: Arc::new(KvStoreStats::default()),
        }
    }
}

struct BoundedRankState {
    pool: Arc<SlotPool>,
    tier: Arc<dyn HostTier>,
    pinned: Arc<AtomicUsize>,
    loads: TaskTracker,
}

struct LeaseGuard {
    tier: Arc<dyn HostTier>,
    hit: Option<LeasedBlocks>,
}

impl LeaseGuard {
    fn blocks(&self) -> usize {
        self.hit
            .as_ref()
            .expect("guard holds its hit until taken")
            .blocks
    }

    fn take(mut self) -> LeasedBlocks {
        self.hit.take().expect("guard holds its hit until taken")
    }
}

impl Drop for LeaseGuard {
    fn drop(&mut self) {
        if let Some(hit) = self.hit.take() {
            self.tier.release(hit);
        }
    }
}

enum QueryOutcome {
    Miss,
    Loading,
    Hit(LeaseGuard),
    TimedOut,
    Failed(anyhow::Error),
}

/// Process-wide store for fixed-slot bounded GPU state slabs (e.g. GDN
/// recurrent/conv slabs, SWA rings), sharing [`PegaflowHost`] with
/// [`crate::KvStore`].
pub struct BoundedStore {
    runtime: tokio::runtime::Handle,
    requery_interval: Duration,
    resolve_deadline: Duration,
    ranks: HashMap<usize, BoundedRankState>,
    stats: Arc<KvStoreStats>,
}

impl BoundedStore {
    /// Staging slots currently pinned by in-flight D2H saves on `rank`.
    pub fn pinned_slots(&self, rank: usize) -> usize {
        self.rank(rank).pinned.load(Ordering::Acquire)
    }

    pub fn stats(&self) -> &KvStoreStats {
        &self.stats
    }

    async fn guarded_query(
        &self,
        tier: &Arc<dyn HostTier>,
        req_id: &str,
        key: Vec<u8>,
        wait_full: bool,
        deadline: Instant,
    ) -> QueryOutcome {
        let tier = Arc::clone(tier);
        let req_id = req_id.to_string();
        let join = self.runtime.spawn(async move {
            match tier.query(&req_id, vec![key], wait_full).await {
                Ok(TierQuery::Miss) => QueryOutcome::Miss,
                Ok(TierQuery::Loading) => QueryOutcome::Loading,
                Ok(TierQuery::Hit(hit)) => QueryOutcome::Hit(LeaseGuard {
                    tier,
                    hit: Some(hit),
                }),
                Err(err) => QueryOutcome::Failed(err),
            }
        });
        match tokio::time::timeout_at(deadline, join).await {
            Err(_elapsed) => QueryOutcome::TimedOut,
            Ok(Err(join_err)) => {
                QueryOutcome::Failed(anyhow::anyhow!("tier query task failed: {join_err}"))
            }
            Ok(Ok(outcome)) => outcome,
        }
    }

    /// Submit an async GPU→host save of the bounded state in `slot` under
    /// `key`. Call only after the compute/D2D step that populated `slot` has
    /// synchronized. `slot` stays pinned until the D2H transfer settles.
    ///
    /// # Panics
    ///
    /// Panics if `key` is empty, `rank` was not registered, or `slot` does not
    /// belong to `rank`'s [`SlotPool`].
    pub fn save_slot(
        &self,
        rank: usize,
        key: Vec<u8>,
        slot: SlotGuard,
        class: SaveClass,
    ) -> BoundedSaveHandle {
        assert!(
            !key.is_empty(),
            "bounded-store save_slot requires a non-empty key"
        );
        let state = self.rank(rank);
        assert!(
            slot.belongs_to(&state.pool),
            "bounded-store save_slot: SlotGuard does not belong to rank {rank}'s SlotPool"
        );
        let slot_id = slot.slot_id();
        state.pinned.fetch_add(1, Ordering::AcqRel);
        self.stats.saves_submitted.fetch_add(1, Ordering::Relaxed);
        let save = state
            .tier
            .save(vec![slot_id as i32], vec![key], Box::new(slot));
        let (tx, rx) = oneshot::channel();
        let pinned = Arc::clone(&state.pinned);
        let stats = Arc::clone(&self.stats);
        self.runtime.spawn(async move {
            let result = save.await;
            pinned.fetch_sub(1, Ordering::AcqRel);
            if let Err(ref err) = result {
                stats.saves_failed.fetch_add(1, Ordering::Relaxed);
                if class == SaveClass::Handoff {
                    stats.handoff_failed.fetch_add(1, Ordering::Relaxed);
                    log::error!(
                        "bounded-store handoff save of slot {slot_id} on rank {rank} failed: {err:#}"
                    );
                } else {
                    log::warn!(
                        "bounded-store save of slot {slot_id} on rank {rank} failed: {err:#}"
                    );
                }
            }
            let _ = tx.send(result);
        });
        BoundedSaveHandle { rx }
    }

    /// Resolve one bounded state checkpoint by `key` into a freshly acquired
    /// GPU staging slot on `rank`.
    ///
    /// Set `wait_for_hit = true` on the disaggregated decode path where a miss
    /// means the producer's registration has not landed yet (re-queries under
    /// the resolve deadline); set `false` for opportunistic cache restore.
    ///
    /// Returns `Some(ResolvedSlot)` once the H2D lands, or `None` on cold miss,
    /// cancellation, slot-pressure timeout, deadline expiry, or tier error
    /// (recording the degrade reason in [`Self::stats`]).
    pub async fn resolve_slot(
        &self,
        rank: usize,
        req_id: &str,
        key: &[u8],
        wait_for_hit: bool,
        cancel: &dyn CancelProbe,
    ) -> Option<ResolvedSlot> {
        assert!(
            !key.is_empty(),
            "bounded-store resolve_slot requires a non-empty key"
        );
        self.stats.resolves.fetch_add(1, Ordering::Relaxed);
        let state = self.rank(rank);

        if cancel.is_cancelled() {
            self.stats.record_degrade(req_id, DegradeReason::Cancelled);
            return None;
        }

        let resolve_id = NEXT_BOUNDED_RESOLVE_ID.fetch_add(1, Ordering::Relaxed);
        let query_req_id = format!("bd-{resolve_id}:{req_id}");
        let deadline = Instant::now() + self.resolve_deadline;
        let wait_start = Instant::now();
        let mut polls = 0u32;
        let (hit, slot) = loop {
            polls += 1;
            if cancel.is_cancelled() {
                self.stats.record_degrade(req_id, DegradeReason::Cancelled);
                return None;
            }
            let outcome = self
                .guarded_query(
                    &state.tier,
                    &query_req_id,
                    key.to_vec(),
                    wait_for_hit,
                    deadline,
                )
                .await;
            match outcome {
                QueryOutcome::TimedOut => {
                    self.stats
                        .record_degrade(req_id, DegradeReason::DeadlineExceeded);
                    return None;
                }
                QueryOutcome::Failed(err) => {
                    log::warn!("bounded-store resolve {req_id}: tier query failed: {err:#}");
                    self.stats.record_degrade(req_id, DegradeReason::TierError);
                    return None;
                }
                QueryOutcome::Miss => {
                    if !wait_for_hit {
                        return None;
                    }
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        self.stats
                            .record_degrade(req_id, DegradeReason::DeadlineExceeded);
                        return None;
                    }
                    tokio::time::sleep(remaining.min(self.requery_interval)).await;
                }
                QueryOutcome::Loading => {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        self.stats
                            .record_degrade(req_id, DegradeReason::DeadlineExceeded);
                        return None;
                    }
                    tokio::time::sleep(remaining.min(self.requery_interval)).await;
                }
                QueryOutcome::Hit(guard) => {
                    debug_assert_eq!(guard.blocks(), 1);
                    if let Some(slot) = state.pool.try_acquire() {
                        break (guard.take(), slot);
                    }
                    // Arm waiter BEFORE re-checking and BEFORE dropping the host
                    // lease so a concurrent SlotGuard::drop cannot be missed.
                    let notified = state.pool.notified();
                    tokio::pin!(notified);
                    notified.as_mut().enable();
                    if let Some(slot) = state.pool.try_acquire() {
                        break (guard.take(), slot);
                    }
                    // Release host pins while waiting out staging-slot pressure.
                    drop(guard);
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        self.stats
                            .record_degrade(req_id, DegradeReason::PoolPressure);
                        return None;
                    }
                    let pause = remaining.min(self.requery_interval);
                    tokio::select! {
                        () = notified => {}
                        () = tokio::time::sleep(pause) => {}
                    }
                }
            }
        };

        if cancel.is_cancelled() {
            state.tier.release(hit);
            drop(slot);
            self.stats.record_degrade(req_id, DegradeReason::Cancelled);
            return None;
        }

        // Uncancellable DMA section: the tracked task owns `slot` until the
        // tier load settles so an abandoned wait can never recycle a slot that
        // is still being written by H2D.
        let wait_ms = wait_start.elapsed().as_millis();
        let slot_id = slot.slot_id();
        let load = state.tier.load(hit, vec![slot_id as i32]);
        let join = self.runtime.spawn(state.loads.track_future(async move {
            let result = load.await;
            (result, slot)
        }));
        let load_start = Instant::now();
        match tokio::time::timeout_at(deadline, join).await {
            Ok(Ok((Ok(()), slot))) => {
                let load_ms = load_start.elapsed().as_millis();
                if wait_ms + load_ms > 50 {
                    log::info!(
                        "bounded-store resolve timing: req={req_id} rank={rank} slot={slot_id} \
                         wait={wait_ms}ms polls={polls} load={load_ms}ms"
                    );
                }
                self.stats.resolve_hits.fetch_add(1, Ordering::Relaxed);
                self.stats
                    .resolve_loaded_blocks
                    .fetch_add(1, Ordering::Relaxed);
                Some(ResolvedSlot { rank, guard: slot })
            }
            Ok(Ok((Err(err), _slot))) => {
                log::warn!("bounded-store resolve {req_id}: tier load failed: {err:#}");
                self.stats.record_degrade(req_id, DegradeReason::TierError);
                None
            }
            Ok(Err(join_err)) => {
                log::warn!("bounded-store resolve {req_id}: load task failed: {join_err}");
                self.stats.record_degrade(req_id, DegradeReason::TierError);
                None
            }
            Err(_elapsed) => {
                self.stats.loads_abandoned.fetch_add(1, Ordering::Relaxed);
                self.stats
                    .record_degrade(req_id, DegradeReason::DeadlineExceeded);
                None
            }
        }
    }

    /// Write-pipeline visibility barrier for `rank`: on return, every save
    /// submitted before this call is query-visible (and MetaServer-registered
    /// when P2P is enabled).
    pub async fn flush_saves(&self, rank: usize) -> anyhow::Result<()> {
        self.rank(rank).tier.flush().await
    }

    /// Terminal teardown barrier: resolves once every restore H2D on `rank`
    /// (including deadline-abandoned ones) has settled. Call before freeing the
    /// registered GPU slab arenas.
    pub async fn flush_loads(&self, rank: usize) {
        let loads = &self.rank(rank).loads;
        loads.close();
        loads.wait().await;
    }

    fn rank(&self, rank: usize) -> &BoundedRankState {
        self.ranks.get(&rank).unwrap_or_else(|| {
            panic!("bounded-store: rank {rank} not registered (rank table is frozen at build)")
        })
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<BoundedStore>();
    assert_send_sync::<SlotPool>();
    assert_send_sync::<SlotGuard>();
    assert_send_sync::<ResolvedSlot>();
};

#[cfg(test)]
mod tests {
    use std::any::Any;
    use std::sync::atomic::AtomicBool;

    use pegaflow_core::QueryLeaseId;

    use super::*;
    use crate::NeverCancelled;
    use crate::tier::TierFuture;

    struct AtomicCancel(AtomicBool);

    impl CancelProbe for AtomicCancel {
        fn is_cancelled(&self) -> bool {
            self.0.load(Ordering::Acquire)
        }
    }

    struct MockTier {
        query_gate: Option<Arc<Notify>>,
        load_gate: Option<Arc<Notify>>,
        released: Arc<AtomicUsize>,
        queries: Arc<AtomicUsize>,
        loads: Arc<AtomicUsize>,
    }

    impl MockTier {
        fn immediate(released: Arc<AtomicUsize>) -> Self {
            Self {
                query_gate: None,
                load_gate: None,
                released,
                queries: Arc::new(AtomicUsize::new(0)),
                loads: Arc::new(AtomicUsize::new(0)),
            }
        }
    }

    impl HostTier for MockTier {
        fn query(
            &self,
            _req_id: &str,
            block_hashes: Vec<Vec<u8>>,
            _wait_full: bool,
        ) -> TierFuture<anyhow::Result<TierQuery>> {
            self.queries.fetch_add(1, Ordering::AcqRel);
            let gate = self.query_gate.clone();
            let blocks = block_hashes.len();
            Box::pin(async move {
                if let Some(gate) = gate {
                    gate.notified().await;
                }
                Ok(TierQuery::Hit(LeasedBlocks {
                    blocks,
                    lease: QueryLeaseId::fresh(),
                }))
            })
        }

        fn load(
            &self,
            _hit: LeasedBlocks,
            _dst_page_ids: Vec<i32>,
        ) -> TierFuture<anyhow::Result<()>> {
            self.loads.fetch_add(1, Ordering::AcqRel);
            let gate = self.load_gate.clone();
            Box::pin(async move {
                if let Some(gate) = gate {
                    gate.notified().await;
                }
                Ok(())
            })
        }

        fn release(&self, _hit: LeasedBlocks) {
            self.released.fetch_add(1, Ordering::AcqRel);
        }

        fn save(
            &self,
            _block_ids: Vec<i32>,
            _block_hashes: Vec<Vec<u8>>,
            _guards: Box<dyn Any + Send>,
        ) -> TierFuture<anyhow::Result<()>> {
            Box::pin(std::future::ready(Ok(())))
        }

        fn flush(&self) -> TierFuture<anyhow::Result<()>> {
            Box::pin(std::future::ready(Ok(())))
        }
    }

    fn mock_store(
        runtime: tokio::runtime::Handle,
        pool: Arc<SlotPool>,
        tier: Arc<dyn HostTier>,
        deadline: Duration,
    ) -> BoundedStore {
        let mut ranks = HashMap::new();
        ranks.insert(
            0,
            BoundedRankState {
                pool,
                tier,
                pinned: Arc::new(AtomicUsize::new(0)),
                loads: TaskTracker::new(),
            },
        );
        BoundedStore {
            runtime,
            requery_interval: Duration::from_millis(2),
            resolve_deadline: deadline,
            ranks,
            stats: Arc::new(KvStoreStats::default()),
        }
    }

    #[test]
    fn slot_pool_acquires_in_order_and_returns_on_drop() {
        let pool = SlotPool::new(2, 512);
        assert_eq!(pool.total_slots(), 2);
        assert_eq!(pool.available_slots(), 2);
        assert_eq!(pool.slot_bytes(), 512);

        let g0 = pool.try_acquire().expect("slot 0");
        let g1 = pool.try_acquire().expect("slot 1");
        assert_eq!(g0.slot_id(), 0);
        assert_eq!(g1.slot_id(), 1);
        assert!(pool.try_acquire().is_none());
        assert_eq!(pool.available_slots(), 0);

        drop(g0);
        assert_eq!(pool.available_slots(), 1);
        let g_reused = pool.try_acquire().expect("reused slot 0");
        assert_eq!(g_reused.slot_id(), 0);
    }

    #[test]
    fn query_timeout_releases_late_hits_lease() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let release_query = Arc::new(Notify::new());
        let released = Arc::new(AtomicUsize::new(0));
        let tier = Arc::new(MockTier {
            query_gate: Some(Arc::clone(&release_query)),
            load_gate: None,
            released: Arc::clone(&released),
            queries: Arc::new(AtomicUsize::new(0)),
            loads: Arc::new(AtomicUsize::new(0)),
        });
        let pool = Arc::new(SlotPool::new(2, 512));
        let store = mock_store(
            rt.handle().clone(),
            Arc::clone(&pool),
            tier,
            Duration::from_millis(30),
        );

        let resolved =
            rt.block_on(store.resolve_slot(0, "q-timeout", b"k1", true, &NeverCancelled));
        assert!(resolved.is_none());
        assert_eq!(store.stats().resolve_degraded.load(Ordering::Relaxed), 1);
        assert_eq!(released.load(Ordering::Acquire), 0);
        assert_eq!(pool.available_slots(), 2);

        release_query.notify_one();
        rt.block_on(async {
            tokio::time::timeout(Duration::from_secs(2), async {
                while released.load(Ordering::Acquire) == 0 {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
        })
        .expect("detached query task releases unconsumed lease");
        assert_eq!(released.load(Ordering::Acquire), 1);
    }

    #[test]
    fn load_timeout_keeps_slot_pinned_until_flush_loads_drains() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let release_load = Arc::new(Notify::new());
        let tier = Arc::new(MockTier {
            query_gate: None,
            load_gate: Some(Arc::clone(&release_load)),
            released: Arc::new(AtomicUsize::new(0)),
            queries: Arc::new(AtomicUsize::new(0)),
            loads: Arc::new(AtomicUsize::new(0)),
        });
        let pool = Arc::new(SlotPool::new(1, 512));
        let store = mock_store(
            rt.handle().clone(),
            Arc::clone(&pool),
            tier,
            Duration::from_millis(30),
        );

        let resolved =
            rt.block_on(store.resolve_slot(0, "l-timeout", b"k1", true, &NeverCancelled));
        assert!(resolved.is_none());
        assert_eq!(store.stats().loads_abandoned.load(Ordering::Relaxed), 1);
        // The detached H2D task must keep the slot pinned until it settles.
        assert_eq!(pool.available_slots(), 0);

        release_load.notify_one();
        rt.block_on(async {
            tokio::time::timeout(Duration::from_secs(2), store.flush_loads(0)).await
        })
        .expect("flush_loads drains detached H2D");
        assert_eq!(pool.available_slots(), 1);
    }

    #[test]
    fn slot_pressure_drops_lease_and_wakes_immediately_on_release() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let released = Arc::new(AtomicUsize::new(0));
        let tier = Arc::new(MockTier::immediate(Arc::clone(&released)));
        let pool = Arc::new(SlotPool::new(1, 512));
        let held = pool.try_acquire().expect("hold sole slot");
        let store = Arc::new(mock_store(
            rt.handle().clone(),
            Arc::clone(&pool),
            tier,
            Duration::from_secs(2),
        ));

        let store_bg = Arc::clone(&store);
        let handle = rt.spawn(async move {
            store_bg
                .resolve_slot(0, "pressure", b"k1", true, &NeverCancelled)
                .await
        });

        // Wait until the resolver observed slot pressure and dropped its lease.
        rt.block_on(async {
            tokio::time::timeout(Duration::from_secs(2), async {
                while released.load(Ordering::Acquire) == 0 {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
        })
        .expect("resolver drops host lease under slot pressure");

        drop(held);
        let resolved = rt
            .block_on(handle)
            .expect("resolve task")
            .expect("resolves once slot returns");
        assert_eq!(resolved.slot_id(), 0);
        assert_eq!(pool.available_slots(), 0);
        drop(resolved);
        assert_eq!(pool.available_slots(), 1);
    }

    #[test]
    fn cancelled_resolve_skips_io_and_returns_none() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let tier = Arc::new(MockTier::immediate(Arc::new(AtomicUsize::new(0))));
        let queries = Arc::clone(&tier.queries);
        let pool = Arc::new(SlotPool::new(1, 512));
        let store = mock_store(
            rt.handle().clone(),
            Arc::clone(&pool),
            tier,
            Duration::from_secs(1),
        );
        let cancel = AtomicCancel(AtomicBool::new(true));

        let resolved = rt.block_on(store.resolve_slot(0, "cancelled", b"k1", true, &cancel));
        assert!(resolved.is_none());
        assert_eq!(queries.load(Ordering::Acquire), 0);
        assert_eq!(pool.available_slots(), 1);
    }

    /// Two concurrent DP ranks issuing `resolve_slot` with the same external
    /// `req_id` (e.g. `"req-0:b512"`) must send distinct tier query IDs so a
    /// shared `PegaflowHost` prefetch tracker can never cross-wire their GDN
    /// slabs.
    #[test]
    fn distinct_resolves_never_collide_on_tier_query_id() {
        struct RecordIdsTier {
            ids: Arc<Mutex<Vec<String>>>,
        }
        impl HostTier for RecordIdsTier {
            fn query(
                &self,
                req_id: &str,
                _block_hashes: Vec<Vec<u8>>,
                _wait_full: bool,
            ) -> TierFuture<anyhow::Result<TierQuery>> {
                self.ids.lock().unwrap().push(req_id.to_owned());
                Box::pin(std::future::ready(Ok(TierQuery::Miss)))
            }
            fn load(
                &self,
                _hit: LeasedBlocks,
                _page_ids: Vec<i32>,
            ) -> TierFuture<anyhow::Result<()>> {
                Box::pin(std::future::ready(Ok(())))
            }
            fn release(&self, _hit: LeasedBlocks) {}
            fn save(
                &self,
                _page_ids: Vec<i32>,
                _block_hashes: Vec<Vec<u8>>,
                _guards: Box<dyn Any + Send>,
            ) -> TierFuture<anyhow::Result<()>> {
                Box::pin(std::future::ready(Ok(())))
            }
            fn flush(&self) -> TierFuture<anyhow::Result<()>> {
                Box::pin(std::future::ready(Ok(())))
            }
        }

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let ids = Arc::new(Mutex::new(Vec::new()));
        let tier = Arc::new(RecordIdsTier {
            ids: Arc::clone(&ids),
        });
        let pool = Arc::new(SlotPool::new(2, 512));
        let store = mock_store(rt.handle().clone(), pool, tier, Duration::from_millis(100));
        rt.block_on(async {
            let (r1, r2) = tokio::join!(
                store.resolve_slot(0, "req-0:b512", b"k1", false, &NeverCancelled),
                store.resolve_slot(0, "req-0:b512", b"k2", false, &NeverCancelled),
            );
            assert!(r1.is_none());
            assert!(r2.is_none());
        });
        let seen = ids.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_ne!(seen[0], seen[1]);
        assert!(seen[0].ends_with(":req-0:b512"));
        assert!(seen[1].ends_with(":req-0:b512"));
    }
}
