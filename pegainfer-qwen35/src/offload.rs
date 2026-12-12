//! External KV + GDN offload orchestration for Qwen3.5 over `pegainfer-kv-store`.
//!
//! Qwen3.5 is a hybrid attention model:
//! - Full-attention layers store page-first KV blocks in [`KvBuffer`], managed
//!   by [`KvStore`] over a rank's [`BlockPool`].
//! - Linear-attention (GDN) layers store one contiguous per-request recurrent +
//!   conv1d slab ([`RecurrentState`]), staged through a fixed-size GPU
//!   [`GdnStagingArena`] and managed by [`BoundedStore`] over a [`SlotPool`].
//!
//! Both stores share one process-wide [`PegaflowHost`] (pinned host RAM, SSD,
//! and optional RDMA P2P) and enforce a single atomic hybrid-restore invariant:
//! a request only restores from external offload when BOTH full-attention KV
//! and the matching GDN slab land at the same content-hashed boundary.

use std::future::Future;
use std::mem::size_of;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use anyhow::Result;
use cudarc::driver::CudaSlice;
use cudarc::driver::CudaStream;
use cudarc::driver::DevicePtr;
use cudarc::driver::DevicePtrMut;
use half::bf16;
use log::info;
use log::warn;
use pegainfer_core::tensor::DeviceContext;
use pegainfer_kv_cache::KvBuffer;
use pegainfer_kv_store::ArenaSpec;
use pegainfer_kv_store::BlockPool;
use pegainfer_kv_store::BoundedSaveHandle;
use pegainfer_kv_store::BoundedStore;
use pegainfer_kv_store::BoundedStoreBuilder;
use pegainfer_kv_store::CacheScope;
use pegainfer_kv_store::CancelProbe;
use pegainfer_kv_store::KvPrefix;
use pegainfer_kv_store::KvStore;
use pegainfer_kv_store::KvStoreBuilder;
use pegainfer_kv_store::OffloadRankSpec;
use pegainfer_kv_store::P2pConfig;
use pegainfer_kv_store::PegaflowHost;
use pegainfer_kv_store::RequestKv;
use pegainfer_kv_store::ResolvePolicy;
use pegainfer_kv_store::ResolvedSlot;
use pegainfer_kv_store::SaveClass;
use pegainfer_kv_store::SaveCursor;
use pegainfer_kv_store::SlotPool;

use crate::config::Config35;
use crate::config::LocalGeometry;
use crate::prefix_cache::PrefixBoundaryKey;
use crate::prefix_cache::SNAPSHOT_STRIDE_TOKENS;
use crate::prefix_cache::eligible_boundaries;
use crate::prefix_cache::history_stop;
use crate::recurrent_state::RecurrentState;
use crate::recurrent_state::RecurrentStateLayout;

/// Default fixed GPU staging slots per rank for [`BoundedStore`] GDN slab I/O.
///
/// Four slots cost 196.5 MiB on Qwen3.5-4B TP1 (49.125 MiB/slot) and 587.25 MiB
/// on Qwen3.5-27B TP1 (146.8125 MiB/slot) -- enough to pipeline concurrent D2H
/// saves and H2D restores without starving KV HBM capacity.
pub const DEFAULT_GDN_STAGING_SLOTS: usize = 4;

const KV_ARENA_NAME: &str = "qwen35.kv.page";
const GDN_ARENA_NAME: &str = "qwen35.gdn.slab";
const GDN_KEY_VERSION: &[u8] = b"q35gdn1";
/// Upper bound on teardown waits for in-flight offload tasks / DMA flushes so a
/// wedged storage tier never hangs process exit indefinitely.
pub(crate) const OFFLOAD_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);
/// Overall budget for probing candidate GDN boundaries after a KV hit, preventing
/// multi-boundary probes from multiplying worst-case resolve latency.
const OFFLOAD_BOUNDARY_PROBE_BUDGET: Duration = Duration::from_secs(15);

/// Drive `fut` on `runtime` up to `timeout` without panicking when dropped on a
/// `current_thread` tokio runtime (where `block_in_place` is forbidden).
/// Returns `true` if `fut` completed within `timeout`, `false` on timeout.
pub(crate) fn run_on_runtime_bounded(
    runtime: &tokio::runtime::Handle,
    timeout: Duration,
    fut: impl Future<Output = ()> + Send + 'static,
) -> bool {
    let timed = async move { tokio::time::timeout(timeout, fut).await.is_ok() };
    match tokio::runtime::Handle::try_current() {
        Ok(current) if current.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(|| runtime.block_on(timed))
        }
        Ok(_) => {
            let rt = runtime.clone();
            std::thread::spawn(move || rt.block_on(timed))
                .join()
                .unwrap_or(false)
        }
        Err(_) => runtime.block_on(timed),
    }
}

/// Peer-to-peer RDMA transfer configuration for Qwen3.5 offload / P-D serving.
#[derive(Clone, Debug)]
pub struct Qwen35P2pOptions {
    pub metaserver_addr: String,
    pub advertise_addr: String,
    pub rdma_nics: Vec<String>,
}

/// Process-wide offload options shared by every local Qwen3.5 DP replica.
#[derive(Clone, Debug)]
pub struct Qwen35OffloadOptions {
    pub pinned_pool_bytes: usize,
    pub use_hugepages: bool,
    pub p2p: Option<Qwen35P2pOptions>,
    pub staging_slots: usize,
}

impl Qwen35OffloadOptions {
    #[must_use]
    pub fn enabled(pinned_pool_bytes: usize) -> Self {
        Self {
            pinned_pool_bytes,
            use_hugepages: false,
            p2p: None,
            staging_slots: DEFAULT_GDN_STAGING_SLOTS,
        }
    }

    #[must_use]
    pub fn with_hugepages(mut self, use_hugepages: bool) -> Self {
        self.use_hugepages = use_hugepages;
        self
    }

    #[must_use]
    pub fn with_p2p(mut self, p2p: Qwen35P2pOptions) -> Self {
        self.p2p = Some(p2p);
        self
    }

    #[must_use]
    pub fn with_staging_slots(mut self, staging_slots: usize) -> Self {
        self.staging_slots = staging_slots;
        self
    }

    pub(crate) fn validate(&self) -> Result<()> {
        anyhow::ensure!(
            self.pinned_pool_bytes > 0,
            "Qwen3.5 KV offload requires a positive host pool size (--kv-offload-host-gib > 0)"
        );
        anyhow::ensure!(
            self.staging_slots > 0,
            "Qwen3.5 KV offload requires at least one GDN staging slot"
        );
        Ok(())
    }
}

/// Cancellation probe driven by an atomic flag mirrored from `RequestLedger::is_aborted`.
pub(crate) struct AtomicCancelProbe(Arc<AtomicBool>);

impl AtomicCancelProbe {
    pub(crate) fn new() -> (Self, Arc<AtomicBool>) {
        let flag = Arc::new(AtomicBool::new(false));
        (Self(Arc::clone(&flag)), flag)
    }
}

impl CancelProbe for AtomicCancelProbe {
    fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

/// Preallocated, pointer-stable GPU staging slab backing [`BoundedStore`] I/O
/// for one rank's GDN recurrent + conv1d states.
pub(crate) struct GdnStagingArena {
    data: CudaSlice<u8>,
    layout: RecurrentStateLayout,
    num_slots: usize,
}

impl GdnStagingArena {
    pub(crate) fn new(
        ctx: &DeviceContext,
        config: &Config35,
        geometry: LocalGeometry,
        num_slots: usize,
    ) -> Result<Self> {
        anyhow::ensure!(num_slots > 0, "GdnStagingArena requires at least one slot");
        let layout = RecurrentStateLayout::new(config, geometry);
        let total_bytes = num_slots
            .checked_mul(layout.total_bytes)
            .ok_or_else(|| anyhow::anyhow!("GdnStagingArena byte size overflow"))?;
        let data = ctx
            .stream
            .alloc_zeros::<u8>(total_bytes)
            .map_err(|err| anyhow::anyhow!("alloc Qwen3.5 GDN staging arena failed: {err}"))?;
        Ok(Self {
            data,
            layout,
            num_slots,
        })
    }

    pub(crate) fn layout(&self) -> RecurrentStateLayout {
        self.layout
    }

    pub(crate) fn num_slots(&self) -> usize {
        self.num_slots
    }

    pub(crate) fn slot_bytes(&self) -> usize {
        self.layout.total_bytes
    }

    pub(crate) fn arena_spec(&self, stream: &CudaStream) -> ArenaSpec {
        let base_device_ptr = {
            let (ptr, _guard) = self.data.device_ptr(stream);
            ptr
        };
        let slot_bytes = self.layout.total_bytes;
        ArenaSpec {
            name: GDN_ARENA_NAME.to_owned(),
            base_device_ptr,
            size_bytes: self.num_slots * slot_bytes,
            num_blocks: self.num_slots,
            segment_bytes: slot_bytes,
            segments: 1,
            kv_stride_bytes: 0,
            block_stride_bytes: slot_bytes,
        }
    }

    /// Stream-ordered single-transfer D2D copy from an active `RecurrentState`
    /// into staging `slot_id`. Caller must own `slot_id` exclusively via
    /// [`pegainfer_kv_store::SlotGuard`] and synchronize `ctx.stream` before
    /// submitting the slot to [`BoundedStore::save_slot`].
    pub(crate) fn copy_from_state(
        &self,
        ctx: &DeviceContext,
        slot_id: usize,
        src: &RecurrentState,
    ) -> Result<()> {
        anyhow::ensure!(
            slot_id < self.num_slots,
            "GDN staging slot {slot_id} out of range (num_slots={})",
            self.num_slots
        );
        anyhow::ensure!(
            src.layout() == self.layout,
            "GDN staging copy_from_state layout mismatch: arena={:?}, src={:?}",
            self.layout,
            src.layout()
        );
        let (arena_base, _arena_guard) = self.data.device_ptr(&ctx.stream);
        let (src_ptr, _src_guard) = src.as_bytes().device_ptr(&ctx.stream);
        let dst_ptr = arena_base + (slot_id * self.layout.total_bytes) as u64;
        // SAFETY: `slot_id < self.num_slots` keeps `[dst_ptr, dst_ptr + total_bytes)`
        // within `self.data`, `src.layout() == self.layout` guarantees exact byte
        // extent, and exclusive `SlotGuard` ownership prevents concurrent writers.
        unsafe {
            cudarc::driver::result::memcpy_dtod_async(
                dst_ptr,
                src_ptr,
                self.layout.total_bytes,
                ctx.stream.cu_stream(),
            )
        }
        .map_err(|err| anyhow::anyhow!("GDN staging D2D save copy failed: {err}"))?;
        Ok(())
    }

    /// Stream-ordered single-transfer D2D copy from staging `slot_id` into an
    /// active `RecurrentState`. Caller must own `slot_id` exclusively via
    /// [`ResolvedSlot`] and synchronize `ctx.stream` before dropping the slot.
    pub(crate) fn copy_to_state(
        &self,
        ctx: &DeviceContext,
        slot_id: usize,
        dst: &mut RecurrentState,
    ) -> Result<()> {
        anyhow::ensure!(
            slot_id < self.num_slots,
            "GDN staging slot {slot_id} out of range (num_slots={})",
            self.num_slots
        );
        anyhow::ensure!(
            dst.layout() == self.layout,
            "GDN staging copy_to_state layout mismatch: arena={:?}, dst={:?}",
            self.layout,
            dst.layout()
        );
        let (arena_base, _arena_guard) = self.data.device_ptr(&ctx.stream);
        let (dst_ptr, _dst_guard) = dst.as_bytes_mut().device_ptr_mut(&ctx.stream);
        let src_ptr = arena_base + (slot_id * self.layout.total_bytes) as u64;
        // SAFETY: `slot_id < self.num_slots` keeps `[src_ptr, src_ptr + total_bytes)`
        // within `self.data`, `dst.layout() == self.layout` guarantees exact byte
        // extent, and exclusive `ResolvedSlot` ownership prevents concurrent H2D overwrites.
        unsafe {
            cudarc::driver::result::memcpy_dtod_async(
                dst_ptr,
                src_ptr,
                self.layout.total_bytes,
                ctx.stream.cu_stream(),
            )
        }
        .map_err(|err| anyhow::anyhow!("GDN staging D2D restore copy failed: {err}"))?;
        Ok(())
    }
}

/// Build the single page-first [`ArenaSpec`] describing `kv_buffer`.
///
/// `BlockPool` reserves block `0` as the CUDA Graph padding page and hands out
/// usable ids in `1..kv_buffer.num_blocks()`, so the arena spans all
/// `kv_buffer.num_blocks()` pages.
pub(crate) fn kv_buffer_arena_spec(kv_buffer: &KvBuffer, stream: &CudaStream) -> ArenaSpec {
    let page_bytes = kv_buffer.layout().page_stride * size_of::<bf16>();
    let num_blocks = kv_buffer.num_blocks();
    ArenaSpec {
        name: KV_ARENA_NAME.to_owned(),
        base_device_ptr: kv_buffer.device_ptr(stream),
        size_bytes: num_blocks * page_bytes,
        num_blocks,
        segment_bytes: page_bytes,
        segments: 1,
        kv_stride_bytes: 0,
        block_stride_bytes: page_bytes,
    }
}

/// Content-addressing namespace for Qwen3.5 full-attention KV pages.
///
/// Encodes every layout-defining dimension (never pool capacity) so two
/// instances share KV blocks iff their per-page byte layouts are identical.
pub(crate) fn kv_namespace(config: &Config35, geometry: LocalGeometry, page_size: usize) -> String {
    format!(
        "pegainfer-qwen35-kv-l{}-h{}-d{}-p{page_size}-tp{}-r{}",
        config.num_full_attention_layers(),
        geometry.local_num_key_value_heads(),
        config.head_dim,
        geometry.world_size(),
        geometry.rank(),
    )
}

/// Content-addressing namespace for Qwen3.5 GDN recurrent + conv1d slabs.
///
/// Encodes every slab layout dimension and total byte stride so two instances
/// share bounded slabs iff their byte layouts are identical.
pub(crate) fn gdn_namespace(
    config: &Config35,
    geometry: LocalGeometry,
    layout: RecurrentStateLayout,
) -> String {
    format!(
        "pegainfer-qwen35-gdn-l{}-vh{}-kd{}-vd{}-ck{}-qkv{}-b{}-tp{}-r{}",
        layout.num_linear_layers,
        geometry.local_linear_num_value_heads(),
        config.linear_key_head_dim,
        config.linear_value_head_dim,
        config.linear_conv_kernel_dim,
        geometry.local_linear_qkv_dim(),
        layout.total_bytes,
        geometry.world_size(),
        geometry.rank(),
    )
}

/// Canonical content-addressed key for one GDN recurrent + conv1d checkpoint.
///
/// Combines the full-attention lineage `sequence_hash` at `boundary_tokens`
/// with the token position and optional LoRA adapter name so checkpoints can
/// never collide across prefix lengths or adapters.
pub(crate) fn gdn_checkpoint_key(key: PrefixBoundaryKey, lora_name: Option<&str>) -> Vec<u8> {
    let lora_len = lora_name.map_or(0, str::len);
    let mut out = Vec::with_capacity(GDN_KEY_VERSION.len() + 16 + 8 + 1 + lora_len);
    out.extend_from_slice(GDN_KEY_VERSION);
    out.extend_from_slice(&key.sequence_hash);
    out.extend_from_slice(&(key.boundary_tokens as u64).to_le_bytes());
    match lora_name {
        Some(lora) => {
            out.push(1);
            out.extend_from_slice(lora.as_bytes());
        }
        None => out.push(0),
    }
    out
}

/// Per-rank input gathered before freezing the shared [`KvStore`] and
/// [`BoundedStore`] across all local DP replicas.
pub(crate) struct OffloadRankInit {
    pub(crate) rank: usize,
    pub(crate) device_ordinal: usize,
    pub(crate) pool: Arc<BlockPool>,
    pub(crate) kv_arena: ArenaSpec,
    pub(crate) gdn_arena: GdnStagingArena,
    pub(crate) gdn_arena_spec: ArenaSpec,
    pub(crate) kv_namespace: String,
    pub(crate) gdn_namespace: String,
}

/// Atomically resolved external hybrid state landed on the target rank's GPU:
/// - `kv_prefix` pins the restored full-attention KV pages in `BlockPool` until
///   admission attaches them to `RequestKv`.
/// - `gdn_slot` pins the restored GDN slab in `GdnStagingArena` until admission
///   copies it into the request's active `RecurrentState`.
pub(crate) struct RestoredOffloadState {
    pub(crate) kv_prefix: KvPrefix,
    pub(crate) gdn_slot: ResolvedSlot,
    pub(crate) boundary_tokens: usize,
}

/// Per-rank handle to the process-wide Qwen3.5 offload stores.
///
/// Field drop order matters: `kv_store` / `bounded_store` must drain before
/// `gdn_arena` (and the model's `KvBuffer`) free their GPU memory. Call
/// [`Self::shutdown_blocking`] from backend `Drop` before releasing arenas.
pub(crate) struct RankOffload {
    rank: usize,
    kv_store: Arc<KvStore>,
    bounded_store: Arc<BoundedStore>,
    pool: Arc<BlockPool>,
    slot_pool: Arc<SlotPool>,
    gdn_arena: GdnStagingArena,
    runtime: tokio::runtime::Handle,
    _host: Arc<PegaflowHost>,
}

impl RankOffload {
    pub(crate) fn rank(&self) -> usize {
        self.rank
    }

    pub(crate) fn runtime(&self) -> &tokio::runtime::Handle {
        &self.runtime
    }

    pub(crate) fn kv_store(&self) -> &Arc<KvStore> {
        &self.kv_store
    }

    pub(crate) fn bounded_store(&self) -> &Arc<BoundedStore> {
        &self.bounded_store
    }

    pub(crate) fn pool(&self) -> &Arc<BlockPool> {
        &self.pool
    }

    /// Seal newly completed KV pages and stage+save the GDN recurrent slab at
    /// `boundary_key` into the shared host/P2P tier.
    ///
    /// Synchronizes `ctx.stream` after staging the GDN D2D copy so both
    /// `KvBuffer` pages and `GdnStagingArena` hold finished bytes before
    /// pegaflow's async DMA stream reads them.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn save_boundary(
        &self,
        ctx: &DeviceContext,
        kv: &RequestKv,
        save_cursor: &mut SaveCursor,
        rec: &RecurrentState,
        boundary_key: PrefixBoundaryKey,
        lora_name: Option<&str>,
        class: SaveClass,
    ) -> Result<Option<BoundedSaveHandle>> {
        let slot = self.slot_pool.try_acquire();
        if let Some(ref guard) = slot {
            self.gdn_arena.copy_from_state(ctx, guard.slot_id(), rec)?;
        }
        // Single stream fence orders both freshly written KV pages and the
        // staged GDN slab before pegaflow's DMA stream begins D2H reads.
        ctx.stream
            .synchronize()
            .map_err(|err| anyhow::anyhow!("sync Qwen3.5 offload save stream failed: {err}"))?;

        self.kv_store.seal(self.rank, kv, save_cursor, class);
        let handle = slot.map(|guard| {
            let key = gdn_checkpoint_key(boundary_key, lora_name);
            self.bounded_store.save_slot(self.rank, key, guard, class)
        });
        Ok(handle)
    }

    /// Synchronize `ctx.stream`, seal any remaining completed KV blocks, and
    /// retire `kv` through `KvStore`.
    pub(crate) fn retire_kv(
        &self,
        ctx: &DeviceContext,
        kv: RequestKv,
        save_cursor: SaveCursor,
        class: SaveClass,
    ) {
        if let Err(err) = ctx.stream.synchronize() {
            warn!(
                "sync Qwen3.5 stream before KV offload retire failed: {err}; skipping final seal"
            );
            drop(kv);
            return;
        }
        self.kv_store.retire(self.rank, kv, save_cursor, class);
    }

    /// Copy a resolved GDN staging slot into `dst`, synchronize the compute
    /// stream so `dst` owns the bytes before `resolved` returns the staging
    /// slot to `SlotPool`, and advance `dst.seq_len`.
    pub(crate) fn restore_gdn_into(
        &self,
        ctx: &DeviceContext,
        resolved: ResolvedSlot,
        dst: &mut RecurrentState,
        boundary_tokens: usize,
    ) -> Result<()> {
        debug_assert_eq!(resolved.rank(), self.rank);
        self.gdn_arena.copy_to_state(ctx, resolved.slot_id(), dst)?;
        ctx.stream
            .synchronize()
            .map_err(|err| anyhow::anyhow!("sync Qwen3.5 offload GDN restore failed: {err}"))?;
        dst.seq_len = boundary_tokens;
        drop(resolved);
        Ok(())
    }

    /// Drain every in-flight H2D restore and flush pending D2H saves on this
    /// rank before GPU arenas are freed, bounded by [`OFFLOAD_SHUTDOWN_TIMEOUT`].
    pub(crate) fn shutdown_blocking(&self) {
        let rank = self.rank;
        let kv_store = Arc::clone(&self.kv_store);
        let bounded_store = Arc::clone(&self.bounded_store);
        let completed =
            run_on_runtime_bounded(&self.runtime, OFFLOAD_SHUTDOWN_TIMEOUT, async move {
                tokio::join!(
                    kv_store.flush_loads(rank),
                    bounded_store.flush_loads(rank),
                    async {
                        if let Err(err) = kv_store.flush_saves(rank).await {
                            warn!(
                                "Qwen3.5 KV offload shutdown flush failed on rank {rank}: {err:#}"
                            );
                        }
                    },
                    async {
                        if let Err(err) = bounded_store.flush_saves(rank).await {
                            warn!(
                                "Qwen3.5 GDN offload shutdown flush failed on rank {rank}: {err:#}"
                            );
                        }
                    },
                );
            });
        if !completed {
            warn!(
                "Qwen3.5 offload shutdown timed out after {:?} on rank {rank}",
                OFFLOAD_SHUTDOWN_TIMEOUT
            );
        }
    }
}

/// Off-scheduler-thread best-effort prefix lookup across `KvStore` + `BoundedStore`.
///
/// Queries the longest KV prefix up to `max_boundary`, then probes `BoundedStore`
/// longest-first over eligible `SNAPSHOT_STRIDE_TOKENS` boundaries strictly above
/// `min_exclusive_tokens`. Enforces the atomic hybrid invariant: if no matching
/// GDN slab lands, the KV hold is dropped and `None` is returned.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn resolve_prefix_checkpoint(
    rank: usize,
    req_id: &str,
    kv_store: &KvStore,
    bounded_store: &BoundedStore,
    pool: &BlockPool,
    prompt_tokens: &[u32],
    history_tokens: Option<usize>,
    lora_name: Option<&str>,
    min_exclusive_tokens: usize,
    cancel: &dyn CancelProbe,
) -> Option<RestoredOffloadState> {
    if cancel.is_cancelled() || prompt_tokens.len() <= SNAPSHOT_STRIDE_TOKENS {
        return None;
    }
    let max_boundary = history_stop(prompt_tokens.len(), history_tokens, SNAPSHOT_STRIDE_TOKENS)
        .min((prompt_tokens.len() - 1) / SNAPSHOT_STRIDE_TOKENS * SNAPSHOT_STRIDE_TOKENS);
    if max_boundary <= min_exclusive_tokens {
        return None;
    }

    // Cap the KV query at `max_boundary + 1` so `resolve_prefix` (which holds
    // at most `prompt_len - 1` cacheable tokens) never pins blocks past the
    // deepest eligible hybrid snapshot boundary.
    let scope = match lora_name {
        Some(lora) => CacheScope::default().lora(lora),
        None => CacheScope::default(),
    };
    let kv_prefix = kv_store
        .resolve_prefix(
            rank,
            req_id,
            &prompt_tokens[..=max_boundary],
            scope,
            ResolvePolicy::default(),
            cancel,
        )
        .await;
    let kv_hit_tokens = kv_prefix.hit_tokens().min(max_boundary);
    if kv_hit_tokens < SNAPSHOT_STRIDE_TOKENS || kv_hit_tokens <= min_exclusive_tokens {
        drop(kv_prefix);
        return None;
    }

    let probe = pool.probe_prefix(prompt_tokens[..=kv_hit_tokens].to_vec(), lora_name);
    let probe_deadline = Instant::now() + OFFLOAD_BOUNDARY_PROBE_BUDGET;
    for boundary in eligible_boundaries(kv_hit_tokens, SNAPSHOT_STRIDE_TOKENS) {
        if boundary <= min_exclusive_tokens
            || cancel.is_cancelled()
            || Instant::now() >= probe_deadline
        {
            break;
        }
        let Some(sequence_hash) = probe.boundary_hash(boundary) else {
            continue;
        };
        let key = gdn_checkpoint_key(
            PrefixBoundaryKey {
                sequence_hash,
                boundary_tokens: boundary,
            },
            lora_name,
        );
        // Distinct per-boundary sub-id prevents colliding with pegaflow's
        // per-request prefetch state across boundary probes.
        let sub_req_id = format!("{req_id}:b{boundary}");
        if let Some(gdn_slot) = bounded_store
            .resolve_slot(rank, &sub_req_id, &key, false, cancel)
            .await
        {
            // Keep the KV pin's held block count strictly equal to `boundary`
            // so admission credit matches pinned blocks 1:1 (no over-pinning
            // when KV hit deeper than the deepest resident GDN snapshot).
            // Re-pin the shorter prefix *before* dropping `kv_prefix` so all
            // `0..boundary` blocks stay GPU-resident (zero tier I/O, zero
            // eviction window).
            let exact_kv_prefix = if kv_prefix.hit_tokens() == boundary {
                kv_prefix
            } else {
                let trim_req_id = format!("{req_id}:trim{boundary}");
                let trimmed = kv_store
                    .resolve_prefix(
                        rank,
                        &trim_req_id,
                        &prompt_tokens[..=boundary],
                        scope,
                        ResolvePolicy::default(),
                        cancel,
                    )
                    .await;
                drop(probe);
                drop(kv_prefix);
                if trimmed.hit_tokens() != boundary {
                    drop(trimmed);
                    drop(gdn_slot);
                    return None;
                }
                trimmed
            };
            return Some(RestoredOffloadState {
                kv_prefix: exact_kv_prefix,
                gdn_slot,
                boundary_tokens: boundary,
            });
        }
    }

    drop(probe);
    drop(kv_prefix);
    None
}

/// Build the shared [`PegaflowHost`], [`KvStore`], and [`BoundedStore`] across
/// all local DP ranks.
pub(crate) fn build_offload_stores(
    opts: &Qwen35OffloadOptions,
    ranks: Vec<OffloadRankInit>,
    runtime: &tokio::runtime::Handle,
) -> Result<Vec<RankOffload>> {
    opts.validate()?;
    let mut host_builder = PegaflowHost::builder(opts.pinned_pool_bytes)
        .use_hugepages(opts.use_hugepages)
        .runtime_threads(2);
    if let Some(p2p) = &opts.p2p {
        host_builder = host_builder.p2p(P2pConfig {
            metaserver_addr: p2p.metaserver_addr.clone(),
            advertise_addr: p2p.advertise_addr.clone(),
            rdma_nics: p2p.rdma_nics.clone(),
        });
    }
    let host = host_builder
        .build()
        .map_err(|err| anyhow::anyhow!("Qwen3.5 KV offload host: {err}"))?;
    build_offload_stores_with_host(
        &host,
        opts.pinned_pool_bytes,
        opts.use_hugepages,
        ranks,
        runtime,
    )
}

fn build_offload_stores_with_host(
    host: &Arc<PegaflowHost>,
    pinned_pool_bytes: usize,
    use_hugepages: bool,
    ranks: Vec<OffloadRankInit>,
    runtime: &tokio::runtime::Handle,
) -> Result<Vec<RankOffload>> {
    anyhow::ensure!(
        !ranks.is_empty(),
        "Qwen3.5 offload requires at least one rank"
    );
    let mut kv_builder = KvStoreBuilder::new(runtime.clone());
    let mut bounded_builder = BoundedStoreBuilder::new(runtime.clone());
    let mut per_rank = Vec::with_capacity(ranks.len());

    let kv_ns_log = ranks[0].kv_namespace.clone();
    let gdn_ns_log = ranks[0].gdn_namespace.clone();
    let staging_slots_log = ranks[0].gdn_arena.num_slots();
    let slab_mib_log = ranks[0].gdn_arena.slot_bytes() as f64 / (1024.0 * 1024.0);

    for init in ranks {
        let slot_pool = Arc::new(SlotPool::new(
            init.gdn_arena.num_slots(),
            init.gdn_arena.slot_bytes(),
        ));
        kv_builder = kv_builder
            .rank_with_offload(
                init.rank,
                Arc::clone(&init.pool),
                host,
                OffloadRankSpec {
                    instance_id: format!("qwen35-kv-rank{}", init.rank),
                    namespace: init.kv_namespace,
                    device_id: init.device_ordinal as i32,
                    arenas: vec![init.kv_arena],
                    page_first: false,
                    mirrors: Vec::new(),
                },
            )
            .map_err(|err| {
                anyhow::anyhow!(
                    "Qwen3.5 KV offload rank {} registration: {err:#}",
                    init.rank
                )
            })?;
        bounded_builder = bounded_builder
            .rank_with_offload(
                init.rank,
                Arc::clone(&slot_pool),
                host,
                OffloadRankSpec {
                    instance_id: format!("qwen35-gdn-rank{}", init.rank),
                    namespace: init.gdn_namespace,
                    device_id: init.device_ordinal as i32,
                    arenas: vec![init.gdn_arena_spec],
                    page_first: false,
                    mirrors: Vec::new(),
                },
            )
            .map_err(|err| {
                anyhow::anyhow!(
                    "Qwen3.5 GDN offload rank {} registration: {err:#}",
                    init.rank
                )
            })?;
        per_rank.push((init.rank, init.pool, slot_pool, init.gdn_arena));
    }

    let kv_store = Arc::new(kv_builder.build());
    let bounded_store = Arc::new(bounded_builder.build());
    info!(
        "Qwen3.5 hybrid KV+GDN offload up: {:.2} GiB pinned host pool (hugepages: {}), \
         {} rank(s), {} GDN staging slot(s)/rank ({:.3} MiB/slot), kv_ns={}, gdn_ns={}",
        pinned_pool_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        use_hugepages,
        per_rank.len(),
        staging_slots_log,
        slab_mib_log,
        kv_ns_log,
        gdn_ns_log,
    );

    Ok(per_rank
        .into_iter()
        .map(|(rank, pool, slot_pool, gdn_arena)| RankOffload {
            rank,
            kv_store: Arc::clone(&kv_store),
            bounded_store: Arc::clone(&bounded_store),
            pool,
            slot_pool,
            gdn_arena,
            runtime: runtime.clone(),
            _host: Arc::clone(host),
        })
        .collect())
}

/// Ambient tokio runtime handle when launched inside the async server, or a
/// dedicated process-wide multi-thread runtime for synchronous callers/tests.
pub(crate) fn store_runtime_handle() -> tokio::runtime::Handle {
    static FALLBACK: std::sync::OnceLock<tokio::runtime::Runtime> = std::sync::OnceLock::new();
    if let Ok(handle) = tokio::runtime::Handle::try_current()
        && handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread
    {
        return handle;
    }
    FALLBACK
        .get_or_init(|| {
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .thread_name("qwen35-offload")
                .enable_all()
                .build()
                .expect("build Qwen3.5 offload tokio runtime")
        })
        .handle()
        .clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::LayerType;
    use crate::config::TensorParallelConfig;

    fn qwen35_4b_config() -> Config35 {
        let mut layer_types = Vec::with_capacity(32);
        for i in 0..32 {
            layer_types.push(if (i + 1) % 4 == 0 {
                LayerType::FullAttention
            } else {
                LayerType::LinearAttention
            });
        }
        Config35 {
            vocab_size: 248_320,
            hidden_size: 2560,
            intermediate_size: 9216,
            num_hidden_layers: 32,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            head_dim: 256,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000_000.0,
            rotary_dim: 64,
            max_position_embeddings: 262_144,
            tie_word_embeddings: true,
            eos_token_ids: vec![248_044],
            linear_num_key_heads: 16,
            linear_num_value_heads: 32,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            layer_types,
            selection_vocab: 248_320,
            decodable_vocab: 248_320,
        }
    }

    #[test]
    fn gdn_checkpoint_key_distinguishes_hash_boundary_and_lora() {
        let h1 = [0x11; 16];
        let h2 = [0x22; 16];
        let k_base = gdn_checkpoint_key(
            PrefixBoundaryKey {
                sequence_hash: h1,
                boundary_tokens: 256,
            },
            None,
        );
        let k_diff_hash = gdn_checkpoint_key(
            PrefixBoundaryKey {
                sequence_hash: h2,
                boundary_tokens: 256,
            },
            None,
        );
        let k_diff_boundary = gdn_checkpoint_key(
            PrefixBoundaryKey {
                sequence_hash: h1,
                boundary_tokens: 512,
            },
            None,
        );
        let k_lora = gdn_checkpoint_key(
            PrefixBoundaryKey {
                sequence_hash: h1,
                boundary_tokens: 256,
            },
            Some("adapter-a"),
        );
        let k_empty_lora = gdn_checkpoint_key(
            PrefixBoundaryKey {
                sequence_hash: h1,
                boundary_tokens: 256,
            },
            Some(""),
        );

        assert_ne!(k_base, k_diff_hash);
        assert_ne!(k_base, k_diff_boundary);
        assert_ne!(k_base, k_lora);
        assert_ne!(k_base, k_empty_lora);
        assert_ne!(k_lora, k_empty_lora);
    }

    #[test]
    fn namespaces_encode_layout_and_tp_shard_only() {
        let cfg = qwen35_4b_config();
        let g_tp1 = LocalGeometry::try_new(&cfg, TensorParallelConfig::default()).unwrap();
        let g_tp2_r0 =
            LocalGeometry::try_new(&cfg, TensorParallelConfig::try_from((0, 2)).unwrap()).unwrap();
        let g_tp2_r1 =
            LocalGeometry::try_new(&cfg, TensorParallelConfig::try_from((1, 2)).unwrap()).unwrap();

        assert_ne!(kv_namespace(&cfg, g_tp1, 16), kv_namespace(&cfg, g_tp1, 32));
        assert_ne!(
            kv_namespace(&cfg, g_tp1, 16),
            kv_namespace(&cfg, g_tp2_r0, 16)
        );
        assert_ne!(
            kv_namespace(&cfg, g_tp2_r0, 16),
            kv_namespace(&cfg, g_tp2_r1, 16)
        );

        let l_tp1 = RecurrentStateLayout::new(&cfg, g_tp1);
        let l_tp2_r0 = RecurrentStateLayout::new(&cfg, g_tp2_r0);
        let l_tp2_r1 = RecurrentStateLayout::new(&cfg, g_tp2_r1);
        assert_ne!(
            gdn_namespace(&cfg, g_tp1, l_tp1),
            gdn_namespace(&cfg, g_tp2_r0, l_tp2_r0)
        );
        assert_ne!(
            gdn_namespace(&cfg, g_tp2_r0, l_tp2_r0),
            gdn_namespace(&cfg, g_tp2_r1, l_tp2_r1)
        );
    }

    #[test]
    fn offload_options_validate_positive_budgets() {
        assert!(Qwen35OffloadOptions::enabled(0).validate().is_err());
        assert!(
            Qwen35OffloadOptions::enabled(1 << 20)
                .with_staging_slots(0)
                .validate()
                .is_err()
        );
        assert!(Qwen35OffloadOptions::enabled(1 << 20).validate().is_ok());
    }
}
