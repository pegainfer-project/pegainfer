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

use std::collections::HashMap;
use std::fmt::Write;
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
use pegainfer_core::kv_buffer::KvBuffer;
use pegainfer_core::tensor::DeviceContext;
use pegainfer_core::weight_loader::find_tensor;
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
use safetensors::SafeTensors;
use sha2::Digest;
use sha2::Sha256;

use crate::config::Config35;
use crate::config::LayerType;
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
const CHECKPOINT_FINGERPRINT_VERSION: &[u8] = b"pegainfer-qwen35-ckpt-v2\0";
const CHECKPOINT_HASH_MAX_THREADS: usize = 16;
/// Upper bound on teardown waits for in-flight offload tasks / DMA flushes so a
/// wedged storage tier never hangs process exit indefinitely.
pub(crate) const OFFLOAD_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);
/// Overall budget for probing candidate GDN boundaries after a KV hit, preventing
/// multi-boundary probes from multiplying worst-case resolve latency.
const OFFLOAD_BOUNDARY_PROBE_BUDGET: Duration = Duration::from_secs(15);

/// Drive `fut` on `runtime` up to `timeout` without panicking when dropped on a
/// `current_thread` tokio runtime (where `block_in_place` is forbidden).
/// Returns `Some(output)` if `fut` completed within `timeout`, `None` on timeout.
pub(crate) fn run_on_runtime_bounded<T: Send + 'static>(
    runtime: &tokio::runtime::Handle,
    timeout: Duration,
    fut: impl Future<Output = T> + Send + 'static,
) -> Option<T> {
    let timed = async move { tokio::time::timeout(timeout, fut).await.ok() };
    match tokio::runtime::Handle::try_current() {
        Ok(current) if current.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(|| runtime.block_on(timed))
        }
        Ok(_) => {
            let rt = runtime.clone();
            std::thread::spawn(move || rt.block_on(timed))
                .join()
                .ok()
                .flatten()
        }
        Err(_) => runtime.block_on(timed),
    }
}

/// What backend teardown may do with registered GPU offload arenas once the
/// bounded resolver and DMA drains have reported.
///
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

/// Compute a deterministic, path- and shard-layout-independent 16-hex-char
/// checkpoint identity from canonical model config and EVERY byte of every
/// text-model weight tensor (`model.language_model.*` and `lm_head.weight`).
///
/// Folded into both KV and GDN offload namespaces so distinct checkpoints that
/// share identical geometry (for example Qwen3.5-27B vs Qwen3.8-27B, or a
/// fine-tune modifying only `v_proj.weight` or `conv1d.weight`) never collide
/// in a shared host pool or P2P mesh.
pub(crate) fn checkpoint_fingerprint(
    config: &Config35,
    shards: &[SafeTensors<'_>],
    weight_map: &HashMap<String, usize>,
) -> Result<String> {
    let mut names: Vec<&str> = shards
        .iter()
        .flat_map(|shard| shard.names().into_iter())
        .filter(|&name| {
            name.starts_with("model.language_model.")
                || (!config.tie_word_embeddings && name == "lm_head.weight")
        })
        .collect();
    names.sort_unstable();
    names.dedup();
    anyhow::ensure!(
        !names.is_empty(),
        "Qwen3.5 checkpoint fingerprint found no text-model tensors in safetensors shards"
    );

    let workers = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(CHECKPOINT_HASH_MAX_THREADS)
        .min(names.len());
    let chunk_size = names.len().div_ceil(workers);
    let per_tensor_digests: Vec<[u8; 32]> = std::thread::scope(|scope| -> Result<Vec<[u8; 32]>> {
        let mut handles = Vec::with_capacity(workers);
        for chunk in names.chunks(chunk_size) {
            handles.push(scope.spawn(move || -> Result<Vec<[u8; 32]>> {
                let mut out = Vec::with_capacity(chunk.len());
                for &name in chunk {
                    out.push(hash_tensor_full(shards, weight_map, name)?);
                }
                Ok(out)
            }));
        }
        let mut combined = Vec::with_capacity(names.len());
        for handle in handles {
            let part = handle
                .join()
                .map_err(|_| anyhow::anyhow!("checkpoint fingerprint worker panicked"))??;
            combined.extend(part);
        }
        Ok(combined)
    })?;

    let mut hasher = Sha256::new();
    hasher.update(CHECKPOINT_FINGERPRINT_VERSION);
    for dim in [
        config.vocab_size,
        config.hidden_size,
        config.intermediate_size,
        config.num_hidden_layers,
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
        config.rotary_dim,
        config.linear_num_key_heads,
        config.linear_num_value_heads,
        config.linear_key_head_dim,
        config.linear_value_head_dim,
        config.linear_conv_kernel_dim,
        config.selection_vocab,
        config.decodable_vocab,
    ] {
        hasher.update((dim as u64).to_le_bytes());
    }
    hasher.update(config.rms_norm_eps.to_bits().to_le_bytes());
    hasher.update(config.rope_theta.to_bits().to_le_bytes());
    hasher.update([u8::from(config.tie_word_embeddings)]);
    for &layer_type in &config.layer_types {
        hasher.update([match layer_type {
            LayerType::LinearAttention => 0u8,
            LayerType::FullAttention => 1u8,
        }]);
    }
    hasher.update((per_tensor_digests.len() as u64).to_le_bytes());
    for digest in &per_tensor_digests {
        hasher.update(digest);
    }

    let digest = hasher.finalize();
    let mut hex = String::with_capacity(16);
    for byte in &digest[..8] {
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Ok(hex)
}

fn hash_tensor_full(
    shards: &[SafeTensors<'_>],
    weight_map: &HashMap<String, usize>,
    name: &str,
) -> Result<[u8; 32]> {
    let tensor = find_tensor(shards, weight_map, name)?;
    let mut hasher = Sha256::new();
    hasher.update((name.len() as u64).to_le_bytes());
    hasher.update(name.as_bytes());
    let dtype = format!("{:?}", tensor.dtype());
    hasher.update((dtype.len() as u64).to_le_bytes());
    hasher.update(dtype.as_bytes());
    hasher.update((tensor.shape().len() as u64).to_le_bytes());
    for &dim in tensor.shape() {
        hasher.update((dim as u64).to_le_bytes());
    }
    let data = tensor.data();
    hasher.update((data.len() as u64).to_le_bytes());
    hasher.update(data);
    Ok(hasher.finalize().into())
}

/// Content-addressing namespace for Qwen3.5 full-attention KV pages.
///
/// Encodes checkpoint identity and every layout-defining dimension (never pool
/// capacity) so two instances share KV blocks iff they serve the same
/// checkpoint weights with identical per-page byte layouts.
pub(crate) fn kv_namespace(
    config: &Config35,
    geometry: LocalGeometry,
    page_size: usize,
    checkpoint_id: &str,
) -> String {
    debug_assert!(!checkpoint_id.is_empty());
    format!(
        "pegainfer-qwen35-kv-c{checkpoint_id}-l{}-h{}-d{}-p{page_size}-tp{}-r{}",
        config.num_full_attention_layers(),
        geometry.local_num_key_value_heads(),
        config.head_dim,
        geometry.world_size(),
        geometry.rank(),
    )
}

/// Content-addressing namespace for Qwen3.5 GDN recurrent + conv1d slabs.
///
/// Encodes checkpoint identity, every slab layout dimension, and total byte
/// stride so two instances share bounded slabs iff they serve the same
/// checkpoint weights with identical byte layouts.
pub(crate) fn gdn_namespace(
    config: &Config35,
    geometry: LocalGeometry,
    layout: RecurrentStateLayout,
    checkpoint_id: &str,
) -> String {
    debug_assert!(!checkpoint_id.is_empty());
    format!(
        "pegainfer-qwen35-gdn-c{checkpoint_id}-l{}-vh{}-kd{}-vd{}-ck{}-qkv{}-b{}-tp{}-r{}",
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
    /// Returns `true` iff every drain settled cleanly within the budget.
    pub(crate) fn shutdown_blocking(&self) -> bool {
        let rank = self.rank;
        let kv_store = Arc::clone(&self.kv_store);
        let bounded_store = Arc::clone(&self.bounded_store);
        let outcome = run_on_runtime_bounded(&self.runtime, OFFLOAD_SHUTDOWN_TIMEOUT, async move {
            let ((), (), kv_save_res, gdn_save_res) = tokio::join!(
                kv_store.flush_loads(rank),
                bounded_store.flush_loads(rank),
                kv_store.flush_saves(rank),
                bounded_store.flush_saves(rank),
            );
            if let Err(err) = &kv_save_res {
                warn!("Qwen3.5 KV offload shutdown flush failed on rank {rank}: {err:#}");
            }
            if let Err(err) = &gdn_save_res {
                warn!("Qwen3.5 GDN offload shutdown flush failed on rank {rank}: {err:#}");
            }
            kv_save_res.is_ok() && gdn_save_res.is_ok()
        });
        match outcome {
            Some(true) => true,
            Some(false) => false,
            None => {
                warn!(
                    "Qwen3.5 offload shutdown timed out after {:?} on rank {rank}",
                    OFFLOAD_SHUTDOWN_TIMEOUT
                );
                false
            }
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
    anyhow::ensure!(
        !ranks.is_empty(),
        "Qwen3.5 offload requires at least one rank"
    );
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
                &host,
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
                &host,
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
        opts.pinned_pool_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        opts.use_hugepages,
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
            _host: Arc::clone(&host),
        })
        .collect())
}

/// Dedicated process-wide multi-thread tokio runtime for Qwen3.5 offload
/// resolvers, DMA waits, and teardown drains.
///
/// Never borrows an ambient caller runtime: shutting down a caller-owned
/// runtime before engine teardown would cancel pending H2D wait tasks (releasing
/// `TaskTracker` counts while Pegaflow's GPU worker still runs the transfer) or
/// panic teardown timers.
pub(crate) fn store_runtime_handle() -> tokio::runtime::Handle {
    static RUNTIME: std::sync::OnceLock<tokio::runtime::Runtime> = std::sync::OnceLock::new();
    RUNTIME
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
    use safetensors::Dtype;
    use safetensors::tensor::TensorView;

    use super::*;
    use crate::config::TensorParallelConfig;

    fn tiny_hybrid_config() -> Config35 {
        Config35 {
            vocab_size: 16,
            hidden_size: 8,
            intermediate_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 4,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000_000.0,
            rotary_dim: 4,
            max_position_embeddings: 1024,
            tie_word_embeddings: true,
            eos_token_ids: vec![1],
            linear_num_key_heads: 2,
            linear_num_value_heads: 2,
            linear_key_head_dim: 4,
            linear_value_head_dim: 4,
            linear_conv_kernel_dim: 4,
            layer_types: vec![LayerType::LinearAttention, LayerType::FullAttention],
            selection_vocab: 16,
            decodable_vocab: 16,
        }
    }

    fn tiny_checkpoint_tensors() -> Vec<(String, Vec<u8>)> {
        let wp = "model.language_model";
        vec![
            (format!("{wp}.embed_tokens.weight"), vec![0x11; 256 * 1024]),
            (format!("{wp}.norm.weight"), vec![0x22; 16]),
            (
                format!("{wp}.layers.0.linear_attn.conv1d.weight"),
                vec![0x31; 32],
            ),
            (
                format!("{wp}.layers.1.self_attn.v_proj.weight"),
                vec![0x41; 64],
            ),
            ("model.visual.patch_embed.weight".to_owned(), vec![0x55; 32]),
        ]
    }

    fn serialize_tensors(entries: &[(String, Vec<u8>)]) -> Vec<u8> {
        let views: Vec<(&str, TensorView<'_>)> = entries
            .iter()
            .map(|(name, bytes)| {
                (
                    name.as_str(),
                    TensorView::new(Dtype::U8, vec![bytes.len()], bytes).unwrap(),
                )
            })
            .collect();
        safetensors::serialize(views, None).unwrap()
    }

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
    fn namespaces_encode_checkpoint_identity_layout_and_tp_shard() {
        let cfg = qwen35_4b_config();
        let g_tp1 = LocalGeometry::try_new(&cfg, TensorParallelConfig::default()).unwrap();
        let g_tp2_r0 =
            LocalGeometry::try_new(&cfg, TensorParallelConfig::try_from((0, 2)).unwrap()).unwrap();
        let g_tp2_r1 =
            LocalGeometry::try_new(&cfg, TensorParallelConfig::try_from((1, 2)).unwrap()).unwrap();
        let ckpt_a = "0123456789abcdef";
        let ckpt_b = "fedcba9876543210";

        // Identical geometry across distinct checkpoints (e.g. Qwen3.5-27B vs Qwen3.8-27B)
        // must never share KV or GDN namespaces.
        assert_ne!(
            kv_namespace(&cfg, g_tp1, 16, ckpt_a),
            kv_namespace(&cfg, g_tp1, 16, ckpt_b)
        );
        assert_ne!(
            kv_namespace(&cfg, g_tp1, 16, ckpt_a),
            kv_namespace(&cfg, g_tp1, 32, ckpt_a)
        );
        assert_ne!(
            kv_namespace(&cfg, g_tp1, 16, ckpt_a),
            kv_namespace(&cfg, g_tp2_r0, 16, ckpt_a)
        );
        assert_ne!(
            kv_namespace(&cfg, g_tp2_r0, 16, ckpt_a),
            kv_namespace(&cfg, g_tp2_r1, 16, ckpt_a)
        );

        let l_tp1 = RecurrentStateLayout::new(&cfg, g_tp1);
        let l_tp2_r0 = RecurrentStateLayout::new(&cfg, g_tp2_r0);
        let l_tp2_r1 = RecurrentStateLayout::new(&cfg, g_tp2_r1);
        assert_ne!(
            gdn_namespace(&cfg, g_tp1, l_tp1, ckpt_a),
            gdn_namespace(&cfg, g_tp1, l_tp1, ckpt_b)
        );
        assert_ne!(
            gdn_namespace(&cfg, g_tp1, l_tp1, ckpt_a),
            gdn_namespace(&cfg, g_tp2_r0, l_tp2_r0, ckpt_a)
        );
        assert_ne!(
            gdn_namespace(&cfg, g_tp2_r0, l_tp2_r0, ckpt_a),
            gdn_namespace(&cfg, g_tp2_r1, l_tp2_r1, ckpt_a)
        );
    }

    #[test]
    fn checkpoint_fingerprint_hashes_all_text_weights_independent_of_sharding() {
        let cfg = tiny_hybrid_config();
        let tensors_a = tiny_checkpoint_tensors();

        // Single-shard vs multi-shard repacking of identical weights must match.
        let single_bytes = serialize_tensors(&tensors_a);
        let single_shards = vec![SafeTensors::deserialize(&single_bytes).unwrap()];
        let fp_single = checkpoint_fingerprint(&cfg, &single_shards, &HashMap::new()).unwrap();
        assert_eq!(fp_single.len(), 16);

        let split = tensors_a.len() / 2;
        let shard0_bytes = serialize_tensors(&tensors_a[..split]);
        let shard1_bytes = serialize_tensors(&tensors_a[split..]);
        let multi_shards = vec![
            SafeTensors::deserialize(&shard0_bytes).unwrap(),
            SafeTensors::deserialize(&shard1_bytes).unwrap(),
        ];
        let mut weight_map = HashMap::new();
        for (name, _) in &tensors_a[..split] {
            weight_map.insert(name.clone(), 0);
        }
        for (name, _) in &tensors_a[split..] {
            weight_map.insert(name.clone(), 1);
        }
        let fp_multi = checkpoint_fingerprint(&cfg, &multi_shards, &weight_map).unwrap();
        assert_eq!(fp_single, fp_multi);

        // Mutating v_proj or conv1d must change the fingerprint.
        let mut tensors_vproj = tensors_a.clone();
        tensors_vproj
            .iter_mut()
            .find(|(n, _)| n.ends_with("v_proj.weight"))
            .unwrap()
            .1[17] ^= 0x01;
        let vproj_bytes = serialize_tensors(&tensors_vproj);
        let fp_vproj = checkpoint_fingerprint(
            &cfg,
            &[SafeTensors::deserialize(&vproj_bytes).unwrap()],
            &HashMap::new(),
        )
        .unwrap();
        assert_ne!(fp_single, fp_vproj);

        let mut tensors_conv = tensors_a.clone();
        tensors_conv
            .iter_mut()
            .find(|(n, _)| n.ends_with("conv1d.weight"))
            .unwrap()
            .1[7] ^= 0x01;
        let conv_bytes = serialize_tensors(&tensors_conv);
        let fp_conv = checkpoint_fingerprint(
            &cfg,
            &[SafeTensors::deserialize(&conv_bytes).unwrap()],
            &HashMap::new(),
        )
        .unwrap();
        assert_ne!(fp_single, fp_conv);

        // Mutating an interior byte of a large tensor (> 192 KiB) must change the fingerprint.
        let mut tensors_interior = tensors_a.clone();
        tensors_interior[0].1[80 * 1024] ^= 0x01;
        let interior_bytes = serialize_tensors(&tensors_interior);
        let fp_interior = checkpoint_fingerprint(
            &cfg,
            &[SafeTensors::deserialize(&interior_bytes).unwrap()],
            &HashMap::new(),
        )
        .unwrap();
        assert_ne!(fp_single, fp_interior);

        // Mutating an unused vision tensor does not change the text-only fingerprint.
        let mut tensors_vision = tensors_a;
        tensors_vision
            .iter_mut()
            .find(|(n, _)| n.starts_with("model.visual."))
            .unwrap()
            .1[0] ^= 0xff;
        let vision_bytes = serialize_tensors(&tensors_vision);
        let fp_vision = checkpoint_fingerprint(
            &cfg,
            &[SafeTensors::deserialize(&vision_bytes).unwrap()],
            &HashMap::new(),
        )
        .unwrap();
        assert_eq!(fp_single, fp_vision);
    }

    #[test]
    fn store_runtime_survives_caller_runtime_shutdown() {
        let caller_rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let offload_handle = caller_rt.block_on(async { store_runtime_handle() });
        caller_rt.shutdown_background();

        let result = run_on_runtime_bounded(&offload_handle, Duration::from_secs(1), async {
            tokio::time::sleep(Duration::from_millis(5)).await;
            42usize
        });
        assert_eq!(result, Some(42));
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
