//! Real GPU + PegaflowHost integration suite for [`BoundedStore`]:
//! - Cross-instance P->D handoff of a full 49.125 MiB Qwen3.5-4B-sized slab
//!   with byte-exact DMA verification.
//! - Multi-GPU (GPU 0 -> GPU 1) P->D handoff of a 73.406 MiB Qwen3.5-27B TP2
//!   slab when >= 2 CUDA devices are present.
//! - Staging-slot pressure backpressure + immediate wake when a slot drops.
//! - Save-side slot pinning through async D2H settlement.

mod common;

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use common::gpu_lock;
use cudarc::driver::CudaContext;
use cudarc::driver::CudaSlice;
use cudarc::driver::CudaStream;
use cudarc::driver::DevicePtr;
use pegainfer_kv_store::ArenaSpec;
use pegainfer_kv_store::BoundedStore;
use pegainfer_kv_store::BoundedStoreBuilder;
use pegainfer_kv_store::NeverCancelled;
use pegainfer_kv_store::OffloadRankSpec;
use pegainfer_kv_store::PegaflowHost;
use pegainfer_kv_store::SaveClass;
use pegainfer_kv_store::SlotPool;

/// Qwen3.5-4B TP1 contiguous recurrent+conv slab size: 49.125 MiB.
const QWEN35_4B_SLAB_BYTES: usize = 24 * (32 * 128 * 128 * 4 + 8192 * 3 * 2);
/// Qwen3.5-27B TP2 per-rank contiguous recurrent+conv slab size: 73.40625 MiB.
const QWEN35_27B_TP2_SLAB_BYTES: usize = 48 * (24 * 128 * 128 * 4 + 5120 * 3 * 2);

struct BoundedRig {
    store: Arc<BoundedStore>,
    pool: Arc<SlotPool>,
    host: Arc<PegaflowHost>,
    stream: Arc<CudaStream>,
    arena: CudaSlice<u8>,
    _ctx: Arc<CudaContext>,
}

impl BoundedRig {
    fn new(
        device_ordinal: usize,
        instance_id: &str,
        namespace: &str,
        num_slots: usize,
        slot_bytes: usize,
        host: Arc<PegaflowHost>,
        resolve_deadline: Option<Duration>,
    ) -> Self {
        let ctx = CudaContext::new(device_ordinal).expect("CUDA device");
        let stream = ctx.default_stream();
        let arena = stream
            .alloc_zeros::<u8>(num_slots * slot_bytes)
            .expect("bounded slab arena alloc");
        let ptr = {
            let (ptr, _guard) = arena.device_ptr(&stream);
            ptr
        };
        let pool = Arc::new(SlotPool::new(num_slots, slot_bytes));
        let mut builder = BoundedStoreBuilder::new(tokio::runtime::Handle::current())
            .with_requery_interval(Duration::from_millis(2));
        if let Some(deadline) = resolve_deadline {
            builder = builder.with_resolve_deadline(deadline);
        }
        let store = Arc::new(
            builder
                .rank_with_offload(
                    0,
                    Arc::clone(&pool),
                    &host,
                    OffloadRankSpec {
                        instance_id: instance_id.to_owned(),
                        namespace: namespace.to_owned(),
                        device_id: device_ordinal as i32,
                        arenas: vec![ArenaSpec {
                            name: "gdn.slab".to_owned(),
                            base_device_ptr: ptr,
                            size_bytes: num_slots * slot_bytes,
                            num_blocks: num_slots,
                            segment_bytes: slot_bytes,
                            segments: 1,
                            kv_stride_bytes: 0,
                            block_stride_bytes: slot_bytes,
                        }],
                        page_first: false,
                        mirrors: Vec::new(),
                    },
                )
                .expect("bounded rank registration")
                .build(),
        );
        Self {
            store,
            pool,
            host,
            stream,
            arena,
            _ctx: ctx,
        }
    }

    fn write_slot(&mut self, slot_id: usize, payload: &[u8]) {
        let stride = self.pool.slot_bytes();
        assert_eq!(payload.len(), stride);
        let start = slot_id * stride;
        let mut dst = self.arena.slice_mut(start..start + stride);
        self.stream
            .memcpy_htod(payload, &mut dst)
            .expect("stage slab H2D");
        self.stream.synchronize().expect("sync staged slab");
    }

    fn read_slot(&self, slot_id: usize) -> Vec<u8> {
        let stride = self.pool.slot_bytes();
        let start = slot_id * stride;
        let src = self.arena.slice(start..start + stride);
        let bytes = self.stream.clone_dtoh(&src).expect("read slab D2H");
        self.stream.synchronize().expect("sync read slab");
        bytes
    }

    async fn shutdown(self) {
        self.store.flush_loads(0).await;
        let _ = self.store.flush_saves(0).await;
        drop(self.store);
        drop(self.host);
    }
}

fn deterministic_slab(len: usize, seed: u8) -> Vec<u8> {
    let mut out = vec![0u8; len];
    // Write strided non-trivial values across every 4 KiB page + head/tail so
    // any offset, truncation, or endianness mismatch is caught without
    // spending seconds in host byte loops.
    for (page_idx, chunk) in out.chunks_mut(4096).enumerate() {
        let tag = (page_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ u64::from(seed);
        let bytes = tag.to_le_bytes();
        chunk[..8].copy_from_slice(&bytes);
        let end = chunk.len();
        chunk[end - 8..end].copy_from_slice(&(!tag).to_le_bytes());
    }
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bounded_4b_49mib_slab_handoff_roundtrips_byte_exact() {
    let _gpu = gpu_lock().lock().await;
    assert_eq!(QWEN35_4B_SLAB_BYTES, 49 * 1024 * 1024 + 128 * 1024);

    let host = PegaflowHost::builder(256 << 20).build().expect("host");
    let ns = "pegainfer-bounded-test-4b-handoff";
    let mut producer = BoundedRig::new(
        0,
        "qwen35-p-4b",
        ns,
        2,
        QWEN35_4B_SLAB_BYTES,
        Arc::clone(&host),
        Some(Duration::from_secs(5)),
    );
    let consumer = BoundedRig::new(
        0,
        "qwen35-d-4b",
        ns,
        2,
        QWEN35_4B_SLAB_BYTES,
        Arc::clone(&host),
        Some(Duration::from_secs(5)),
    );
    drop(host);

    let expected = deterministic_slab(QWEN35_4B_SLAB_BYTES, 0x35);
    let key = b"qwen35-4b-handoff-key-0001".to_vec();

    // P-side: acquire staging slot, populate, save + flush visibility.
    let p_slot = producer.pool.try_acquire().expect("producer slot");
    let p_slot_id = p_slot.slot_id();
    producer.write_slot(p_slot_id, &expected);

    let t_save = Instant::now();
    let save_handle = producer
        .store
        .save_slot(0, key.clone(), p_slot, SaveClass::Handoff);
    save_handle.wait().await.expect("handoff save");
    // Save completion must have released both the slot guard and pinned counter
    // before `wait()` resolves, even prior to `flush_saves`.
    assert_eq!(producer.store.pinned_slots(0), 0);
    assert_eq!(producer.pool.available_slots(), 2);
    producer
        .store
        .flush_saves(0)
        .await
        .expect("producer flush_saves");
    let save_ms = t_save.elapsed().as_secs_f64() * 1e3;

    // D-side: resolve from the shared namespace into consumer's own GPU slab.
    let t_resolve = Instant::now();
    let resolved = consumer
        .store
        .resolve_slot(0, "d-req-1", &key, true, &NeverCancelled)
        .await
        .expect("consumer resolves producer's slab");
    let resolve_ms = t_resolve.elapsed().as_secs_f64() * 1e3;
    assert_eq!(resolved.rank(), 0);
    assert_eq!(consumer.pool.available_slots(), 1);

    let actual = consumer.read_slot(resolved.slot_id());
    assert_eq!(actual, expected, "49.125 MiB slab bytes must match exactly");
    assert_eq!(
        consumer
            .store
            .stats()
            .resolve_loaded_blocks
            .load(Ordering::Relaxed),
        1
    );
    eprintln!(
        "bounded 49.125 MiB P->D roundtrip: save+flush={save_ms:.2}ms ({:.1} GB/s), resolve+H2D={resolve_ms:.2}ms ({:.1} GB/s)",
        (QWEN35_4B_SLAB_BYTES as f64 / 1e9) / (save_ms * 1e-3),
        (QWEN35_4B_SLAB_BYTES as f64 / 1e9) / (resolve_ms * 1e-3),
    );

    drop(resolved);
    assert_eq!(consumer.pool.available_slots(), 2);

    producer.shutdown().await;
    consumer.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bounded_27b_tp2_73mib_cross_gpu_handoff_roundtrips_byte_exact() {
    let _gpu = gpu_lock().lock().await;
    let count = CudaContext::device_count().expect("CUDA device count");
    if count < 2 {
        eprintln!("skipping cross-GPU bounded handoff test: need >=2 GPUs, found {count}");
        return;
    }

    let host = PegaflowHost::builder(512 << 20).build().expect("host");
    let ns = "pegainfer-bounded-test-27b-tp2-cross-gpu";
    let mut producer = BoundedRig::new(
        0,
        "qwen35-p-gpu0",
        ns,
        2,
        QWEN35_27B_TP2_SLAB_BYTES,
        Arc::clone(&host),
        Some(Duration::from_secs(5)),
    );
    let consumer = BoundedRig::new(
        1,
        "qwen35-d-gpu1",
        ns,
        2,
        QWEN35_27B_TP2_SLAB_BYTES,
        Arc::clone(&host),
        Some(Duration::from_secs(5)),
    );
    drop(host);

    let expected = deterministic_slab(QWEN35_27B_TP2_SLAB_BYTES, 0x27);
    let key = b"qwen35-27b-tp2-gpu0-to-gpu1".to_vec();

    let p_slot = producer.pool.try_acquire().expect("producer slot");
    producer.write_slot(p_slot.slot_id(), &expected);

    let t_save = Instant::now();
    producer
        .store
        .save_slot(0, key.clone(), p_slot, SaveClass::Handoff)
        .wait()
        .await
        .expect("GPU 0 save");
    producer.store.flush_saves(0).await.expect("GPU 0 flush");
    let save_ms = t_save.elapsed().as_secs_f64() * 1e3;

    let t_resolve = Instant::now();
    let resolved = consumer
        .store
        .resolve_slot(0, "d-gpu1-req", &key, true, &NeverCancelled)
        .await
        .expect("GPU 1 resolves GPU 0 slab");
    let resolve_ms = t_resolve.elapsed().as_secs_f64() * 1e3;

    let actual = consumer.read_slot(resolved.slot_id());
    assert_eq!(
        actual, expected,
        "73.406 MiB cross-GPU slab bytes must match exactly"
    );
    eprintln!(
        "bounded 73.406 MiB GPU0->GPU1 handoff: save+flush={save_ms:.2}ms ({:.1} GB/s), resolve+H2D={resolve_ms:.2}ms ({:.1} GB/s)",
        (QWEN35_27B_TP2_SLAB_BYTES as f64 / 1e9) / (save_ms * 1e-3),
        (QWEN35_27B_TP2_SLAB_BYTES as f64 / 1e9) / (resolve_ms * 1e-3),
    );

    drop(resolved);
    producer.shutdown().await;
    consumer.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bounded_slot_pressure_waits_and_recovers_on_real_engine() {
    const SLOT_BYTES: usize = 64 * 1024;
    let _gpu = gpu_lock().lock().await;
    let host = PegaflowHost::builder(64 << 20).build().expect("host");
    let ns = "pegainfer-bounded-test-slot-pressure";
    let mut rig = BoundedRig::new(
        0,
        "qwen35-pressure",
        ns,
        1,
        SLOT_BYTES,
        host,
        Some(Duration::from_secs(5)),
    );

    let expected = deterministic_slab(SLOT_BYTES, 0xAA);
    let key = b"pressure-key-1".to_vec();
    let slot = rig.pool.try_acquire().expect("sole slot");
    rig.write_slot(slot.slot_id(), &expected);
    rig.store
        .save_slot(0, key.clone(), slot, SaveClass::Handoff)
        .wait()
        .await
        .expect("save");
    rig.store.flush_saves(0).await.expect("flush");

    // Hold the sole slot so the concurrent resolve must wait out pressure.
    let blocker = rig.pool.try_acquire().expect("block sole slot");
    let store = Arc::clone(&rig.store);
    let key_clone = key.clone();
    let task = tokio::spawn(async move {
        store
            .resolve_slot(0, "waiter", &key_clone, true, &NeverCancelled)
            .await
    });

    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(!task.is_finished(), "resolve must wait while slot is held");
    drop(blocker);

    let resolved = task
        .await
        .expect("resolve task")
        .expect("resolves once sole slot frees");
    assert_eq!(rig.read_slot(resolved.slot_id()), expected);
    drop(resolved);
    rig.shutdown().await;
}
