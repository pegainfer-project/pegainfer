//! Safetensors weight loading.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::time::Instant;

use anyhow::Result;
use cudarc::driver::CudaSlice;
use cudarc::driver::result::memcpy_htod_async;
use half::bf16;
use log::info;
use log::warn;
use memmap2::Mmap;
use safetensors::Dtype;
use safetensors::SafeTensors;

use crate::tensor::DeviceContext;
use crate::tensor::DeviceMatrix;
use crate::tensor::DeviceVec;

mod staging;
use staging::ColShardPlan;
pub use staging::RANK_FILL_THREADS;
use staging::WeightStager;

/// Raw-byte uploads through the same pinned double buffers used by the BF16
/// checkpoint loader. Source slices are concatenated into staging chunks.
pub struct ByteWeightStager {
    stream: Arc<cudarc::driver::CudaStream>,
    stager: WeightStager,
}

impl ByteWeightStager {
    pub fn new(ctx: &DeviceContext) -> Result<Self> {
        Ok(Self {
            stream: ctx.stream.clone(),
            stager: WeightStager::new(ctx)?,
        })
    }

    /// With [`RANK_FILL_THREADS`] fill workers named after `rank`.
    pub fn for_rank(ctx: &DeviceContext, rank: usize) -> Result<Self> {
        Ok(Self {
            stream: ctx.stream.clone(),
            stager: WeightStager::for_rank(ctx, rank)?,
        })
    }

    pub fn upload(&mut self, srcs: &[&[u8]], dst: &mut CudaSlice<u8>) -> Result<()> {
        let dst_at = staging::prepare_bytes(&self.stream, srcs, dst)?;
        // SAFETY: prepare_bytes validated the destination and concatenated size.
        unsafe { self.stager.upload_slices_at(srcs, dst_at) }
    }

    /// Writes `src` into `dst` from byte `dst_offset` on; returns the H2D
    /// copies issued.
    pub fn upload_at(
        &mut self,
        src: &[u8],
        dst: &mut CudaSlice<u8>,
        dst_offset: usize,
    ) -> Result<usize> {
        let dst_at = staging::prepare_bytes_at(&self.stream, src.len(), dst, dst_offset)?;
        // SAFETY: prepare_bytes_at validated the destination range.
        unsafe { self.stager.upload_at(src, dst_at) }
    }
}

/// Load shard metadata. Returns (shard_file_paths, weight_map: tensor_name -> shard_index)
pub fn load_shard_info(model_path: &str) -> Result<(Vec<String>, HashMap<String, usize>)> {
    let single_path = format!("{}/model.safetensors", model_path);
    if std::path::Path::new(&single_path).exists() {
        return Ok((vec![single_path], HashMap::new()));
    }

    let index_path = format!("{}/model.safetensors.index.json", model_path);
    let index_content = fs::read_to_string(&index_path)?;
    let index: serde_json::Value = serde_json::from_str(&index_content)?;

    let weight_map_json = index["weight_map"]
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("Invalid index.json: missing weight_map"))?;

    let mut shard_files: Vec<String> = Vec::new();
    let mut file_to_idx: HashMap<String, usize> = HashMap::new();
    let mut weight_map: HashMap<String, usize> = HashMap::new();

    for (tensor_name, shard_file_val) in weight_map_json {
        let shard_file = shard_file_val.as_str().unwrap().to_string();
        let idx = if let Some(&idx) = file_to_idx.get(&shard_file) {
            idx
        } else {
            let idx = shard_files.len();
            shard_files.push(format!("{model_path}/{shard_file}"));
            file_to_idx.insert(shard_file, idx);
            idx
        };
        weight_map.insert(tensor_name.clone(), idx);
    }

    Ok((shard_files, weight_map))
}

/// Advisory parallel page-cache prefetch for a whole-checkpoint load;
/// the loader never depends on it. Dropping cancels and joins the workers, and
/// failures are aggregated into one warning with the first cause retained.
pub struct WeightPrefetch {
    cancel: Arc<AtomicBool>,
    stats: Arc<PrefetchStats>,
    unreadable_shards: usize,
    spawn_failures: usize,
    workers: Vec<std::thread::JoinHandle<()>>,
}

#[derive(Default)]
struct PrefetchStats {
    read_errors: AtomicUsize,
    first_error: Mutex<Option<String>>,
}

impl PrefetchStats {
    fn record_first_error(&self, message: impl FnOnce() -> String) {
        let mut slot = match self.first_error.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if slot.is_none() {
            *slot = Some(message());
        }
    }
}

/// `RWF_NOWAIT` fails with `EAGAIN` for a page the kernel would have to fetch.
/// One page stands for the chunk, and any error counts as a miss.
fn chunk_looks_resident(file: &fs::File, off: u64) -> bool {
    let mut page = [0u8; 4096];
    let iov = libc::iovec {
        iov_base: page.as_mut_ptr().cast(),
        iov_len: page.len(),
    };
    // SAFETY: `iov` describes `page.len()` writable bytes that outlive the call.
    let got = unsafe {
        libc::preadv2(
            file.as_raw_fd(),
            &raw const iov,
            1,
            off as libc::off_t,
            libc::RWF_NOWAIT,
        )
    };
    got > 0
}

impl WeightPrefetch {
    pub fn spawn(shard_paths: &[String]) -> Self {
        const CHUNK: u64 = 16 << 20;
        const THREADS: usize = 8;
        /// Below this the prefetch cannot outrun the load path it shares the
        /// device with, and only contends with it.
        const FLOOR_BYTES_PER_SEC: f64 = 1e9;
        /// Read enough that the rate is the device's and not thread start-up.
        const PROBE_BYTES: u64 = 512 << 20;

        let stats = Arc::new(PrefetchStats::default());
        let mut files: Vec<(Arc<fs::File>, u64, String)> = Vec::new();
        let mut chunks: Vec<(usize, u64)> = Vec::new();
        let mut unreadable_shards = 0usize;
        for path in shard_paths {
            let meta = fs::File::open(path).and_then(|file| {
                let len = file.metadata()?.len();
                Ok((file, len))
            });
            match meta {
                Ok((file, len)) => {
                    let idx = files.len();
                    files.push((Arc::new(file), len, path.clone()));
                    chunks.extend((0..len).step_by(CHUNK as usize).map(|off| (idx, off)));
                }
                Err(err) => {
                    unreadable_shards += 1;
                    stats.record_first_error(|| format!("{path}: {err}"));
                }
            }
        }

        let cancel = Arc::new(AtomicBool::new(false));
        let mut workers = Vec::new();
        let mut spawn_failures = 0usize;
        let threads = THREADS.min(chunks.len());
        if !chunks.is_empty() {
            let total_bytes: u64 = files.iter().map(|(_, len, _)| len).sum();
            let num_files = files.len();
            let files = Arc::new(files);
            let chunks = Arc::new(chunks);
            let next = Arc::new(AtomicUsize::new(0));
            let read_bytes = Arc::new(AtomicU64::new(0));
            let started = Instant::now();
            for _ in 0..threads {
                let worker = {
                    let (files, chunks, next) = (files.clone(), chunks.clone(), next.clone());
                    let (cancel, stats) = (cancel.clone(), stats.clone());
                    let read_bytes = read_bytes.clone();
                    std::thread::Builder::new()
                        .name("weight-prefetch".into())
                        .spawn(move || {
                            // A resident checkpoint reads no chunk at all.
                            let mut buf = Vec::new();
                            while !cancel.load(Ordering::Relaxed) {
                                let i = next.fetch_add(1, Ordering::Relaxed);
                                let Some(&(file_idx, off)) = chunks.get(i) else {
                                    break;
                                };
                                let (file, len, path) = &files[file_idx];
                                if chunk_looks_resident(file, off) {
                                    continue;
                                }
                                let want = CHUNK.min(len - off) as usize;
                                if buf.is_empty() {
                                    buf = vec![0u8; CHUNK as usize];
                                }
                                match file.read_exact_at(&mut buf[..want], off) {
                                    Ok(()) => {
                                        let read = want as u64;
                                        let done =
                                            read_bytes.fetch_add(read, Ordering::Relaxed) + read;
                                        if done >= PROBE_BYTES && done - read < PROBE_BYTES {
                                            let rate =
                                                done as f64 / started.elapsed().as_secs_f64();
                                            if rate < FLOOR_BYTES_PER_SEC {
                                                cancel.store(true, Ordering::Relaxed);
                                                info!(
                                                    "Weight prefetch standing down: source reads at {:.2} GB/s, leaving the device to the load path",
                                                    rate / 1e9
                                                );
                                            }
                                        }
                                    }
                                    Err(err) => {
                                        stats.read_errors.fetch_add(1, Ordering::Relaxed);
                                        stats
                                            .record_first_error(|| format!("{path}@{off}: {err}"));
                                    }
                                }
                            }
                        })
                };
                match worker {
                    Ok(handle) => workers.push(handle),
                    Err(err) => {
                        spawn_failures += 1;
                        stats.record_first_error(|| format!("worker spawn: {err}"));
                    }
                }
            }
            if !workers.is_empty() {
                info!(
                    "Prefetching {num_files} weight shard(s) ({:.1} GB) on {} threads",
                    total_bytes as f64 / 1e9,
                    workers.len()
                );
            }
        }
        Self {
            cancel,
            stats,
            unreadable_shards,
            spawn_failures,
            workers,
        }
    }
}

impl Drop for WeightPrefetch {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        let mut panicked = 0usize;
        for worker in self.workers.drain(..) {
            if let Err(payload) = worker.join() {
                panicked += 1;
                let message = payload
                    .downcast_ref::<&str>()
                    .map(|s| (*s).to_string())
                    .or_else(|| payload.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "non-string panic payload".to_string());
                self.stats
                    .record_first_error(|| format!("worker panic: {message}"));
            }
        }
        let read_errors = self.stats.read_errors.load(Ordering::Relaxed);
        if self.unreadable_shards + self.spawn_failures + read_errors + panicked > 0 {
            let first = match self.stats.first_error.lock() {
                Ok(guard) => guard.clone(),
                Err(poisoned) => poisoned.into_inner().clone(),
            };
            warn!(
                "weight prefetch incomplete: {} unreadable shard(s), {} worker spawn failure(s), {} chunk read error(s), {} panic(s); first error: {}",
                self.unreadable_shards,
                self.spawn_failures,
                read_errors,
                panicked,
                first.as_deref().unwrap_or("unknown")
            );
        }
    }
}

/// Memory-map shard files and return the mmaps.
///
/// Typically chained with [`deserialize_shards`] to get `SafeTensors` views:
/// ```ignore
/// let mmaps = mmap_shards(&paths)?;
/// let shards = deserialize_shards(&mmaps)?;
/// ```
pub fn mmap_shards(shard_paths: &[String]) -> Result<Vec<Mmap>> {
    let mmaps: Vec<Mmap> = shard_paths
        .iter()
        .map(|p| {
            let file = fs::File::open(p)?;
            // SAFETY: we keep the Mmap alive for the duration of model loading,
            // and the file is not modified concurrently.
            unsafe { Mmap::map(&file) }
        })
        .collect::<std::io::Result<_>>()?;

    let total_bytes: usize = mmaps.iter().map(|m| m.len()).sum();
    info!(
        "Memory-mapped {} shard(s) ({:.1} MB)",
        mmaps.len(),
        total_bytes as f64 / 1e6
    );
    Ok(mmaps)
}

/// Deserialize memory-mapped shard data into `SafeTensors` views.
pub fn deserialize_shards(mmaps: &[Mmap]) -> Result<Vec<SafeTensors<'_>>> {
    mmaps
        .iter()
        .map(|m| {
            SafeTensors::deserialize(m).map_err(|e| anyhow::anyhow!("Deserialize error: {}", e))
        })
        .collect()
}

pub fn find_tensor<'a>(
    shards: &'a [SafeTensors<'a>],
    weight_map: &HashMap<String, usize>,
    name: &str,
) -> Result<safetensors::tensor::TensorView<'a>> {
    if let Some(&idx) = weight_map.get(name) {
        shards[idx]
            .tensor(name)
            .map_err(|e| anyhow::anyhow!("Failed to load tensor '{}': {}", name, e))
    } else {
        // Fallback: try all shards (single-file case)
        for shard in shards {
            if let Ok(t) = shard.tensor(name) {
                return Ok(t);
            }
        }
        Err(anyhow::anyhow!("Tensor '{}' not found in any shard", name))
    }
}

fn ensure_shape(
    tensor: &safetensors::tensor::TensorView<'_>,
    name: &str,
    expected: &[usize],
) -> Result<()> {
    anyhow::ensure!(
        tensor.shape() == expected,
        "Tensor '{name}' has shape {:?}, config expects {expected:?}",
        tensor.shape()
    );
    Ok(())
}

fn tensor_bf16_bytes<'d>(
    tensor: &safetensors::tensor::TensorView<'d>,
    name: &str,
) -> Result<&'d [u8]> {
    anyhow::ensure!(
        tensor.dtype() == Dtype::BF16,
        "Tensor '{name}': expected dtype BF16, got {:?}",
        tensor.dtype()
    );
    let data = tensor.data();
    anyhow::ensure!(
        data.len().is_multiple_of(std::mem::size_of::<bf16>()),
        "Tensor '{name}': {} bytes is not a whole number of bf16 elements",
        data.len()
    );
    Ok(data)
}

/// Aligned payloads borrow zero-copy; misaligned ones (legal in safetensors)
/// decode into an owned buffer, since a misaligned bf16 view is UB.
#[allow(clippy::cast_ptr_alignment)]
fn tensor_bf16_cow<'d>(
    tensor: &safetensors::tensor::TensorView<'d>,
    name: &str,
) -> Result<Cow<'d, [bf16]>> {
    let data = tensor_bf16_bytes(tensor, name)?;
    if (data.as_ptr() as usize).is_multiple_of(std::mem::align_of::<bf16>()) {
        // SAFETY: alignment checked; any bit pattern is a valid bf16.
        Ok(Cow::Borrowed(unsafe {
            std::slice::from_raw_parts(
                data.as_ptr().cast::<bf16>(),
                data.len() / std::mem::size_of::<bf16>(),
            )
        }))
    } else {
        Ok(Cow::Owned(
            data.as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_bits(u16::from_le_bytes(b)))
                .collect(),
        ))
    }
}

/// Typed F32 payload with 1D-shape validation. A BF16 vector is widened
/// (bf16 → f32 is exact, and the reference implementations upcast these
/// vectors at the point of use). Aligned f32 payloads borrow zero-copy;
/// misaligned ones (legal in safetensors) decode little-endian into an owned
/// buffer, since a misaligned f32 view is UB.
#[allow(clippy::cast_ptr_alignment)]
fn tensor_f32_cow<'d>(
    tensor: &safetensors::tensor::TensorView<'d>,
    name: &str,
) -> Result<Cow<'d, [f32]>> {
    anyhow::ensure!(
        tensor.shape().len() == 1,
        "Tensor '{name}': expected 1D shape, got {:?}",
        tensor.shape()
    );
    if tensor.dtype() == Dtype::BF16 {
        let bits = tensor_bf16_cow(tensor, name)?;
        return Ok(Cow::Owned(bits.iter().map(|&b| f32::from(b)).collect()));
    }
    anyhow::ensure!(
        tensor.dtype() == Dtype::F32,
        "Tensor '{name}': expected dtype F32 or BF16, got {:?}",
        tensor.dtype()
    );
    let data = tensor.data();
    anyhow::ensure!(
        data.len().is_multiple_of(std::mem::size_of::<f32>()),
        "Tensor '{name}': {} bytes is not a whole number of f32 elements",
        data.len()
    );
    if (data.as_ptr() as usize).is_multiple_of(std::mem::align_of::<f32>()) {
        // SAFETY: alignment checked; any bit pattern is a valid f32.
        Ok(Cow::Borrowed(unsafe {
            std::slice::from_raw_parts(
                data.as_ptr().cast::<f32>(),
                data.len() / std::mem::size_of::<f32>(),
            )
        }))
    } else {
        Ok(Cow::Owned(
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect(),
        ))
    }
}

/// One row-consecutive part of a fused matrix: `rows` rows starting at
/// `row_offset` of a source tensor that must have exactly `src_rows` rows.
pub struct FusedPart<'a> {
    pub name: &'a str,
    pub src_rows: usize,
    pub row_offset: usize,
    pub rows: usize,
}

/// Redeemed by [`StagedWeightLoader::take`] after `finish`.
#[derive(Clone, Copy)]
pub struct SlotId(usize);

/// Redeemed by [`StagedWeightLoader::take_vec`] after `finish`.
#[derive(Clone, Copy)]
pub struct VecSlotId(usize);

enum PendingUpload<'d> {
    Contiguous { src: &'d [u8], dst_at: u64 },
    ColShard { src: &'d [u8], plan: ColShardPlan },
    Vector { src: Cow<'d, [bf16]>, dst_at: u64 },
}

fn bf16_bytes(src: &[bf16]) -> &[u8] {
    // bf16 is a plain two-byte value; a byte view of it is always valid.
    unsafe { std::slice::from_raw_parts(src.as_ptr().cast(), std::mem::size_of_val(src)) }
}

struct Slot {
    data: Option<CudaSlice<bf16>>,
    rows: usize,
    cols: usize,
}

struct VecSlot {
    data: Option<CudaSlice<bf16>>,
    len: usize,
}

/// Validating BF16 checkpoint loader backed by pinned staging: every method
/// checks dtype and config-derived dimensions at the load boundary; payload
/// alignment is not required. Uploads run in [`Self::finish`], after every
/// tensor has been validated.
pub struct StagedWeightLoader<'a> {
    ctx: &'a DeviceContext,
    stager: WeightStager,
    shards: &'a [SafeTensors<'a>],
    weight_map: &'a HashMap<String, usize>,
    slots: Vec<Slot>,
    vec_slots: Vec<VecSlot>,
    pending: Vec<PendingUpload<'a>>,
    retained: Vec<Vec<bf16>>,
    finished: bool,
    failed: bool,
    alloc_ms: f64,
}

impl<'a> StagedWeightLoader<'a> {
    pub fn new(
        ctx: &'a DeviceContext,
        shards: &'a [SafeTensors<'a>],
        weight_map: &'a HashMap<String, usize>,
    ) -> Result<Self> {
        Ok(Self {
            ctx,
            stager: WeightStager::new(ctx)?,
            shards,
            weight_map,
            slots: Vec::new(),
            vec_slots: Vec::new(),
            pending: Vec::new(),
            retained: Vec::new(),
            finished: false,
            failed: false,
            alloc_ms: 0.0,
        })
    }

    fn ensure_recording(&self) -> Result<()> {
        anyhow::ensure!(
            !self.finished && !self.failed,
            "staged loader already finished"
        );
        Ok(())
    }

    fn push_slot(&mut self, data: CudaSlice<bf16>, rows: usize, cols: usize) -> SlotId {
        self.slots.push(Slot {
            data: Some(data),
            rows,
            cols,
        });
        SlotId(self.slots.len() - 1)
    }

    /// Executes every recorded upload; must run before [`Self::take`].
    pub fn finish(&mut self) -> Result<()> {
        anyhow::ensure!(
            !self.finished && !self.failed,
            "staged loader already finished"
        );
        // Poisoned until every upload lands; a failed finish cannot retry
        // vacuously over the drained op list.
        self.failed = true;
        let uploads = self.pending.len();
        let t_upload = std::time::Instant::now();
        if let Err(err) = self.execute_uploads() {
            // Soundness closes here, not in Drop (skippable via `mem::forget`):
            // no submitted copy may outlive this call unresolved.
            staging::drain_or_abort(&self.ctx.stream, "staged upload failure");
            self.retained.clear();
            return Err(err);
        }
        self.retained.clear();
        self.failed = false;
        self.finished = true;
        info!(
            "weight load: {} uploads, alloc_api_wall {:.0}ms, execute_and_drain_wall {:.0}ms",
            uploads,
            self.alloc_ms,
            t_upload.elapsed().as_secs_f64() * 1e3
        );
        Ok(())
    }

    fn execute_uploads(&mut self) -> Result<()> {
        for op in std::mem::take(&mut self.pending) {
            match op {
                // SAFETY: the destination is owned by `self.slots` (`take`
                // refuses to hand it out before a successful finish) and the
                // range was validated by prepare/prepare_cols at record time.
                PendingUpload::Contiguous { src, dst_at } => unsafe {
                    self.stager.upload_at(src, dst_at)?;
                },
                PendingUpload::ColShard { src, plan } => unsafe {
                    self.stager.upload_cols_at(src, &plan)?;
                },
                // SAFETY: destination validated at record time; sources
                // outlive the drain (borrowed: shards; owned: retained first).
                PendingUpload::Vector { src, dst_at } => {
                    let bytes = match src {
                        Cow::Borrowed(borrowed) => bf16_bytes(borrowed),
                        Cow::Owned(owned) => {
                            self.retained.push(owned);
                            bf16_bytes(self.retained.last().expect("just pushed"))
                        }
                    };
                    unsafe {
                        memcpy_htod_async(dst_at, bytes, self.ctx.stream.cu_stream())
                            .map_err(|e| anyhow::anyhow!("vector upload failed: {e}"))?;
                    }
                }
            }
        }
        self.ctx.sync()
    }

    /// Redeems a recorded matrix after a successful [`Self::finish`].
    pub fn take(&mut self, slot: SlotId) -> DeviceMatrix {
        assert!(self.finished, "take before successful finish");
        let slot = &mut self.slots[slot.0];
        DeviceMatrix {
            data: slot.data.take().expect("slot already taken"),
            rows: slot.rows,
            cols: slot.cols,
        }
    }

    fn tensor_2d(&self, name: &str, rows: usize, cols: usize) -> Result<&'a [u8]> {
        let tensor = find_tensor(self.shards, self.weight_map, name)?;
        let shape = tensor.shape();
        anyhow::ensure!(
            shape.len() == 2,
            "Tensor '{name}' expected 2D, got shape {shape:?}"
        );
        anyhow::ensure!(
            shape[0] == rows && shape[1] == cols,
            "Tensor '{name}' has shape {shape:?}, config expects [{rows}, {cols}]"
        );
        tensor_bf16_bytes(&tensor, name)
    }

    fn alloc_timed(&mut self, elems: usize, name: &str) -> Result<CudaSlice<bf16>> {
        let t = std::time::Instant::now();
        // SAFETY: overwritten by its recorded upload before `take` can
        // expose it.
        let data = unsafe { self.ctx.stream.alloc::<bf16>(elems) }
            .map_err(|e| anyhow::anyhow!("Alloc failed for '{name}': {e}"))?;
        self.alloc_ms += t.elapsed().as_secs_f64() * 1e3;
        Ok(data)
    }

    pub fn matrix(&mut self, name: &str, rows: usize, cols: usize) -> Result<SlotId> {
        self.ensure_recording()?;
        let src = self.tensor_2d(name, rows, cols)?;
        let mut data = self.alloc_timed(rows * cols, name)?;
        let dst_at = staging::prepare(&self.ctx.stream, src, &mut data, 0)?;
        self.pending.push(PendingUpload::Contiguous { src, dst_at });
        Ok(self.push_slot(data, rows, cols))
    }

    /// A fused expert stack stored as `[experts, rows, cols]`, uploaded as one
    /// `experts * rows` by `cols` matrix with expert `e` at rows `e * rows..`.
    pub fn expert_stack(
        &mut self,
        name: &str,
        experts: usize,
        rows: usize,
        cols: usize,
    ) -> Result<SlotId> {
        self.ensure_recording()?;
        let tensor = find_tensor(self.shards, self.weight_map, name)?;
        let shape = tensor.shape();
        anyhow::ensure!(
            shape == [experts, rows, cols],
            "Tensor '{name}' has shape {shape:?}, config expects [{experts}, {rows}, {cols}]"
        );
        let src = tensor_bf16_bytes(&tensor, name)?;
        let mut data = self.alloc_timed(experts * rows * cols, name)?;
        let dst_at = staging::prepare(&self.ctx.stream, src, &mut data, 0)?;
        self.pending.push(PendingUpload::Contiguous { src, dst_at });
        Ok(self.push_slot(data, experts * rows, cols))
    }

    /// Row-concatenation of `parts`, each a validated row range of its
    /// source tensor; all sources must have exactly `cols` columns.
    pub fn fused_rows(&mut self, cols: usize, parts: &[FusedPart]) -> Result<SlotId> {
        self.ensure_recording()?;
        anyhow::ensure!(!parts.is_empty(), "fused load needs at least one part");
        let mut total_rows = 0usize;
        let mut srcs = Vec::with_capacity(parts.len());
        for part in parts {
            let name = part.name;
            let full = self.tensor_2d(name, part.src_rows, cols)?;
            anyhow::ensure!(
                part.row_offset
                    .checked_add(part.rows)
                    .is_some_and(|end| end <= part.src_rows),
                "row range out of bounds for '{name}': row_offset={} rows={} total_rows={}",
                part.row_offset,
                part.rows,
                part.src_rows
            );
            let elem = std::mem::size_of::<bf16>();
            srcs.push(
                &full[part.row_offset * cols * elem..(part.row_offset + part.rows) * cols * elem],
            );
            total_rows += part.rows;
        }
        let mut data = self.alloc_timed(total_rows * cols, parts[0].name)?;
        let mut dst_offset = 0;
        for src in srcs {
            let dst_at = staging::prepare(&self.ctx.stream, src, &mut data, dst_offset)?;
            self.pending.push(PendingUpload::Contiguous { src, dst_at });
            dst_offset += src.len() / std::mem::size_of::<bf16>();
        }
        Ok(self.push_slot(data, total_rows, cols))
    }

    /// `take` columns starting at `col_offset` of a source tensor validated
    /// to exactly `src_rows` x `src_cols` before anything is allocated.
    pub fn col_shard(
        &mut self,
        name: &str,
        src_rows: usize,
        src_cols: usize,
        col_offset: usize,
        take: usize,
    ) -> Result<SlotId> {
        self.ensure_recording()?;
        let full = self.tensor_2d(name, src_rows, src_cols)?;
        anyhow::ensure!(
            col_offset
                .checked_add(take)
                .is_some_and(|end| end <= src_cols),
            "col range out of bounds for '{name}': col_offset={col_offset} take={take} total_cols={src_cols}"
        );
        let mut data = self.alloc_timed(src_rows * take, name)?;
        let plan = staging::prepare_cols(
            &self.ctx.stream,
            full,
            src_cols,
            col_offset,
            take,
            &mut data,
        )?;
        self.pending
            .push(PendingUpload::ColShard { src: full, plan });
        Ok(self.push_slot(data, src_rows, take))
    }

    /// Small tensors; uploaded as plain pageable copies.
    pub fn vector(&mut self, name: &str, len: usize) -> Result<VecSlotId> {
        self.ensure_recording()?;
        let tensor = find_tensor(self.shards, self.weight_map, name)?;
        ensure_shape(&tensor, name, &[len])?;
        let src = tensor_bf16_cow(&tensor, name)?;
        let mut data = self.alloc_timed(len, name)?;
        let dst_at = staging::prepare(&self.ctx.stream, bf16_bytes(&src), &mut data, 0)?;
        self.pending.push(PendingUpload::Vector { src, dst_at });
        self.vec_slots.push(VecSlot {
            data: Some(data),
            len,
        });
        Ok(VecSlotId(self.vec_slots.len() - 1))
    }

    /// Redeems a recorded vector after a successful [`Self::finish`].
    pub fn take_vec(&mut self, slot: VecSlotId) -> DeviceVec {
        assert!(self.finished, "take before successful finish");
        let slot = &mut self.vec_slots[slot.0];
        DeviceVec {
            data: slot.data.take().expect("slot already taken"),
            len: slot.len,
        }
    }
}

impl Drop for StagedWeightLoader<'_> {
    // Second layer only: the soundness boundary closes inside `finish`.
    fn drop(&mut self) {
        if self.failed {
            staging::drain_or_abort(&self.ctx.stream, "staged loader drop");
        }
    }
}

/// Load a whole BF16 tensor as one flat vector. `shape` is the config-derived
/// shape the header must match, which may have more than one axis.
pub fn load_tensor_1d(
    ctx: &DeviceContext,
    shards: &[SafeTensors],
    weight_map: &HashMap<String, usize>,
    name: &str,
    shape: &[usize],
) -> Result<DeviceVec> {
    let tensor = find_tensor(shards, weight_map, name)?;
    ensure_shape(&tensor, name, shape)?;
    DeviceVec::from_host(ctx, &tensor_bf16_cow(&tensor, name)?)
}

pub fn load_tensor_2d(
    ctx: &DeviceContext,
    shards: &[SafeTensors],
    weight_map: &HashMap<String, usize>,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<DeviceMatrix> {
    let tensor = find_tensor(shards, weight_map, name)?;
    ensure_shape(&tensor, name, &[rows, cols])?;
    DeviceMatrix::from_host(ctx, &tensor_bf16_cow(&tensor, name)?, rows, cols)
}

fn tensor_2d_dims(
    tensor: &safetensors::tensor::TensorView<'_>,
    name: &str,
) -> Result<(usize, usize)> {
    let shape = tensor.shape();
    anyhow::ensure!(
        shape.len() == 2,
        "Tensor '{name}' expected 2D, got shape {shape:?}"
    );
    Ok((shape[0], shape[1]))
}

fn check_row_range(name: &str, row_offset: usize, rows: usize, total_rows: usize) -> Result<()> {
    anyhow::ensure!(
        row_offset + rows <= total_rows,
        "2D row range out of bounds for '{name}': row_offset={row_offset} rows={rows} total_rows={total_rows}"
    );
    Ok(())
}

/// Reject a checkpoint whose full tensor shape disagrees with the config the
/// shard ranges were derived from, before any slice of it is trusted.
fn ensure_global_shape(name: &str, actual: (usize, usize), expected: (usize, usize)) -> Result<()> {
    anyhow::ensure!(
        actual == expected,
        "Tensor '{name}' has shape [{}, {}], expected [{}, {}]",
        actual.0,
        actual.1,
        expected.0,
        expected.1
    );
    Ok(())
}

/// Load one row range of a row-parallel 2D tensor. `global` is the
/// config-derived `(rows, cols)` of the full unsharded tensor; the header must
/// match it before the slice is taken.
pub fn load_tensor_2d_row_shard(
    ctx: &DeviceContext,
    shards: &[SafeTensors],
    weight_map: &HashMap<String, usize>,
    name: &str,
    row_offset: usize,
    rows: usize,
    global: (usize, usize),
) -> Result<DeviceMatrix> {
    let tensor = find_tensor(shards, weight_map, name)?;
    let (total_rows, cols) = tensor_2d_dims(&tensor, name)?;
    ensure_global_shape(name, (total_rows, cols), global)?;
    check_row_range(name, row_offset, rows, total_rows)?;
    let elems = tensor_bf16_cow(&tensor, name)?;
    let start = row_offset * cols;
    let end = (row_offset + rows) * cols;
    DeviceMatrix::from_host(ctx, &elems[start..end], rows, cols)
}

fn gather_cols(
    elems: &[bf16],
    rows: usize,
    total_cols: usize,
    col_offset: usize,
    take: usize,
) -> Vec<bf16> {
    let mut host = vec![bf16::ZERO; rows * take];
    for row in 0..rows {
        let src = row * total_cols + col_offset;
        let dst = row * take;
        host[dst..dst + take].copy_from_slice(&elems[src..src + take]);
    }
    host
}

/// Load one column range of a column-parallel 2D tensor. `global` is the
/// config-derived `(rows, cols)` of the full unsharded tensor; the header must
/// match it before the slice is taken.
pub fn load_tensor_2d_col_shard(
    ctx: &DeviceContext,
    shards: &[SafeTensors],
    weight_map: &HashMap<String, usize>,
    name: &str,
    col_offset: usize,
    cols: usize,
    global: (usize, usize),
) -> Result<DeviceMatrix> {
    let tensor = find_tensor(shards, weight_map, name)?;
    let (rows, total_cols) = tensor_2d_dims(&tensor, name)?;
    ensure_global_shape(name, (rows, total_cols), global)?;
    if col_offset + cols > total_cols {
        return Err(anyhow::anyhow!(
            "2D col shard out of bounds for '{}': col_offset={} cols={} total_cols={}",
            name,
            col_offset,
            cols,
            total_cols
        ));
    }
    let elems = tensor_bf16_cow(&tensor, name)?;
    let host = gather_cols(&elems, rows, total_cols, col_offset, cols);
    DeviceMatrix::from_host(ctx, &host, rows, cols)
}

/// Load a 2D tensor assembled from multiple row ranges of one source tensor,
/// stitched in `ranges` order: each entry is (row_offset, rows). `global` is
/// the config-derived `(rows, cols)` of the full source tensor; the header
/// must match it before any slice is taken.
pub fn load_tensor_2d_row_stitch(
    ctx: &DeviceContext,
    shards: &[SafeTensors],
    weight_map: &HashMap<String, usize>,
    name: &str,
    ranges: &[(usize, usize)],
    global: (usize, usize),
) -> Result<DeviceMatrix> {
    let tensor = find_tensor(shards, weight_map, name)?;
    let (total_rows, cols) = tensor_2d_dims(&tensor, name)?;
    ensure_global_shape(name, (total_rows, cols), global)?;
    let mut total = 0usize;
    for &(row_offset, rows) in ranges {
        check_row_range(name, row_offset, rows, total_rows)?;
        total += rows;
    }
    let elems = tensor_bf16_cow(&tensor, name)?;
    let mut host = Vec::with_capacity(total * cols);
    for &(row_offset, rows) in ranges {
        let start = row_offset * cols;
        host.extend_from_slice(&elems[start..start + rows * cols]);
    }
    DeviceMatrix::from_host(ctx, &host, total, cols)
}

/// Load a 1D BF16 tensor assembled from multiple element ranges of one source
/// tensor, stitched in `ranges` order: each entry is (offset, len) into the
/// flattened tensor. `shape` is the config-derived shape of the full source
/// tensor; the header must match it before any range is taken.
pub fn load_tensor_1d_stitch(
    ctx: &DeviceContext,
    shards: &[SafeTensors],
    weight_map: &HashMap<String, usize>,
    name: &str,
    ranges: &[(usize, usize)],
    shape: &[usize],
) -> Result<DeviceVec> {
    let tensor = find_tensor(shards, weight_map, name)?;
    ensure_shape(&tensor, name, shape)?;
    let elems = tensor_bf16_cow(&tensor, name)?;
    let mut total = 0usize;
    for &(offset, len) in ranges {
        if offset + len > elems.len() {
            return Err(anyhow::anyhow!(
                "1D stitch out of bounds for '{}': offset={} len={} total_len={}",
                name,
                offset,
                len,
                elems.len()
            ));
        }
        total += len;
    }
    let mut host = Vec::with_capacity(total);
    for &(offset, len) in ranges {
        host.extend_from_slice(&elems[offset..offset + len]);
    }
    DeviceVec::from_host(ctx, &host)
}

/// Load a 1D F32 element range to GPU (tensor-parallel shard of a 1D weight).
/// `global_len` is the config-derived length of the full unsharded tensor.
pub fn load_tensor_1d_f32_shard(
    ctx: &DeviceContext,
    shards: &[SafeTensors],
    weight_map: &HashMap<String, usize>,
    name: &str,
    offset: usize,
    len: usize,
    global_len: usize,
) -> Result<CudaSlice<f32>> {
    let tensor = find_tensor(shards, weight_map, name)?;
    ensure_shape(&tensor, name, &[global_len])?;
    let elems = tensor_f32_cow(&tensor, name)?;
    if offset + len > elems.len() {
        return Err(anyhow::anyhow!(
            "F32 1D shard out of bounds for '{}': offset={} len={} total_len={}",
            name,
            offset,
            len,
            elems.len()
        ));
    }
    upload_f32(ctx, name, &elems[offset..offset + len])
}

/// Load a 1D F32 tensor to GPU as CudaSlice<f32>; a BF16 vector is widened
/// (see [`tensor_f32_cow`]). For weights stored in float32 (e.g., A_log,
/// norm.weight in linear attention).
pub fn load_tensor_1d_f32(
    ctx: &DeviceContext,
    shards: &[SafeTensors],
    weight_map: &HashMap<String, usize>,
    name: &str,
    len: usize,
) -> Result<CudaSlice<f32>> {
    let tensor = find_tensor(shards, weight_map, name)?;
    ensure_shape(&tensor, name, &[len])?;
    let elems = tensor_f32_cow(&tensor, name)?;
    upload_f32(ctx, name, elems.as_ref())
}

fn upload_f32(ctx: &DeviceContext, name: &str, host: &[f32]) -> Result<CudaSlice<f32>> {
    ctx.stream
        .clone_htod(host)
        .map_err(|e| anyhow::anyhow!("H2D copy failed for '{name}': {e}"))
}

/// Load a 1D I64 tensor into a host `Vec<i64>`.
///
/// For small integer lookup tables that live on the host (e.g. EAGLE-3's `d2t`
/// draft→target vocab offset map), not weights destined for a GEMM.
pub fn load_tensor_i64_host(
    shards: &[SafeTensors],
    weight_map: &HashMap<String, usize>,
    name: &str,
) -> Result<Vec<i64>> {
    let tensor = find_tensor(shards, weight_map, name)?;

    if tensor.dtype() != Dtype::I64 {
        return Err(anyhow::anyhow!(
            "I64 tensor '{}': expected dtype I64, got {:?}",
            name,
            tensor.dtype()
        ));
    }
    if tensor.shape().len() != 1 {
        return Err(anyhow::anyhow!(
            "I64 tensor '{}': expected 1D, got shape {:?}",
            name,
            tensor.shape()
        ));
    }
    let data = tensor.data();
    if data.len() % 8 != 0 {
        return Err(anyhow::anyhow!(
            "I64 tensor '{}': data length {} not multiple of 8",
            name,
            data.len()
        ));
    }
    Ok(data
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&b| i64::from_le_bytes(b))
        .collect())
}

/// Load a 1D BOOL tensor into a host `Vec<bool>` (safetensors stores BOOL as one
/// byte per element, `0`/`1`). For mask tables like EAGLE-3's `t2d`.
pub fn load_tensor_bool_host(
    shards: &[SafeTensors],
    weight_map: &HashMap<String, usize>,
    name: &str,
) -> Result<Vec<bool>> {
    let tensor = find_tensor(shards, weight_map, name)?;
    if tensor.dtype() != Dtype::BOOL {
        return Err(anyhow::anyhow!(
            "BOOL tensor '{}': expected dtype BOOL, got {:?}",
            name,
            tensor.dtype()
        ));
    }
    if tensor.shape().len() != 1 {
        return Err(anyhow::anyhow!(
            "BOOL tensor '{}': expected 1D, got shape {:?}",
            name,
            tensor.shape()
        ));
    }
    Ok(tensor.data().iter().map(|&b| b != 0).collect())
}

/// Load shard info with fixup for mismatched shard filenames in index.json.
///
/// Some models (e.g., Qwen3.5) have index.json with shard filenames like
/// `model.safetensors-00001-of-00002.safetensors` while actual files are
/// `model-00001-of-00002.safetensors`. This function detects and fixes that.
pub fn load_shard_info_fixed(model_path: &str) -> Result<(Vec<String>, HashMap<String, usize>)> {
    let (mut shard_files, weight_map) = load_shard_info(model_path)?;

    for path in &mut shard_files {
        if !std::path::Path::new(path).exists() {
            // Try replacing "model.safetensors-" with "model-" in filename
            let filename = std::path::Path::new(path)
                .file_name()
                .unwrap()
                .to_str()
                .unwrap();
            if let Some(rest) = filename.strip_prefix("model.safetensors-") {
                let fixed = format!("{}/model-{}", model_path, rest);
                if std::path::Path::new(&fixed).exists() {
                    log::info!(
                        "Fixed shard path: {} -> {}",
                        filename,
                        std::path::Path::new(&fixed)
                            .file_name()
                            .unwrap()
                            .to_str()
                            .unwrap()
                    );
                    *path = fixed;
                    continue;
                }
            }
            return Err(anyhow::anyhow!("Shard file not found: {}", path));
        }
    }

    Ok((shard_files, weight_map))
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::collections::HashMap;

    use safetensors::Dtype;
    use safetensors::SafeTensors;
    use safetensors::tensor::TensorView;

    use super::ByteWeightStager;
    use super::DeviceContext;
    use super::load_tensor_1d;
    use super::load_tensor_1d_f32;
    use super::load_tensor_1d_f32_shard;
    use super::load_tensor_1d_stitch;
    use super::load_tensor_2d;
    use super::tensor_bf16_cow;
    use super::tensor_f32_cow;

    #[test]
    fn rank_stager_upload_at_writes_only_its_range() {
        let ctx = DeviceContext::new().expect("GPU required for staged upload tests");
        let mut stager = ByteWeightStager::for_rank(&ctx, 0).expect("rank stager");
        let len = (70 << 20) + 13;
        let mut dst = ctx.stream.alloc_zeros::<u8>(len).expect("alloc dst");
        let big: Vec<u8> = (0..(65 << 20) + 7).map(|i| (i % 251) as u8).collect();
        let small = [7u8, 8, 9];
        assert_eq!(stager.upload_at(&big, &mut dst, 5).expect("big upload"), 3);
        assert_eq!(
            stager.upload_at(&small, &mut dst, len - 3).expect("tail"),
            1
        );
        assert_eq!(stager.upload_at(&[], &mut dst, len).expect("empty"), 0);
        assert!(stager.upload_at(&small, &mut dst, len - 2).is_err());
        let host = ctx.stream.clone_dtoh(&dst).expect("read back");
        ctx.sync().expect("sync");
        let mut expected = vec![0u8; len];
        expected[5..5 + big.len()].copy_from_slice(&big);
        expected[len - 3..].copy_from_slice(&small);
        assert!(
            host == expected,
            "staged bytes differ from the expected layout"
        );
    }

    #[test]
    fn loads_name_the_tensor_that_disagrees_with_the_config() {
        let bytes = [0u8; 32];
        let tensors = [
            ("norm", Dtype::BF16, vec![4], 8),
            ("half", Dtype::F16, vec![4], 8),
            ("conv", Dtype::BF16, vec![2, 1, 4], 16),
            ("a_log", Dtype::F32, vec![4], 16),
            ("proj", Dtype::BF16, vec![2, 4], 16),
            ("half_proj", Dtype::F16, vec![2, 4], 16),
        ]
        .map(|(name, dtype, shape, len)| {
            (name, TensorView::new(dtype, shape, &bytes[..len]).unwrap())
        });
        let file = safetensors::serialize(tensors, None).unwrap();
        let shards = [SafeTensors::deserialize(&file).unwrap()];
        let map = HashMap::new();
        let ctx = DeviceContext::new().expect("GPU required for weight load tests");

        let vector = |name, shape: &[usize]| {
            load_tensor_1d(&ctx, &shards, &map, name, shape).map(|loaded| loaded.len)
        };
        assert_eq!(vector("norm", &[4]).unwrap(), 4);
        assert_eq!(vector("conv", &[2, 1, 4]).unwrap(), 8);
        let stitch = |shape: &[usize]| {
            load_tensor_1d_stitch(&ctx, &shards, &map, "conv", &[(0, 2), (4, 2)], shape)
                .map(|loaded| loaded.len)
        };
        assert_eq!(stitch(&[2, 1, 4]).unwrap(), 4);
        let floats = |len| load_tensor_1d_f32(&ctx, &shards, &map, "a_log", len).map(|v| v.len());
        assert_eq!(floats(4).unwrap(), 4);
        let float_shard = |global_len| {
            load_tensor_1d_f32_shard(&ctx, &shards, &map, "a_log", 2, 2, global_len)
                .map(|v| v.len())
        };
        assert_eq!(float_shard(4).unwrap(), 2);
        let matrix = |name, rows, cols| {
            load_tensor_2d(&ctx, &shards, &map, name, rows, cols).map(|m| m.rows * m.cols)
        };
        assert_eq!(matrix("proj", 2, 4).unwrap(), 8);

        for (name, result) in [
            ("norm", vector("norm", &[8])),
            ("half", vector("half", &[4])),
            ("conv", vector("conv", &[4, 1, 2])),
            ("conv", stitch(&[4, 1, 4])),
            ("a_log", floats(2)),
            ("a_log", float_shard(8)),
            ("proj", matrix("proj", 4, 2)),
            ("half_proj", matrix("half_proj", 2, 4)),
        ] {
            let error = result.expect_err("mismatch must be refused").to_string();
            assert!(error.contains(&format!("'{name}'")), "{error}");
        }
    }

    #[test]
    fn tensor_f32_cow_borrows_aligned_and_decodes_unaligned() {
        let vals: [u32; 4] = [0x3f80_0000, 0x0000_0001, 0xbf12_3456, 0x7f80_0001];
        let mut bytes = vec![0u8; vals.len() * 4 + 3];
        // A Vec<u8> base has no alignment guarantee; derive both offsets from
        // the actual address so each branch is forced deterministically.
        let base = bytes.as_ptr() as usize;
        let aligned_off = base.next_multiple_of(4) - base;
        for (off, expect_borrowed) in [(aligned_off, true), (aligned_off + 1, false)] {
            for (i, v) in vals.iter().enumerate() {
                bytes[off + i * 4..off + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            let view = TensorView::new(
                Dtype::F32,
                vec![vals.len()],
                &bytes[off..off + vals.len() * 4],
            )
            .unwrap();
            let cow = tensor_f32_cow(&view, "w").unwrap();
            assert_eq!(
                matches!(cow, Cow::Borrowed(_)),
                expect_borrowed,
                "off={off}"
            );
            let got: Vec<u32> = cow.iter().map(|f| f.to_bits()).collect();
            assert_eq!(got, vals, "off={off}");
        }
    }

    #[test]
    fn tensor_f32_cow_accepts_bf16_and_rejects_invalid_dtype_or_rank() {
        let bytes = vec![0u8; 8];
        let bf16_view = TensorView::new(Dtype::BF16, vec![4], &bytes).unwrap();
        assert!(tensor_f32_cow(&bf16_view, "w").is_ok());
        let f16_view = TensorView::new(Dtype::F16, vec![4], &bytes).unwrap();
        assert!(tensor_f32_cow(&f16_view, "w").is_err());
        let f32_2d_view = TensorView::new(Dtype::F32, vec![2, 1], &bytes).unwrap();
        assert!(tensor_f32_cow(&f32_2d_view, "w").is_err());
        let bf16_2d_view = TensorView::new(Dtype::BF16, vec![2, 2], &bytes).unwrap();
        assert!(tensor_f32_cow(&bf16_2d_view, "w").is_err());
    }

    #[test]
    fn tensor_bf16_cow_borrows_aligned_and_decodes_unaligned() {
        let vals: [u16; 4] = [0x3f80, 0x0001, 0xbf12, 0x7fff];
        let mut bytes = vec![0u8; vals.len() * 2 + 3];
        // A Vec<u8> base has no alignment guarantee; derive both offsets from
        // the actual address so each branch is forced deterministically.
        let base = bytes.as_ptr() as usize;
        let aligned_off = base.next_multiple_of(2) - base;
        for (off, expect_borrowed) in [(aligned_off, true), (aligned_off + 1, false)] {
            for (i, v) in vals.iter().enumerate() {
                bytes[off + i * 2..off + i * 2 + 2].copy_from_slice(&v.to_le_bytes());
            }
            let view = TensorView::new(
                Dtype::BF16,
                vec![vals.len()],
                &bytes[off..off + vals.len() * 2],
            )
            .unwrap();
            let cow = tensor_bf16_cow(&view, "w").unwrap();
            assert_eq!(
                matches!(cow, Cow::Borrowed(_)),
                expect_borrowed,
                "off={off}"
            );
            let got: Vec<u16> = cow.iter().map(|b| b.to_bits()).collect();
            assert_eq!(got, vals, "off={off}");
        }
    }
}
