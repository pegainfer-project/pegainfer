// The whole crate is gated: Qwen3.5 needs the Triton AOT kernels from
// `pegainfer-kernels/qwen35`, which need Python + Triton at build time.
// Without the feature this compiles to an empty crate so plain workspace
// builds stay Python-free.
// Submodule `use self::*` globs are the established module-tree convention.
#![allow(clippy::wildcard_imports)]
#![cfg(feature = "qwen35")]

mod batch_decode;
pub(crate) mod batch_decode_graph;
pub mod capacity;
pub(crate) mod config;
mod decode_buffers;
mod executor;
mod ffi;
mod flashinfer_gdn;
mod logprobs;
pub mod model_line;
mod offload;
mod ops;
mod prefill;
pub mod prefill_buffers;
mod prefix_cache;
pub(crate) mod recurrent;
pub(crate) mod recurrent_state;
mod scheduler;
#[cfg(test)]
mod test_fixture;
#[cfg(test)]
#[path = "../tests/common/mod.rs"]
mod test_fixture_common;
mod tp_executor;
mod unified_forward;
mod weights;

use std::path::Path;

use anyhow::Context;
use anyhow::Result;
use anyhow::anyhow;
pub use capacity::ServingCapacity;
pub(crate) use config::probe_config_json;
use log::info;
use log::warn;
pub use offload::DEFAULT_GDN_STAGING_SLOTS;
pub use offload::Qwen35OffloadOptions;
pub use offload::Qwen35P2pOptions;
use pegainfer_frontend::engine::Engine;
use pegainfer_frontend::engine::EngineInfo;
use pegainfer_frontend::engine::EngineLoadOptions;
use pegainfer_frontend::engine::EpBackend;
use pegainfer_frontend::engine::KvCapacity;
pub use scheduler::DEFAULT_MAX_PREFILL_TOKENS;
pub use scheduler::plan::StepCostModel;
pub use scheduler::plan::StepPolicy;

/// Default per-step decode width limit (64).
pub const DEFAULT_DECODE_WIDTH: usize = capacity::DEFAULT_DECODE_WIDTH;

/// Default single-GPU max resident requests (2 x 64 = 128).
pub const DEFAULT_SINGLE_GPU_MAX_RESIDENT: usize = capacity::DEFAULT_SINGLE_GPU_MAX_RESIDENT;

/// Current safe Qwen3.5 Shared-SM overlap admission cap.
///
/// Decode buckets above this value fall back to the prefill cuBLAS handle today.
/// Replaying decode while async prefill concurrently calls that same handle from
/// another stream relies on undocumented single-handle multi-stream behavior.
/// Keep overlap opt-in below this boundary until the larger decode buckets have
/// an independent per-stream handle/workspace route.
pub const MAX_SHARED_SM_DECODE_BATCH: usize = ops::GEMM_LT_MAX_N;
const _: () = assert!(MAX_SHARED_SM_DECODE_BATCH <= ops::GEMM_LT_MAX_N);

/// Low-level Qwen3.5 execution interface.
///
/// This is for model-local tests, debugging, and benchmarks. The root server
/// should use `start_engine` instead.
pub mod runtime {
    pub use crate::executor::DecodePlan;
    pub use crate::executor::DecodeRequestResult;
    pub use crate::executor::DecodeResult;
    pub use crate::executor::DecodeStepItem;
    pub use crate::executor::PrefillPlan;
    pub use crate::executor::PrefillRequestResult;
    pub use crate::executor::PrefillResult;
    pub use crate::executor::PrefillStepItem;
    pub use crate::executor::Qwen35Executor;
    pub use crate::executor::RequestId;
    pub use crate::scheduler::start_with_capacity;
    pub use crate::tp_executor::DropExpectation;
    pub use crate::tp_executor::Qwen35TpExecutor;
    pub use crate::weights::Qwen35Model;
}

/// Public operator surface used by Qwen3.5-local benches.
pub mod runtime_ops {
    pub use crate::ops::gated_delta_rule_prefill_chunkwise_into;
    pub use crate::ops::rms_norm_batch_offset_into;
    pub use crate::ops::rms_norm_offset_into;
}

/// How Qwen3.5 handles a prefill chunk that arrives while decode is active.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Qwen35DecodeOverlap {
    /// Preserve the serial Unified prefill-then-decode path.
    #[default]
    Off,
    /// Run prefill on a second CUDA stream while decode uses the model stream.
    SharedSm,
}

/// GDN prefill implementation requested when loading Qwen3.5.
#[derive(Clone, Copy, Debug, Eq, PartialEq, clap::ValueEnum)]
enum Qwen35GdnBackend {
    /// Use the existing Triton implementation, irrespective of linked candidates.
    Triton,
    /// Use the build-linked SM120/Hv32/TP1 candidate; unsupported loads fail.
    #[value(name = "flashinfer-candidate")]
    FlashInferCandidate,
}

impl std::fmt::Display for Qwen35GdnBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Triton => "triton",
            Self::FlashInferCandidate => "flashinfer-candidate",
        })
    }
}

/// TP decode runs CUDA Graphs when `cuda_graph` is set AND the rank-local
/// decode GQA group has a compiled kernel (`tp-design.md` P2c gate); otherwise
/// TP keeps the batched eager path.
pub fn start_engine(
    model_path: &Path,
    options: EngineLoadOptions,
    decode_width: usize,
    max_resident: usize,
    max_prefill_tokens: usize,
) -> Result<Engine> {
    start_engine_with_capacity_and_overlap(
        model_path,
        options,
        decode_width,
        max_resident,
        max_prefill_tokens,
        Qwen35DecodeOverlap::Off,
        0,
        0,
    )
}

#[derive(Clone, Debug)]
pub struct Qwen35LaunchOptions {
    /// CUDA device for single-GPU loads (must be 0 when `dp_size > 1`; ignored when `tp_size > 1` and `dp_size == 1`).
    device_ordinal: usize,
    /// Tensor-parallel world size per replica.
    tp_size: usize,
    /// Data-parallel replica count; multi-GPU launches partition `0..(tp_size * dp_size)`.
    dp_size: usize,
    /// TP decode captures CUDA Graphs when the rank-local decode GQA group has
    /// a compiled kernel; uncompiled groups stay on the eager path.
    cuda_graph: bool,
    /// Per-step decode width (1..=64, default 64).
    decode_width: usize,
    /// Max resident requests per instance (single-GPU default 128, TP default 64).
    max_resident: usize,
    /// Serving context ceiling in tokens; `None` keeps the checkpoint's
    /// `max_position_embeddings`. The ceiling sizes the minimum KV reservation,
    /// the executable context limit, and the advertised `max_model_len`.
    max_model_len: Option<usize>,
    max_prefill_tokens: usize,
    gdn_backend: Qwen35GdnBackend,
    prefix_cache_mib: usize,
    snapshot_host_mib: usize,
    step_policy: StepPolicy,
    offload: Option<Qwen35OffloadOptions>,
}

impl Qwen35LaunchOptions {
    /// Configure the runtime and optional per-rank snapshot budget.
    pub fn new(
        device_ordinal: usize,
        tp_size: usize,
        cuda_graph: bool,
        decode_width: usize,
        max_resident: usize,
        max_prefill_tokens: usize,
        prefix_cache_mib: usize,
    ) -> Self {
        Self {
            device_ordinal,
            tp_size,
            dp_size: 1,
            cuda_graph,
            decode_width,
            max_resident,
            max_model_len: None,
            max_prefill_tokens,
            prefix_cache_mib,
            snapshot_host_mib: 0,
            gdn_backend: Qwen35GdnBackend::Triton,
            step_policy: StepPolicy::Fixed,
            offload: None,
        }
    }

    /// Cap the served context below the checkpoint's `max_position_embeddings`
    /// so a short-context deployment keeps its KV reservation small. The value
    /// must be positive and no larger than the checkpoint ceiling.
    #[must_use]
    pub fn with_max_model_len(mut self, max_model_len: usize) -> Self {
        self.max_model_len = Some(max_model_len);
        self
    }

    /// Enable external hybrid KV + GDN offload over `PegaflowHost`.
    #[must_use]
    pub fn with_offload(mut self, offload: Qwen35OffloadOptions) -> Self {
        self.offload = Some(offload);
        self
    }

    #[must_use]
    pub fn with_dp_size(mut self, dp_size: usize) -> Self {
        self.dp_size = dp_size;
        self
    }

    #[must_use]
    pub fn with_step_policy(mut self, step_policy: StepPolicy) -> Self {
        self.step_policy = step_policy;
        self
    }

    /// Optional pinned-host snapshot budget in MiB. Requires a non-zero
    /// `prefix_cache_mib`; zero disables the host tier.
    #[must_use]
    pub fn with_snapshot_host_mib(mut self, snapshot_host_mib: usize) -> Self {
        self.snapshot_host_mib = snapshot_host_mib;
        self
    }

    pub(crate) fn replica_device_ordinals(&self) -> Result<Vec<Vec<usize>>> {
        anyhow::ensure!(self.tp_size >= 1, "Qwen3.5 tp_size must be >= 1");
        anyhow::ensure!(self.dp_size >= 1, "Qwen3.5 dp_size must be >= 1");
        if self.dp_size > 1 {
            anyhow::ensure!(
                self.device_ordinal == 0,
                "--device-ordinal cannot be combined with --dp-size > 1; multi-replica launch uses devices 0..(tp_size * dp_size)"
            );
        }
        let total_gpus = self
            .tp_size
            .checked_mul(self.dp_size)
            .ok_or_else(|| anyhow!("Qwen3.5 tp_size * dp_size overflows usize"))?;
        if self.tp_size == 1 && self.dp_size == 1 {
            anyhow::ensure!(
                self.device_ordinal < tp_executor::TRITON_AOT_DEVICE_TABLE_LEN,
                "Qwen3.5 CUDA ordinal {} exceeds the Triton AOT device table bound {}",
                self.device_ordinal,
                tp_executor::TRITON_AOT_DEVICE_TABLE_LEN
            );
            return Ok(vec![vec![self.device_ordinal]]);
        }
        anyhow::ensure!(
            total_gpus <= tp_executor::TRITON_AOT_DEVICE_TABLE_LEN,
            "Qwen3.5 launch requires {total_gpus} CUDA devices (tp_size={} x dp_size={}), exceeding the Triton AOT device table bound {}",
            self.tp_size,
            self.dp_size,
            tp_executor::TRITON_AOT_DEVICE_TABLE_LEN
        );
        Ok((0..self.dp_size)
            .map(|dp_rank| {
                let start = dp_rank * self.tp_size;
                (start..start + self.tp_size).collect()
            })
            .collect())
    }
}

fn validate_visible_cuda_devices(
    replica_ordinals: &[Vec<usize>],
    tp_size: usize,
    dp_size: usize,
) -> Result<()> {
    let max_ordinal = replica_ordinals
        .iter()
        .flatten()
        .copied()
        .max()
        .expect("validated replica_ordinals must be non-empty");
    // `cuDeviceGetCount` requires the CUDA driver to be initialized; `init` is
    // idempotent and process-wide.
    cudarc::driver::result::init().map_err(|err| {
        anyhow!("CUDA driver init failed before Qwen3.5 launch (tp_size={tp_size}, dp_size={dp_size}): {err:?}")
    })?;
    let visible_devices = cudarc::driver::result::device::get_count().map_err(|err| {
        anyhow!("failed to query visible CUDA device count for Qwen3.5 launch: {err:?}")
    })?;
    let visible_devices = usize::try_from(visible_devices).unwrap_or(0);
    anyhow::ensure!(
        max_ordinal < visible_devices,
        "Qwen3.5 launch (tp_size={tp_size}, dp_size={dp_size}) requires CUDA device ordinal {max_ordinal}, but only {visible_devices} CUDA device(s) are visible"
    );
    Ok(())
}

fn shutdown_engines(engines: Vec<Engine>) {
    // Only called on startup failure before any request has been submitted, so
    // every started scheduler is idle on channel recv and exits immediately
    // once its handle is dropped. Drop all handles first so replicas drain in
    // parallel, then join each thread to release GPU memory before returning.
    let joins: Vec<_> = engines
        .into_iter()
        .flat_map(|engine| engine.schedulers)
        .map(|scheduler| {
            drop(scheduler.handle);
            scheduler.join
        })
        .collect();
    for join in joins {
        if join.join().is_err() {
            warn!("Qwen3.5 DP replica scheduler thread panicked during startup rollback");
        }
    }
}

fn merge_engine_infos(infos: &[EngineInfo]) -> Result<EngineInfo> {
    let first = infos
        .first()
        .ok_or_else(|| anyhow!("Qwen3.5 multi-replica launch produced no engine info"))?;
    let mut servable_len = first.servable_len;
    let mut kv_capacity = first.kv_capacity;
    let features = first.features;
    let mut max_num_seqs = first.max_num_seqs;
    for (dp_rank, info) in infos.iter().enumerate().skip(1) {
        anyhow::ensure!(
            features == info.features,
            "Qwen3.5 DP replica {dp_rank} features {:?} do not match replica 0 {features:?}",
            info.features
        );
        servable_len = match (servable_len, info.servable_len) {
            (Some(cur), Some(next)) => Some(cur.min(next)),
            (None, _) | (_, None) => None,
        };
        kv_capacity = match (kv_capacity, info.kv_capacity) {
            (Some(cur), Some(next)) => {
                anyhow::ensure!(
                    cur.block_size == next.block_size,
                    "Qwen3.5 DP replica {dp_rank} KV block_size {} does not match replica 0 block_size {}",
                    next.block_size,
                    cur.block_size
                );
                Some(KvCapacity {
                    total_blocks: cur.total_blocks.min(next.total_blocks),
                    block_size: cur.block_size,
                })
            }
            (None, _) | (_, None) => None,
        };
        max_num_seqs = match (max_num_seqs, info.max_num_seqs) {
            (Some(cur), Some(next)) => Some(cur.min(next)),
            (None, _) | (_, None) => None,
        };
    }
    Ok(EngineInfo {
        servable_len,
        kv_capacity,
        features,
        max_num_seqs,
    })
}

fn merge_replica_engines(replicas: Vec<Engine>) -> Result<Engine> {
    let infos: Vec<EngineInfo> = replicas.iter().map(|engine| engine.info).collect();
    let info = match merge_engine_infos(&infos) {
        Ok(info) => info,
        Err(err) => {
            shutdown_engines(replicas);
            return Err(err);
        }
    };
    let mut schedulers = Vec::with_capacity(replicas.len());
    for replica in replicas {
        schedulers.extend(replica.schedulers);
    }
    Ok(Engine::new(schedulers, info, None))
}

#[allow(clippy::too_many_arguments)]
fn validate_replica_launch(
    decode_width: usize,
    max_resident: usize,
    max_model_len: Option<usize>,
    max_prefill_tokens: usize,
    tp_world_size: usize,
    enable_cuda_graph: bool,
    decode_overlap: Qwen35DecodeOverlap,
    gdn_backend: Qwen35GdnBackend,
    prefix_cache_mib: usize,
    snapshot_host_mib: usize,
    step_policy: StepPolicy,
    offload: Option<&Qwen35OffloadOptions>,
) -> Result<(usize, usize)> {
    check_launch(
        decode_width,
        max_resident,
        max_model_len,
        max_prefill_tokens,
        tp_world_size,
        decode_overlap,
        snapshot_host_mib,
        step_policy,
        offload,
    )?;
    let prefix_snapshot_bytes = prefix_cache_mib
        .checked_mul(1024 * 1024)
        .ok_or_else(|| anyhow!("Qwen3.5 prefix-cache MiB budget overflows usize"))?;
    let host_snapshot_bytes = snapshot_host_mib
        .checked_mul(1024 * 1024)
        .ok_or_else(|| anyhow!("Qwen3.5 host-snapshot MiB budget overflows usize"))?;
    anyhow::ensure!(
        host_snapshot_bytes == 0 || prefix_snapshot_bytes > 0,
        "Qwen3.5 host snapshot budget requires --qwen35-prefix-cache-mib > 0"
    );
    if tp_world_size > 1 {
        anyhow::ensure!(
            gdn_backend == Qwen35GdnBackend::Triton,
            "Qwen3.5 flashinfer-candidate requires TP world_size=1"
        );
    } else {
        anyhow::ensure!(
            enable_cuda_graph,
            "Qwen3.5 decode always captures CUDA Graphs; --cuda-graph=false is not supported"
        );
    }
    Ok((prefix_snapshot_bytes, host_snapshot_bytes))
}

#[allow(clippy::needless_pass_by_value)]
pub fn launch_with_options(
    model_path: &Path,
    options: Qwen35LaunchOptions,
    decode_overlap: Qwen35DecodeOverlap,
) -> Result<Engine> {
    let replica_ordinals = options.replica_device_ordinals()?;
    let (prefix_snapshot_bytes, _) = validate_replica_launch(
        options.decode_width,
        options.max_resident,
        options.max_model_len,
        options.max_prefill_tokens,
        options.tp_size,
        options.cuda_graph,
        decode_overlap,
        options.gdn_backend,
        options.prefix_cache_mib,
        options.snapshot_host_mib,
        options.step_policy,
        options.offload.as_ref(),
    )?;
    validate_visible_cuda_devices(&replica_ordinals, options.tp_size, options.dp_size)?;

    if let Some(offload_opts) = options.offload.as_ref() {
        return launch_single_gpu_replicas_with_offload(
            model_path,
            &replica_ordinals,
            &options,
            offload_opts,
            prefix_snapshot_bytes,
        );
    }

    if replica_ordinals.len() == 1 {
        let device_ordinals = replica_ordinals
            .into_iter()
            .next()
            .expect("single replica must have device ordinals");
        return start_engine_with_backend(
            model_path,
            EngineLoadOptions {
                enable_cuda_graph: options.cuda_graph,
                device_ordinals,
                parallel_config: None,
                ep_backend: EpBackend::Nccl,
                seed: 42,
            },
            options.decode_width,
            options.max_resident,
            options.max_model_len,
            options.max_prefill_tokens,
            decode_overlap,
            options.gdn_backend,
            options.prefix_cache_mib,
            options.snapshot_host_mib,
            options.step_policy,
            None,
        );
    }

    info!(
        "Launching Qwen3.5 data-parallel replicas: tp_size={}, dp_size={}, devices={:?}",
        options.tp_size, options.dp_size, replica_ordinals
    );
    let mut replicas = Vec::with_capacity(replica_ordinals.len());
    for (dp_rank, device_ordinals) in replica_ordinals.into_iter().enumerate() {
        let ordinals_label = format!("{device_ordinals:?}");
        match start_engine_with_backend(
            model_path,
            EngineLoadOptions {
                enable_cuda_graph: options.cuda_graph,
                device_ordinals,
                parallel_config: None,
                ep_backend: EpBackend::Nccl,
                seed: 42,
            },
            options.decode_width,
            options.max_resident,
            options.max_model_len,
            options.max_prefill_tokens,
            decode_overlap,
            options.gdn_backend,
            options.prefix_cache_mib,
            options.snapshot_host_mib,
            options.step_policy,
            Some(dp_rank),
        ) {
            Ok(engine) => replicas.push(engine),
            Err(err) => {
                shutdown_engines(replicas);
                return Err(err).with_context(|| {
                    format!(
                        "failed to launch Qwen3.5 DP replica {dp_rank} on CUDA devices {ordinals_label}"
                    )
                });
            }
        }
    }
    merge_replica_engines(replicas)
}

fn launch_single_gpu_replicas_with_offload(
    model_path: &Path,
    replica_ordinals: &[Vec<usize>],
    options: &Qwen35LaunchOptions,
    offload_opts: &Qwen35OffloadOptions,
    prefix_snapshot_bytes: usize,
) -> Result<Engine> {
    let model_path_str = model_path
        .to_str()
        .ok_or_else(|| anyhow!("model path must be valid UTF-8"))?;
    let multi_dp = replica_ordinals.len() > 1;
    if multi_dp {
        info!(
            "Launching Qwen3.5 data-parallel replicas with hybrid KV+GDN offload: tp_size={}, dp_size={}, devices={:?}",
            options.tp_size, options.dp_size, replica_ordinals
        );
    }

    let checkpoint_id = weights::Qwen35Model::checkpoint_fingerprint_from_dir(model_path_str)?;
    let mut backends = Vec::with_capacity(replica_ordinals.len());
    let mut rank_inits = Vec::with_capacity(replica_ordinals.len());
    for (dp_rank, ordinals) in replica_ordinals.iter().enumerate() {
        let device_ordinal = ordinals[0];
        let model = weights::Qwen35Model::from_safetensors_with_runtime_and_capacity(
            model_path_str,
            weights::ModelRuntimeConfig {
                enable_cuda_graph: options.cuda_graph,
                device_ordinal,
                gdn_backend: options.gdn_backend,
                tensor_parallel: None,
                prefix_snapshot_bytes,
                offload_staging_slots: offload_opts.staging_slots,
            },
            options.decode_width,
            options.max_resident,
            options.max_model_len,
        )?;
        // `check_launch` refuses a snapshot host tier next to the offload.
        let backend = scheduler::SingleGpuBackend::new(
            model,
            options.max_prefill_tokens,
            Qwen35DecodeOverlap::Off,
            0,
        )?;
        let init =
            backend.build_offload_rank_init(dp_rank, offload_opts.staging_slots, &checkpoint_id)?;
        backends.push(backend);
        rank_inits.push(init);
    }

    let runtime = offload::store_runtime_handle();
    let rank_offloads = offload::build_offload_stores(offload_opts, rank_inits, &runtime)?;
    for (backend, rank_offload) in backends.iter_mut().zip(rank_offloads) {
        backend.attach_offload(rank_offload);
    }

    let mut replicas = Vec::with_capacity(backends.len());
    for (dp_rank, backend) in backends.into_iter().enumerate() {
        match scheduler::start_single_backend(
            backend,
            42,
            options.max_prefill_tokens,
            options.step_policy,
            multi_dp.then_some(dp_rank),
        ) {
            Ok(engine) => replicas.push(engine),
            Err(err) => {
                shutdown_engines(replicas);
                return Err(err)
                    .with_context(|| format!("failed to start Qwen3.5 offload replica {dp_rank}"));
            }
        }
    }
    if replicas.len() == 1 {
        Ok(replicas
            .into_iter()
            .next()
            .expect("single offload replica must exist"))
    } else {
        merge_replica_engines(replicas)
    }
}

/// Launch rules every caller meets. The CLI checks them before anything loads,
/// and the launch checks them again for callers that skip the CLI.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_launch(
    decode_width: usize,
    max_resident: usize,
    max_model_len: Option<usize>,
    max_prefill_tokens: usize,
    tp_world_size: usize,
    decode_overlap: Qwen35DecodeOverlap,
    snapshot_host_mib: usize,
    step_policy: StepPolicy,
    offload: Option<&Qwen35OffloadOptions>,
) -> Result<()> {
    ServingCapacity::validate_request(decode_width, max_resident, tp_world_size)?;
    if let Some(max_model_len) = max_model_len {
        anyhow::ensure!(
            max_model_len > 0,
            "Qwen3.5 --max-model-len must be at least 1, got {max_model_len}"
        );
    }
    anyhow::ensure!(
        max_prefill_tokens > 0,
        "Qwen3.5 --max-prefill-tokens must be at least 1, got {max_prefill_tokens}"
    );
    if let StepPolicy::StallBounded {
        max_stall_us,
        cost_model,
    } = step_policy
    {
        anyhow::ensure!(
            max_stall_us > 0,
            "Qwen3.5 --qwen35-prefill-stall-ms must be at least 1, got 0"
        );
        anyhow::ensure!(
            cost_model.us_per_prefill_row > 0,
            "Qwen3.5 step cost model requires a positive prefill slope"
        );
        let min_stall_us = cost_model.min_reachable_stall_us();
        anyhow::ensure!(
            max_stall_us >= min_stall_us,
            "Qwen3.5 --qwen35-prefill-stall-ms must be at least {} ms to cover one prefill row alongside one active decoder; a mixed prefill+decode step cannot stall less than {min_stall_us} us, got {max_stall_us} us",
            min_stall_us.div_ceil(1_000)
        );
        anyhow::ensure!(
            decode_overlap == Qwen35DecodeOverlap::Off,
            "Qwen3.5 --qwen35-prefill-stall-ms cannot be combined with --decode-overlap=stream"
        );
    }
    if let Some(offload) = offload {
        offload.validate()?;
        anyhow::ensure!(
            tp_world_size == 1,
            "Qwen3.5 --kv-offload currently requires --tp-size=1"
        );
        anyhow::ensure!(
            decode_overlap == Qwen35DecodeOverlap::Off,
            "Qwen3.5 --kv-offload currently requires --decode-overlap=off"
        );
        // Both tiers would pin a copy of the same snapshots.
        anyhow::ensure!(
            snapshot_host_mib == 0,
            "Qwen3.5 --kv-offload already keeps prefix snapshots in host memory and cannot be combined with --qwen35-snapshot-host-mib; remove one of them"
        );
    }
    if decode_overlap == Qwen35DecodeOverlap::SharedSm {
        anyhow::ensure!(
            decode_width <= MAX_SHARED_SM_DECODE_BATCH,
            "Qwen3.5 --decode-overlap=stream requires --decode-width <= {MAX_SHARED_SM_DECODE_BATCH}, got {decode_width}; larger decode buckets still fall back to the prefill GEMM handle"
        );
    }
    if tp_world_size > 1 {
        anyhow::ensure!(
            decode_overlap == Qwen35DecodeOverlap::Off,
            "Qwen3.5 --decode-overlap is single-GPU only; tensor parallelism has no prefill/decode overlap"
        );
    }
    Ok(())
}

pub fn start_engine_with_capacity_and_overlap(
    model_path: &Path,
    options: EngineLoadOptions,
    decode_width: usize,
    max_resident: usize,
    max_prefill_tokens: usize,
    decode_overlap: Qwen35DecodeOverlap,
    prefix_cache_mib: usize,
    snapshot_host_mib: usize,
) -> Result<Engine> {
    start_engine_with_backend(
        model_path,
        options,
        decode_width,
        max_resident,
        None,
        max_prefill_tokens,
        decode_overlap,
        Qwen35GdnBackend::Triton,
        prefix_cache_mib,
        snapshot_host_mib,
        StepPolicy::Fixed,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn start_engine_with_backend(
    model_path: &Path,
    options: EngineLoadOptions,
    decode_width: usize,
    max_resident: usize,
    max_model_len: Option<usize>,
    max_prefill_tokens: usize,
    decode_overlap: Qwen35DecodeOverlap,
    gdn_backend: Qwen35GdnBackend,
    prefix_cache_mib: usize,
    snapshot_host_mib: usize,
    step_policy: StepPolicy,
    dp_rank: Option<usize>,
) -> Result<Engine> {
    let EngineLoadOptions {
        enable_cuda_graph,
        device_ordinals,
        seed,
        ..
    } = options;
    let tp_world_size = device_ordinals.len().max(1);
    let (prefix_snapshot_bytes, host_snapshot_bytes) = validate_replica_launch(
        decode_width,
        max_resident,
        max_model_len,
        max_prefill_tokens,
        tp_world_size,
        enable_cuda_graph,
        decode_overlap,
        gdn_backend,
        prefix_cache_mib,
        snapshot_host_mib,
        step_policy,
        None,
    )?;
    if tp_world_size > 1 {
        let model_path = model_path
            .to_str()
            .ok_or_else(|| anyhow!("model path must be valid UTF-8"))?;
        return scheduler::start_tp_with_capacity(
            model_path,
            seed,
            &device_ordinals,
            decode_width,
            max_resident,
            max_model_len,
            max_prefill_tokens,
            enable_cuda_graph,
            prefix_snapshot_bytes,
            step_policy,
            dp_rank,
            host_snapshot_bytes,
        );
    }

    let device_ordinal = match device_ordinals.as_slice() {
        [] => 0,
        [device_ordinal] => *device_ordinal,
        ordinals => {
            return Err(anyhow!(
                "Qwen3.5 engine supports exactly one CUDA device, got {}",
                ordinals.len()
            ));
        }
    };
    let model_path = model_path
        .to_str()
        .ok_or_else(|| anyhow!("model path must be valid UTF-8"))?;
    let model = weights::Qwen35Model::from_safetensors_with_runtime_and_capacity(
        model_path,
        weights::ModelRuntimeConfig {
            enable_cuda_graph,
            device_ordinal,
            gdn_backend,
            tensor_parallel: None,
            prefix_snapshot_bytes,
            offload_staging_slots: 0,
        },
        decode_width,
        max_resident,
        max_model_len,
    )?;
    let snapshot_bytes_per_slot =
        crate::recurrent_state::bytes_per_request(model.config(), model.geometry);
    let host_slot_count =
        crate::recurrent_state::host_snapshot_slots(host_snapshot_bytes, snapshot_bytes_per_slot)?;
    scheduler::start_with_capacity_and_overlap(
        model,
        seed,
        max_prefill_tokens,
        decode_overlap,
        step_policy,
        dp_rank,
        host_slot_count,
    )
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use pegainfer_frontend::engine::EngineInfo;
    use pegainfer_frontend::engine::EngineLoadOptions;
    use pegainfer_frontend::engine::EpBackend;
    use pegainfer_frontend::engine::KvCapacity;
    use pegainfer_frontend::engine::RequestFeatures;

    use super::Qwen35DecodeOverlap;
    use super::Qwen35GdnBackend;
    use super::Qwen35LaunchOptions;
    use super::StepCostModel;
    use super::StepPolicy;
    use super::check_launch;
    use super::merge_engine_infos;
    use super::start_engine_with_backend;
    use super::start_engine_with_capacity_and_overlap;

    fn start_with_step_policy(
        max_batch: usize,
        decode_overlap: Qwen35DecodeOverlap,
        step_policy: StepPolicy,
    ) -> anyhow::Result<crate::Engine> {
        start_engine_with_backend(
            Path::new("unused-model-path"),
            EngineLoadOptions {
                enable_cuda_graph: false,
                device_ordinals: vec![0],
                parallel_config: None,
                ep_backend: EpBackend::Nccl,
                seed: 42,
            },
            max_batch,
            max_batch,
            None,
            1_024,
            decode_overlap,
            Qwen35GdnBackend::Triton,
            0,
            0,
            step_policy,
            None,
        )
    }

    #[test]
    fn launch_options_reject_zero_tp_size() {
        let options = Qwen35LaunchOptions {
            device_ordinal: 3,
            tp_size: 0,
            dp_size: 1,
            cuda_graph: false,
            decode_width: 1,
            max_resident: 1,
            max_model_len: None,
            max_prefill_tokens: 1,
            gdn_backend: Qwen35GdnBackend::Triton,
            prefix_cache_mib: 0,
            snapshot_host_mib: 0,
            step_policy: StepPolicy::Fixed,
            offload: None,
        };

        let err = options.replica_device_ordinals().unwrap_err().to_string();
        assert!(err.contains("tp_size must be >= 1"));
    }

    #[test]
    fn launch_options_reject_zero_dp_size() {
        let options = Qwen35LaunchOptions::new(0, 1, true, 4, 4, 1_024, 0).with_dp_size(0);
        let err = options.replica_device_ordinals().unwrap_err().to_string();
        assert!(err.contains("dp_size must be >= 1"), "{err}");
    }

    #[test]
    fn launch_options_reject_nonzero_device_ordinal_with_dp() {
        let options = Qwen35LaunchOptions::new(3, 1, true, 4, 4, 1_024, 0).with_dp_size(2);
        let err = options.replica_device_ordinals().unwrap_err().to_string();
        assert!(err.contains("--device-ordinal"), "{err}");
    }

    #[test]
    fn launch_options_partition_tp_x_dp_devices() {
        let single = Qwen35LaunchOptions::new(3, 1, true, 4, 4, 1_024, 0);
        assert_eq!(single.replica_device_ordinals().unwrap(), vec![vec![3]]);

        let dp8 = Qwen35LaunchOptions::new(0, 1, true, 4, 4, 1_024, 0).with_dp_size(8);
        assert_eq!(
            dp8.replica_device_ordinals().unwrap(),
            vec![
                vec![0],
                vec![1],
                vec![2],
                vec![3],
                vec![4],
                vec![5],
                vec![6],
                vec![7],
            ]
        );

        let tp2_dp4 = Qwen35LaunchOptions::new(0, 2, true, 4, 4, 1_024, 0).with_dp_size(4);
        assert_eq!(
            tp2_dp4.replica_device_ordinals().unwrap(),
            vec![vec![0, 1], vec![2, 3], vec![4, 5], vec![6, 7]]
        );
    }

    #[test]
    fn launch_options_reject_devices_past_triton_aot_table() {
        let too_many = Qwen35LaunchOptions::new(0, 4, true, 4, 4, 1_024, 0).with_dp_size(5);
        let err = too_many.replica_device_ordinals().unwrap_err().to_string();
        assert!(err.contains("Triton AOT device table bound"), "{err}");

        let single_oob = Qwen35LaunchOptions::new(16, 1, true, 4, 4, 1_024, 0);
        let err = single_oob
            .replica_device_ordinals()
            .unwrap_err()
            .to_string();
        assert!(err.contains("Triton AOT device table bound"), "{err}");
    }

    #[test]
    fn merge_engine_infos_takes_conservative_minimum_and_checks_block_size() {
        let merged = merge_engine_infos(&[
            EngineInfo {
                servable_len: Some(32_768),
                kv_capacity: Some(KvCapacity {
                    total_blocks: 2048,
                    block_size: 16,
                }),
                features: RequestFeatures::ALL,
                max_num_seqs: Some(128),
            },
            EngineInfo {
                servable_len: Some(16_384),
                kv_capacity: Some(KvCapacity {
                    total_blocks: 1024,
                    block_size: 16,
                }),
                features: RequestFeatures::ALL,
                max_num_seqs: Some(64),
            },
        ])
        .expect("matching block sizes should merge");
        assert_eq!(merged.servable_len, Some(16_384));
        let kv = merged.kv_capacity.expect("merged kv capacity");
        assert_eq!(kv.total_blocks, 1024);
        assert_eq!(kv.block_size, 16);
        assert_eq!(merged.features, RequestFeatures::ALL);
        assert_eq!(merged.max_num_seqs, Some(64));

        let err = merge_engine_infos(&[
            EngineInfo {
                servable_len: Some(16_384),
                kv_capacity: Some(KvCapacity {
                    total_blocks: 1024,
                    block_size: 16,
                }),
                features: RequestFeatures::ALL,
                max_num_seqs: Some(64),
            },
            EngineInfo {
                servable_len: Some(16_384),
                kv_capacity: Some(KvCapacity {
                    total_blocks: 1024,
                    block_size: 32,
                }),
                features: RequestFeatures::ALL,
                max_num_seqs: Some(64),
            },
        ])
        .unwrap_err()
        .to_string();
        assert!(err.contains("block_size"), "{err}");

        let err = merge_engine_infos(&[
            EngineInfo {
                servable_len: Some(16_384),
                kv_capacity: Some(KvCapacity {
                    total_blocks: 1024,
                    block_size: 16,
                }),
                features: RequestFeatures::ALL,
                max_num_seqs: Some(64),
            },
            EngineInfo {
                servable_len: Some(16_384),
                kv_capacity: Some(KvCapacity {
                    total_blocks: 1024,
                    block_size: 16,
                }),
                features: RequestFeatures::default(),
                max_num_seqs: Some(64),
            },
        ])
        .unwrap_err()
        .to_string();
        assert!(err.contains("features"), "{err}");
    }

    #[test]
    fn launch_options_default_step_policy_is_fixed() {
        let options = Qwen35LaunchOptions::new(0, 1, true, 4, 4, 1_024, 0);
        assert_eq!(options.step_policy, StepPolicy::Fixed);

        let tp_options = Qwen35LaunchOptions::new(0, 2, false, 4, 4, 1_024, 0);
        assert_eq!(tp_options.step_policy, StepPolicy::Fixed);

        let options = options.with_step_policy(StepPolicy::stall_bounded_ms(60));
        assert_eq!(options.step_policy, StepPolicy::stall_bounded_ms(60));
    }

    #[test]
    fn tp_rejects_decode_overlap_before_loading_model() {
        let err = start_engine_with_capacity_and_overlap(
            Path::new("unused-model-path"),
            EngineLoadOptions {
                enable_cuda_graph: false,
                device_ordinals: vec![0, 1],
                parallel_config: None,
                ep_backend: EpBackend::Nccl,
                seed: 42,
            },
            1,
            1,
            1,
            Qwen35DecodeOverlap::SharedSm,
            0,
            0,
        )
        .err()
        .expect("decode-overlap validation should reject TP launch")
        .to_string();

        assert!(err.contains("single-GPU only"));
    }

    #[test]
    fn rejects_zero_prefill_budget_before_loading_model() {
        let err = start_engine_with_capacity_and_overlap(
            Path::new("unused-model-path"),
            EngineLoadOptions {
                enable_cuda_graph: false,
                device_ordinals: vec![0],
                parallel_config: None,
                ep_backend: EpBackend::Nccl,
                seed: 42,
            },
            1,
            1,
            0,
            Qwen35DecodeOverlap::Off,
            0,
            0,
        )
        .err()
        .expect("zero prefill budget should reject the launch")
        .to_string();

        assert!(err.contains("at least 1"));
    }

    #[test]
    fn rejects_zero_stall_bound_before_loading_model() {
        let err = start_with_step_policy(
            1,
            Qwen35DecodeOverlap::Off,
            StepPolicy::StallBounded {
                max_stall_us: 0,
                cost_model: StepCostModel::H20_QWEN35_4B,
            },
        )
        .err()
        .expect("zero stall bound should reject the launch")
        .to_string();

        assert!(
            err.contains("--qwen35-prefill-stall-ms must be at least 1, got 0"),
            "{err}"
        );
    }

    #[test]
    fn rejects_unreachable_stall_bound_before_loading_model() {
        for stall_ms in [1, 11] {
            let err = start_with_step_policy(
                1,
                Qwen35DecodeOverlap::Off,
                StepPolicy::stall_bounded_ms(stall_ms),
            )
            .err()
            .expect("an unreachable stall bound should reject the launch")
            .to_string();

            assert!(err.contains("at least 12 ms"), "{err}");
        }
    }

    #[test]
    fn accepts_reachable_stall_bound_before_loading_model() {
        for stall_ms in [12, 60] {
            check_launch(
                1,
                1,
                None,
                1_024,
                1,
                Qwen35DecodeOverlap::Off,
                0,
                StepPolicy::stall_bounded_ms(stall_ms),
                None,
            )
            .expect("a stall bound at or above the keepalive floor should launch");
        }
    }

    #[test]
    fn rejects_zero_cost_model_slope_before_loading_model() {
        let err = start_with_step_policy(
            1,
            Qwen35DecodeOverlap::Off,
            StepPolicy::StallBounded {
                max_stall_us: 60_000,
                cost_model: StepCostModel {
                    base_us: 7_000,
                    us_per_prefill_prompt: 4_800,
                    us_per_prefill_row: 0,
                    us_per_decode_row: 100,
                    us_per_million_attn_pairs: 1_930,
                },
            },
        )
        .err()
        .expect("a zero prefill slope should reject the launch")
        .to_string();

        assert!(err.contains("positive prefill slope"), "{err}");
    }

    #[test]
    fn rejects_stall_bound_with_stream_overlap_before_loading_model() {
        let err = start_with_step_policy(
            32,
            Qwen35DecodeOverlap::SharedSm,
            StepPolicy::stall_bounded_ms(60),
        )
        .err()
        .expect("stream overlap should reject a stall-bounded policy")
        .to_string();

        assert!(
            err.contains("cannot be combined with --decode-overlap=stream"),
            "{err}"
        );
    }
}
