use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;
use std::sync::Barrier;
use std::thread;
use std::time::Instant;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use anyhow::ensure;
use bytesize::ByteSize;
use crossbeam_channel::bounded;
use log::debug;
use log::info;
use pegainfer_frontend::engine::EngineHandle;
use pegainfer_frontend::engine::EngineLoadOptions;
use pegainfer_frontend::engine::EpBackend;
use pegainfer_frontend::engine::RequestFeatures;
use pegainfer_frontend::engine::SubmittedRequest;
use pegainfer_frontend::parallel::ParallelConfig;
use pegainfer_kernels::ops::KIMI_K2_EXPERT_INTERMEDIATE;
use pegainfer_kernels::ops::KIMI_K2_HIDDEN;
use pegainfer_kernels::ops::KIMI_K2_LOCAL_EXPERTS;
use pegainfer_kernels::ops::KIMI_K2_MLA_KV_LORA_RANK;
use pegainfer_kernels::ops::KIMI_K2_MLA_Q_HEAD_DIM;
use pegainfer_kernels::ops::KIMI_K2_MLA_QKV_A_OUT;
use pegainfer_kernels::ops::KIMI_K2_MLA_ROPE_DIM;
use pegainfer_kernels::ops::KIMI_K2_MLA_V_HEAD_DIM;
use pegainfer_kernels::ops::KIMI_K2_Q_LORA_RANK;
use pegainfer_kernels::ops::KIMI_K2_QK_NOPE_HEAD_DIM;
use pegainfer_kernels::ops::KIMI_K2_ROUTED_EXPERTS;
use pegainfer_kernels::ops::KIMI_K2_TOPK;
use pegainfer_kernels::ops::KIMI_K2_V_HEAD_DIM;
use pegainfer_kernels::ops::marlin_padded_route_capacity;
use pegainfer_kernels::ops::marlin_pre_expanded_route_capacity;
use pegainfer_kv_cache::BlockPool;
use tokio::sync::mpsc;

use crate::config::KIMI_K2_LAYERS;
use crate::config::KIMI_K2_VOCAB;
use crate::config::KimiK2ParallelShape;
use crate::config::KimiLocalDims;
use crate::runner::affinity::pin_scheduler_thread;
use crate::runner::config::KimiK2RunnerConfig;
use crate::runner::executor::ForwardExecutor;
use crate::runner::executor::Tp1Dp8ForwardExecutor;
use crate::runner::executor::Tp8Dp1ForwardExecutor;
use crate::runner::load_balancer::DpLoadBalancer;
use crate::runner::moe_deepep::DEEPEP_MARLIN_BLOCK;
use crate::runner::moe_deepep::DEEPEP_MAX_DISPATCH_TOKENS;
use crate::runner::moe_deepep::deepep_prefill_expanded_capacity;
use crate::runner::scheduler::KimiK2Scheduler;
use crate::runner::scheduler::dp::DpCoordinator;
use crate::runner::worker::KIMI_KV_PAGE_SIZE;
use crate::runner::worker::KIMI_MAX_REQUEST_TOKENS;
use crate::runner::worker::KimiRankWeightLoadReport;
use crate::runner::worker::KimiRankWorker;
use crate::runner::worker::MARLIN_W13_OUT_DIM;
use crate::runner::worker::build_placements;
use crate::runner::worker::kimi_marlin_block_size;
use crate::weights::KimiK2WeightManifest;
use crate::weights::KimiRankGpuContext;
use crate::weights::KimiRankSlicedLoadPlan;

/// Decode arenas, CUDA graphs, cuBLASLt workspaces and allocator slack that
/// sit next to the measured KV pool. The transient prefill peak is derived
/// from the exact buffer formulas, not from these constants.
const KIMI_TP8_ARENA_HEADROOM_BYTES: usize = 5 * (1 << 30) / 2;
const KIMI_DP8_ARENA_HEADROOM_BYTES: usize = 12 * (1 << 30) / 10;
const KIMI_KV_POOL_PAGES_ENV: &str = "PEGAINFER_KIMI_KV_POOL_PAGES";
const KIMI_VRAM_RESERVE_MIB_ENV: &str = "PEGAINFER_KIMI_VRAM_RESERVE_MIB";

/// Bytes one physical MLA page costs on a rank: 61 layers × 16 tokens ×
/// (512 ckv + 64 kpe) bf16.
pub(crate) fn kimi_kv_bytes_per_page() -> usize {
    KIMI_K2_LAYERS
        * KIMI_KV_PAGE_SIZE
        * (KIMI_K2_MLA_KV_LORA_RANK + KIMI_K2_MLA_ROPE_DIM)
        * std::mem::size_of::<half::bf16>()
}

/// Pages a request of `max_request_tokens` needs, plus the one `BlockPool`
/// padding block. `(prompt + max_tokens + 1)` is the kvbm lifetime draw at a
/// page boundary.
pub(crate) fn kimi_min_kv_pool_pages(max_request_tokens: usize) -> usize {
    (max_request_tokens + 1).div_ceil(KIMI_KV_PAGE_SIZE) + 1
}

fn parse_optional_usize_env(name: &str) -> Result<Option<usize>> {
    let Some(value) = std::env::var_os(name) else {
        return Ok(None);
    };
    let value = value.to_string_lossy();
    if value.is_empty() {
        return Ok(None);
    }
    value.parse::<usize>().map(Some).with_context(|| {
        format!("environment variable {name}={value:?} must be a non-negative integer")
    })
}

fn kimi_kv_pool_pages_override() -> Result<Option<usize>> {
    parse_optional_usize_env(KIMI_KV_POOL_PAGES_ENV)
}

fn kimi_vram_reserve_bytes_override() -> Result<Option<usize>> {
    let Some(mib) = parse_optional_usize_env(KIMI_VRAM_RESERVE_MIB_ENV)? else {
        return Ok(None);
    };
    mib.checked_mul(1024 * 1024).map(Some).ok_or_else(|| {
        anyhow::anyhow!("environment variable {KIMI_VRAM_RESERVE_MIB_ENV}={mib} overflows bytes")
    })
}

/// Worst-case transient prefill peak, mirroring `prefill_buffers.rs` and
/// `moe_deepep.rs` buffer by buffer. TP8 runs an 8192-token NCCL MoE prefill;
/// DP8 runs a 2048-token DeepEP prefill, with a conservative cached-prefix
/// allowance on top of the 2048-token KV span.
fn kimi_prefill_peak_bytes(dims: &KimiLocalDims, is_deepep: bool) -> Result<usize> {
    let bf16 = std::mem::size_of::<half::bf16>();
    let f32_bytes = std::mem::size_of::<f32>();
    let hidden = KIMI_K2_HIDDEN;
    let (seq_len, kv_len, cached_tokens, block_size) = if is_deepep {
        (
            DEEPEP_MAX_DISPATCH_TOKENS,
            DEEPEP_MAX_DISPATCH_TOKENS,
            DEEPEP_MAX_DISPATCH_TOKENS,
            DEEPEP_MARLIN_BLOCK,
        )
    } else {
        (
            KIMI_MAX_REQUEST_TOKENS,
            KIMI_MAX_REQUEST_TOKENS,
            0,
            kimi_marlin_block_size(KIMI_MAX_REQUEST_TOKENS),
        )
    };
    let kv_b_out = dims.local_heads * (KIMI_K2_QK_NOPE_HEAD_DIM + KIMI_K2_V_HEAD_DIM);
    let mut peak = 0usize;
    // hidden, normed, next_hidden, projected
    peak += 4 * seq_len * hidden * bf16;
    // MLA scratch: qkv_a, q_a/q_a_normed, compressed_kv/compressed_normed,
    // k_rope/append_kpe, q_proj/q_attn, kv_b, attn_out.
    peak += seq_len * KIMI_K2_MLA_QKV_A_OUT * bf16;
    peak += 2 * seq_len * KIMI_K2_Q_LORA_RANK * bf16;
    peak += 2 * seq_len * KIMI_K2_MLA_KV_LORA_RANK * bf16;
    peak += 2 * seq_len * KIMI_K2_MLA_ROPE_DIM * bf16;
    peak += 2 * seq_len * dims.q_proj_out * bf16;
    peak += seq_len * kv_b_out * bf16;
    peak += seq_len * dims.o_proj_in * bf16;
    peak += kv_len * dims.local_heads * KIMI_K2_MLA_Q_HEAD_DIM * bf16;
    peak += kv_len * dims.local_heads * KIMI_K2_MLA_V_HEAD_DIM * bf16;
    // Prefix-cache allowance: ckv_gathered + kv_b_cached.
    peak += cached_tokens * (KIMI_K2_MLA_KV_LORA_RANK + kv_b_out) * bf16;

    // Shared expert + router, common to both MoE backends.
    peak += seq_len * dims.shared_gate_up * bf16;
    peak += seq_len * dims.shared_activated * bf16;
    peak += seq_len * KIMI_K2_ROUTED_EXPERTS * f32_bytes;
    peak += 2 * seq_len * KIMI_K2_TOPK * f32_bytes;

    if is_deepep {
        let (recv_capacity, expanded_capacity) =
            deepep_prefill_expanded_capacity(DEEPEP_MAX_DISPATCH_TOKENS)?;
        peak += expanded_capacity * hidden * bf16;
        peak += expanded_capacity * f32_bytes;
        peak += recv_capacity * (KIMI_K2_TOPK + 2) * f32_bytes;
        peak += expanded_capacity * MARLIN_W13_OUT_DIM * bf16;
        peak += expanded_capacity * KIMI_K2_EXPERT_INTERMEDIATE * bf16;
        peak += expanded_capacity * hidden * bf16;
        peak += seq_len * hidden * bf16;
        let (padded_rows, m_blocks) =
            marlin_pre_expanded_route_capacity(expanded_capacity, block_size)?;
        peak += padded_rows * 4 + m_blocks * 4 + 4 + (KIMI_K2_LOCAL_EXPERTS + 1) * 4;
        peak += (hidden / 64) * m_blocks * 4;
        let c_tmp_scale = if block_size == 8 { 2 } else { 1 };
        peak += hidden * m_blocks * block_size * 4 * c_tmp_scale;
    } else {
        let route_elems = seq_len * KIMI_K2_TOPK;
        let padded_rows = marlin_padded_route_capacity(seq_len, block_size)?;
        let m_blocks = padded_rows.div_ceil(block_size);
        peak += padded_rows * 4 + m_blocks * 4 + 4 + (KIMI_K2_LOCAL_EXPERTS + 1) * 4;
        peak += (hidden / 64) * m_blocks * 4;
        let c_tmp_scale = if block_size == 8 { 2 } else { 1 };
        peak += hidden * m_blocks * block_size * 4 * c_tmp_scale;
        peak += route_elems * MARLIN_W13_OUT_DIM * bf16;
        peak += route_elems * KIMI_K2_EXPERT_INTERMEDIATE * bf16;
        peak += route_elems * hidden * bf16;
        peak += seq_len * hidden * f32_bytes;
    }
    Ok(peak)
}

pub(crate) fn kimi_default_vram_reserve_bytes(
    local_dims: &KimiLocalDims,
    is_deepep: bool,
) -> Result<usize> {
    let prefill = kimi_prefill_peak_bytes(local_dims, is_deepep)?;
    let headroom = if is_deepep {
        KIMI_DP8_ARENA_HEADROOM_BYTES
    } else {
        KIMI_TP8_ARENA_HEADROOM_BYTES
    };
    prefill
        .checked_add(headroom)
        .ok_or_else(|| anyhow::anyhow!("Kimi VRAM reserve overflows usize"))
}

pub(crate) fn kimi_measured_kv_pool_pages(
    min_free_bytes: usize,
    reserve_bytes: usize,
    floor_pages: usize,
    override_pages: Option<usize>,
) -> Result<usize> {
    let bytes_per_page = kimi_kv_bytes_per_page();
    let usable = min_free_bytes.saturating_sub(reserve_bytes);
    let affordable = usable / bytes_per_page;
    ensure!(
        affordable >= floor_pages,
        "Kimi measured KV pool cannot cover the request floor: min_free_bytes={min_free_bytes}, \
         reserve_bytes={reserve_bytes}, usable={usable}, affordable={affordable}, \
         floor_pages={floor_pages}, bytes_per_page={bytes_per_page}"
    );
    if let Some(pinned) = override_pages {
        ensure!(
            pinned >= floor_pages,
            "Kimi KV pool override {pinned} pages is below the floor {floor_pages}"
        );
        ensure!(
            pinned <= affordable,
            "Kimi KV pool override {pinned} pages exceeds the {affordable} affordable pages"
        );
        Ok(pinned)
    } else {
        Ok(affordable)
    }
}

pub(crate) fn start_engine(model_path: &Path, options: &EngineLoadOptions) -> Result<EngineHandle> {
    let parallel = resolve_parallel_config(options);
    info!(
        "resolving engine startup: model_path={}, tp_size={}, dp_size={}, ep_size={}, ep_backend={:?}, devices={:?}",
        model_path.display(),
        parallel.tp_world(),
        parallel.dp_world(),
        parallel.ep_world(),
        options.ep_backend,
        options.device_ordinals
    );
    ensure!(
        options.device_ordinals.len() == parallel.ep_world(),
        "Kimi-K2 {:?} requires {} devices, got {:?}",
        parallel,
        parallel.ep_world(),
        options.device_ordinals
    );

    match (parallel.tp_world(), parallel.dp_world()) {
        (8, 1) => start_engine_tp8_dp1(model_path, options, parallel),
        (1, 8) => start_engine_tp1_dp8(model_path, options, parallel),
        _ => bail!(
            "Kimi-K2 TP{}/DP{} not yet supported (v1: TP8DP1 or TP1DP8)",
            parallel.tp_world(),
            parallel.dp_world()
        ),
    }
}

fn resolve_parallel_config(options: &EngineLoadOptions) -> ParallelConfig {
    options
        .parallel_config
        .unwrap_or_else(|| ParallelConfig::new(8, 1))
}

fn build_runner_config(
    model_path: &Path,
    options: &EngineLoadOptions,
    parallel: ParallelConfig,
    shape: KimiK2ParallelShape,
) -> Result<KimiK2RunnerConfig> {
    let started = Instant::now();
    info!("start build runner config");
    let weight_manifest =
        KimiK2WeightManifest::from_model_dir(model_path)?.with_parallel_shape(shape)?;
    let placements = build_placements(&options.device_ordinals)?;
    let thread_placement = crate::runner::affinity::KimiRankThreadPlacementPlan::for_devices(
        &options.device_ordinals,
    )?;
    let rank_weight_names = (0..placements.len())
        .map(|rank| weight_manifest.rank_weight_names(rank))
        .collect::<Result<Vec<_>>>()?;
    let rank_sliced_load_plans = (0..placements.len())
        .map(|rank| weight_manifest.rank_sliced_load_plan(rank))
        .collect::<Result<Vec<_>>>()?;
    let config = KimiK2RunnerConfig {
        model_path: model_path.to_path_buf(),
        parallel,
        local_dims: shape.local_dims(),
        rank_weight_names,
        rank_sliced_load_plans,
        placements,
        thread_placement,
        enable_cuda_graph: options.enable_cuda_graph,
    };
    info!(
        "build runner config cost {:.2}s: ranks={}",
        started.elapsed().as_secs_f64(),
        config.placements.len()
    );
    debug!(
        "runner config detail: tensors_per_rank={:?}",
        config
            .rank_sliced_load_plans
            .iter()
            .map(|plan| plan.tensor_count)
            .collect::<Vec<_>>()
    );
    Ok(config)
}

fn start_engine_tp8_dp1(
    model_path: &Path,
    options: &EngineLoadOptions,
    parallel: ParallelConfig,
) -> Result<EngineHandle> {
    info!("starting TP8/DP1 engine");
    ensure!(
        options.ep_backend == EpBackend::Nccl,
        "Kimi-K2 TP8/DP1 routes MoE through the NCCL backend; --ep-backend={:?} has no TP8 path",
        options.ep_backend
    );
    let config = build_runner_config(
        model_path,
        options,
        parallel,
        KimiK2ParallelShape::tp8_ep8(),
    )?;
    let stop_token_ids = pegainfer_frontend::eos::eos_token_ids(model_path, KIMI_K2_VOCAB)?;
    info!("stop tokens: {stop_token_ids:?}");
    let (executor, kv_pool_pages) = build_tp8_dp1_executor(&config)?;
    let pool = BlockPool::new(KIMI_KV_PAGE_SIZE, kv_pool_pages)?;

    let (submit_tx, submit_rx) = mpsc::unbounded_channel::<SubmittedRequest>();
    let (init_tx, init_rx) = bounded::<Result<()>>(1);
    let scheduler_handle = thread::Builder::new()
        .name("kimi-k2-scheduler".into())
        .spawn(move || {
            pin_scheduler_thread(&config.thread_placement);
            let mut scheduler = match KimiK2Scheduler::new(executor, stop_token_ids, pool) {
                Ok(scheduler) => scheduler,
                Err(err) => {
                    let _ = init_tx.send(Err(err));
                    return;
                }
            };
            let _ = init_tx.send(Ok(()));
            scheduler.run(submit_rx);
        })
        .map_err(|err| anyhow::anyhow!("failed to spawn Kimi-K2 scheduler thread: {err}"))?;
    init_rx
        .recv()
        .map_err(|err| anyhow::anyhow!("Kimi-K2 scheduler init channel closed: {err}"))??;
    Ok(
        EngineHandle::new_with_join_handle(submit_tx, scheduler_handle)
            // TP8 holds vocab shards per rank: greedy-only, no stop_token_ids, KV transfer, or logprobs.
            .with_features(RequestFeatures::default()),
    )
}

fn start_engine_tp1_dp8(
    model_path: &Path,
    options: &EngineLoadOptions,
    parallel: ParallelConfig,
) -> Result<EngineHandle> {
    info!("starting TP1/DP8 engine");
    ensure!(
        options.ep_backend == EpBackend::DeepEp,
        "Kimi-K2 TP1/DP8 requires --ep-backend=deepep"
    );
    let dp_world = parallel.dp_world();
    let config = build_runner_config(
        model_path,
        options,
        parallel,
        KimiK2ParallelShape::tp1_dp8(),
    )?;
    let stop_token_ids = pegainfer_frontend::eos::eos_token_ids(model_path, KIMI_K2_VOCAB)?;
    info!("stop tokens: {stop_token_ids:?}");
    let (executors, kv_pool_pages) = build_tp1_dp8_executors(&config)?;
    let pools = (0..dp_world)
        .map(|_| BlockPool::new(KIMI_KV_PAGE_SIZE, kv_pool_pages))
        .collect::<Result<Vec<_>>>()?;
    let coordinator = DpCoordinator::new(executors, stop_token_ids, options.seed, pools);
    let lb = DpLoadBalancer::new(dp_world);

    let (submit_tx, submit_rx) = mpsc::unbounded_channel::<SubmittedRequest>();
    let (init_tx, init_rx) = bounded::<Result<()>>(1);
    let coord_handle = thread::Builder::new()
        .name("kimi-k2-dp-coord".into())
        .spawn(move || {
            let _ = init_tx.send(Ok(()));
            coordinator.run(submit_rx, lb);
        })
        .map_err(|err| anyhow::anyhow!("failed to spawn Kimi-K2 DP coordinator: {err}"))?;
    init_rx
        .recv()
        .map_err(|err| anyhow::anyhow!("Kimi-K2 DP coordinator init failed: {err}"))??;

    info!("TP1 DP{dp_world} coordinated engine started");
    Ok(
        EngineHandle::new_with_join_handle(submit_tx, coord_handle).with_features(
            RequestFeatures {
                sampling: true,
                logprobs: true,
                ..RequestFeatures::default()
            },
        ),
    )
}

fn build_tp8_dp1_executor(
    config: &KimiK2RunnerConfig,
) -> Result<(Box<dyn ForwardExecutor + Send>, usize)> {
    let started = Instant::now();
    info!("start build TP8/DP1 executor");
    let workers = spawn_workers(config)?;
    let weight_reports =
        maybe_load_rank_weights(&config.model_path, &config.rank_sliced_load_plans, &workers)?;
    init_tp_nccl(&workers)?;
    let kv_pool_pages = allocate_measured_kv_pool(&workers, &config.local_dims, false)?;
    let executor: Box<dyn ForwardExecutor + Send> = Box::new(Tp8Dp1ForwardExecutor {
        workers,
        weight_reports,
    });
    info!(
        "build TP8/DP1 executor cost {:.2}s",
        started.elapsed().as_secs_f64()
    );
    Ok((executor, kv_pool_pages))
}

fn build_tp1_dp8_executors(
    config: &KimiK2RunnerConfig,
) -> Result<(Vec<Box<dyn ForwardExecutor + Send>>, usize)> {
    let started = Instant::now();
    info!("start build TP1/DP8 executors");
    let mut workers = spawn_workers(config)?;
    let weight_reports =
        maybe_load_rank_weights(&config.model_path, &config.rank_sliced_load_plans, &workers)?;
    install_deepep_backends(&workers)?;
    let kv_pool_pages = match allocate_measured_kv_pool(&workers, &config.local_dims, true) {
        Ok(pages) => pages,
        Err(err) => {
            // DeepEP's `ctx_destroy` runs an 8-rank collective NVLink barrier.
            // Signal every rank before joining so dropping `workers` doesn't
            // stall rank 0 waiting on peers that have not seen `Shutdown`.
            for worker in &workers {
                worker.send_shutdown();
            }
            for worker in &mut workers {
                let _ = worker.join_shutdown();
            }
            return Err(err);
        }
    };

    let mut executors: Vec<Box<dyn ForwardExecutor + Send>> =
        Vec::with_capacity(config.parallel.dp_world());
    for (worker, weight_report) in workers.into_iter().zip(weight_reports) {
        executors.push(Box::new(Tp1Dp8ForwardExecutor {
            worker,
            weight_report,
        }));
    }
    info!(
        "build TP1/DP8 executors cost {:.2}s",
        started.elapsed().as_secs_f64()
    );
    Ok((executors, kv_pool_pages))
}

fn allocate_measured_kv_pool(
    workers: &[KimiRankWorker],
    local_dims: &KimiLocalDims,
    is_deepep: bool,
) -> Result<usize> {
    let started = Instant::now();
    let receivers = workers
        .iter()
        .map(KimiRankWorker::probe_free_vram_async)
        .collect::<Result<Vec<_>>>()?;
    let mut min_free_bytes = usize::MAX;
    for (rank, receiver) in receivers.into_iter().enumerate() {
        let free = receiver
            .recv()
            .map_err(|_| anyhow::anyhow!("Kimi rank {rank} dropped free-VRAM probe response"))?
            .with_context(|| format!("Kimi rank {rank} free-VRAM probe"))?;
        info!(
            "Kimi rank {rank} free VRAM before KV pool: {}",
            ByteSize(free as u64)
        );
        min_free_bytes = min_free_bytes.min(free);
    }
    let override_pages = kimi_kv_pool_pages_override()?;
    let reserve_bytes = match kimi_vram_reserve_bytes_override()? {
        Some(bytes) => bytes,
        None => kimi_default_vram_reserve_bytes(local_dims, is_deepep)?,
    };
    let max_request_tokens = if is_deepep {
        DEEPEP_MAX_DISPATCH_TOKENS
    } else {
        KIMI_MAX_REQUEST_TOKENS
    };
    let floor_pages = kimi_min_kv_pool_pages(max_request_tokens);
    let kv_pool_pages =
        kimi_measured_kv_pool_pages(min_free_bytes, reserve_bytes, floor_pages, override_pages)?;
    let bytes_per_page = kimi_kv_bytes_per_page();
    info!(
        "Kimi measured KV pool: min_free={}, reserve={}, usable={}, floor_pages={}, \
         bytes_per_page={}, pages={}, kv_bytes={}, override={override_pages:?}",
        ByteSize(min_free_bytes as u64),
        ByteSize(reserve_bytes as u64),
        ByteSize(min_free_bytes.saturating_sub(reserve_bytes) as u64),
        floor_pages,
        bytes_per_page,
        kv_pool_pages,
        ByteSize((kv_pool_pages * bytes_per_page) as u64),
    );
    let receivers = workers
        .iter()
        .map(|worker| worker.allocate_kv_pool_async(kv_pool_pages))
        .collect::<Result<Vec<_>>>()?;
    for (rank, receiver) in receivers.into_iter().enumerate() {
        let free = receiver
            .recv()
            .map_err(|_| anyhow::anyhow!("Kimi rank {rank} dropped KV pool allocation response"))?
            .with_context(|| format!("Kimi rank {rank} KV pool allocation"))?;
        info!(
            "Kimi rank {rank} free VRAM after KV pool: {}",
            ByteSize(free as u64)
        );
    }
    info!(
        "allocate measured KV pool cost {:.2}s: pages={kv_pool_pages}",
        started.elapsed().as_secs_f64()
    );
    Ok(kv_pool_pages)
}

fn maybe_load_rank_weights(
    model_path: &Path,
    load_plans: &[KimiRankSlicedLoadPlan],
    workers: &[KimiRankWorker],
) -> Result<Vec<KimiRankWeightLoadReport>> {
    let started = Instant::now();
    info!("start load rank weights: ranks={}", workers.len());
    ensure_weight_payload_available(model_path, load_plans)?;
    let receivers = workers
        .iter()
        .map(|worker| worker.load_sliced_weights_async(model_path))
        .collect::<Result<Vec<_>>>()?;
    let mut reports = Vec::with_capacity(workers.len());
    for (worker, receiver) in workers.iter().zip(receivers) {
        let rank = worker.placement().rank;
        let report = receiver
            .recv()
            .map_err(|_| {
                anyhow::anyhow!(
                    "Kimi-K2 rank {} dropped weight load response",
                    worker.placement().rank
                )
            })?
            .with_context(|| {
                format!(
                    "Kimi-K2 rank {} sliced weight load failed",
                    worker.placement().rank
                )
            })?;
        debug!(
            "rank {rank} weights loaded: tensors={}, bytes={}, expert_layers={}",
            report.tensor_count,
            ByteSize(report.total_bytes as u64),
            report.expert_kernel_layers
        );
        reports.push(report);
    }
    info!(
        "load rank weights cost {:.2}s: ranks={}",
        started.elapsed().as_secs_f64(),
        reports.len()
    );
    Ok(reports)
}

fn spawn_workers(config: &KimiK2RunnerConfig) -> Result<Vec<KimiRankWorker>> {
    let started = Instant::now();
    let n = config.placements.len();
    info!("start spawn rank workers: ranks={n}");
    ensure!(
        config.rank_weight_names.len() == n && config.rank_sliced_load_plans.len() == n,
        "Kimi-K2 names/sliced counts must match {} placements",
        n
    );
    let contexts = config
        .placements
        .iter()
        .map(|placement| KimiRankGpuContext::new(placement.device_ordinal))
        .collect::<Result<Vec<_>>>()?;
    let collective_barrier = Arc::new(Barrier::new(config.parallel.tp_world()));
    let mut workers = Vec::with_capacity(n);
    for (((&placement, weight_names), sliced_load_plan), ctx) in config
        .placements
        .iter()
        .zip(config.rank_weight_names.iter().cloned())
        .zip(config.rank_sliced_load_plans.iter().cloned())
        .zip(contexts)
    {
        let thread_placement = config.thread_placement.rank(placement.rank)?;
        let worker = KimiRankWorker::spawn(
            placement,
            weight_names,
            sliced_load_plan,
            thread_placement,
            config.local_dims,
            ctx,
            Arc::clone(&collective_barrier),
            config.enable_cuda_graph,
        )?;
        debug_assert_eq!(worker.placement(), placement);
        workers.push(worker);
    }
    info!(
        "spawn rank workers cost {:.2}s: ranks={}",
        started.elapsed().as_secs_f64(),
        workers.len()
    );
    Ok(workers)
}

fn init_tp_nccl(workers: &[KimiRankWorker]) -> Result<()> {
    let started = Instant::now();
    info!("start TP NCCL init: ranks={}", workers.len());
    let nccl_id = cudarc::nccl::safe::Id::new()
        .map_err(|err| anyhow::anyhow!("Kimi TP NCCL unique id creation failed: {err:?}"))?;
    let comm_receivers = workers
        .iter()
        .map(|worker| worker.init_tp_comm_async(nccl_id, workers.len()))
        .collect::<Result<Vec<_>>>()?;
    for (rank, receiver) in comm_receivers.into_iter().enumerate() {
        receiver
            .recv()
            .map_err(|_| anyhow::anyhow!("Kimi rank {rank} dropped TP comm init response"))?
            .with_context(|| format!("Kimi rank {rank} TP comm init"))?;
    }
    info!(
        "TP NCCL init cost {:.2}s: ranks={}",
        started.elapsed().as_secs_f64(),
        workers.len()
    );
    Ok(())
}

/// Collective DeepEP bootstrap: rank 0's unique id fans out to every rank
/// worker, which all enter the NCCL communicator + symmetric-window create
/// together. Send to all ranks before waiting on any response — each worker
/// blocks inside the collective until the last rank joins.
fn install_deepep_backends(workers: &[KimiRankWorker]) -> Result<()> {
    let started = Instant::now();
    info!("start install DeepEP EP backend: ranks={}", workers.len());
    let unique_id = pegainfer_kernels::ops::deepep_unique_id()?;
    let receivers = workers
        .iter()
        .map(|worker| worker.enable_deepep_async(unique_id, workers.len()))
        .collect::<Result<Vec<_>>>()?;
    for (rank, receiver) in receivers.into_iter().enumerate() {
        receiver
            .recv()
            .map_err(|_| anyhow::anyhow!("Kimi rank {rank} dropped DeepEP enable response"))?
            .with_context(|| format!("Kimi rank {rank} DeepEP enable"))?;
    }
    info!(
        "DeepEP EP backend install cost {:.2}s: ranks={}",
        started.elapsed().as_secs_f64(),
        workers.len()
    );
    Ok(())
}

fn ensure_weight_payload_available(
    model_path: &Path,
    load_plans: &[KimiRankSlicedLoadPlan],
) -> Result<()> {
    let shards = load_plans
        .iter()
        .flat_map(|plan| plan.shards.iter().map(|shard| shard.shard.as_str()))
        .collect::<BTreeSet<_>>();
    let existing = shards
        .iter()
        .filter(|shard| model_path.join(shard).exists())
        .count();
    if existing != shards.len() {
        bail!(
            "Kimi-K2 weight payload under {} is incomplete: found {existing}/{} planned shards",
            model_path.display(),
            shards.len()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use pegainfer_frontend::engine::GenerateRequest;
    use pegainfer_frontend::engine::TokenSink;
    use pegainfer_frontend::sampler::SamplingParams;

    use super::*;
    use crate::runner::scheduler::lifecycle::validate_kv_capacity;

    const GIB: usize = 1 << 30;

    fn request(prompt_tokens: Vec<u32>, max_tokens: usize) -> GenerateRequest {
        let (token_tx, _token_rx) = TokenSink::standalone();
        GenerateRequest {
            trace_parent: None,
            request_id: None,
            queued_at_unix_s: None,
            data_parallel_rank: None,
            prompt_tokens,
            params: SamplingParams::default(),
            max_tokens,
            lora_adapter: None,
            kv_transfer_params: None,
            token_tx,
            logprobs: None,
            prompt_logprobs: None,
        }
    }

    fn accepts_prompt(pages: usize, prompt_tokens: usize) -> bool {
        let pool = BlockPool::new(KIMI_KV_PAGE_SIZE, pages).expect("block pool");
        let req = request(vec![0u32; prompt_tokens], 1);
        validate_kv_capacity(&req, pool.block_size(), pool.max_request_blocks(), None).is_ok()
    }

    #[test]
    fn kv_page_bytes_match_the_mla_pool_geometry() {
        assert_eq!(kimi_kv_bytes_per_page(), 1_124_352);
    }

    #[test]
    fn min_kv_pool_pages_covers_the_tp8_request_ceiling() {
        assert_eq!(kimi_min_kv_pool_pages(8192), 514);
        assert!(accepts_prompt(514, 8192));
        assert!(!accepts_prompt(513, 8192));
    }

    #[test]
    fn min_kv_pool_pages_covers_the_dp8_prompt_ceiling() {
        assert_eq!(kimi_min_kv_pool_pages(2048), 130);
        assert!(accepts_prompt(130, 2048));
        assert!(!accepts_prompt(129, 2048));
    }

    #[test]
    fn measured_kv_pool_fills_the_usable_bytes() {
        let bytes_per_page = kimi_kv_bytes_per_page();
        let floor_pages = 10;
        let reserve_bytes = GIB;
        let free = reserve_bytes + (floor_pages + 3) * bytes_per_page;
        assert_eq!(
            kimi_measured_kv_pool_pages(free, reserve_bytes, floor_pages, None).unwrap(),
            floor_pages + 3
        );
    }

    #[test]
    fn measured_kv_pool_accepts_the_exact_floor() {
        let bytes_per_page = kimi_kv_bytes_per_page();
        let floor_pages = 10;
        let reserve_bytes = GIB;
        let free = reserve_bytes + floor_pages * bytes_per_page;
        assert_eq!(
            kimi_measured_kv_pool_pages(free, reserve_bytes, floor_pages, None).unwrap(),
            floor_pages
        );
    }

    #[test]
    fn measured_kv_pool_fails_closed_below_the_floor() {
        let bytes_per_page = kimi_kv_bytes_per_page();
        let floor_pages = 10;
        let reserve_bytes = GIB;
        let free = reserve_bytes + floor_pages * bytes_per_page - 1;
        assert!(kimi_measured_kv_pool_pages(free, reserve_bytes, floor_pages, None).is_err());
    }

    #[test]
    fn measured_kv_pool_honors_an_override_inside_the_window() {
        let bytes_per_page = kimi_kv_bytes_per_page();
        let floor_pages = 10;
        let reserve_bytes = GIB;
        let free = reserve_bytes + (floor_pages + 3) * bytes_per_page;
        assert_eq!(
            kimi_measured_kv_pool_pages(free, reserve_bytes, floor_pages, Some(floor_pages + 1))
                .unwrap(),
            floor_pages + 1
        );
    }

    #[test]
    fn measured_kv_pool_rejects_an_override_below_the_floor() {
        let bytes_per_page = kimi_kv_bytes_per_page();
        let floor_pages = 10;
        let reserve_bytes = GIB;
        let free = reserve_bytes + (floor_pages + 3) * bytes_per_page;
        assert!(
            kimi_measured_kv_pool_pages(free, reserve_bytes, floor_pages, Some(floor_pages - 1))
                .is_err()
        );
    }

    #[test]
    fn measured_kv_pool_rejects_an_override_above_the_affordable_pages() {
        let bytes_per_page = kimi_kv_bytes_per_page();
        let floor_pages = 10;
        let reserve_bytes = GIB;
        let free = reserve_bytes + (floor_pages + 3) * bytes_per_page;
        assert!(
            kimi_measured_kv_pool_pages(free, reserve_bytes, floor_pages, Some(floor_pages + 4))
                .is_err()
        );
    }

    #[test]
    fn default_vram_reserve_covers_the_tp8_prefill_peak() {
        let dims = KimiK2ParallelShape::tp8_ep8().local_dims();
        let reserve = kimi_default_vram_reserve_bytes(&dims, false).unwrap();
        assert!(
            (6 * GIB..=7 * GIB).contains(&reserve),
            "TP8 reserve {reserve} outside 6..=7 GiB"
        );
    }

    #[test]
    fn default_vram_reserve_covers_the_dp8_prefill_peak() {
        let dims = KimiK2ParallelShape::tp1_dp8().local_dims();
        let reserve = kimi_default_vram_reserve_bytes(&dims, true).unwrap();
        assert!(
            (3 * GIB..=4 * GIB).contains(&reserve),
            "DP8 reserve {reserve} outside 3..=4 GiB"
        );
    }
}
