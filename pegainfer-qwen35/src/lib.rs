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

use anyhow::Result;
use anyhow::anyhow;
pub use capacity::ServingCapacity;
pub(crate) use config::probe_config_json;
use pegainfer_frontend::engine::Engine;
use pegainfer_frontend::engine::EngineLoadOptions;
use pegainfer_frontend::engine::EpBackend;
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
    )
}

#[derive(Clone, Debug)]
pub struct Qwen35LaunchOptions {
    /// CUDA device for single-GPU loads (ignored when `tp_size > 1`).
    device_ordinal: usize,
    /// Tensor-parallel world size; `> 1` uses devices `0..tp_size`.
    tp_size: usize,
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
    step_policy: StepPolicy,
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
            cuda_graph,
            decode_width,
            max_resident,
            max_model_len: None,
            max_prefill_tokens,
            prefix_cache_mib,
            gdn_backend: Qwen35GdnBackend::Triton,
            step_policy: StepPolicy::Fixed,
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

    #[must_use]
    pub fn with_step_policy(mut self, step_policy: StepPolicy) -> Self {
        self.step_policy = step_policy;
        self
    }

    fn device_ordinals(&self) -> Result<Vec<usize>> {
        anyhow::ensure!(self.tp_size >= 1, "Qwen3.5 tp_size must be >= 1");
        Ok(if self.tp_size == 1 {
            vec![self.device_ordinal]
        } else {
            (0..self.tp_size).collect()
        })
    }
}

#[allow(clippy::needless_pass_by_value)]
pub fn launch_with_options(
    model_path: &Path,
    options: Qwen35LaunchOptions,
    decode_overlap: Qwen35DecodeOverlap,
) -> Result<Engine> {
    let device_ordinals = options.device_ordinals()?;
    start_engine_with_backend(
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
        options.step_policy,
    )
}

/// Launch rules every caller meets. The CLI checks them before anything loads,
/// and the launch checks them again for callers that skip the CLI.
pub(crate) fn check_launch(
    decode_width: usize,
    max_resident: usize,
    max_model_len: Option<usize>,
    max_prefill_tokens: usize,
    tp_world_size: usize,
    decode_overlap: Qwen35DecodeOverlap,
    step_policy: StepPolicy,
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
        StepPolicy::Fixed,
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
    step_policy: StepPolicy,
) -> Result<Engine> {
    let EngineLoadOptions {
        enable_cuda_graph,
        device_ordinals,
        seed,
        ..
    } = options;
    let tp_world_size = device_ordinals.len().max(1);
    check_launch(
        decode_width,
        max_resident,
        max_model_len,
        max_prefill_tokens,
        tp_world_size,
        decode_overlap,
        step_policy,
    )?;
    let prefix_snapshot_bytes = prefix_cache_mib
        .checked_mul(1024 * 1024)
        .ok_or_else(|| anyhow!("Qwen3.5 prefix-cache MiB budget overflows usize"))?;
    if device_ordinals.len() > 1 {
        anyhow::ensure!(
            gdn_backend == Qwen35GdnBackend::Triton,
            "Qwen3.5 flashinfer-candidate requires TP world_size=1"
        );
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
        );
    }

    anyhow::ensure!(
        enable_cuda_graph,
        "Qwen3.5 decode always captures CUDA Graphs; --cuda-graph=false is not supported"
    );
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
        },
        decode_width,
        max_resident,
        max_model_len,
    )?;
    scheduler::start_with_capacity_and_overlap(
        model,
        seed,
        max_prefill_tokens,
        decode_overlap,
        step_policy,
    )
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use pegainfer_frontend::engine::EngineLoadOptions;
    use pegainfer_frontend::engine::EpBackend;

    use super::Qwen35DecodeOverlap;
    use super::Qwen35GdnBackend;
    use super::Qwen35LaunchOptions;
    use super::StepCostModel;
    use super::StepPolicy;
    use super::check_launch;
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
            step_policy,
        )
    }

    #[test]
    fn launch_options_reject_zero_tp_size() {
        let options = Qwen35LaunchOptions {
            device_ordinal: 3,
            tp_size: 0,
            cuda_graph: false,
            decode_width: 1,
            max_resident: 1,
            max_model_len: None,
            max_prefill_tokens: 1,
            gdn_backend: Qwen35GdnBackend::Triton,
            prefix_cache_mib: 0,
            step_policy: StepPolicy::Fixed,
        };

        let err = options.device_ordinals().unwrap_err().to_string();
        assert!(err.contains("tp_size must be >= 1"));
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
                StepPolicy::stall_bounded_ms(stall_ms),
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
