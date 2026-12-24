//! Qwen3.5's [`ModelLine`] implementation.

use std::collections::BTreeSet;

use clap::Args as ClapArgs;
use clap::FromArgMatches;
use pegainfer_frontend::engine::LaunchedEngine;
use pegainfer_frontend::model_line::CliDecodeOverlap;
use pegainfer_frontend::model_line::CliError;
use pegainfer_frontend::model_line::LaunchContext;
use pegainfer_frontend::model_line::ModelLine;
use pegainfer_frontend::model_line::ServePlan;
use pegainfer_frontend::vllm::ParserSelection;

use crate::Qwen35DecodeOverlap;
use crate::Qwen35GdnBackend;
use crate::Qwen35LaunchOptions;
use crate::Qwen35OffloadOptions;
use crate::Qwen35P2pOptions;
use crate::StepPolicy;

pub static MODEL_LINE: Qwen35Line = Qwen35Line;

pub struct Qwen35Line;

// Qwen3.5-exclusive CLI flags.
#[derive(ClapArgs)]
struct Qwen35Cli {
    /// Per-rank GPU budget in MiB for joint prefix snapshots; zero disables reuse.
    #[arg(long, default_value_t = 0)]
    qwen35_prefix_cache_mib: usize,
    /// Per-rank pinned-host budget in MiB for spilled prefix snapshots; zero
    /// disables the host tier and requires no extra GPU memory. Cannot be
    /// combined with --kv-offload, which keeps its own host copy.
    #[arg(long, default_value_t = 0)]
    qwen35_snapshot_host_mib: usize,
    /// Per-step decode width limit (1..=64, default 64).
    #[arg(long)]
    decode_width: Option<usize>,
    /// Max resident requests per instance (single-GPU default 128 = 2 x decode_width; TP default 64, single cohort only).
    #[arg(long)]
    max_resident: Option<usize>,

    /// Served context ceiling in tokens (prompt + max_tokens - 1). Defaults to
    /// the checkpoint's max_position_embeddings. A smaller ceiling lowers the
    /// startup KV reservation and the executable context limit together, so a
    /// short-context deployment does not reserve KV for lengths it never
    /// serves. Values above the checkpoint ceiling are rejected.
    #[arg(long = "qwen35-max-model-len")]
    qwen35_max_model_len: Option<usize>,

    /// GDN prefill backend. The FlashInfer candidate requires a build-linked
    /// artifact and SM120/Hv32/TP1; Triton remains the default.
    #[arg(long, value_enum, default_value_t = Qwen35GdnBackend::Triton)]
    qwen35_gdn_backend: Qwen35GdnBackend,

    /// Bound mixed prefill+decode steps that have active decoders by a fitted
    /// stall target in milliseconds. The built-in coefficients are fitted on a
    /// single-card H20 with Qwen3.5-4B and charge a per-prompt launch cost plus
    /// the attention cost of the context already resident in KV, so a packed
    /// burst of short prompts and a deep continuation are both priced. Pure
    /// prefill steps still let the head prompt use the full
    /// --max-prefill-tokens budget. Unset keeps the fixed --max-prefill-tokens
    /// budget (1024 rows by default); requires --decode-overlap=off.
    #[arg(long)]
    qwen35_prefill_stall_ms: Option<u64>,
}

fn resolve_step_policy(cli: &Qwen35Cli) -> StepPolicy {
    cli.qwen35_prefill_stall_ms
        .map_or(StepPolicy::Fixed, StepPolicy::stall_bounded_ms)
}

fn cli(ctx: &LaunchContext<'_>) -> Qwen35Cli {
    Qwen35Cli::from_arg_matches(ctx.matches).expect("Qwen35Cli parses from the merged command")
}

fn resolve_capacity_args(cli: &Qwen35Cli, tp_size: usize) -> (usize, usize) {
    let decode_width = cli.decode_width.unwrap_or(crate::DEFAULT_DECODE_WIDTH);
    let max_resident = cli
        .max_resident
        .unwrap_or_else(|| crate::ServingCapacity::default_max_resident(decode_width, tp_size));
    (decode_width, max_resident)
}

fn resolve_dp_size(ctx: &LaunchContext<'_>) -> usize {
    ctx.shared.dp_size.unwrap_or(1)
}

fn offload_options_from_cli(
    ctx: &LaunchContext<'_>,
) -> Result<Option<Qwen35OffloadOptions>, CliError> {
    let shared = ctx.shared;
    if !shared.kv_offload {
        return Ok(None);
    }
    if !shared.kv_offload_host_gib.is_finite() || shared.kv_offload_host_gib <= 0.0 {
        return Err(CliError::rule(
            "--kv-offload-host-gib must be finite and positive",
        ));
    }
    let bytes_f64 = shared.kv_offload_host_gib * f64::from(1u32 << 30);
    if !bytes_f64.is_finite() || bytes_f64 < 1.0 || bytes_f64 >= usize::MAX as f64 {
        return Err(CliError::rule(
            "--kv-offload-host-gib is out of valid byte range",
        ));
    }
    let bytes = bytes_f64 as usize;
    let mut offload =
        Qwen35OffloadOptions::enabled(bytes).with_hugepages(shared.kv_offload_hugepages);
    if let (Some(metaserver_addr), Some(advertise_addr)) = (
        shared.kv_p2p_metaserver_addr.clone(),
        shared.kv_p2p_advertise_addr.clone(),
    ) {
        offload = offload.with_p2p(Qwen35P2pOptions {
            metaserver_addr,
            advertise_addr,
            rdma_nics: shared.kv_p2p_nics.clone(),
        });
    }
    offload
        .validate()
        .map_err(|err| CliError::rule(err.to_string()))?;
    Ok(Some(offload))
}

fn launch_options_from_cli(
    ctx: &LaunchContext<'_>,
    cli: &Qwen35Cli,
    offload: Option<Qwen35OffloadOptions>,
) -> Qwen35LaunchOptions {
    let (decode_width, max_resident) = resolve_capacity_args(cli, ctx.shared.tp_size);
    let mut opts = Qwen35LaunchOptions {
        device_ordinal: ctx.shared.device_ordinal,
        tp_size: ctx.shared.tp_size,
        dp_size: resolve_dp_size(ctx),
        cuda_graph: ctx.shared.cuda_graph,
        gdn_backend: cli.qwen35_gdn_backend,
        prefix_cache_mib: cli.qwen35_prefix_cache_mib,
        snapshot_host_mib: cli.qwen35_snapshot_host_mib,
        decode_width,
        max_resident,
        max_model_len: cli.qwen35_max_model_len,
        max_prefill_tokens: ctx
            .shared
            .max_prefill_tokens
            .unwrap_or(crate::DEFAULT_MAX_PREFILL_TOKENS),
        step_policy: resolve_step_policy(cli),
        offload: None,
    };
    if let Some(offload) = offload {
        opts = opts.with_offload(offload);
    }
    opts
}

pub(crate) fn launch_options(ctx: &LaunchContext<'_>) -> Qwen35LaunchOptions {
    let offload = offload_options_from_cli(ctx).expect("validated offload CLI options");
    launch_options_from_cli(ctx, &cli(ctx), offload)
}

fn resolve_decode_overlap(overlap: CliDecodeOverlap) -> Result<Qwen35DecodeOverlap, CliError> {
    match overlap {
        CliDecodeOverlap::Off => Ok(Qwen35DecodeOverlap::Off),
        CliDecodeOverlap::Stream => Ok(Qwen35DecodeOverlap::SharedSm),
        CliDecodeOverlap::GreenCtx => Err(CliError::rule(
            "Qwen3.5 supports --decode-overlap=off|stream only",
        )),
    }
}

impl ModelLine for Qwen35Line {
    fn name(&self) -> &'static str {
        "Qwen3.5"
    }

    fn probe(&self, config: &serde_json::Value) -> Result<(), String> {
        crate::probe_config_json(config).map_err(|error| error.to_string())
    }

    fn augment_cli(&self, cmd: clap::Command) -> clap::Command {
        Qwen35Cli::augment_args(cmd)
    }

    fn consumed_shared_args(&self) -> &'static [&'static str] {
        &[
            "device_ordinal",
            "tp_size",
            "dp_size",
            "cuda_graph",
            "no_prefix_cache",
            "kv_offload",
            "kv_offload_host_gib",
            "kv_offload_hugepages",
            "kv_p2p_metaserver_addr",
            "kv_p2p_advertise_addr",
            "kv_p2p_nics",
            "max_prefill_tokens",
            "decode_overlap",
            "decode_sm_pct",
        ]
    }

    fn validate(
        &self,
        ctx: &LaunchContext<'_>,
        provided: &BTreeSet<String>,
    ) -> Result<(), CliError> {
        let cli = cli(ctx);
        let dp_size = resolve_dp_size(ctx);
        if provided.contains("device_ordinal") && dp_size > 1 {
            return Err(CliError::rule(
                "--device-ordinal cannot be combined with --dp-size > 1; multi-replica launch uses devices 0..(tp_size * dp_size)",
            ));
        }
        let offload = offload_options_from_cli(ctx)?;
        launch_options_from_cli(ctx, &cli, offload.clone())
            .replica_device_ordinals()
            .map_err(|error| CliError::rule(error.to_string()))?;
        let decode_overlap = resolve_decode_overlap(ctx.shared.decode_overlap)?;
        if ctx.shared.tp_size > 1 && cli.qwen35_gdn_backend != Qwen35GdnBackend::Triton {
            return Err(CliError::rule(
                "Qwen3.5 --qwen35-gdn-backend=flashinfer-candidate requires TP world_size=1",
            ));
        }
        if cli.qwen35_prefix_cache_mib > 0 && ctx.shared.no_prefix_cache {
            return Err(CliError::rule(
                "--qwen35-prefix-cache-mib and --no-prefix-cache are contradictory",
            ));
        }
        if cli.qwen35_snapshot_host_mib > 0 && cli.qwen35_prefix_cache_mib == 0 {
            return Err(CliError::rule(
                "--qwen35-snapshot-host-mib requires --qwen35-prefix-cache-mib > 0",
            ));
        }
        let (decode_width, max_resident) = resolve_capacity_args(&cli, ctx.shared.tp_size);
        if let Some(max_model_len) = cli.qwen35_max_model_len {
            let checkpoint_ceiling = crate::config::probe_max_position_embeddings(ctx.config)
                .map_err(|error| CliError::rule(error.to_string()))?;
            if max_model_len > checkpoint_ceiling {
                return Err(CliError::rule(format!(
                    "Qwen3.5 --qwen35-max-model-len {max_model_len} exceeds the checkpoint's max_position_embeddings {checkpoint_ceiling}"
                )));
            }
        }
        if offload.is_some() && ctx.shared.no_prefix_cache {
            return Err(CliError::rule(
                "--kv-offload and --no-prefix-cache are contradictory",
            ));
        }
        crate::check_launch(
            decode_width,
            max_resident,
            cli.qwen35_max_model_len,
            ctx.shared
                .max_prefill_tokens
                .unwrap_or(crate::DEFAULT_MAX_PREFILL_TOKENS),
            ctx.shared.tp_size,
            decode_overlap,
            cli.qwen35_snapshot_host_mib,
            resolve_step_policy(&cli),
            offload.as_ref(),
        )
        .map_err(|error| CliError::rule(error.to_string()))
    }

    fn serve_plan(&self, ctx: &LaunchContext<'_>) -> Result<ServePlan, CliError> {
        Ok(ServePlan {
            scheduler_partition_count: resolve_dp_size(ctx),
            // Both generations' templates request the Qwen Coder tool syntax,
            // but upstream `Auto` matches the model *path* by substring: a
            // `Qwen3.8-27B` directory resolves to the JSON `qwen3_json` parser
            // (`docs/models/qwen35/support-qwen38.md`). The line knows better
            // than the directory name.
            auto_tool_call_parser: Some(ParserSelection::Explicit("qwen3_coder".to_string())),
            ..Default::default()
        })
    }

    fn launch(&self, ctx: &LaunchContext<'_>) -> anyhow::Result<LaunchedEngine> {
        crate::launch_with_options(
            ctx.model_path,
            launch_options(ctx),
            resolve_decode_overlap(ctx.shared.decode_overlap)
                .map_err(|error| anyhow::anyhow!(error.to_string()))?,
        )
        .map(LaunchedEngine::Stepped)
    }
}

#[cfg(test)]
mod tests {
    use pegainfer_frontend::model_line::parse_for_line;

    use super::*;

    fn validate_argv(argv: &[&str]) -> Result<(), CliError> {
        validate_argv_with_config(argv, &serde_json::json!({}))
    }

    fn validate_argv_with_config(
        argv: &[&str],
        config: &serde_json::Value,
    ) -> Result<(), CliError> {
        let (shared, matches, provided) =
            parse_for_line(&MODEL_LINE, argv).map_err(|error| CliError::rule(error.to_string()))?;
        let ctx = LaunchContext {
            model_path: std::path::Path::new("unused"),
            config,
            shared: &shared,
            matches: &matches,
        };
        MODEL_LINE.validate(&ctx, &provided)
    }

    fn resolved_launch_options(argv: &[&str]) -> Qwen35LaunchOptions {
        let (shared, matches, _) =
            parse_for_line(&MODEL_LINE, argv).expect("the shared flags parse");
        let config = serde_json::json!({});
        let ctx = LaunchContext {
            model_path: std::path::Path::new("unused"),
            config: &config,
            shared: &shared,
            matches: &matches,
        };
        launch_options(&ctx)
    }

    /// The launch default is one standard chunk on both paths; an explicit
    /// `--max-prefill-tokens` still wins.
    #[test]
    fn default_budget_is_one_standard_chunk() {
        assert_eq!(
            resolved_launch_options(&["pegainfer"]).max_prefill_tokens,
            crate::DEFAULT_MAX_PREFILL_TOKENS
        );
        assert_eq!(
            resolved_launch_options(&["pegainfer", "--tp-size", "2", "--cuda-graph=false"])
                .max_prefill_tokens,
            crate::DEFAULT_MAX_PREFILL_TOKENS
        );
        assert_eq!(
            resolved_launch_options(&[
                "pegainfer",
                "--tp-size",
                "2",
                "--cuda-graph=false",
                "--max-prefill-tokens",
                "4096",
            ])
            .max_prefill_tokens,
            4096
        );
    }

    #[test]
    fn default_step_policy_is_fixed_single_and_tp() {
        assert_eq!(
            resolved_launch_options(&["pegainfer"]).step_policy,
            StepPolicy::Fixed
        );
        assert_eq!(
            resolved_launch_options(&["pegainfer", "--tp-size", "2", "--cuda-graph=false"])
                .step_policy,
            StepPolicy::Fixed
        );
    }

    #[test]
    fn parses_prefill_stall_ms_into_stall_bounded_policy() {
        let policy =
            resolved_launch_options(&["pegainfer", "--qwen35-prefill-stall-ms", "60"]).step_policy;
        assert_eq!(
            policy,
            StepPolicy::StallBounded {
                max_stall_us: 60_000,
                cost_model: crate::StepCostModel::H20_QWEN35_4B,
            }
        );
    }

    #[test]
    fn parses_an_explicit_serving_ceiling() {
        assert_eq!(
            resolved_launch_options(&["pegainfer"]).max_model_len,
            None,
            "the checkpoint's max_position_embeddings is the default ceiling"
        );
        assert_eq!(
            resolved_launch_options(&["pegainfer", "--qwen35-max-model-len", "8192"]).max_model_len,
            Some(8192)
        );
    }

    #[test]
    fn accepts_a_serving_ceiling_at_the_checkpoint_bound() {
        let config = serde_json::json!({ "text_config": { "max_position_embeddings": 4096 } });
        validate_argv_with_config(&["pegainfer", "--qwen35-max-model-len", "4096"], &config)
            .expect("a ceiling equal to the checkpoint bound is legal");
    }

    #[test]
    fn rejects_a_serving_ceiling_above_the_checkpoint_bound() {
        let config = serde_json::json!({ "text_config": { "max_position_embeddings": 4096 } });
        let error =
            validate_argv_with_config(&["pegainfer", "--qwen35-max-model-len", "4097"], &config)
                .unwrap_err()
                .to_string();
        assert!(
            error.contains(
                "Qwen3.5 --qwen35-max-model-len 4097 exceeds the checkpoint's max_position_embeddings 4096"
            ),
            "{error}"
        );
    }

    #[test]
    fn rejects_zero_prefill_stall_ms() {
        let error = validate_argv(&["pegainfer", "--qwen35-prefill-stall-ms", "0"])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("--qwen35-prefill-stall-ms must be at least 1, got 0"),
            "{error}"
        );
    }

    #[test]
    fn rejects_unreachable_prefill_stall_ms() {
        for stall_ms in ["1", "11"] {
            let error = validate_argv(&["pegainfer", "--qwen35-prefill-stall-ms", stall_ms])
                .unwrap_err()
                .to_string();
            assert!(error.contains("at least 12 ms"), "{error}");
        }
    }

    #[test]
    fn rejects_stall_bound_with_stream_overlap() {
        let error = validate_argv(&[
            "pegainfer",
            "--qwen35-prefill-stall-ms",
            "60",
            "--decode-overlap",
            "stream",
            "--decode-width",
            "32",
        ])
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("cannot be combined with --decode-overlap=stream"),
            "{error}"
        );
    }

    #[test]
    fn rejects_contradictory_prefix_cache_flags() {
        let error = validate_argv(&[
            "pegainfer",
            "--qwen35-prefix-cache-mib",
            "128",
            "--no-prefix-cache",
        ])
        .unwrap_err()
        .to_string();
        assert!(error.contains("contradictory"), "{error}");
    }

    #[test]
    fn host_snapshot_budget_requires_gpu_prefix_cache() {
        let error = validate_argv(&["pegainfer", "--qwen35-snapshot-host-mib", "64"])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("requires --qwen35-prefix-cache-mib"),
            "{error}"
        );

        let error = validate_argv(&[
            "pegainfer",
            "--qwen35-snapshot-host-mib",
            "64",
            "--no-prefix-cache",
        ])
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("requires --qwen35-prefix-cache-mib"),
            "{error}"
        );

        let error = validate_argv(&[
            "pegainfer",
            "--qwen35-prefix-cache-mib",
            "128",
            "--qwen35-snapshot-host-mib",
            "64",
            "--no-prefix-cache",
        ])
        .unwrap_err()
        .to_string();
        assert!(error.contains("contradictory"), "{error}");

        validate_argv(&[
            "pegainfer",
            "--qwen35-prefix-cache-mib",
            "128",
            "--qwen35-snapshot-host-mib",
            "64",
        ])
        .expect("host budget should be accepted with a GPU prefix cache");
    }

    #[test]
    fn probe_accepts_qwen35_identity() {
        let json = serde_json::json!({
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "text_config": {"model_type": "qwen3_5_text"}
        });
        MODEL_LINE
            .probe(&json)
            .expect("qwen3_5 config should probe");
    }

    #[test]
    fn accepts_tp_size() {
        validate_argv(&[
            "pegainfer",
            "--tp-size",
            "2",
            "--cuda-graph=false",
            "--qwen35-prefix-cache-mib",
            "128",
        ])
        .expect("Qwen3.5 should accept prefix caching with eager TP startup");
    }

    #[test]
    fn default_capacity_is_128_single_gpu_and_64_tp2() {
        let single = resolved_launch_options(&["pegainfer"]);
        assert_eq!(single.decode_width, 64);
        assert_eq!(single.max_resident, 128);

        let tp2 = resolved_launch_options(&["pegainfer", "--tp-size", "2", "--cuda-graph=false"]);
        assert_eq!(tp2.decode_width, 64);
        assert_eq!(tp2.max_resident, 64);
    }

    #[test]
    fn accepts_shared_stream_overlap() {
        let width = crate::MAX_SHARED_SM_DECODE_BATCH.to_string();
        validate_argv(&[
            "pegainfer",
            "--decode-overlap",
            "stream",
            "--decode-width",
            &width,
        ])
        .expect("Qwen3.5 should accept shared-stream overlap");
    }

    #[test]
    fn rejects_stream_overlap_default_decode_width() {
        let error = validate_argv(&["pegainfer", "--decode-overlap", "stream"])
            .expect_err("Qwen3.5 should reject stream overlap at the default decode_width");
        assert!(error.to_string().contains("decode-width"));
        assert!(
            error
                .to_string()
                .contains(&crate::MAX_SHARED_SM_DECODE_BATCH.to_string())
        );
    }

    #[test]
    fn rejects_green_context_overlap() {
        let error = validate_argv(&["pegainfer", "--decode-overlap", "green-ctx"])
            .expect_err("Qwen3.5 should reject green-context overlap");
        assert!(error.to_string().contains("off|stream"));
    }

    #[test]
    fn accepts_non_bucket_decode_width_and_resident_override() {
        validate_argv(&["pegainfer", "--decode-width", "5", "--max-resident", "10"])
            .expect("Qwen3.5 should accept decode_width between buckets with 2 cohorts");
    }

    #[test]
    fn rejects_zero_decode_width_and_tp2_dual_cohort() {
        let error = validate_argv(&["pegainfer", "--decode-width", "0"])
            .expect_err("Qwen3.5 should reject zero decode_width");
        assert!(
            error.to_string().contains("decode_width must be in 1..="),
            "unexpected error: {error}"
        );

        let tp2_err = validate_argv(&[
            "pegainfer",
            "--tp-size",
            "2",
            "--cuda-graph=false",
            "--max-resident",
            "128",
        ])
        .expect_err("TP2 must reject max_resident > decode_width");
        assert!(
            tp2_err.to_string().contains("single cohort"),
            "unexpected error: {tp2_err}"
        );
    }

    #[test]
    fn rejects_legacy_max_batch_flag() {
        assert!(
            validate_argv(&["pegainfer", "--max-batch", "64"]).is_err(),
            "legacy --max-batch flag must no longer be accepted"
        );
    }

    /// The server resolves `--tool-call-parser` through this plan, so the
    /// line's answer is the parser the served grammar gets: `auto` must become
    /// the Coder parser both generations' templates emit, and an explicit
    /// choice must survive untouched.
    #[test]
    fn auto_tool_call_parser_resolves_to_the_coder_parser() {
        let (shared, matches, _) =
            parse_for_line(&MODEL_LINE, &["pegainfer"]).expect("the shared flags parse");
        let config = serde_json::json!({});
        let ctx = LaunchContext {
            model_path: std::path::Path::new("unused"),
            config: &config,
            shared: &shared,
            matches: &matches,
        };
        let plan = MODEL_LINE.serve_plan(&ctx).expect("the plan builds");

        assert_eq!(
            plan.resolve_tool_call_parser(ParserSelection::Auto),
            ParserSelection::Explicit("qwen3_coder".to_string())
        );
        let explicit = ParserSelection::Explicit("qwen3_xml".to_string());
        assert_eq!(
            plan.resolve_tool_call_parser(explicit.clone()),
            explicit,
            "an explicit name is the caller's to make"
        );
    }

    #[test]
    fn dp_size_defaults_to_one_and_populates_serve_plan() {
        let (shared, matches, _) =
            parse_for_line(&MODEL_LINE, &["pegainfer"]).expect("default flags parse");
        let config = serde_json::json!({});
        let ctx = LaunchContext {
            model_path: std::path::Path::new("unused"),
            config: &config,
            shared: &shared,
            matches: &matches,
        };
        assert_eq!(launch_options(&ctx).dp_size, 1);
        assert_eq!(
            MODEL_LINE
                .serve_plan(&ctx)
                .expect("default plan builds")
                .scheduler_partition_count,
            1
        );

        let (shared, matches, provided) = parse_for_line(
            &MODEL_LINE,
            &["pegainfer", "--tp-size", "2", "--dp-size", "4"],
        )
        .expect("tp x dp flags parse");
        let ctx = LaunchContext {
            model_path: std::path::Path::new("unused"),
            config: &config,
            shared: &shared,
            matches: &matches,
        };
        MODEL_LINE
            .validate(&ctx, &provided)
            .expect("tp=2 x dp=4 should validate");
        let opts = launch_options(&ctx);
        assert_eq!(opts.tp_size, 2);
        assert_eq!(opts.dp_size, 4);
        assert_eq!(
            MODEL_LINE
                .serve_plan(&ctx)
                .expect("dp plan builds")
                .scheduler_partition_count,
            4
        );
    }

    #[test]
    fn rejects_invalid_dp_size_combinations() {
        let err = validate_argv(&["pegainfer", "--dp-size", "0"])
            .unwrap_err()
            .to_string();
        assert!(err.contains("dp_size must be >= 1"), "{err}");

        let err = validate_argv(&["pegainfer", "--dp-size", "2", "--device-ordinal", "1"])
            .unwrap_err()
            .to_string();
        assert!(err.contains("--device-ordinal"), "{err}");

        let err = validate_argv(&["pegainfer", "--tp-size", "4", "--dp-size", "5"])
            .unwrap_err()
            .to_string();
        assert!(err.contains("Triton AOT device table bound"), "{err}");
    }

    #[test]
    fn validates_and_parses_kv_offload_cli_flags() {
        assert!(
            validate_argv(&[
                "pegainfer",
                "--kv-offload",
                "--kv-offload-host-gib",
                "8",
                "--dp-size",
                "2",
            ])
            .is_ok()
        );

        let opts = resolved_launch_options(&[
            "pegainfer",
            "--kv-offload",
            "--kv-offload-host-gib",
            "4",
            "--kv-offload-hugepages",
            "--kv-p2p-metaserver-addr",
            "http://127.0.0.1:50051",
            "--kv-p2p-advertise-addr",
            "10.0.0.1:9100",
            "--kv-p2p-nics",
            "mlx5_0,mlx5_1",
        ]);
        let offload = opts.offload.expect("offload enabled");
        assert_eq!(offload.pinned_pool_bytes, 4 * (1 << 30));
        assert!(offload.use_hugepages);
        let p2p = offload.p2p.expect("p2p enabled");
        assert_eq!(p2p.metaserver_addr, "http://127.0.0.1:50051");
        assert_eq!(p2p.advertise_addr, "10.0.0.1:9100");
        assert_eq!(p2p.rdma_nics, vec!["mlx5_0", "mlx5_1"]);

        let err = validate_argv(&["pegainfer", "--kv-offload", "--tp-size", "2"])
            .unwrap_err()
            .to_string();
        assert!(err.contains("--tp-size=1"), "{err}");

        let err = validate_argv(&["pegainfer", "--kv-offload", "--decode-overlap", "stream"])
            .unwrap_err()
            .to_string();
        assert!(err.contains("--decode-overlap=off"), "{err}");

        let err = validate_argv(&["pegainfer", "--kv-offload", "--kv-offload-host-gib", "0"])
            .unwrap_err()
            .to_string();
        assert!(err.contains("--kv-offload-host-gib"), "{err}");

        let err = validate_argv(&[
            "pegainfer",
            "--kv-offload",
            "--kv-offload-host-gib",
            "1e-12",
        ])
        .unwrap_err()
        .to_string();
        assert!(err.contains("--kv-offload-host-gib"), "{err}");

        let err = validate_argv(&["pegainfer", "--kv-offload", "--kv-offload-host-gib", "1e20"])
            .unwrap_err()
            .to_string();
        assert!(err.contains("--kv-offload-host-gib"), "{err}");

        let err = validate_argv(&["pegainfer", "--kv-offload", "--no-prefix-cache"])
            .unwrap_err()
            .to_string();
        assert!(err.contains("--no-prefix-cache"), "{err}");

        validate_argv(&[
            "pegainfer",
            "--kv-offload",
            "--qwen35-prefix-cache-mib",
            "128",
        ])
        .expect("the offload works alongside the GPU snapshot cache");
        let err = validate_argv(&[
            "pegainfer",
            "--kv-offload",
            "--qwen35-prefix-cache-mib",
            "128",
            "--qwen35-snapshot-host-mib",
            "64",
        ])
        .unwrap_err()
        .to_string();
        assert!(err.contains("--qwen35-snapshot-host-mib"), "{err}");
    }
}
