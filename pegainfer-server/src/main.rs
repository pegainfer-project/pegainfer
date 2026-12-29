//! The pegainfer server binary: pure dispatch over the compiled-in
//! [`ModelLine`]s. Every model-specific flag, rule, and option type lives in
//! its model crate; this file only wires detection, CLI validation, and the
//! serve path selection together.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use anyhow::Context;
use clap::FromArgMatches;
use log::info;
use pegainfer_frontend::engine::LaunchedEngine;
use pegainfer_frontend::logging;
use pegainfer_frontend::model_line::DetectError;
use pegainfer_frontend::model_line::LaunchContext;
use pegainfer_frontend::model_line::ModelLine;
use pegainfer_frontend::model_line::ModelLineRegistry;
use pegainfer_frontend::model_line::SharedArgs;
use pegainfer_frontend::model_line::provided_args;

#[cfg(not(target_env = "msvc"))]
#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

fn model_lines() -> Vec<&'static dyn ModelLine> {
    vec![
        #[cfg(feature = "deepseek-v2-lite")]
        &pegainfer_deepseek_v2_lite::model_line::MODEL_LINE,
        #[cfg(feature = "gemma4")]
        &pegainfer_gemma4::model_line::MODEL_LINE,
        #[cfg(feature = "glm52")]
        &pegainfer_glm52::model_line::MODEL_LINE,
        #[cfg(feature = "k3")]
        &pegainfer_k3::model_line::MODEL_LINE,
        #[cfg(feature = "kimi-k2")]
        &pegainfer_kimi_k2::model_line::MODEL_LINE,
        #[cfg(feature = "qwen3")]
        &pegainfer_qwen3::model_line::MODEL_LINE,
        #[cfg(feature = "qwen35")]
        &pegainfer_qwen35::model_line::MODEL_LINE,
        #[cfg(feature = "qwen4")]
        &pegainfer_qwen4::model_line::MODEL_LINE,
        #[cfg(feature = "rocm")]
        &pegainfer_rocm::qwen3::model_line::MODEL_LINE,
        #[cfg(feature = "ascend")]
        &pegainfer_ascend::qwen3::model_line::MODEL_LINE,
    ]
}

/// One row of [`families`]: a line's feature, the identities its `probe` claims,
/// and whether that line is compiled into this binary.
struct Family {
    feature: &'static str,
    model_types: &'static [&'static str],
    text_model_types: &'static [&'static str],
    compiled: bool,
}

/// Every line the server can be built with, and the identities its `probe`
/// claims.
///
/// This is **a second source of truth by necessity**: the hint exists for the
/// case where the line — and therefore its `probe` — is compiled out, so these
/// strings cannot be read from the line crate. The `qwen4` row is bound to that
/// crate's own `MODEL_TYPE`/`TEXT_MODEL_TYPE` by a test under the feature
/// (`qwen4_hint_identity_matches_the_line_crate`).
///
/// The hint is **identity-only**: it cannot run a compiled-out probe, so it also
/// fires for a variant that probe would refuse — a quantized sibling (its
/// `quantization_config`), tied embeddings, a YaRN rope. It names the feature to
/// rebuild with; it is not a promise that the checkpoint is servable.
fn families() -> [Family; 8] {
    [
        Family {
            feature: "deepseek-v2-lite",
            model_types: &["deepseek_v2"],
            text_model_types: &[],
            compiled: cfg!(feature = "deepseek-v2-lite"),
        },
        Family {
            feature: "gemma4",
            model_types: &["gemma4", "gemma4_unified"],
            text_model_types: &["gemma4_text", "gemma4_unified_text"],
            compiled: cfg!(feature = "gemma4"),
        },
        Family {
            feature: "glm52",
            model_types: &["glm_moe_dsa"],
            text_model_types: &[],
            compiled: cfg!(feature = "glm52"),
        },
        Family {
            feature: "k3",
            model_types: &["kimi_k3"],
            text_model_types: &["kimi_linear"],
            compiled: cfg!(feature = "k3"),
        },
        Family {
            feature: "kimi-k2",
            model_types: &["kimi_k25", "kimi_k2"],
            text_model_types: &["kimi_k2"],
            compiled: cfg!(feature = "kimi-k2"),
        },
        Family {
            feature: "qwen3",
            model_types: &["qwen3"],
            text_model_types: &[],
            compiled: cfg!(feature = "qwen3"),
        },
        Family {
            feature: "qwen35",
            model_types: &["qwen3_5"],
            text_model_types: &["qwen3_5_text"],
            compiled: cfg!(feature = "qwen35"),
        },
        Family {
            feature: "qwen4",
            model_types: &["qwen4_exp", "qwen4_moe"],
            text_model_types: &["qwen4_exp_text", "qwen4_moe_text"],
            compiled: cfg!(feature = "qwen4"),
        },
    ]
}

/// When no compiled-in line claims the config but the identity belongs to a
/// known family, tell the user which feature to rebuild with. See [`families`]
/// for the identity table and its limits.
fn feature_gate_hint(config: &serde_json::Value) -> Option<String> {
    let model_type = config
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    let text_model_type = config
        .get("text_config")
        .and_then(|text| text.get("model_type"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    families().iter().find_map(|family| {
        (!family.compiled
            && (family.model_types.contains(&model_type)
                || family.text_model_types.contains(&text_model_type)))
        .then(|| {
            format!(
                "this looks like a {} model; rebuild pegainfer-server with --features {}",
                family.feature, family.feature
            )
        })
    })
}

/// Process-level escape hatch: once SIGINT/SIGTERM starts the drain, the
/// engine join may block forever behind a wedged scheduler. A plain OS thread
/// enforces the 30s budget independent of the Tokio runtime, and exits only
/// while the serve future is still alive.
#[allow(clippy::exit)]
fn spawn_shutdown_deadline(
    shutdown: tokio_util::sync::CancellationToken,
    serve_done: Arc<AtomicBool>,
) {
    std::thread::spawn(move || {
        while !shutdown.is_cancelled() {
            if serve_done.load(Ordering::Acquire) {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline {
            if serve_done.load(Ordering::Acquire) {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        if !serve_done.load(Ordering::Acquire) {
            eprintln!("shutdown deadline exceeded; forcing exit");
            std::process::exit(1);
        }
    });
}

/// CANN installs its own SIGINT/SIGTERM handlers once its runtime is up, which
/// turns CTRL+C into a signal exit instead of the frontend drain. On Ascend,
/// keep a handler of our own armed and cancel the shutdown token from a manager
/// thread. This is gated to the Ascend feature so every other backend keeps the
/// shared frontend's Tokio signal behavior untouched.
#[cfg(all(unix, feature = "ascend"))]
fn install_ascend_signal_shutdown(shutdown: tokio_util::sync::CancellationToken) {
    use std::sync::Once;
    use std::sync::atomic::AtomicBool;

    static RECEIVED: AtomicBool = AtomicBool::new(false);
    static ONCE: Once = Once::new();

    extern "C" fn handler(_: libc::c_int) {
        RECEIVED.store(true, Ordering::SeqCst);
    }

    fn install() {
        // SAFETY: initializing the mask and installing a plain handler is sound.
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = handler as extern "C" fn(libc::c_int) as usize;
            action.sa_flags = libc::SA_RESTART;
            libc::sigemptyset(&mut action.sa_mask);
            libc::sigaction(libc::SIGINT, &action, std::ptr::null_mut());
            libc::sigaction(libc::SIGTERM, &action, std::ptr::null_mut());
        }
    }

    ONCE.call_once(move || {
        install();
        let _ = std::thread::Builder::new()
            .name("ascend-signal".into())
            .spawn(move || {
                loop {
                    // CANN re-installs its handler once its runtime is up; re-arm ours.
                    install();
                    if RECEIVED.swap(false, Ordering::SeqCst) {
                        shutdown.cancel();
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
            });
    });
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    logging::init_default();
    pegainfer_frontend::tracing::init();

    let registry = ModelLineRegistry::new(model_lines());
    let cmd = registry.build_command(
        clap::Command::new("pegainfer")
            .version(env!("CARGO_PKG_VERSION"))
            .about("PegaInfer GPU inference server"),
    );
    let matches = cmd.clone().get_matches();
    let shared = SharedArgs::from_arg_matches(&matches)
        .map_err(|error| anyhow::anyhow!("invalid CLI args: {error}"))?;
    let provided = provided_args(&matches, &cmd);

    let config_path = shared.model_path.join("config.json");
    let content = std::fs::read_to_string(&config_path)
        .with_context(|| format!("failed to read {}", config_path.display()))?;
    let config: serde_json::Value = serde_json::from_str(&content)
        .with_context(|| format!("failed to parse {}", config_path.display()))?;

    let line = registry.detect(&config).map_err(|error| {
        if matches!(error, DetectError::NoMatch { .. }) {
            if let Some(hint) = feature_gate_hint(&config) {
                return anyhow::anyhow!("{error}; {hint}");
            }
        }
        anyhow::Error::from(error)
    })?;

    registry.validate_provided(line, &provided, &cmd)?;
    shared.validate(&provided)?;
    let ctx = LaunchContext {
        model_path: &shared.model_path,
        config: &config,
        shared: &shared,
        matches: &matches,
    };
    line.validate(&ctx, &provided)?;
    let plan = line.serve_plan(&ctx)?;

    info!("=== pegainfer - {} (GPU) ===", line.name());
    info!("Loading engine...");
    let start = Instant::now();
    info!(
        "Runtime: model_path={}, user-set flags {provided:?}",
        shared.model_path.display(),
    );

    let model_path = shared.model_path.clone();
    let served_model_name = shared.served_model_name.clone();
    let tool_call_parser = plan.resolve_tool_call_parser(shared.tool_call_parser.clone());
    let port = shared.port;

    // Engine load (weights → GPU) runs on a blocking thread so the HTTP
    // frontend (tokenizer, chat templates) loads concurrently. The frontend
    // binds only after the engine registers, so readiness is unchanged.
    let engine_load = tokio::task::spawn_blocking(move || -> anyhow::Result<LaunchedEngine> {
        let ctx = LaunchContext {
            model_path: &shared.model_path,
            config: &config,
            shared: &shared,
            matches: &matches,
        };
        line.launch(&ctx)
            .with_context(|| format!("failed to start {} engine", line.name()))
    });

    let serve_done = Arc::new(AtomicBool::new(false));
    let serve_result = if let Some(lora_modules) = plan.lora_modules {
        // LoRA routes need the engine's control plane when the router is
        // built, so this path stays sequential.
        let launched = engine_load
            .await
            .context("engine loader thread panicked")??;
        let LaunchedEngine::Stepped(engine) = launched else {
            anyhow::bail!("LoRA serving requires a step-driven engine");
        };
        info!("Engine loaded: elapsed_ms={}", start.elapsed().as_millis());
        let max_model_len =
            pegainfer_frontend::vllm::load_max_model_len(&model_path).unwrap_or(4096);
        // The LoRA lane drains and then joins the engine exactly like the
        // default lane, so it needs the same process-level escape hatch: a
        // wedged scheduler must not hold shutdown past the 30s budget. Arm it
        // only now — the signal handlers take over from the default
        // kill-on-signal behavior, which must stay in force while the
        // uncancellable blocking load runs.
        let shutdown = tokio_util::sync::CancellationToken::new();
        spawn_shutdown_deadline(shutdown.clone(), serve_done.clone());
        pegainfer_frontend::vllm::cancel_token_on_signal(&shutdown);
        #[cfg(all(unix, feature = "ascend"))]
        install_ascend_signal_shutdown(shutdown.clone());
        Box::pin(pegainfer_frontend::vllm::serve_model_with_lora_routes(
            engine,
            model_path.to_string_lossy().into_owned(),
            served_model_name.into_iter().collect(),
            tool_call_parser,
            lora_modules,
            port,
            max_model_len,
            shutdown,
        ))
        .await
    } else {
        let shutdown = tokio_util::sync::CancellationToken::new();
        spawn_shutdown_deadline(shutdown.clone(), serve_done.clone());
        let engine = {
            let shutdown = shutdown.clone();
            async move {
                let handle = engine_load
                    .await
                    .context("engine loader thread panicked")??;
                info!("Engine loaded: elapsed_ms={}", start.elapsed().as_millis());
                // The blocking load can't be cancelled, so signals keep their
                // default kill behavior until the engine is up; only then
                // switch to graceful shutdown.
                pegainfer_frontend::vllm::cancel_token_on_signal(&shutdown);
                #[cfg(all(unix, feature = "ascend"))]
                install_ascend_signal_shutdown(shutdown.clone());
                anyhow::Ok(handle)
            }
        };
        if plan.prefill_only {
            pegainfer_frontend::vllm::serve_prefill_only_with_engine_count(
                engine,
                &model_path,
                served_model_name.into_iter().collect(),
                tool_call_parser.clone(),
                port,
                None,
                plan.scheduler_partition_count,
                shutdown,
            )
            .await
        } else if let Some(extend_router) = plan.extend_router {
            pegainfer_frontend::vllm::serve_with_router_extension(
                engine,
                &model_path,
                served_model_name.into_iter().collect(),
                tool_call_parser,
                port,
                None,
                plan.scheduler_partition_count,
                shutdown,
                extend_router,
            )
            .await
        } else {
            pegainfer_frontend::vllm::serve_with_engine_count(
                engine,
                &model_path,
                served_model_name.into_iter().collect(),
                tool_call_parser,
                port,
                None,
                plan.scheduler_partition_count,
                shutdown,
            )
            .await
        }
    }
    .context("vLLM frontend server failed");

    // Export the final batch of request spans before the runtime tears down.
    // Flush before propagating an error too — a failed server is exactly where
    // the last buffered spans matter. No-op when tracing was never enabled.
    pegainfer_frontend::tracing::flush();
    serve_done.store(true, Ordering::Release);
    serve_result?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(feature = "glm52"))]
    #[test]
    fn hint_names_the_feature_for_a_known_but_uncompiled_family() {
        let config = serde_json::json!({"model_type": "glm_moe_dsa"});
        let hint = feature_gate_hint(&config).expect("glm52 identity should hint");
        assert!(hint.contains("--features glm52"), "{hint}");
    }

    #[cfg(not(feature = "gemma4"))]
    #[test]
    fn hint_matches_text_config_identities() {
        let config = serde_json::json!({"text_config": {"model_type": "gemma4_unified_text"}});
        let hint = feature_gate_hint(&config).expect("gemma4 text identity should hint");
        assert!(hint.contains("--features gemma4"), "{hint}");
    }

    #[cfg(feature = "qwen3")]
    #[test]
    fn hint_is_silent_for_a_compiled_family() {
        let config = serde_json::json!({"model_type": "qwen3"});
        assert!(feature_gate_hint(&config).is_none());
    }

    #[test]
    fn hint_is_silent_for_an_unknown_family() {
        let config = serde_json::json!({"model_type": "frobnicate_lm"});
        assert!(feature_gate_hint(&config).is_none());
    }

    /// Binds the qwen4 row of [`families`] to the line crate's own constants, so
    /// changing one side without the other fails here.
    #[cfg(feature = "qwen4")]
    #[test]
    fn qwen4_hint_identity_matches_the_line_crate() {
        use pegainfer_qwen4::MODEL_TYPE;
        use pegainfer_qwen4::MOE_MODEL_TYPE;
        use pegainfer_qwen4::MOE_TEXT_MODEL_TYPE;
        use pegainfer_qwen4::TEXT_MODEL_TYPE;
        let family = families()
            .into_iter()
            .find(|family| family.feature == "qwen4")
            .expect("the qwen4 family is always listed");
        assert_eq!(family.model_types, [MODEL_TYPE, MOE_MODEL_TYPE].as_slice());
        assert_eq!(
            family.text_model_types,
            [TEXT_MODEL_TYPE, MOE_TEXT_MODEL_TYPE].as_slice()
        );
    }
}
