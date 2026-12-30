use std::collections::HashMap;
use std::collections::HashSet;
use std::future::Future;
use std::num::NonZeroU32;
use std::os::fd::IntoRawFd;
use std::os::unix::net::UnixListener;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use anyhow::ensure;
use axum::Router;
use log::warn;
use serde::Deserialize;
use tokio::sync::RwLock;
use tokio_util::sync::CancellationToken;
use vllm_chat::LoadModelBackendsOptions;
use vllm_chat::load_model_backends;
use vllm_engine_core_client::TransportMode;
use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputBackend;
use vllm_server::AccessLogConfig;
use vllm_server::ApiServerOptions;
use vllm_server::ChatTemplateContentFormatOption;
use vllm_server::Config;
use vllm_server::CoordinatorMode;
use vllm_server::CorsConfig;
use vllm_server::CustomHistogramBuckets;
use vllm_server::DEFAULT_KEEP_ALIVE_TIMEOUT;
use vllm_server::DEFAULT_LOG_STATS_INTERVAL;
use vllm_server::DefaultMmLoras;
use vllm_server::FingerprintMode;
use vllm_server::GenerationConfigMode;
use vllm_server::HttpListenerMode;
pub use vllm_server::ParserSelection;
use vllm_server::RendererSelection;
use vllm_text::backend::hf::HfOverrides;

use crate::engine::LaunchedEngine;

mod admission;
mod bridge;
mod history;
mod http;
mod lora;
mod qwen3_thinking;
mod reasoning_effort;
mod request_contract;
mod wire;

use bridge::LocalEngineBridge;
use bridge::ipc_endpoint;
use bridge::local_ipc_namespace;
pub use lora::LoraModule;
use lora::load_startup_lora_modules;
use lora::lora_openai_routes;
use lora::lora_routes;
pub use lora::parse_lora_modules_arg;

#[derive(Debug, Deserialize)]
struct ModelLenConfig {
    max_position_embeddings: Option<u32>,
    text_config: Option<Box<ModelLenConfig>>,
}

impl ModelLenConfig {
    fn max_model_len(&self) -> Option<u32> {
        self.max_position_embeddings
            .or_else(|| self.text_config.as_ref()?.max_model_len())
    }
}

/// Serve while the engine is still loading: the HTTP frontend (tokenizer,
/// chat templates) starts immediately and the engine bridge attaches once
/// `engine` resolves. HTTP binds only after the bridge registers, so a
/// reachable port still means the engine is ready.
///
/// Pass `max_model_len: None` to read `max_position_embeddings` from
/// `model_path/config.json`; pass `Some(n)` when the path has no config
/// (e.g. a HuggingFace model id for the sim frontend).
/// `tool_call_parser` selects the output tool-call parser (see the
/// `--tool-call-parser` CLI flag for the `Auto` matching caveat).
pub async fn serve(
    engine: impl Future<Output = Result<LaunchedEngine>> + Send + 'static,
    model_path: &Path,
    served_model_name: Vec<String>,
    tool_call_parser: ParserSelection,
    port: u16,
    max_model_len: Option<u32>,
    shutdown: CancellationToken,
) -> Result<()> {
    serve_with_engine_count(
        engine,
        model_path,
        served_model_name,
        tool_call_parser,
        port,
        max_model_len,
        1,
        shutdown,
    )
    .await
}

/// Serve one HTTP endpoint backed by `engine_count` frontend-visible engine
/// identities. Data-parallel model lines use one identity per scheduler
/// partition; ordinary model lines call [`serve`] and get the single-engine
/// case.
pub async fn serve_with_engine_count(
    engine: impl Future<Output = Result<LaunchedEngine>> + Send + 'static,
    model_path: &Path,
    served_model_name: Vec<String>,
    tool_call_parser: ParserSelection,
    port: u16,
    max_model_len: Option<u32>,
    engine_count: usize,
    shutdown: CancellationToken,
) -> Result<()> {
    serve_model_on_host(
        engine,
        model_path.to_string_lossy().into_owned(),
        served_model_name,
        tool_call_parser,
        "0.0.0.0".to_string(),
        port,
        resolve_max_model_len(model_path, max_model_len),
        engine_count,
        shutdown,
    )
    .await
}

/// Serve as [`serve_with_engine_count`] does, behind the caller's routes:
/// `extend_router` takes the vLLM router and returns the one that listens.
/// An engine refuses what it does not serve here, with a 400 before the
/// request reaches it, as the prefill-only contract does.
#[allow(clippy::too_many_arguments)]
pub async fn serve_with_router_extension<F>(
    engine: impl Future<Output = Result<LaunchedEngine>> + Send + 'static,
    model_path: &Path,
    served_model_name: Vec<String>,
    tool_call_parser: ParserSelection,
    port: u16,
    max_model_len: Option<u32>,
    engine_count: usize,
    shutdown: CancellationToken,
    extend_router: F,
) -> Result<()>
where
    F: FnOnce(Router) -> Router,
{
    serve_model_on_host_with_router_extension(
        engine,
        model_path.to_string_lossy().into_owned(),
        served_model_name,
        tool_call_parser,
        "0.0.0.0".to_string(),
        port,
        resolve_max_model_len(model_path, max_model_len),
        engine_count,
        shutdown,
        extend_router,
    )
    .await
}

/// Serve an endpoint that requires `max_tokens=1`.
#[allow(clippy::too_many_arguments)]
pub async fn serve_prefill_only_with_engine_count(
    engine: impl Future<Output = Result<LaunchedEngine>> + Send + 'static,
    model_path: &Path,
    served_model_name: Vec<String>,
    tool_call_parser: ParserSelection,
    port: u16,
    max_model_len: Option<u32>,
    engine_count: usize,
    shutdown: CancellationToken,
) -> Result<()> {
    serve_with_router_extension(
        engine,
        model_path,
        served_model_name,
        tool_call_parser,
        port,
        max_model_len,
        engine_count,
        shutdown,
        request_contract::prefill_only_routes,
    )
    .await
}

pub async fn serve_model_with_lora_routes(
    engine: crate::engine::Engine,
    model_id: impl Into<String>,
    served_model_name: Vec<String>,
    tool_call_parser: ParserSelection,
    lora_modules: Vec<LoraModule>,
    port: u16,
    max_model_len: u32,
    shutdown: CancellationToken,
) -> Result<()> {
    let model_id = model_id.into();
    let adapter_names = Arc::new(RwLock::new(HashSet::new()));
    // The Option is the capability: only engines that minted a LoRA channel
    // can serve these routes.
    let control = engine
        .lora
        .clone()
        .ok_or_else(|| anyhow::anyhow!("engine does not expose LoRA adapter control"))?;
    load_startup_lora_modules(&control, &adapter_names, &lora_modules).await?;
    let base_model_name = served_model_name
        .first()
        .cloned()
        .unwrap_or_else(|| model_id.clone());
    serve_model_on_host_with_router_extension(
        std::future::ready(Ok(LaunchedEngine::Stepped(engine))),
        model_id,
        served_model_name.clone(),
        tool_call_parser,
        "0.0.0.0".to_string(),
        port,
        max_model_len,
        1,
        shutdown,
        move |router| {
            let lora_router = lora_routes(control, Arc::clone(&adapter_names));
            let openai_router = lora_openai_routes(
                router.clone(),
                base_model_name,
                served_model_name,
                Arc::clone(&adapter_names),
            );
            openai_router.merge(lora_router).fallback_service(router)
        },
    )
    .await
}

async fn serve_model_on_host(
    engine: impl Future<Output = Result<LaunchedEngine>> + Send + 'static,
    model_id: String,
    served_model_name: Vec<String>,
    tool_call_parser: ParserSelection,
    host: String,
    port: u16,
    max_model_len: u32,
    engine_count: usize,
    shutdown: CancellationToken,
) -> Result<()> {
    serve_model_on_host_with_router_extension(
        engine,
        model_id,
        served_model_name,
        tool_call_parser,
        host,
        port,
        max_model_len,
        engine_count,
        shutdown,
        |router| router,
    )
    .await
}

async fn serve_model_on_host_with_router_extension<F>(
    engine: impl Future<Output = Result<LaunchedEngine>> + Send + 'static,
    model_id: String,
    served_model_name: Vec<String>,
    tool_call_parser: ParserSelection,
    host: String,
    port: u16,
    max_model_len: u32,
    engine_count: usize,
    shutdown: CancellationToken,
    extend_router: F,
) -> Result<()>
where
    F: FnOnce(Router) -> Router,
{
    ensure!(engine_count > 0, "frontend engine_count must be positive");
    let data_parallel_size = u32::try_from(engine_count)
        .map_err(|_| anyhow::anyhow!("frontend engine_count {engine_count} exceeds u32"))?;
    let namespace = local_ipc_namespace()?;
    let input_address = ipc_endpoint(&namespace, "input.sock");
    let output_address = ipc_endpoint(&namespace, "output.sock");
    // vllm-server adopts already-bound listeners (the supervisor's role in
    // upstream's Python deployment); binding them here means the bridge can
    // connect at any time, the server owns and closes the descriptors.
    let input_listener_fd = UnixListener::bind(namespace.join("input.sock"))?.into_raw_fd();
    let output_listener_fd = UnixListener::bind(namespace.join("output.sock"))?.into_raw_fd();

    let health_slot = http::new_health_slot();
    let metrics_slot = http::new_metrics_slot();
    let admission = admission::Admission::for_engine_count(engine_count);

    // The signal token only starts the frontend drain; the server token stays
    // alive until the drain finishes so the listener keeps answering /ready
    // 503 and refuses new work while in-flight requests complete.
    let server_shutdown = CancellationToken::new();
    // Keep the bridge token independent of `server_shutdown`: disconnecting the
    // bridge's ZMQ sockets while `vllm_server` is still finishing its own
    // shutdown causes `vllm_server` to report a spurious engine-death error.
    // The bridge is cancelled after `vllm_server` returns (or immediately on an
    // engine-side failure).
    let bridge_shutdown = CancellationToken::new();

    // Start resolving the engine immediately so it runs concurrently with
    // loading the checkpoint's tokenizer/template backends below.
    let engine_future = tokio::spawn(engine);

    // The request-shaping layers and the bridge's stop-token check read the
    // served checkpoint's template, tokenizer, and EOS hints once here;
    // vllm-server loads its own afterwards and reports its own error if the
    // model is genuinely broken.
    let chat_template = qwen3_thinking::chat_template(&model_id).await;
    let backends = match Box::pin(load_model_backends(
        &model_id,
        LoadModelBackendsOptions {
            chat_template: chat_template.clone(),
            language_model_only: true,
            ..Default::default()
        },
    ))
    .await
    {
        Ok(backends) => Some(backends),
        Err(error) => {
            warn!(
                "chat request shaping and stop-ID EOS probe disabled: \
                 backends for {model_id} did not load: {error}"
            );
            None
        }
    };
    let model_eos = backends
        .as_ref()
        .and_then(|b| match b.text_backend.sampling_hints() {
            Ok(hints) => Some(Arc::new(wire::ModelEosInfo {
                primary: hints.primary_eos_token_id,
                extra: hints.extra_eos_token_ids,
            })),
            Err(error) => {
                warn!("stop-ID EOS probe disabled: sampling_hints for {model_id} failed: {error}");
                None
            }
        });

    // The HTTP server runs concurrently with the engine load: vllm-server
    // spends ~1s loading the tokenizer and chat templates before it waits for
    // an engine to register, so neither waits on the other. This task attaches
    // the bridge once the engine resolves and runs it to completion; on engine
    // failure it cancels the server so the error surfaces instead of hanging
    // in the registration wait.
    let engine_task = tokio::spawn({
        let shutdown = shutdown.clone();
        let server_shutdown = server_shutdown.clone();
        let bridge_shutdown = bridge_shutdown.clone();
        let input_address = input_address.clone();
        let output_address = output_address.clone();
        let health_slot = health_slot.clone();
        let metrics_slot = metrics_slot.clone();
        let admission = admission.clone();
        let model_eos = model_eos.clone();
        async move {
            let launched = match engine_future.await {
                Ok(Ok(launched)) => launched,
                Ok(Err(error)) => {
                    server_shutdown.cancel();
                    return Err(error);
                }
                Err(join_error) => {
                    server_shutdown.cancel();
                    return Err(anyhow::anyhow!("engine startup task failed: {join_error}"));
                }
            };
            let mut bridges = tokio::task::JoinSet::new();
            // Stepped engines own their scheduler threads; reaped below after
            // the bridges (and with them the scheduler handles) are gone.
            let mut scheduler_joins: Vec<std::thread::JoinHandle<()>> = Vec::new();
            match launched {
                LaunchedEngine::Handle(handle) => {
                    let actual_partitions = handle.scheduler_partition_count();
                    if actual_partitions != engine_count {
                        server_shutdown.cancel();
                        anyhow::bail!(
                            "frontend declared {engine_count} engines but the resolved handle \
                             exposes {actual_partitions} scheduler partitions"
                        );
                    }
                    let servable_limit = handle.servable_len().map(|cap| max_model_len.min(cap));
                    let max_model_len = servable_limit.unwrap_or(max_model_len);
                    let partition_metrics: Vec<_> = (0..engine_count)
                        .filter_map(|engine_index| {
                            handle
                                .metrics_watch_for(engine_index)
                                .map(http::PartitionMetrics::Watch)
                        })
                        .collect();
                    if partition_metrics.len() == engine_count {
                        http::publish_metrics(&metrics_slot, partition_metrics);
                    }
                    for engine_index in 0..engine_count {
                        let bridge = LocalEngineBridge {
                            input_address: input_address.clone(),
                            output_address: output_address.clone(),
                            handle: handle.clone(),
                            model_eos: model_eos.clone(),
                            max_model_len,
                            engine_index: engine_index as u32,
                            data_parallel_size,
                            metrics_watch: handle.metrics_watch_for(engine_index),
                            admission: admission.clone(),
                        };
                        let shutdown = bridge_shutdown.clone();
                        bridges.spawn(async move { (engine_index, bridge.run(shutdown).await) });
                    }
                    drop(handle);
                }
                LaunchedEngine::Stepped(engine) => {
                    let actual_schedulers = engine.schedulers.len();
                    if actual_schedulers != engine_count {
                        server_shutdown.cancel();
                        anyhow::bail!(
                            "frontend declared {engine_count} engines but the launched engine \
                             exposes {actual_schedulers} schedulers"
                        );
                    }
                    let readers: Vec<_> = engine
                        .metrics_readers()
                        .into_iter()
                        .map(http::PartitionMetrics::Stepped)
                        .collect();
                    if !readers.is_empty() {
                        http::publish_metrics(&metrics_slot, readers);
                    }
                    let healths = engine.healths();
                    if !healths.is_empty() {
                        http::publish_health(&health_slot, healths);
                    }
                    let info = engine.info;
                    let servable_limit = info.servable_len.map(|cap| max_model_len.min(cap));
                    let max_model_len = servable_limit.unwrap_or(max_model_len);
                    for (engine_index, scheduler) in engine.schedulers.into_iter().enumerate() {
                        scheduler_joins.push(scheduler.join);
                        let bridge = bridge::SteppedEngineBridge {
                            input_address: input_address.clone(),
                            output_address: output_address.clone(),
                            scheduler: scheduler.handle,
                            kv_capacity: info.kv_capacity,
                            features: info.features,
                            model_eos: model_eos.clone(),
                            max_num_seqs: info.max_num_seqs,
                            max_model_len,
                            engine_index: engine_index as u32,
                            data_parallel_size,
                            admission: admission.clone(),
                        };
                        let shutdown = bridge_shutdown.clone();
                        bridges.spawn(async move { (engine_index, bridge.run(shutdown).await) });
                    }
                }
            }

            let mut bridge_error = None;
            while let Some(joined) = bridges.join_next().await {
                match joined {
                    Ok((_, Ok(()))) if bridge_shutdown.is_cancelled() => {}
                    // Once graceful shutdown has finished draining and cancelled
                    // `server_shutdown`, `vllm_server` is tearing down its ZMQ
                    // listeners; a transport error in that window before
                    // `bridge_shutdown` cancels is expected teardown.
                    Ok((engine_index, Err(error)))
                        if shutdown.is_cancelled() && server_shutdown.is_cancelled() =>
                    {
                        warn!(
                            "local vLLM engine {engine_index} bridge exited during server teardown: {error:#}"
                        );
                    }
                    Ok((engine_index, Ok(()))) => {
                        bridge_error = Some(anyhow::anyhow!(
                            "local vLLM engine {engine_index} bridge exited unexpectedly"
                        ));
                        break;
                    }
                    Ok((engine_index, Err(error))) => {
                        bridge_error = Some(
                            error
                                .context(format!("local vLLM engine {engine_index} bridge failed")),
                        );
                        break;
                    }
                    Err(error) => {
                        bridge_error = Some(anyhow::anyhow!(
                            "local vLLM engine bridge task panicked: {error}"
                        ));
                        break;
                    }
                }
            }
            if let Some(error) = &bridge_error {
                let healths = health_slot.read().expect("health slot poisoned").clone();
                if let Some(healths) = healths {
                    for health in &healths {
                        health.mark_failed(format!("{error:#}"));
                    }
                    // Keep the listener up long enough for /health to report
                    // 503 before the process winds down.
                    tokio::time::sleep(Duration::from_secs(2)).await;
                }
                server_shutdown.cancel();
                bridge_shutdown.cancel();
                // Let the other bridges abort their requests and flush their output.
                while bridges.join_next().await.is_some() {}
            }
            // The bridges are gone, and with them the partition handles:
            // submission channels are disconnected, so the drivers drain and
            // exit. Reap their threads to surface scheduler panics.
            if !scheduler_joins.is_empty() {
                let _ = tokio::task::spawn_blocking(move || {
                    for join in scheduler_joins {
                        if join.join().is_err() {
                            warn!("scheduler thread panicked during shutdown");
                        }
                    }
                })
                .await;
            }
            match bridge_error {
                Some(error) => Err(error),
                None => Ok(()),
            }
        }
    });

    let effort_aliases = reasoning_effort::probe_effort_aliases(&model_id, backends.as_ref());
    let boundary = backends.map(|b| Arc::new(history::Boundary::new(&b)));
    let prefill_thinking = chat_template.is_some();

    // Compose the caller's router extension (e.g. LoRA) underneath the
    // health/ready/metrics routes and the admission gate. The request-shaping
    // layers stay outermost so the boundary sees the rendered template.
    let extension = {
        let health_slot = health_slot.clone();
        let metrics_slot = metrics_slot.clone();
        let admission = admission.clone();
        move |router: Router| {
            let router = reasoning_effort::normalize_chat_requests(
                history::mark_history(extend_router(router), boundary, prefill_thinking),
                effort_aliases,
            );
            http::routes(health_slot.clone(), metrics_slot, admission, router)
        }
    };
    http::start_watchdog(
        health_slot.clone(),
        admission.clone(),
        server_shutdown.clone(),
    );
    http::drain_on_shutdown(
        shutdown.clone(),
        health_slot.clone(),
        admission.clone(),
        server_shutdown.clone(),
    );

    let config = Config {
        transport_mode: TransportMode::Bootstrapped {
            input_listener_fd,
            output_listener_fd,
            engine_start_index: 0,
            engine_count,
            data_parallel_size: engine_count,
            // The in-process bridge registers once the engine future resolves,
            // so this bounds the whole engine load (multi-GPU MoE models take
            // minutes, cold starts longer). Load *failure* already cancels the
            // server via the engine task; this only catches a truly hung load.
            ready_timeout: Duration::from_mins(30),
        },
        coordinator_mode: CoordinatorMode::None,
        model: model_id,
        revision: None,
        tokenizer: None,
        hf_config: None,
        skip_tokenizer_init: false,
        hf_token: None,
        hf_overrides: HfOverrides::default(),
        generation_config: GenerationConfigMode::Auto,
        override_generation_config: serde_json::Map::new(),
        served_model_name,
        listener_mode: HttpListenerMode::BindTcp { host, port },
        tool_call_parser,
        reasoning_parser: ParserSelection::default(),
        tool_strict_level: None,
        // No engine compiles grammars. With xgrammar selected, vllm-chat adds
        // its own grammar to tool requests, which the bridge would then refuse;
        // any other backend leaves only the constraints a client asked for.
        structured_outputs_backend: StructuredOutputBackend::Guidance,
        renderer: RendererSelection::default(),
        chat_template,
        default_chat_template_kwargs: None,
        reasoning_effort_map: HashMap::new(),
        // As in Python vLLM, a request that brings its own template is refused.
        trust_request_chat_template: false,
        exclude_tools_when_tool_choice_none: false,
        limit_mm_per_prompt: HashMap::new(),
        mm_processor_kwargs: HashMap::new(),
        // Startup adapters go through the engine-side LoRA channel
        // (`load_startup_lora_modules`), never the upstream static loader.
        lora_modules: Vec::new(),
        default_mm_loras: DefaultMmLoras::default(),
        chat_template_content_format: ChatTemplateContentFormatOption::default(),
        max_logprobs: None,
        language_model_only: true,
        cors: CorsConfig::default(),
        access_log: AccessLogConfig::default(),
        root_path: None,
        api_keys: Vec::new(),
        api_server_options: ApiServerOptions {
            enable_log_requests: true,
            enable_prompt_tokens_details: true,
            enable_request_id_headers: false,
            enable_scale_out: false,
            enable_per_request_metrics: false,
            sse_keep_alive_interval: None,
            ..ApiServerOptions::default()
        },
        // The bridge reports no engine config hash to build one from.
        fingerprint_mode: FingerprintMode::None,
        // Upstream ties the scheduler-stats and request-event metric recorders
        // to this flag, and the bridge's stats are what `/metrics` exports; the
        // periodic stats log line comes with it.
        disable_log_stats: false,
        custom_histogram_buckets: CustomHistogramBuckets::default(),
        log_stats_interval: Some(DEFAULT_LOG_STATS_INTERVAL),
        disable_request_id_randomization: false,
        keep_alive_on_engine_death: false,
        grpc_listener_mode: None,
        manages_engine: false,
        // The frontend drain owns the 30s budget: 22s of request drain plus a
        // 2s health window leave this 5s force-stop inside it.
        shutdown_timeout: Duration::from_secs(5),
        stream_interval: NonZeroU32::MIN,
        keep_alive_timeout: DEFAULT_KEEP_ALIVE_TIMEOUT,
        profiler: None,
        tls: None,
    };

    let result = Box::pin(vllm_server::serve_with_router_extension(
        config,
        server_shutdown,
        extension,
    ))
    .await;
    // Stop the bridge (no-op if the caller's shutdown already cancelled it),
    // then collect the engine task. If the server failed while the engine is
    // still loading, the uncancellable blocking load must finish first.
    bridge_shutdown.cancel();
    if result.is_err() && !engine_task.is_finished() {
        warn!("HTTP server failed; waiting for the in-flight engine load to finish before exit");
    }
    let result = match engine_task.await {
        Ok(Ok(())) => result,
        // Engine failed: the server either saw the cancel or failed on the
        // engine's disconnect, so the engine error is the one worth reporting.
        // A server that failed on its own leaves the bridge waiting for the
        // cancel; its error is logged in case both failed.
        Ok(Err(engine_error)) => {
            if let Err(server_error) = &result {
                warn!("the HTTP server failed too: {server_error:#}");
            }
            Err(engine_error)
        }
        Err(join_error) => result.and(Err(anyhow::anyhow!(
            "engine startup task panicked: {join_error}"
        ))),
    };
    let _ = std::fs::remove_dir_all(namespace);
    result
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MaxModelLenMiss {
    Unreadable,
    InvalidJson,
    MissingField,
}

fn read_max_model_len(model_path: &Path) -> Result<u32, MaxModelLenMiss> {
    let content = std::fs::read_to_string(model_path.join("config.json"))
        .map_err(|_| MaxModelLenMiss::Unreadable)?;
    let config = serde_json::from_str::<ModelLenConfig>(&content)
        .map_err(|_| MaxModelLenMiss::InvalidJson)?;
    config.max_model_len().ok_or(MaxModelLenMiss::MissingField)
}

pub fn load_max_model_len(model_path: &Path) -> Option<u32> {
    read_max_model_len(model_path).ok()
}

fn resolve_max_model_len(model_path: &Path, max_model_len: Option<u32>) -> u32 {
    max_model_len.unwrap_or_else(|| match read_max_model_len(model_path) {
        Ok(len) => len,
        Err(miss) => {
            const FALLBACK_MAX_MODEL_LEN: u32 = 4096;
            match miss {
                MaxModelLenMiss::Unreadable => warn!(
                    "config.json missing or unreadable at {}/config.json; capping max_model_len at {FALLBACK_MAX_MODEL_LEN}. \
                     Requests are limited to this length — check the model path.",
                    model_path.display()
                ),
                MaxModelLenMiss::InvalidJson => warn!(
                    "{}/config.json is not valid JSON; capping max_model_len at {FALLBACK_MAX_MODEL_LEN}. \
                     Requests are limited to this length.",
                    model_path.display()
                ),
                MaxModelLenMiss::MissingField => warn!(
                    "max_position_embeddings not found in {}/config.json; capping max_model_len at {FALLBACK_MAX_MODEL_LEN}. \
                     Requests are limited to this length — set max_position_embeddings in the model config if it supports more.",
                    model_path.display()
                ),
            }
            FALLBACK_MAX_MODEL_LEN
        }
    })
}

/// Cancel `token` on the first SIGINT or SIGTERM. Installing the handlers
/// replaces the default kill behavior — only call this once whatever the token
/// guards can actually wind down (e.g. after an uncancellable blocking engine
/// load has finished), otherwise the signal turns into a no-op wait.
pub fn cancel_token_on_signal(token: &CancellationToken) {
    let shutdown = token.clone();
    tokio::spawn(async move {
        #[cfg(unix)]
        {
            use tokio::signal::unix::SignalKind;
            use tokio::signal::unix::signal;
            let mut interrupt =
                signal(SignalKind::interrupt()).expect("failed to install SIGINT handler");
            let mut terminate =
                signal(SignalKind::terminate()).expect("failed to install SIGTERM handler");
            tokio::select! {
                _ = interrupt.recv() => {}
                _ = terminate.recv() => {}
            }
        }
        #[cfg(not(unix))]
        {
            if let Err(error) = tokio::signal::ctrl_c().await {
                warn!("failed to install CTRL+C handler: {error}");
            }
        }
        shutdown.cancel();
    });
}

pub fn shutdown_token_from_signals() -> CancellationToken {
    let token = CancellationToken::new();
    cancel_token_on_signal(&token);
    token
}

#[cfg(test)]
mod max_model_len_tests {
    use super::*;

    fn write_config(dir: &tempfile::TempDir, contents: &str) {
        std::fs::write(dir.path().join("config.json"), contents).expect("write config.json");
    }

    #[test]
    fn top_level_max_position_embeddings_is_loaded() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_config(&dir, r#"{"max_position_embeddings":8192}"#);
        assert_eq!(read_max_model_len(dir.path()), Ok(8192));
        assert_eq!(load_max_model_len(dir.path()), Some(8192));
        assert_eq!(resolve_max_model_len(dir.path(), None), 8192);
    }

    #[test]
    fn nested_text_config_max_position_embeddings_is_loaded() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_config(&dir, r#"{"text_config":{"max_position_embeddings":32768}}"#);
        assert_eq!(read_max_model_len(dir.path()), Ok(32768));
        assert_eq!(load_max_model_len(dir.path()), Some(32768));
        assert_eq!(resolve_max_model_len(dir.path(), None), 32768);
    }

    #[test]
    fn missing_config_json_is_unreadable() {
        let dir = tempfile::tempdir().expect("tempdir");
        assert_eq!(
            read_max_model_len(dir.path()),
            Err(MaxModelLenMiss::Unreadable)
        );
        assert_eq!(load_max_model_len(dir.path()), None);
        assert_eq!(resolve_max_model_len(dir.path(), None), 4096);
    }

    #[cfg(unix)]
    #[test]
    fn chmod_000_config_json_is_unreadable() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().expect("tempdir");
        let config_path = dir.path().join("config.json");
        std::fs::write(&config_path, r#"{"max_position_embeddings":8192}"#)
            .expect("write config.json");
        std::fs::set_permissions(&config_path, std::fs::Permissions::from_mode(0o000))
            .expect("chmod 000");
        // Root can still read mode 000 files; only assert when the read actually fails.
        if std::fs::read_to_string(&config_path).is_err() {
            assert_eq!(
                read_max_model_len(dir.path()),
                Err(MaxModelLenMiss::Unreadable)
            );
            assert_eq!(load_max_model_len(dir.path()), None);
            assert_eq!(resolve_max_model_len(dir.path(), None), 4096);
        }
        let _ = std::fs::set_permissions(&config_path, std::fs::Permissions::from_mode(0o644));
    }

    #[test]
    fn invalid_json_config_is_invalid_json() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_config(&dir, "{not json");
        assert_eq!(
            read_max_model_len(dir.path()),
            Err(MaxModelLenMiss::InvalidJson)
        );
        assert_eq!(load_max_model_len(dir.path()), None);
        assert_eq!(resolve_max_model_len(dir.path(), None), 4096);
    }

    #[test]
    fn missing_length_field_is_missing_field() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_config(&dir, r#"{"model_type":"qwen3"}"#);
        assert_eq!(
            read_max_model_len(dir.path()),
            Err(MaxModelLenMiss::MissingField)
        );
        assert_eq!(load_max_model_len(dir.path()), None);
        assert_eq!(resolve_max_model_len(dir.path(), None), 4096);
    }
}
