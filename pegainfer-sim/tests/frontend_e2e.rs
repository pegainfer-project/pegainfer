use std::collections::BTreeSet;
use std::fs;
use std::net::TcpListener;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use anyhow::Context;
use anyhow::Result;
use anyhow::anyhow;
use anyhow::bail;
use pegainfer_frontend::engine::Engine;
use pegainfer_frontend::engine::EngineInfo;
use pegainfer_frontend::engine::FinishReason;
use pegainfer_frontend::engine::LiveScheduler;
use pegainfer_frontend::engine::PrefixCacheCounters;
use pegainfer_frontend::engine::QueuedRequest;
use pegainfer_frontend::engine::RequestFeatures;
use pegainfer_frontend::engine::RequestId;
use pegainfer_frontend::engine::RequestLedger;
use pegainfer_frontend::engine::Scheduler;
use pegainfer_frontend::engine::SchedulerMetrics;
use pegainfer_frontend::engine::spawn_scheduler;
use pegainfer_sim::SimulatedEngineConfig;
use pegainfer_sim::profile::EngineProfile;
use pegainfer_sim::profile::LoadedEngineProfile;
use pegainfer_sim::profile::MixedAdditive;
use pegainfer_sim::profile::PredictorModel;
use pegainfer_sim::profile::StepShape;
use pegainfer_sim::start_engine;
use pegainfer_sim::start_engine_with_partitions;
use pegainfer_sim::worker::WorkerRequest;
use pegainfer_sim::worker::WorkerState;
use reqwest::Client;
use serde_json::Value;
use serde_json::json;
use tempfile::TempDir;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

const HTTP_TIMEOUT: Duration = Duration::from_secs(10);
const MODEL_NAME: &str = "pegainfer-sim-e2e";
const METRICS_MODEL_NAME: &str = "pegainfer-sim-e2e-metrics";
const SLOW_METRICS_MODEL_NAME: &str = "pegainfer-sim-e2e-slow-metrics";
const SPEC_METRICS_MODEL_NAME: &str = "pegainfer-sim-e2e-spec-metrics";
const PREFIX_METRICS_MODEL_NAME: &str = "pegainfer-sim-e2e-prefix-metrics";
const PROFILE_GATE_MODEL_NAME: &str = "pegainfer-sim-online-gate";
const REFUSAL_MODEL_NAME: &str = "pegainfer-sim-e2e-refusal";
const ZERO_COST_MODEL_NAME: &str = "pegainfer-sim-zero-cost";
/// The pretend drafter the spec-metrics server runs: `K` and how many of those
/// draft tokens each verify step accepts.
const SPEC_K: usize = 3;
const SPEC_ACCEPTED: usize = 2;
const ABORT_METRICS_MODEL_NAME: &str = "pegainfer-sim-e2e-abort-metrics";
const PREFIX_MISS_METRICS_MODEL_NAME: &str = "pegainfer-sim-e2e-prefix-miss-metrics";
const PREFIX_LOGPROBS_MODEL_NAME: &str = "pegainfer-sim-e2e-prefix-logprobs-metrics";
/// Long enough that a request is admitted (counting its lookup) well before it
/// can emit a token, so abandoning it leaves a delta with no output to ride.
const ABORT_TTFT_MS: f64 = 400.0;
/// Long enough that the request is admitted while the whole suite runs at once,
/// and short enough that the client gives up inside that prefill window.
const ABORT_CLIENT_TIMEOUT: Duration = Duration::from_millis(250);
/// The pretend lookup the prefix-metrics server reports on every admitted
/// ordinary request: 8 prompt tokens queried, 5 found in local KV and 2 of the
/// remainder restored from the connector.
const PREFIX_PROMPT: usize = 8;
const PREFIX_LOCAL_HITS: usize = 5;
const PREFIX_EXTERNAL_HITS: usize = 2;
const SERVER_START_ATTEMPTS: usize = 5;

struct SimServer {
    base_url: String,
    model_name: String,
    shutdown: CancellationToken,
    task: JoinHandle<Result<()>>,
    _model_dir: TempDir,
}

impl SimServer {
    async fn spawn() -> Result<Self> {
        Self::spawn_with_model_dir(model_dir_with_minimal_metadata()?).await
    }

    async fn spawn_partitioned() -> Result<Self> {
        Self::spawn_with_config(
            model_dir_with_minimal_metadata()?,
            2,
            METRICS_MODEL_NAME,
            SimulatedEngineConfig::new(0.0, 1000.0, 0.0, 1)?,
        )
        .await
    }

    /// A single engine whose every decode step is a verify step, so the
    /// stepped bridge has spec-decode counters to stamp onto its batches.
    async fn spawn_with_drafter() -> Result<Self> {
        Self::spawn_with_config(
            model_dir_with_minimal_metadata()?,
            1,
            SPEC_METRICS_MODEL_NAME,
            SimulatedEngineConfig::new(0.0, 1000.0, 0.0, 1)?
                .with_speculative_decoding(SPEC_K, SPEC_ACCEPTED),
        )
        .await
    }

    /// A single engine that reports a scripted prefix lookup on every admitted
    /// request, so the stepped bridge has prefix-cache counters (local and
    /// external) to stamp onto its batches. Each server gets its own name
    /// because they share one process-wide Prometheus registry: two tests
    /// driving the same `model_name` would add into the same series and each
    /// would then see the other's totals.
    async fn spawn_with_prefix_cache_as(model_name: &'static str) -> Result<Self> {
        Self::spawn_with_config(
            model_dir_with_minimal_metadata()?,
            1,
            model_name,
            SimulatedEngineConfig::new(0.0, 1000.0, 0.0, 1)?
                .with_prefix_cache(PREFIX_LOCAL_HITS, PREFIX_EXTERNAL_HITS),
        )
        .await
    }

    /// As `spawn_with_prefix_cache_as`, but the scripted lookup matches nothing, so the counters must
    /// show a query with no hit rather than a cache that was never asked.
    async fn spawn_with_miss_prefix_cache() -> Result<Self> {
        Self::spawn_with_config(
            model_dir_with_minimal_metadata()?,
            1,
            PREFIX_MISS_METRICS_MODEL_NAME,
            SimulatedEngineConfig::new(0.0, 1000.0, 0.0, 1)?.with_prefix_cache(0, 0),
        )
        .await
    }

    /// A scripted lookup plus a slow prefill: the request counts its lookup on
    /// admission and is then abandoned without ever emitting a token.
    async fn spawn_aborting_prefix_cache() -> Result<Self> {
        Self::spawn_with_config(
            model_dir_with_minimal_metadata()?,
            1,
            ABORT_METRICS_MODEL_NAME,
            SimulatedEngineConfig::new(ABORT_TTFT_MS, 1000.0, 0.0, 1)?
                .with_prefix_cache(PREFIX_LOCAL_HITS, PREFIX_EXTERNAL_HITS),
        )
        .await
    }

    async fn spawn_slow() -> Result<Self> {
        Self::spawn_with_config(
            model_dir_with_minimal_metadata()?,
            1,
            SLOW_METRICS_MODEL_NAME,
            SimulatedEngineConfig::new(0.0, 1000.0, 80.0, 1)?,
        )
        .await
    }

    async fn spawn_with_model_dir(model_dir: TempDir) -> Result<Self> {
        Self::spawn_with_config(
            model_dir,
            1,
            MODEL_NAME,
            SimulatedEngineConfig::new(0.0, 1000.0, 0.0, 1)?,
        )
        .await
    }

    async fn spawn_with_config(
        model_dir: TempDir,
        engine_count: usize,
        model_name: &str,
        config: SimulatedEngineConfig,
    ) -> Result<Self> {
        let mut last_error = None;
        for attempt in 1..=SERVER_START_ATTEMPTS {
            match Self::spawn_once(&model_dir, engine_count, model_name, config.clone()).await {
                Ok(started) => {
                    return Ok(Self {
                        base_url: started.base_url,
                        model_name: started.model_name,
                        shutdown: started.shutdown,
                        task: started.task,
                        _model_dir: model_dir,
                    });
                }
                Err(error) => {
                    last_error = Some(error);
                    if attempt < SERVER_START_ATTEMPTS {
                        tokio::time::sleep(Duration::from_millis(100)).await;
                    }
                }
            }
        }

        Err(last_error.unwrap_or_else(|| anyhow!("sim frontend startup was not attempted")))
            .with_context(|| {
                format!("failed to start sim frontend after {SERVER_START_ATTEMPTS} attempts")
            })
    }

    async fn spawn_once(
        model_dir: &TempDir,
        engine_count: usize,
        model_name: &str,
        config: SimulatedEngineConfig,
    ) -> Result<StartedSimServer> {
        let port = reserve_loopback_port()?;
        let base_url = format!("http://127.0.0.1:{port}");
        let shutdown = CancellationToken::new();
        let engine = start_engine_with_partitions(&config, engine_count);
        let server_shutdown = shutdown.clone();
        let served_model_name = model_name.to_string();
        let started_model_name = served_model_name.clone();
        let model_path_buf = model_dir.path().to_path_buf();
        let mut task = tokio::spawn(async move {
            pegainfer_frontend::vllm::serve_with_engine_count(
                std::future::ready(Ok(engine.into())),
                &model_path_buf,
                vec![served_model_name],
                pegainfer_frontend::vllm::ParserSelection::Auto,
                port,
                Some(128),
                engine_count,
                server_shutdown,
            )
            .await
        });

        let client = test_client()?;
        let health_result = tokio::select! {
            result = wait_for_health(&client, &base_url) => result,
            result = &mut task => {
                return match result {
                    Ok(Ok(())) => Err(anyhow!("sim frontend exited before becoming healthy")),
                    Ok(Err(error)) => Err(error).context("sim frontend exited before becoming healthy"),
                    Err(error) => Err(error).context("sim frontend task panicked"),
                };
            }
        };

        if let Err(error) = health_result {
            shutdown.cancel();
            let _ = tokio::time::timeout(Duration::from_secs(10), task).await;
            return Err(error);
        }

        Ok(StartedSimServer {
            base_url,
            model_name: started_model_name,
            shutdown,
            task,
        })
    }

    async fn shutdown(self) -> Result<()> {
        self.shutdown.cancel();
        tokio::time::timeout(Duration::from_secs(10), self.task)
            .await
            .context("timed out waiting for sim frontend shutdown")?
            .context("sim frontend task panicked")?
    }
}

struct StartedSimServer {
    base_url: String,
    model_name: String,
    shutdown: CancellationToken,
    task: JoinHandle<Result<()>>,
}

#[derive(Debug, Eq, PartialEq)]
struct PlanTrace {
    shape: StepShape,
    duration_us: u64,
    admitted: Vec<u64>,
    prefill: Vec<(u64, u32)>,
    decode: Vec<(u64, u32)>,
}

fn profile_fixture(name: &str) -> Result<(TempDir, LoadedEngineProfile)> {
    let (profile_bytes, manifest_name, manifest_bytes): (&[u8], &str, &[u8]) = match name {
        "online-step-gate.json" => (
            include_bytes!("fixtures/online-step-gate.json"),
            "online-step-gate.manifest.json",
            include_bytes!("fixtures/online-step-gate.manifest.json"),
        ),
        "online-zero-cost.json" => (
            include_bytes!("fixtures/online-zero-cost.json"),
            "online-zero-cost.manifest.json",
            include_bytes!("fixtures/online-zero-cost.manifest.json"),
        ),
        "functional-step-gate.json" => (
            include_bytes!("fixtures/functional-step-gate.json"),
            "functional-step-gate.manifest.json",
            include_bytes!("fixtures/functional-step-gate.manifest.json"),
        ),
        other => bail!("unknown profile fixture {other}"),
    };
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join(name), profile_bytes)?;
    fs::write(dir.path().join(manifest_name), manifest_bytes)?;
    let profile = EngineProfile::load_from_path(dir.path().join(name))?;
    Ok((dir, profile))
}

fn replay_profiled_worker(profile: &LoadedEngineProfile) -> Result<Vec<PlanTrace>> {
    let mut worker = WorkerState::new(profile.scheduler.clone())?;
    for request in [
        WorkerRequest {
            id: 1_u64,
            prompt_tokens: 4,
            output_tokens: 2,
        },
        WorkerRequest {
            id: 2,
            prompt_tokens: 2,
            output_tokens: 2,
        },
        WorkerRequest {
            id: 3,
            prompt_tokens: 1,
            output_tokens: 2,
        },
    ] {
        assert!(matches!(
            worker.submit(request)?,
            pegainfer_sim::worker::SubmissionResult::Queued
        ));
    }

    let mut trace = Vec::new();
    let mut observed_waiting = false;
    while !worker.is_idle() {
        observed_waiting |= worker.waiting_len() > 0;
        let plan = worker
            .plan_step()?
            .context("worker with active requests produced no step")?;
        let step_id = plan.id();
        let shape = plan.shape();
        let estimate = profile.estimate_step(shape)?;
        assert!(matches!(
            estimate.source,
            pegainfer_sim::profile::StepTimingSource::FixedStep
        ));
        assert!(
            shape.decode_reqs <= profile.scheduler.max_num_seqs,
            "decode request count exceeded scheduler capacity: {shape:?}"
        );
        assert!(
            shape.decode_reqs + shape.prefill_tokens_in_step
                <= profile.scheduler.max_num_batched_tokens,
            "step token count exceeded scheduler capacity: {shape:?}"
        );
        let entry = PlanTrace {
            shape,
            duration_us: estimate.duration_us,
            admitted: plan.admitted().to_vec(),
            prefill: plan
                .prefill()
                .iter()
                .map(|work| (work.request_id, work.tokens))
                .collect(),
            decode: plan
                .decode()
                .iter()
                .map(|work| (work.request_id, work.context_tokens))
                .collect(),
        };
        worker.complete_step(step_id)?;
        trace.push(entry);
    }
    assert!(observed_waiting, "replay must exercise sequence admission");
    Ok(trace)
}

fn empty_model_dir() -> Result<TempDir> {
    tempfile::tempdir().context("failed to create temp model dir")
}

fn model_dir_with_minimal_metadata() -> Result<TempDir> {
    let dir = empty_model_dir()?;

    // The simulated frontend still builds the normal vLLM text/chat stack.
    // Token-id prompts avoid tokenizer encode work, but generated ids still
    // need a tokenizer for detokenization and a tiny config for metadata.
    fs::write(dir.path().join("tokenizer.json"), TINY_TOKENIZER_JSON)
        .context("failed to write tiny tokenizer.json")?;
    fs::write(
        dir.path().join("tokenizer_config.json"),
        TINY_TOKENIZER_CONFIG_JSON,
    )
    .context("failed to write tiny tokenizer_config.json")?;
    fs::write(dir.path().join("config.json"), TINY_CONFIG_JSON)
        .context("failed to write tiny config.json")?;

    Ok(dir)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn simulated_engine_serves_openai_completions_over_http() -> Result<()> {
    let server = SimServer::spawn().await?;
    let client = test_client()?;

    assert_models_endpoint(&client, &server.base_url, &server.model_name).await?;
    assert_non_streaming_completion_has_output(&client, &server.base_url, &server.model_name)
        .await?;
    assert_streaming_completion_emits_done(&client, &server.base_url, &server.model_name).await?;

    server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn binary_debug_log_leaves_out_http_library_output() -> Result<()> {
    let model_dir = model_dir_with_minimal_metadata()?;
    let log_path = model_dir.path().join("stderr.log");
    let port = reserve_loopback_port()?;
    let mut server = tokio::process::Command::new(env!("CARGO_BIN_EXE_pegainfer-sim"))
        .arg("--model-path")
        .arg(model_dir.path())
        .args(["--model-id", MODEL_NAME, "--port", &port.to_string()])
        .env("RUST_LOG", "debug")
        .stderr(fs::File::create(&log_path)?)
        .kill_on_drop(true)
        .spawn()?;

    let client = test_client()?;
    let base_url = format!("http://127.0.0.1:{port}");
    wait_for_health(&client, &base_url).await?;
    assert_non_streaming_completion_has_output(&client, &base_url, MODEL_NAME).await?;
    server.kill().await?;

    let log = fs::read_to_string(&log_path)?;
    assert!(log.contains("DEBUG"), "no debug lines in:\n{log}");
    assert!(!log.contains("tower_http"), "tower_http lines in:\n{log}");
    Ok(())
}

#[test]
fn profiled_worker_replay_is_deterministic_and_bounded() -> Result<()> {
    let (_fixture_dir, profile) = profile_fixture("online-step-gate.json")?;
    let first = replay_profiled_worker(&profile)?;
    let second = replay_profiled_worker(&profile)?;

    assert_eq!(
        first, second,
        "same profile and arrivals must replay identically"
    );
    assert!(
        first
            .iter()
            .any(|step| step.shape.prefill_tokens_in_step > 0),
        "replay must include prefill work"
    );
    assert!(
        first.iter().any(|step| step.shape.decode_reqs > 0),
        "replay must include decode work"
    );
    assert!(
        first
            .iter()
            .all(|step| step.duration_us == first[0].duration_us),
        "fixed predictor must price every in-domain step consistently"
    );

    Ok(())
}

#[test]
fn zero_cost_profile_fixture_is_valid() -> Result<()> {
    let (_fixture_dir, profile) = profile_fixture("online-zero-cost.json")?;
    assert!(
        profile.predictor.model
            == pegainfer_sim::profile::PredictorModel::FixedStep { duration_us: 0 },
        "zero-cost fixture must not add synthetic engine delay"
    );
    let estimate = profile.estimate_step(StepShape {
        decode_reqs: 1,
        sum_decode_ctx_tokens: 2,
        prefill_tokens_in_step: 0,
    })?;
    assert_eq!(estimate.duration_us, 0);

    Ok(())
}

#[test]
fn functional_profile_prices_pure_work_and_fails_closed() -> Result<()> {
    let (_fixture_dir, profile) = profile_fixture("functional-step-gate.json")?;
    let prefill = profile.estimate_step(StepShape {
        decode_reqs: 0,
        sum_decode_ctx_tokens: 0,
        prefill_tokens_in_step: 2,
    })?;
    assert_eq!(prefill.duration_us, 1_000);
    assert_eq!(
        prefill.source,
        pegainfer_sim::profile::StepTimingSource::PrefillPiecewise
    );

    let decode = profile.estimate_step(StepShape {
        decode_reqs: 1,
        sum_decode_ctx_tokens: 2,
        prefill_tokens_in_step: 0,
    })?;
    assert_eq!(decode.duration_us, 3_000);
    assert_eq!(
        decode.source,
        pegainfer_sim::profile::StepTimingSource::DecodeSurface
    );

    let mixed = profile.estimate_step(StepShape {
        decode_reqs: 1,
        sum_decode_ctx_tokens: 2,
        prefill_tokens_in_step: 1,
    });
    assert!(
        mixed.is_err(),
        "mixed work must fail without a mixed predictor"
    );

    let out_of_domain = profile.estimate_step(StepShape {
        decode_reqs: 1,
        sum_decode_ctx_tokens: 5,
        prefill_tokens_in_step: 0,
    });
    assert!(out_of_domain.is_err(), "profile coverage must fail closed");
    Ok(())
}

#[test]
fn serving_rejects_incomplete_functional_profiles() -> Result<()> {
    let (_fixture_dir, mut profile) = profile_fixture("functional-step-gate.json")?;
    if let PredictorModel::Functional { mixed, .. } = &mut profile.profile.predictor.model {
        *mixed = Some(MixedAdditive {
            intercept_us: 0,
            kind: None,
        });
    }
    SimulatedEngineConfig::default().with_engine_profile(profile.clone())?;
    for missing in ["prefill", "decode", "mixed"] {
        let mut partial = profile.clone();
        if let PredictorModel::Functional {
            prefill,
            decode,
            mixed,
        } = &mut partial.profile.predictor.model
        {
            match missing {
                "prefill" => *prefill = None,
                "decode" => *decode = None,
                _ => *mixed = None,
            }
        }
        SimulatedEngineConfig::default()
            .with_engine_profile(partial)
            .expect_err(&format!("serving must reject a missing {missing} model"));
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unpriced_prefill_and_decode_requests_leave_server_running() -> Result<()> {
    let (_fixture_dir, mut profile) = profile_fixture("functional-step-gate.json")?;
    if let PredictorModel::Functional { decode, mixed, .. } = &mut profile.profile.predictor.model {
        decode
            .as_mut()
            .context("fixture decode model missing")?
            .sum_decode_ctx_tokens = vec![3, 4];
        *mixed = Some(MixedAdditive {
            intercept_us: 0,
            kind: None,
        });
    }
    let config = SimulatedEngineConfig::default().with_engine_profile(profile)?;
    let model_name = "pegainfer-sim-unpriced-request";
    let server =
        SimServer::spawn_with_config(model_dir_with_minimal_metadata()?, 1, model_name, config)
            .await?;
    let client = test_client()?;

    for prompt in [vec![1], vec![1, 2]] {
        let refused = client
            .post(format!("{}/v1/completions", server.base_url))
            .json(&json!({
                "model": model_name,
                "prompt": prompt,
                "max_tokens": 2,
                "temperature": 0.0,
                "ignore_eos": true
            }))
            .send()
            .await?;
        assert_eq!(refused.status(), reqwest::StatusCode::INTERNAL_SERVER_ERROR);

        let valid = client
            .post(format!("{}/v1/completions", server.base_url))
            .json(&json!({
                "model": model_name,
                "prompt": [1, 2, 3],
                "max_tokens": 2,
                "temperature": 0.0,
                "ignore_eos": true
            }))
            .send()
            .await?
            .error_for_status()?
            .json::<Value>()
            .await?;
        assert_eq!(valid["choices"][0]["finish_reason"], "length");
        assert_eq!(valid["usage"]["completion_tokens"], 2);
    }
    wait_for_metrics(
        &client,
        &server.base_url,
        &[
            ("vllm:num_requests_running", "0", 0.0),
            ("vllm:num_requests_waiting", "0", 0.0),
        ],
        model_name,
    )
    .await?;
    server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn profiled_online_worker_serves_multi_request_workload() -> Result<()> {
    let (_fixture_dir, profile) = profile_fixture("online-step-gate.json")?;
    let config = SimulatedEngineConfig::default().with_engine_profile(profile)?;
    let server = SimServer::spawn_with_config(
        model_dir_with_minimal_metadata()?,
        1,
        PROFILE_GATE_MODEL_NAME,
        config,
    )
    .await?;
    let client = test_client()?;

    assert_models_endpoint(&client, &server.base_url, PROFILE_GATE_MODEL_NAME).await?;

    let base_url = server.base_url.clone();
    let post_request = move |client: Client| {
        let url = format!("{base_url}/v1/completions");
        tokio::spawn(async move {
            client
                .post(url)
                .header(reqwest::header::CONTENT_TYPE, "application/json")
                .json(&json!({
                    "model": PROFILE_GATE_MODEL_NAME,
                    "prompt": [1, 2],
                    "max_tokens": 2,
                    "temperature": 0.0,
                    "ignore_eos": true
                }))
                .send()
                .await?
                .error_for_status()?
                .json::<Value>()
                .await
                .context("failed to parse profiled completion")
        })
    };

    let mut requests = vec![post_request(client.clone()), post_request(client.clone())];
    // Capacity ordering is asserted by the deterministic worker replay; the
    // HTTP gate checks stable post-drain counters instead of a transient scrape.
    requests.push(post_request(client.clone()));

    for request in requests {
        let response = request
            .await
            .context("profiled completion task panicked")??;
        assert_eq!(
            response["choices"][0]["finish_reason"].as_str(),
            Some("length"),
            "profiled completion must consume the requested output budget: {response}"
        );
    }
    wait_for_metrics(
        &client,
        &server.base_url,
        &[
            ("vllm:num_requests_running", "0", 0.0),
            ("vllm:num_requests_waiting", "0", 0.0),
            ("vllm:prompt_tokens_total", "0", 6.0),
            ("vllm:generation_tokens_total", "0", 6.0),
        ],
        PROFILE_GATE_MODEL_NAME,
    )
    .await?;
    wait_for_labeled_metrics(
        &client,
        &server.base_url,
        &[(
            "vllm:request_success_total",
            "0",
            &[("finished_reason", "length")][..],
            3.0,
        )],
        PROFILE_GATE_MODEL_NAME,
    )
    .await?;

    server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn zero_cost_profile_measures_frontend_baseline() -> Result<()> {
    let (_fixture_dir, profile) = profile_fixture("online-zero-cost.json")?;
    let config = SimulatedEngineConfig::default().with_engine_profile(profile)?;
    let server = SimServer::spawn_with_config(
        model_dir_with_minimal_metadata()?,
        1,
        ZERO_COST_MODEL_NAME,
        config,
    )
    .await?;
    let client = test_client()?;
    let started = Instant::now();
    let response = client
        .post(format!("{}/v1/completions", server.base_url))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .json(&json!({
            "model": ZERO_COST_MODEL_NAME,
            "prompt": [1, 2],
            "max_tokens": 2,
            "temperature": 0.0,
            "ignore_eos": true
        }))
        .send()
        .await?
        .error_for_status()?
        .json::<Value>()
        .await?;
    let elapsed = started.elapsed();
    assert_eq!(
        response["choices"][0]["finish_reason"].as_str(),
        Some("length"),
        "zero-cost completion must still traverse the normal frontend: {response}"
    );
    eprintln!(
        "zero-cost profile frontend baseline: {:.3} ms",
        elapsed.as_secs_f64() * 1_000.0
    );

    server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn one_http_endpoint_exports_per_engine_scheduler_metrics() -> Result<()> {
    let server = SimServer::spawn_partitioned().await?;
    let client = test_client()?;

    assert_non_streaming_completion_has_output(&client, &server.base_url, &server.model_name)
        .await?;
    // Two real schedulers: a finishing step stamps drained occupancy, so both
    // engines settle at zero. There is no watch to inject fake KV/running.
    wait_for_metrics(
        &client,
        &server.base_url,
        &[
            ("vllm:num_requests_running", "0", 0.0),
            ("vllm:num_requests_running", "1", 0.0),
            ("vllm:num_requests_waiting", "0", 0.0),
            ("vllm:num_requests_waiting", "1", 0.0),
            ("vllm:kv_cache_usage_perc", "0", 0.0),
            ("vllm:kv_cache_usage_perc", "1", 0.0),
        ],
        &server.model_name,
    )
    .await?;

    server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stepped_bridge_reports_spec_decode_counters_to_prometheus() -> Result<()> {
    // One verify step per decode step, so the totals are the drafter's shape
    // times the tokens generated: 4 drafts, 4 x 3 = 12 proposed, 4 x 2 = 8
    // accepted, and positions 0 and 1 credited every step.
    const SPEC_MAX_TOKENS: usize = 4;

    let server = SimServer::spawn_with_drafter().await?;
    let client = test_client()?;

    let body = json!({
        "model": server.model_name,
        "prompt": [1, 2],
        "max_tokens": SPEC_MAX_TOKENS,
        "temperature": 0.0,
        "ignore_eos": true,
    });
    client
        .post(format!("{}/v1/completions", server.base_url))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(body.to_string())
        .send()
        .await?
        .error_for_status()?;

    let drafts = SPEC_MAX_TOKENS as f64;
    // `_total` is appended at exposition; the registered name scrapes empty.
    wait_for_metrics(
        &client,
        &server.base_url,
        &[
            ("vllm:spec_decode_num_drafts_total", "0", drafts),
            (
                "vllm:spec_decode_num_draft_tokens_total",
                "0",
                drafts * SPEC_K as f64,
            ),
            (
                "vllm:spec_decode_num_accepted_tokens_total",
                "0",
                drafts * SPEC_ACCEPTED as f64,
            ),
        ],
        &server.model_name,
    )
    .await?;

    wait_for_labeled_metrics(
        &client,
        &server.base_url,
        &[
            (
                "vllm:spec_decode_num_accepted_tokens_per_pos_total",
                "0",
                &[("position", "0")][..],
                drafts,
            ),
            (
                "vllm:spec_decode_num_accepted_tokens_per_pos_total",
                "0",
                &[("position", "1")][..],
                drafts,
            ),
            (
                "vllm:spec_decode_num_accepted_tokens_per_pos_total",
                "0",
                &[("position", "2")][..],
                0.0,
            ),
        ],
        &server.model_name,
    )
    .await?;

    // Exposition is one series per draft slot the drafter has, so the fixed
    // `MAX_SPEC_TOKENS` array width must not leak past `K`.
    let metrics = client
        .get(format!("{}/metrics", server.base_url))
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    let leaked: Vec<_> = metrics
        .lines()
        .filter(|line| {
            line.contains(&format!("model_name=\"{}\"", server.model_name))
                && line.contains(&format!("position=\"{SPEC_K}\""))
        })
        .collect();
    assert!(
        leaked.is_empty(),
        "per-position series past K={SPEC_K} were exposed: {leaked:?}"
    );

    server.shutdown().await
}

/// A request that is admitted and then aborted produces no tokens to carry its
/// prefix delta: only the cached-token metadata record, then nothing. The
/// stepped bridge still has to ship that delta in a stats-only batch, or the
/// lookup is lost for good (and a later batch must not re-send it).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn aborted_request_still_ships_its_prefix_lookup() -> Result<()> {
    let server = SimServer::spawn_aborting_prefix_cache().await?;
    let client = test_client()?;
    let abandoning = test_client_with_timeout(ABORT_CLIENT_TIMEOUT)?;

    let body = json!({
        "model": server.model_name,
        "prompt": vec![1u32; PREFIX_PROMPT],
        "max_tokens": 4,
        "temperature": 0.0,
        "ignore_eos": true,
    })
    .to_string();

    // Abandoned mid-prefill: admitted (so its lookup was counted), never served.
    // Asserting the timeout is what keeps this an abort rather than a normal
    // completion — with `let _ =` the test would also pass if it finished.
    match abandoning
        .post(format!("{}/v1/completions", server.base_url))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(body.clone())
        .send()
        .await
    {
        Ok(response) => panic!(
            "the abandoned request was served instead of timing out: {}",
            response.status()
        ),
        Err(error) => assert!(
            error.is_timeout(),
            "the abandoned request failed for the wrong reason: {error}"
        ),
    }

    // A second request drives the next step — the moment a stranded delta would
    // be flushed, and the moment a re-sent one would double the total.
    client
        .post(format!("{}/v1/completions", server.base_url))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(body)
        .send()
        .await?
        .error_for_status()?;

    // All four families carry both lookups exactly once. Only the second
    // request emits tokens, yet the first one's lookup must land too: the
    // totals are those of two admitted requests, split into the local hits and
    // the externally-restored hits, with no delta replayed on top.
    let queries = 2.0 * PREFIX_PROMPT as f64;
    let external_queries = 2.0 * (PREFIX_PROMPT - PREFIX_LOCAL_HITS) as f64;
    wait_for_metrics(
        &client,
        &server.base_url,
        &[
            ("vllm:prefix_cache_queries_total", "0", queries),
            (
                "vllm:prefix_cache_hits_total",
                "0",
                2.0 * PREFIX_LOCAL_HITS as f64,
            ),
            (
                "vllm:external_prefix_cache_queries_total",
                "0",
                external_queries,
            ),
            (
                "vllm:external_prefix_cache_hits_total",
                "0",
                2.0 * PREFIX_EXTERNAL_HITS as f64,
            ),
        ],
        &server.model_name,
    )
    .await?;

    server.shutdown().await
}

/// A cache that is asked and misses is different from one that is never asked,
/// and the counters must keep them apart: the query advances while the hit
/// stays at zero. Counting hits alone would report a 100% hit rate for a cache
/// that never warms.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prefix_cache_miss_counts_its_query_without_a_hit() -> Result<()> {
    let server = SimServer::spawn_with_miss_prefix_cache().await?;
    let client = test_client()?;

    let body = json!({
        "model": server.model_name,
        "prompt": vec![1u32; PREFIX_PROMPT],
        "max_tokens": 1,
        "temperature": 0.0,
        "ignore_eos": true,
    });

    client
        .post(format!("{}/v1/completions", server.base_url))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(body.to_string())
        .send()
        .await?
        .error_for_status()?;

    // The whole prompt was queried and nothing came back locally. With no local
    // hit to subtract, the connector was asked about all of it and restored
    // none — every family is present, but only the queries move.
    wait_for_metrics(
        &client,
        &server.base_url,
        &[
            ("vllm:prefix_cache_queries_total", "0", PREFIX_PROMPT as f64),
            ("vllm:prefix_cache_hits_total", "0", 0.0),
            (
                "vllm:external_prefix_cache_queries_total",
                "0",
                PREFIX_PROMPT as f64,
            ),
            ("vllm:external_prefix_cache_hits_total", "0", 0.0),
        ],
        &server.model_name,
    )
    .await?;

    server.shutdown().await
}

/// A prompt-scoring request forwards its prompt whole instead of consulting the
/// prefix cache, so it must move none of the four families — on a server that
/// does report a lookup for ordinary requests.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prompt_logprobs_request_counts_no_prefix_lookup() -> Result<()> {
    let server = SimServer::spawn_with_prefix_cache_as(PREFIX_LOGPROBS_MODEL_NAME).await?;
    let client = test_client()?;

    // Establish that this engine does count, so the zeroes below cannot come
    // from a server that never counts anything.
    client
        .post(format!("{}/v1/completions", server.base_url))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(
            json!({
                "model": server.model_name,
                "prompt": vec![1u32; PREFIX_PROMPT],
                "max_tokens": 1,
                "temperature": 0.0,
                "ignore_eos": true,
            })
            .to_string(),
        )
        .send()
        .await?
        .error_for_status()?;
    wait_for_metrics(
        &client,
        &server.base_url,
        &[("vllm:prefix_cache_queries_total", "0", PREFIX_PROMPT as f64)],
        &server.model_name,
    )
    .await?;

    // Same prompt, but scored: no lookup runs, so the totals must not move.
    // They are cumulative, so a second lookup would show up as `2 * PROMPT`.
    client
        .post(format!("{}/v1/completions", server.base_url))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(
            json!({
                "model": server.model_name,
                "prompt": vec![1u32; PREFIX_PROMPT],
                "max_tokens": 1,
                "temperature": 0.0,
                "prompt_logprobs": 0,
            })
            .to_string(),
        )
        .send()
        .await?
        .error_for_status()?;

    wait_for_metrics(
        &client,
        &server.base_url,
        &[
            ("vllm:prefix_cache_queries_total", "0", PREFIX_PROMPT as f64),
            (
                "vllm:prefix_cache_hits_total",
                "0",
                PREFIX_LOCAL_HITS as f64,
            ),
            (
                "vllm:external_prefix_cache_queries_total",
                "0",
                (PREFIX_PROMPT - PREFIX_LOCAL_HITS) as f64,
            ),
            (
                "vllm:external_prefix_cache_hits_total",
                "0",
                PREFIX_EXTERNAL_HITS as f64,
            ),
        ],
        &server.model_name,
    )
    .await?;

    server.shutdown().await
}

/// Without the knob there is no lookup at all, so a cache-disabled engine must
/// report zero queries — not the prompt length of everything it served.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prefix_cache_counters_stay_zero_when_no_lookup_runs() -> Result<()> {
    let server = SimServer::spawn().await?;
    let client = test_client()?;

    let body = json!({
        "model": server.model_name,
        "prompt": vec![1u32; PREFIX_PROMPT],
        "max_tokens": 1,
        "temperature": 0.0,
        "ignore_eos": true,
    });
    client
        .post(format!("{}/v1/completions", server.base_url))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(body.to_string())
        .send()
        .await?
        .error_for_status()?;

    // The completion returning proves requests were served; the prefix
    // families must nevertheless never have moved.
    for _ in 0..20 {
        let metrics = client
            .get(format!("{}/metrics", server.base_url))
            .send()
            .await?
            .text()
            .await?;
        let exported = |name: &str| -> bool {
            metrics.lines().any(|line| {
                line.starts_with(name)
                    && line.contains(&format!("model_name=\"{}\"", server.model_name))
                    && !line.trim_end().ends_with(" 0")
            })
        };
        assert!(
            !exported("vllm:prefix_cache_queries_total")
                && !exported("vllm:prefix_cache_hits_total")
                && !exported("vllm:external_prefix_cache_queries_total")
                && !exported("vllm:external_prefix_cache_hits_total"),
            "a cache-disabled engine reported a prefix lookup: {metrics}"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn running_gauge_rises_during_a_slow_request() -> Result<()> {
    let server = SimServer::spawn_slow().await?;
    let client = test_client()?;

    let inflight = {
        let client = client.clone();
        let url = format!("{}/v1/completions", server.base_url);
        let body = json!({
            "model": server.model_name,
            "prompt": [1, 2],
            "max_tokens": 4,
            "temperature": 0.0,
            "ignore_eos": true,
        });
        tokio::spawn(async move {
            client
                .post(url)
                .header(reqwest::header::CONTENT_TYPE, "application/json")
                .body(body.to_string())
                .send()
                .await?
                .error_for_status()?;
            Ok::<_, anyhow::Error>(())
        })
    };

    wait_for_metrics(
        &client,
        &server.base_url,
        &[("vllm:num_requests_running", "0", 1.0)],
        &server.model_name,
    )
    .await?;

    inflight.await.context("slow completion task panicked")??;
    wait_for_metrics(
        &client,
        &server.base_url,
        &[("vllm:num_requests_running", "0", 0.0)],
        &server.model_name,
    )
    .await?;

    server.shutdown().await
}

async fn wait_for_metrics(
    client: &Client,
    base_url: &str,
    expected: &[(&str, &str, f64)],
    model_name: &str,
) -> Result<()> {
    let expected: Vec<_> = expected
        .iter()
        .map(|(metric, engine, value)| (*metric, *engine, &[][..], *value))
        .collect();
    wait_for_labeled_metrics(client, base_url, &expected, model_name).await
}

/// One expected exposition line: metric name, `engine` label, any further
/// labels, and the value it must carry.
type ExpectedMetric<'a> = (&'a str, &'a str, &'a [(&'a str, &'a str)], f64);

/// [`wait_for_metrics`] plus arbitrary extra labels, for families keyed by more
/// than engine and model — the per-position spec-decode counter adds `position`.
async fn wait_for_labeled_metrics(
    client: &Client,
    base_url: &str,
    expected: &[ExpectedMetric<'_>],
    model_name: &str,
) -> Result<()> {
    let metrics_url = format!("{base_url}/metrics");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    let mut last_metrics = String::new();
    loop {
        if tokio::time::Instant::now() >= deadline {
            bail!("timed out waiting for scheduler metrics at {metrics_url}:\n{last_metrics}");
        }

        if let Ok(response) = client.get(&metrics_url).send().await {
            if let Ok(response) = response.error_for_status() {
                if let Ok(metrics) = response.text().await {
                    let all_found =
                        expected
                            .iter()
                            .all(|(metric, engine, labels, expected_value)| {
                                metrics.lines().any(|line| {
                                    line.starts_with(metric)
                                        && line.contains(&format!("engine=\"{engine}\""))
                                        && line.contains(&format!("model_name=\"{model_name}\""))
                                        && labels.iter().all(|(name, value)| {
                                            line.contains(&format!("{name}=\"{value}\""))
                                        })
                                        && line
                                            .rsplit_once(' ')
                                            .and_then(|(_, value)| value.parse::<f64>().ok())
                                            .is_some_and(|value| {
                                                (value - expected_value).abs() < 1e-9
                                            })
                                })
                            });
                    if all_found {
                        return Ok(());
                    }
                    last_metrics = metrics;
                }
            }
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn frontend_rejects_engine_partition_mismatch() -> Result<()> {
    let model_dir = model_dir_with_minimal_metadata()?;
    let port = reserve_loopback_port()?;
    let engine = start_engine(&SimulatedEngineConfig::new(0.0, 1000.0, 0.0, 1)?);
    let result = tokio::time::timeout(
        Duration::from_secs(10),
        pegainfer_frontend::vllm::serve_with_engine_count(
            std::future::ready(Ok(engine.into())),
            model_dir.path(),
            vec![MODEL_NAME.to_string()],
            pegainfer_frontend::vllm::ParserSelection::Auto,
            port,
            Some(128),
            2,
            CancellationToken::new(),
        ),
    )
    .await
    .context("partition-mismatch server did not stop")?;
    let error = result.expect_err("one scheduler partition cannot register as two engines");
    if !error
        .to_string()
        .contains("declared 2 engines but the launched engine exposes 1 schedulers")
    {
        bail!("unexpected partition-mismatch error: {error:#}");
    }
    Ok(())
}

/// Fails, or panics, on the first step that has a request to work on.
#[derive(Default)]
struct FatalScheduler {
    queued: u64,
    panics: bool,
}

impl Scheduler for FatalScheduler {
    fn submit(&mut self, _request: QueuedRequest) {
        self.queued += 1;
    }

    fn step(&mut self, _ledger: &mut RequestLedger) -> Result<()> {
        if self.queued > 0 {
            assert!(!self.panics, "injected panic");
            bail!("injected fatal");
        }
        Ok(())
    }

    fn metrics(&self) -> SchedulerMetrics {
        SchedulerMetrics {
            num_waiting_reqs: self.queued,
            ..SchedulerMetrics::default()
        }
    }
}

/// Keeps every request it admits running until the request is aborted.
struct HoldScheduler {
    queued: Vec<RequestId>,
    running: Vec<RequestId>,
    admitted: Arc<AtomicBool>,
}

impl Scheduler for HoldScheduler {
    fn submit(&mut self, request: QueuedRequest) {
        self.queued.push(request.id);
    }

    fn step(&mut self, ledger: &mut RequestLedger) -> Result<()> {
        for id in self.queued.drain(..) {
            ledger.admit(id);
            self.running.push(id);
            self.admitted.store(true, Ordering::Release);
        }
        self.running.retain(|&id| {
            if ledger.is_aborted(id) {
                ledger.retire(id);
                false
            } else {
                true
            }
        });
        Ok(())
    }

    fn metrics(&self) -> SchedulerMetrics {
        SchedulerMetrics {
            num_running_reqs: self.running.len() as u64,
            num_waiting_reqs: self.queued.len() as u64,
            ..SchedulerMetrics::default()
        }
    }
}

/// One prefix-cache lookup per admitted request, taken from a fixed script of
/// turns, published as cumulative totals the way a tiered engine does; each
/// request then finishes after one token.
struct TieredPrefixCacheScheduler {
    turns: std::vec::IntoIter<PrefixCacheCounters>,
    queued: Vec<RequestId>,
    totals: PrefixCacheCounters,
}

impl Scheduler for TieredPrefixCacheScheduler {
    fn submit(&mut self, request: QueuedRequest) {
        self.queued.push(request.id);
    }

    fn step(&mut self, ledger: &mut RequestLedger) -> Result<()> {
        for id in self.queued.drain(..) {
            ledger.admit(id);
            let turn = self.turns.next().context("no scripted turn left")?;
            self.totals.queries += turn.queries;
            self.totals.hits += turn.hits;
            self.totals.host_queries += turn.host_queries;
            self.totals.host_hits += turn.host_hits;
            self.totals.external_unspecified_hits += turn.external_unspecified_hits;
            ledger.push_tokens(id, &[0], &[]);
            ledger.finish(id, FinishReason::Length);
        }
        Ok(())
    }

    fn metrics(&self) -> SchedulerMetrics {
        SchedulerMetrics {
            num_waiting_reqs: self.queued.len() as u64,
            prefix_cache: Some(self.totals),
            ..SchedulerMetrics::default()
        }
    }
}

/// A scheduler that serves hits from several tiers reaches `/metrics` with the
/// split intact: device hits in `vllm:prefix_cache_*` and `source="device"`,
/// connector lookups and hits in `vllm:external_prefix_cache_*`, labeled
/// `source="host"` when the engine knows the tier and
/// `source="external_unspecified"` when it cannot say. The frontend credits
/// every local hit to device, so an external hit carried as a local one would
/// export as device.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stepped_bridge_reports_prefix_cache_hits_by_tier_to_prometheus() -> Result<()> {
    let scheduler = TieredPrefixCacheScheduler {
        turns: vec![
            // A cold turn: 4096 tokens looked up, none cached.
            PrefixCacheCounters {
                queries: 4096,
                ..PrefixCacheCounters::default()
            },
            // A later turn: 4352 looked up, 3072 resident on device; the 1280
            // that missed device were looked up in host, which had 1024.
            PrefixCacheCounters {
                queries: 4352,
                hits: 4096,
                host_queries: 1280,
                host_hits: 1024,
                ..PrefixCacheCounters::default()
            },
            // A turn whose connector restored 512 tokens from a tier it cannot
            // name: 2048 looked up, 1024 resident on device; the 1024 that
            // missed device went to the connector.
            PrefixCacheCounters {
                queries: 2048,
                hits: 1536,
                host_queries: 1024,
                external_unspecified_hits: 512,
                ..PrefixCacheCounters::default()
            },
        ]
        .into_iter(),
        queued: Vec::new(),
        totals: PrefixCacheCounters::default(),
    };
    let (base_url, _server, _model_dir) = serve_schedulers_as(
        PREFIX_METRICS_MODEL_NAME,
        vec![spawn_scheduler("tiered-prefix", scheduler)],
    )
    .await?;
    let client = test_client()?;
    for _ in 0..3 {
        post_completion(&client, &base_url, PREFIX_METRICS_MODEL_NAME, false).await?;
    }

    wait_for_metrics(
        &client,
        &base_url,
        &[
            ("vllm:prefix_cache_queries_total", "0", 10496.0),
            ("vllm:prefix_cache_hits_total", "0", 4096.0),
            ("vllm:external_prefix_cache_queries_total", "0", 2304.0),
            ("vllm:external_prefix_cache_hits_total", "0", 1536.0),
        ],
        PREFIX_METRICS_MODEL_NAME,
    )
    .await?;
    wait_for_labeled_metrics(
        &client,
        &base_url,
        &[
            (
                "vllm:prompt_tokens_cached_by_source_total",
                "0",
                &[("source", "device")][..],
                4096.0,
            ),
            (
                "vllm:prompt_tokens_cached_by_source_total",
                "0",
                &[("source", "host")][..],
                1024.0,
            ),
            (
                "vllm:prompt_tokens_cached_by_source_total",
                "0",
                &[("source", "external_unspecified")][..],
                512.0,
            ),
        ],
        PREFIX_METRICS_MODEL_NAME,
    )
    .await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn frontend_shuts_down_when_its_scheduler_panics() -> Result<()> {
    let scheduler = FatalScheduler {
        panics: true,
        ..FatalScheduler::default()
    };
    let (base_url, server, _model_dir) =
        serve_schedulers(vec![spawn_scheduler("panic", scheduler)]).await?;
    expect_error_response(&test_client()?, &base_url, 0).await?;
    expect_scheduler_exit(server).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_failed_scheduler_answers_and_stops_the_other_engines() -> Result<()> {
    let admitted = Arc::new(AtomicBool::new(false));
    let hold = HoldScheduler {
        queued: Vec::new(),
        running: Vec::new(),
        admitted: Arc::clone(&admitted),
    };
    let (base_url, server, _model_dir) = serve_schedulers(vec![
        spawn_scheduler("hold", hold),
        spawn_scheduler("fatal", FatalScheduler::default()),
    ])
    .await?;
    let client = test_client()?;
    let held = tokio::spawn({
        let client = client.clone();
        let base_url = base_url.clone();
        async move { expect_error_response(&client, &base_url, 0).await }
    });
    let deadline = Instant::now() + Duration::from_secs(10);
    while !admitted.load(Ordering::Acquire) {
        if Instant::now() >= deadline {
            bail!("engine 0 never admitted the held request");
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    expect_error_response(&client, &base_url, 1).await?;
    held.await.context("held request task panicked")??;
    expect_scheduler_exit(server).await
}

/// Serves one engine per scheduler and waits until the server is healthy. The
/// server runs on its own thread and runtime, so one that never stops fails the
/// test instead of blocking the test runtime's shutdown on a scheduler join.
async fn serve_schedulers(
    schedulers: Vec<LiveScheduler>,
) -> Result<(String, oneshot::Receiver<Result<()>>, TempDir)> {
    serve_schedulers_as(MODEL_NAME, schedulers).await
}

/// [`serve_schedulers`] under `model_name`, so a test's counters are not
/// shared with other servers in this process.
async fn serve_schedulers_as(
    model_name: &str,
    schedulers: Vec<LiveScheduler>,
) -> Result<(String, oneshot::Receiver<Result<()>>, TempDir)> {
    let model_dir = model_dir_with_minimal_metadata()?;
    let port = reserve_loopback_port()?;
    let engine_count = schedulers.len();
    let engine = Engine::new(
        schedulers,
        EngineInfo {
            kv_capacity: None,
            servable_len: None,
            features: RequestFeatures::ALL,
            max_num_seqs: None,
        },
        None,
    );
    let model_path = model_dir.path().to_path_buf();
    let model_name = model_name.to_string();
    let (done_tx, done) = oneshot::channel();
    std::thread::spawn(move || {
        let result = tokio::runtime::Runtime::new()
            .context("failed to build the server runtime")
            .and_then(|runtime| {
                runtime.block_on(pegainfer_frontend::vllm::serve_with_engine_count(
                    std::future::ready(Ok(engine.into())),
                    &model_path,
                    vec![model_name],
                    pegainfer_frontend::vllm::ParserSelection::Auto,
                    port,
                    Some(128),
                    engine_count,
                    CancellationToken::new(),
                ))
            });
        let _ = done_tx.send(result);
    });
    let base_url = format!("http://127.0.0.1:{port}");
    wait_for_health(&test_client()?, &base_url).await?;
    Ok((base_url, done, model_dir))
}

/// Sends one completion to `engine` and requires the server to answer it with an error.
async fn expect_error_response(client: &Client, base_url: &str, engine: u32) -> Result<()> {
    let response = client
        .post(format!("{base_url}/v1/completions"))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .header("X-data-parallel-rank", engine.to_string())
        .body(completion_body(MODEL_NAME, false).to_string())
        .send()
        .await
        .with_context(|| format!("the request to engine {engine} got no response"))?;
    let status = response.status();
    let body = response.text().await?;
    if status.is_success() {
        bail!("the request to engine {engine} succeeded: {body}");
    }
    Ok(())
}

async fn expect_scheduler_exit(server: oneshot::Receiver<Result<()>>) -> Result<()> {
    let result = tokio::time::timeout(Duration::from_secs(10), server)
        .await
        .context("server kept running after its scheduler exited")?
        .context("server thread ended without a result")?;
    let error = result.expect_err("a server whose scheduler exited must stop with an error");
    if !format!("{error:#}").contains("scheduler exited") {
        bail!("unexpected shutdown error: {error:#}");
    }
    Ok(())
}

// The old "mounted LoRA routes report unsupported" sim test is gone by
// construction: `serve_model_with_lora_routes` now requires an `Engine` whose
// `lora` capability is `Some(LoraClient)` — the `Option` is the capability —
// and the simulated engine does not mint a LoRA channel. The gone-engine HTTP
// mapping is pinned by the `vllm::lora` route tests.

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn non_streaming_completion_returns_nonempty_output_for_positive_max_tokens() -> Result<()> {
    let server = SimServer::spawn().await?;
    let client = test_client()?;

    assert_non_streaming_completion_has_output(&client, &server.base_url, &server.model_name)
        .await?;

    server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn invalid_lora_xarg_rejects_only_its_request() -> Result<()> {
    let server = SimServer::spawn().await?;
    let client = test_client()?;
    let mut body = completion_body(&server.model_name, false);
    body["vllm_xargs"] = json!({ "pegainfer_lora_adapter": 123 });

    let response = client
        .post(format!("{}/v1/completions", server.base_url))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(body.to_string())
        .send()
        .await?;
    let status = response.status();
    let response_body: Value = response.json().await?;
    assert_eq!(status, reqwest::StatusCode::BAD_REQUEST, "{response_body}");
    assert_eq!(
        response_body["error"]["message"],
        "pegainfer_lora_adapter must be a string"
    );

    assert_non_streaming_completion_has_output(&client, &server.base_url, &server.model_name)
        .await?;
    server.shutdown().await
}

/// A request the engine refuses at admission answers 400 with the reason, and
/// the server goes on serving.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_admission_refusal_answers_400_with_its_reason() -> Result<()> {
    let (_fixture_dir, profile) = profile_fixture("online-step-gate.json")?;
    let config = SimulatedEngineConfig::default().with_engine_profile(profile)?;
    let server = SimServer::spawn_with_config(
        model_dir_with_minimal_metadata()?,
        1,
        REFUSAL_MODEL_NAME,
        config,
    )
    .await?;
    let client = test_client()?;
    let completion = |max_tokens: usize| {
        client
            .post(format!("{}/v1/completions", server.base_url))
            .json(&json!({
                "model": REFUSAL_MODEL_NAME,
                "prompt": [1, 2],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "ignore_eos": true
            }))
            .send()
    };

    // The profile holds 16 tokens per request and the server allows 128, so
    // only the engine sees that 22 is too long.
    let refused = completion(20).await?;
    let status = refused.status();
    let body: Value = refused.json().await?;
    assert_eq!(status, reqwest::StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(
        body["error"]["message"],
        "request exceeds this model's maximum context length of 16 tokens: \
         requested 22 (prompt=2 + max_tokens=20)"
    );

    let served: Value = completion(2).await?.error_for_status()?.json().await?;
    assert_eq!(served["choices"][0]["finish_reason"], "length");
    server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn streaming_completion_emits_terminal_done() -> Result<()> {
    let server = SimServer::spawn().await?;
    let client = test_client()?;

    assert_streaming_completion_emits_done(&client, &server.base_url, &server.model_name).await?;

    server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_completions_returns_correct_format() -> Result<()> {
    let server = SimServer::spawn().await?;
    let client = test_client()?;

    let response: Value = client
        .post(format!("{}/v1/chat/completions", server.base_url))
        .json(&json!({
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "alpha beta"}],
            "max_tokens": 4,
            "temperature": 0.0
        }))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;

    assert_eq!(
        response["object"].as_str(),
        Some("chat.completion"),
        "object field must be chat.completion: {response}"
    );

    let choice = &response["choices"][0];
    assert_eq!(
        choice["message"]["role"].as_str(),
        Some("assistant"),
        "message role must be assistant: {response}"
    );
    assert!(
        choice["message"]["content"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "message content must be a non-empty string: {response}"
    );
    assert_eq!(
        choice["finish_reason"].as_str(),
        Some("length"),
        "finish_reason must be length when max_tokens is exhausted: {response}"
    );

    let usage = &response["usage"];
    let prompt_tokens = usage["prompt_tokens"]
        .as_u64()
        .ok_or_else(|| anyhow!("usage.prompt_tokens missing: {response}"))?;
    let completion_tokens = usage["completion_tokens"]
        .as_u64()
        .ok_or_else(|| anyhow!("usage.completion_tokens missing: {response}"))?;
    let total_tokens = usage["total_tokens"]
        .as_u64()
        .ok_or_else(|| anyhow!("usage.total_tokens missing: {response}"))?;
    assert!(
        prompt_tokens > 0,
        "prompt_tokens must be positive: {response}"
    );
    assert_eq!(
        completion_tokens, 4,
        "completion_tokens must equal max_tokens: {response}"
    );
    assert_eq!(
        total_tokens,
        prompt_tokens + completion_tokens,
        "total_tokens must equal prompt + completion: {response}"
    );

    server.shutdown().await
}

/// The every-chat-route fixture with a `reasoning_effort` guard shaped like
/// Qwen3.8's template (`docs/models/qwen35/support-qwen38.md`): the check is
/// *inside* the thinking branch, so `enable_thinking=false` — which the renderer
/// derives from `reasoning_effort=none` — skips it entirely. `raise_exception`
/// is deliberately not registered by the pinned frontend, so a rejected value is
/// a hard render failure exactly as in production, not a friendly message. The
/// config carries the save-time `output_gate_type` marker, which triggers the
/// serving-side startup probe; the guarded template then arms the mapping.
fn model_dir_with_effort_guard() -> Result<TempDir> {
    let dir = model_dir_with_minimal_metadata()?;
    fs::write(
        dir.path().join("tokenizer_config.json"),
        TINY_TOKENIZER_CONFIG_EFFORT_GUARD_JSON,
    )
    .context("failed to write effort-guard tokenizer_config.json")?;
    fs::write(
        dir.path().join("config.json"),
        TINY_CONFIG_JSON_EFFORT_GUARD,
    )
    .context("failed to write effort-guard config.json")?;
    Ok(dir)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn reasoning_effort_extremes_are_mapped_onto_the_templates_vocabulary() -> Result<()> {
    let server = SimServer::spawn_with_model_dir(model_dir_with_effort_guard()?).await?;
    let client = test_client()?;

    let chat = |body: Value| {
        let client = &client;
        let base_url = server.base_url.clone();
        async move {
            let response = client
                .post(format!("{base_url}/v1/chat/completions"))
                .json(&body)
                .send()
                .await?;
            let status = response.status();
            let text = response.text().await?;
            anyhow::Ok((status, text))
        }
    };

    // Without the rewrite each of these hits the template's reject branch; the
    // middleware maps them onto `xhigh` / `low` before the renderer sees them.
    for effort in ["high", "max", "minimal"] {
        let (status, text) = chat(json!({
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "alpha beta"}],
            "max_tokens": 2,
            "temperature": 0.0,
            "reasoning_effort": effort
        }))
        .await?;
        if !status.is_success() {
            bail!(
                "reasoning_effort={effort} must be mapped onto the template's vocabulary, got {status}: {text}"
            );
        }
    }

    // Values the template already accepts, and `none`, which the renderer turns
    // into enable_thinking=false so the guard never runs.
    for effort in ["xhigh", "medium", "low", "none"] {
        let (status, text) = chat(json!({
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "alpha beta"}],
            "max_tokens": 2,
            "temperature": 0.0,
            "reasoning_effort": effort
        }))
        .await?;
        if !status.is_success() {
            bail!("reasoning_effort={effort} is valid and must pass through, got {status}: {text}");
        }
    }

    // Control: the guard is live, and only the *top-level* field is rewritten.
    // Addressed through template kwargs the caller keeps full control, so a
    // rejected value still fails the render.
    let (status, text) = chat(json!({
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": "alpha beta"}],
        "max_tokens": 2,
        "temperature": 0.0,
        "chat_template_kwargs": {"reasoning_effort": "high", "enable_thinking": true}
    }))
    .await?;
    if status.is_success() {
        bail!(
            "a template-kwargs reasoning_effort outside the vocabulary must still be rejected: {text}"
        );
    }

    server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_completions_streaming_emits_role_content_and_done() -> Result<()> {
    let server = SimServer::spawn().await?;
    let client = test_client()?;

    let response = client
        .post(format!("{}/v1/chat/completions", server.base_url))
        .json(&json!({
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "alpha"}],
            "max_tokens": 2,
            "temperature": 0.0,
            "stream": true
        }))
        .send()
        .await?
        .error_for_status()?;
    assert_event_stream_content_type(&response)?;
    let stream_text = response.text().await?;

    let chunks = parse_terminal_sse_chunks(&stream_text)?;

    assert!(
        !chunks.is_empty(),
        "streaming response must contain at least one chunk"
    );

    for chunk in &chunks {
        assert_eq!(
            chunk["object"].as_str(),
            Some("chat.completion.chunk"),
            "chunk object must be chat.completion.chunk: {chunk}"
        );
    }

    assert_eq!(
        chunks[0]["choices"][0]["delta"]["role"].as_str(),
        Some("assistant"),
        "first chunk must declare assistant role: {}",
        chunks[0]
    );

    let content: String = chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(
        content, " alpha alpha",
        "streaming response must emit the simulated content: {stream_text}"
    );

    let last_chunk = chunks.last().expect("at least one chunk");
    assert_eq!(
        last_chunk["choices"][0]["finish_reason"].as_str(),
        Some("length"),
        "last chunk must carry finish_reason: {last_chunk}"
    );

    server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_completions_usage_with_stream_options() -> Result<()> {
    let server = SimServer::spawn().await?;
    let client = test_client()?;

    let response = client
        .post(format!("{}/v1/chat/completions", server.base_url))
        .json(&json!({
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "alpha"}],
            "max_tokens": 3,
            "temperature": 0.0,
            "stream": true,
            "stream_options": {"include_usage": true}
        }))
        .send()
        .await?
        .error_for_status()?;
    assert_event_stream_content_type(&response)?;
    let stream_text = response.text().await?;

    let chunks = parse_terminal_sse_chunks(&stream_text)?;
    let usage_indices: Vec<usize> = chunks
        .iter()
        .enumerate()
        .filter_map(|(index, chunk)| (!chunk["usage"].is_null()).then_some(index))
        .collect();
    assert_eq!(
        usage_indices.len(),
        1,
        "stream_options.include_usage must emit exactly one usage chunk: {stream_text}"
    );

    let usage_index = usage_indices[0];
    let usage_chunk = &chunks[usage_index];
    assert_eq!(
        usage_chunk["choices"].as_array().map(Vec::len),
        Some(0),
        "usage chunk must not contain choices: {usage_chunk}"
    );

    let finish_index = chunks
        .iter()
        .position(|chunk| chunk["choices"][0]["finish_reason"] == "length")
        .ok_or_else(|| anyhow!("streaming response has no length finish chunk: {stream_text}"))?;
    assert_eq!(
        usage_index,
        finish_index + 1,
        "usage chunk must immediately follow the finish chunk: {stream_text}"
    );
    assert_eq!(
        usage_index,
        chunks.len() - 1,
        "usage chunk must be the final JSON chunk before [DONE]: {stream_text}"
    );

    let usage = &usage_chunk["usage"];
    let prompt_tokens = usage["prompt_tokens"]
        .as_u64()
        .ok_or_else(|| anyhow!("usage.prompt_tokens missing: {usage_chunk}"))?;
    let completion_tokens = usage["completion_tokens"]
        .as_u64()
        .ok_or_else(|| anyhow!("usage.completion_tokens missing: {usage_chunk}"))?;
    let total_tokens = usage["total_tokens"]
        .as_u64()
        .ok_or_else(|| anyhow!("usage.total_tokens missing: {usage_chunk}"))?;
    assert!(
        prompt_tokens > 0,
        "usage.prompt_tokens must be positive: {usage_chunk}"
    );
    assert_eq!(
        completion_tokens, 3,
        "usage.completion_tokens must equal max_tokens: {usage_chunk}"
    );
    assert_eq!(
        total_tokens,
        prompt_tokens + completion_tokens,
        "usage.total_tokens must equal prompt + completion: {usage_chunk}"
    );

    server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn simulated_frontend_metadata_contract_is_executable() -> Result<()> {
    let model_dir = model_dir_with_minimal_metadata()?;
    for file in ["tokenizer.json", "tokenizer_config.json", "config.json"] {
        if !model_dir.path().join(file).is_file() {
            bail!("minimal simulated frontend metadata fixture is missing {file}");
        }
    }

    let server = SimServer::spawn_with_model_dir(model_dir).await?;
    server.shutdown().await?;

    let failed = tokio::time::timeout(
        HTTP_TIMEOUT,
        SimServer::spawn_with_model_dir(empty_model_dir()?),
    )
    .await
    .context("a frontend that cannot load its tokenizer must fail fast")?;
    let error = match failed {
        Ok(server) => {
            server.shutdown().await?;
            bail!("empty local model metadata directory should fail frontend startup");
        }
        Err(error) => error,
    };
    let message = format!("{error:#}");
    if !message.contains("supported tokenizer file") || !message.contains("tokenizer.json") {
        bail!("empty metadata dir failed with unexpected error: {message}");
    }

    Ok(())
}

#[path = "frontend_e2e/features.rs"]
mod features;
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn repeated_multi_engine_graceful_shutdown_succeeds_cleanly() -> Result<()> {
    const SHUTDOWN_MODEL_NAME: &str = "pegainfer-sim-e2e-shutdown";
    let client = test_client()?;
    for cycle in 0..3 {
        let server = SimServer::spawn_with_config(
            model_dir_with_minimal_metadata()?,
            2,
            SHUTDOWN_MODEL_NAME,
            SimulatedEngineConfig::new(0.0, 1000.0, 0.0, 1)?,
        )
        .await?;
        assert_non_streaming_completion_has_output(&client, &server.base_url, &server.model_name)
            .await?;
        server
            .shutdown()
            .await
            .with_context(|| format!("graceful shutdown failed on cycle {cycle}"))?;
    }
    Ok(())
}

#[path = "frontend_e2e/logprobs.rs"]
mod logprobs;

async fn assert_models_endpoint(client: &Client, base_url: &str, model_name: &str) -> Result<()> {
    let models: Value = client
        .get(format!("{base_url}/v1/models"))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    let advertised = models["data"]
        .as_array()
        .ok_or_else(|| anyhow!("/v1/models response has no data array"))?;
    if !advertised.iter().any(|model| model["id"] == model_name) {
        bail!("/v1/models did not advertise {model_name}: {models}");
    }

    Ok(())
}

async fn assert_non_streaming_completion_has_output(
    client: &Client,
    base_url: &str,
    model_name: &str,
) -> Result<()> {
    let completion: Value = post_completion(client, base_url, model_name, false).await?;
    let text = completion["choices"][0]["text"]
        .as_str()
        .ok_or_else(|| anyhow!("non-streaming completion has no text: {completion}"))?;
    if text.is_empty() {
        bail!("non-streaming completion returned empty text for max_tokens > 0");
    }

    Ok(())
}

async fn assert_streaming_completion_emits_done(
    client: &Client,
    base_url: &str,
    model_name: &str,
) -> Result<()> {
    let stream = post_completion_stream(client, base_url, model_name).await?;
    if !stream.lines().any(|line| line.trim() == "data: [DONE]") {
        bail!("streaming completion did not emit terminal data: [DONE]: {stream}");
    }

    Ok(())
}

async fn post_completion(
    client: &Client,
    base_url: &str,
    model_name: &str,
    stream: bool,
) -> Result<Value> {
    let response = client
        .post(format!("{base_url}/v1/completions"))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(completion_body(model_name, stream).to_string())
        .send()
        .await?
        .error_for_status()?;
    response
        .json()
        .await
        .context("failed to parse non-streaming completion response")
}

async fn post_completion_stream(
    client: &Client,
    base_url: &str,
    model_name: &str,
) -> Result<String> {
    client
        .post(format!("{base_url}/v1/completions"))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(completion_body(model_name, true).to_string())
        .send()
        .await?
        .error_for_status()?
        .text()
        .await
        .context("failed to read streaming completion response")
}

fn test_client() -> Result<Client> {
    test_client_with_timeout(HTTP_TIMEOUT)
}

/// A client that gives up mid-prefill, which is how a test abandons a request
/// without the server's cooperation.
fn test_client_with_timeout(timeout: Duration) -> Result<Client> {
    Client::builder()
        .timeout(timeout)
        .build()
        .context("failed to build HTTP test client")
}

fn completion_body(model_name: &str, stream: bool) -> Value {
    json!({
        "model": model_name,
        "prompt": [1, 2],
        "max_tokens": 3,
        "temperature": 0.0,
        "ignore_eos": true,
        "stream": stream
    })
}

fn assert_event_stream_content_type(response: &reqwest::Response) -> Result<()> {
    let content_type = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .ok_or_else(|| anyhow!("streaming response is missing Content-Type"))?
        .to_str()
        .context("streaming response has an invalid Content-Type")?;
    let media_type = content_type.split(';').next().unwrap_or_default().trim();
    if media_type != "text/event-stream" {
        bail!("streaming response must use text/event-stream, got {content_type}");
    }
    Ok(())
}

fn parse_terminal_sse_chunks(stream: &str) -> Result<Vec<Value>> {
    let normalized = stream.replace("\r\n", "\n").replace('\r', "\n");
    let mut payloads = Vec::new();
    let mut data_lines = Vec::new();

    for line in normalized.split_terminator('\n') {
        if line.is_empty() {
            if !data_lines.is_empty() {
                payloads.push(data_lines.join("\n"));
                data_lines.clear();
            }
            continue;
        }
        if line.starts_with(':') {
            continue;
        }

        let (field, value) = line.split_once(':').unwrap_or((line, ""));
        if field == "data" {
            data_lines.push(value.strip_prefix(' ').unwrap_or(value));
        }
    }
    if !data_lines.is_empty() {
        bail!("streaming response ended before its final SSE event was dispatched: {stream}");
    }

    let done_count = payloads
        .iter()
        .filter(|payload| payload.as_str() == "[DONE]")
        .count();
    if done_count != 1 {
        bail!("streaming response must contain exactly one data: [DONE]: {stream}");
    }
    if payloads.last().map(String::as_str) != Some("[DONE]") {
        bail!("streaming response must end with data: [DONE]: {stream}");
    }

    payloads[..payloads.len() - 1]
        .iter()
        .map(|payload| serde_json::from_str(payload))
        .collect::<std::result::Result<Vec<_>, _>>()
        .context("failed to parse streaming chunks")
}

#[test]
fn sse_parser_requires_dispatched_events_and_unique_terminal_done() -> Result<()> {
    let valid = "data: {\"object\":\"chat.completion.chunk\"}\n\ndata:[DONE]\n\n";
    assert_eq!(parse_terminal_sse_chunks(valid)?.len(), 1);

    let missing_separator = "data: {\"object\":\"chat.completion.chunk\"}\ndata:[DONE]\n\n";
    assert!(parse_terminal_sse_chunks(missing_separator).is_err());

    let duplicate_done = "data: {}\n\ndata:[DONE]\n\ndata: [DONE]\n\n";
    assert!(parse_terminal_sse_chunks(duplicate_done).is_err());

    let undispatched_done = "data: {}\n\ndata:[DONE]";
    assert!(parse_terminal_sse_chunks(undispatched_done).is_err());

    let line_terminated_but_undispatched_done = "data: {}\n\ndata:[DONE]\n";
    assert!(parse_terminal_sse_chunks(line_terminated_but_undispatched_done).is_err());

    Ok(())
}

async fn wait_for_health(client: &Client, base_url: &str) -> Result<()> {
    let health_url = format!("{base_url}/health");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    loop {
        if tokio::time::Instant::now() >= deadline {
            bail!("timed out waiting for sim frontend health at {health_url}");
        }

        match client
            .get(&health_url)
            .timeout(Duration::from_secs(1))
            .send()
            .await
        {
            Ok(response) if response.status().is_success() => return Ok(()),
            Ok(_) | Err(_) => tokio::time::sleep(Duration::from_millis(100)).await,
        }
    }
}

/// Ports already given to a test in this process. A reserved port is free again
/// until its server binds it, so the OS can offer it to another test in the
/// meantime, and the test whose server loses the bind ends up talking to the
/// other test's server.
static HANDED_OUT_PORTS: Mutex<BTreeSet<u16>> = Mutex::new(BTreeSet::new());

fn reserve_loopback_port() -> Result<u16> {
    let mut handed_out = HANDED_OUT_PORTS
        .lock()
        .map_err(|_| anyhow!("the sim e2e port ledger is poisoned"))?;
    for _ in 0..64 {
        let listener = TcpListener::bind(("127.0.0.1", 0))
            .context("failed to reserve loopback port for sim e2e test")?;
        let port = listener.local_addr()?.port();
        if handed_out.insert(port) {
            return Ok(port);
        }
    }
    bail!("the OS kept offering loopback ports already given to other sim e2e tests")
}

const TINY_TOKENIZER_JSON: &str = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {
      "id": 0,
      "content": "<unk>",
      "single_word": false,
      "lstrip": false,
      "rstrip": false,
      "normalized": false,
      "special": true
    }
  ],
  "normalizer": null,
  "pre_tokenizer": {
    "type": "Whitespace"
  },
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "WordLevel",
    "vocab": {
      "<unk>": 0,
      "alpha": 1,
      "beta": 2
    },
    "unk_token": "<unk>"
  }
}"#;

const TINY_TOKENIZER_CONFIG_JSON: &str = r#"{
  "unk_token": "<unk>",
  "tokenizer_class": "PreTrainedTokenizerFast",
  "chat_template": "{% for message in messages %}{{ message.content }}{% endfor %}"
}"#;

/// Qwen3.8's guard shape: the vocabulary check lives inside the thinking branch,
/// so it only runs when `enable_thinking` is not disabled.
const TINY_TOKENIZER_CONFIG_EFFORT_GUARD_JSON: &str = r#"{
  "unk_token": "<unk>",
  "tokenizer_class": "PreTrainedTokenizerFast",
  "chat_template": "{%- if enable_thinking is undefined or enable_thinking is true %}{%- set resolved = reasoning_effort|default('xhigh') %}{%- if resolved not in ('xhigh', 'medium', 'low') %}{{ raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) }}{%- endif %}{%- endif %}{% for message in messages %}{{ message.content }}{% endfor %}"
}"#;

// Leave room for simulated alternatives (scored id + 1..k) within the vocabulary.
const TINY_CONFIG_JSON: &str = r#"{
  "model_type": "pegainfer_sim",
  "max_position_embeddings": 128,
  "vocab_size": 16
}"#;

/// The tiny config plus the save-time `output_gate_type` marker a Qwen3.8
/// checkpoint carries — the field that triggers the serving-side
/// `reasoning_effort` startup probe
/// (`pegainfer-frontend/src/vllm/reasoning_effort.rs`).
const TINY_CONFIG_JSON_EFFORT_GUARD: &str = r#"{
  "model_type": "pegainfer_sim",
  "max_position_embeddings": 128,
  "vocab_size": 16,
  "text_config": {"output_gate_type": "swish"}
}"#;
