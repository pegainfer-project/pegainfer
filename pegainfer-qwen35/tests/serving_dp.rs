use std::net::TcpListener;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::Context;
use anyhow::Result;
use anyhow::anyhow;
use anyhow::bail;
use pegainfer_qwen35::Qwen35DecodeOverlap;
use pegainfer_qwen35::Qwen35LaunchOptions;
use reqwest::Client;
use serde_json::Value;
use serde_json::json;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

mod common;

const MODEL_NAME: &str = "qwen35-dp-serving-smoke";
const HTTP_TIMEOUT: Duration = Duration::from_secs(120);
/// Prompts the reliability gate runs beside the faults, each with the text that
/// must follow. The patterns leave no near ties, so the output is the same at
/// every batch size, and they differ enough that damaged state changes it.
const PATTERNS: [(&str, &str); 4] = [
    ("100, 101, 102, 103, 104,", " 105, 106"),
    ("red green blue red green blue red green blue", " red green"),
    ("999 998 997 996 995", " 994 993"),
    ("A-B-C-D-A-B-C-D-A-B-C-D", "-A-B"),
];
/// Dozens of prefill chunks at the 1024-token budget the server is launched with.
const LONG_PROMPT_TOKENS: usize = 32_768;

struct Qwen35DpServer {
    base_url: String,
    shutdown: CancellationToken,
    task: JoinHandle<Result<()>>,
}

impl Qwen35DpServer {
    async fn shutdown(self) -> Result<()> {
        self.shutdown.cancel();
        tokio::time::timeout(Duration::from_secs(30), self.task)
            .await
            .context("timed out waiting for Qwen3.5 DP frontend shutdown")?
            .context("Qwen3.5 DP frontend task panicked")?
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires two CUDA devices, Qwen3.5 weights, and real HTTP frontend startup"]
async fn qwen35_tp1_dp2_serves_openai_completions_over_http() -> Result<()> {
    run_dp_serving_smoke(1, 2).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires four CUDA devices, NCCL, Qwen3.5 weights, and real HTTP frontend startup"]
async fn qwen35_tp2_dp2_serves_openai_completions_over_http() -> Result<()> {
    run_dp_serving_smoke(2, 2).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires one CUDA device, Qwen3.5 weights, and real HTTP frontend startup"]
async fn qwen35_prefix_cache_exports_prometheus_and_replica_metrics() -> Result<()> {
    let model_path = common::required_model_path();
    let frontend_model_path = PathBuf::from(common::model_fixture::required_frontend_model_path(
        &model_path,
    ));
    let engine_model_path = PathBuf::from(model_path);

    let server =
        spawn_ready_server_with_prefix_cache(engine_model_path, frontend_model_path, 1, 1, 128)
            .await?;
    let client = test_client()?;

    assert_health_and_ready(&client, &server.base_url).await?;

    let prompt_tokens: Vec<u32> = (0..320).map(|i| 1_000 + (i as u32 % 500)).collect();
    let body = json!({
        "model": MODEL_NAME,
        "prompt": prompt_tokens,
        "max_tokens": 4,
        "temperature": 0.0,
        "ignore_eos": true,
        "stream": false
    });
    // First completion populates the 256-token joint prefix snapshot (cold miss).
    let _ = post_completion(&client, &server.base_url, body.clone()).await?;
    // Second identical completion hits the 256-token boundary.
    let _ = post_completion(&client, &server.base_url, body).await?;

    let metrics: Value = client
        .get(format!("{}/pegainfer/metrics", server.base_url))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    let engines = metrics["engines"]
        .as_array()
        .ok_or_else(|| anyhow!("missing engines array in /pegainfer/metrics: {metrics}"))?;
    anyhow::ensure!(
        engines.len() == 1,
        "expected 1 engine entry in /pegainfer/metrics, got {}",
        engines.len()
    );
    let prefix = &engines[0]["prefix_cache"];
    anyhow::ensure!(
        prefix["queries"].as_u64() == Some(640) && prefix["hits"].as_u64() == Some(256),
        "unexpected /pegainfer/metrics prefix_cache counters: {metrics}"
    );
    let hit_ratio = prefix["hit_ratio"]
        .as_f64()
        .ok_or_else(|| anyhow!("missing hit_ratio in {metrics}"))?;
    anyhow::ensure!(
        (hit_ratio - 0.4).abs() < 1e-6,
        "expected hit_ratio 0.4, got {hit_ratio} in {metrics}"
    );

    let prom_body = client
        .get(format!("{}/metrics", server.base_url))
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    let prom_queries = prometheus_metric_value(&prom_body, "vllm:prefix_cache_queries_total")
        .ok_or_else(|| anyhow!("missing vllm:prefix_cache_queries_total in /metrics"))?;
    let prom_hits = prometheus_metric_value(&prom_body, "vllm:prefix_cache_hits_total")
        .ok_or_else(|| anyhow!("missing vllm:prefix_cache_hits_total in /metrics"))?;
    anyhow::ensure!(
        (prom_queries - 640.0).abs() < 1e-6 && (prom_hits - 256.0).abs() < 1e-6,
        "unexpected Prometheus prefix_cache counters: queries={prom_queries}, hits={prom_hits}"
    );

    server.shutdown().await
}

/// Clients that hang up mid-prefill or mid-decode, a request over the context
/// window and a burst beyond the decode slots must leave the other requests'
/// output and the engine's capacity intact.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires one CUDA device, Qwen3.5 weights, and real HTTP frontend startup"]
async fn qwen35_survives_disconnects_rejection_and_overload_over_http() -> Result<()> {
    let model_path = common::required_model_path();
    let frontend_model_path = PathBuf::from(common::model_fixture::required_frontend_model_path(
        &model_path,
    ));
    let server = spawn_ready_server(PathBuf::from(model_path), frontend_model_path, 1, 1).await?;
    let base_url = server.base_url.as_str();
    let client = test_client()?;

    let mut references = Vec::new();
    for (prompt, next) in PATTERNS {
        let text = continue_pattern(&client, base_url, prompt).await?;
        anyhow::ensure!(
            text.starts_with(next),
            "the model must continue {prompt:?} with {next:?}: {text}"
        );
        references.push(text);
    }

    // Hang up mid-decode. The victim decodes first, so it holds the first batch
    // row and its retirement moves a neighbour into that row.
    let mut victim = client
        .post(format!("{base_url}/v1/completions"))
        .json(&completion_body(true, 4096))
        .send()
        .await?
        .error_for_status()?;
    anyhow::ensure!(
        victim.chunk().await?.is_some(),
        "the victim stream ended before its first token"
    );
    let mut neighbours = spawn_patterns(&client, base_url, PATTERNS.len());
    wait_for_engine(&client, base_url, "all five decoding", |engine| {
        engine["num_running_reqs"] == 5
    })
    .await?;
    drop(victim);
    wait_for_retirement(&client, base_url, &mut neighbours).await?;
    assert_patterns(neighbours, &references).await?;
    wait_for_clean_metrics(&client, base_url).await?;

    // Hang up mid-prefill, with the same neighbours decoding between chunks. An
    // uninterrupted run first times the whole prompt.
    let mut long_prompt = completion_body(false, 4);
    long_prompt["prompt"] = json!(vec![9707; LONG_PROMPT_TOKENS]);
    let started = tokio::time::Instant::now();
    post_completion(&client, base_url, long_prompt.clone()).await?;
    let uninterrupted = started.elapsed();
    let mut neighbours = spawn_patterns(&client, base_url, PATTERNS.len());
    wait_for_engine(&client, base_url, "four decoding", |engine| {
        engine["num_running_reqs"] == 4
    })
    .await?;
    tokio::select! {
        answer = post_completion(&client, base_url, long_prompt) => {
            bail!("the long prompt answered before the hang up: {answer:?}")
        }
        admitted = wait_for_engine(&client, base_url, "the long prompt prefilling", |engine| {
            engine["num_running_reqs"] == 5
        }) => admitted?,
    }
    let hung_up = tokio::time::Instant::now();
    wait_for_retirement(&client, base_url, &mut neighbours).await?;
    let retired = hung_up.elapsed();
    eprintln!("long prompt: {uninterrupted:?} uninterrupted, retired {retired:?} after hang up");
    anyhow::ensure!(
        retired < uninterrupted / 2,
        "the hang up must stop the prefill: retired after {retired:?} of {uninterrupted:?}"
    );
    assert_patterns(neighbours, &references).await?;
    wait_for_clean_metrics(&client, base_url).await?;

    // Over the context window: a client error, and the engine keeps serving.
    let rejected = client
        .post(format!("{base_url}/v1/completions"))
        .json(&completion_body(false, 100_000_000))
        .send()
        .await?;
    let status = rejected.status();
    let message = rejected.text().await?;
    anyhow::ensure!(
        status == reqwest::StatusCode::BAD_REQUEST,
        "an over-context request must answer 400, got {status}: {message}"
    );

    // Three times the decode slots: all eight fill, so no hang up leaked one,
    // the excess waits and every request finishes.
    let burst = spawn_patterns(&client, base_url, 24);
    wait_for_engine(&client, base_url, "full slots and a queue", |engine| {
        engine["num_running_reqs"] == 8 && engine["num_waiting_reqs"].as_u64() > Some(0)
    })
    .await?;
    assert_patterns(burst, &references).await?;
    wait_for_clean_metrics(&client, base_url).await?;
    assert_health_and_ready(&client, base_url).await?;

    server.shutdown().await
}

async fn continue_pattern(client: &Client, base_url: &str, prompt: &str) -> Result<String> {
    let body = json!({
        "model": MODEL_NAME,
        "prompt": prompt,
        "max_tokens": 256,
        "temperature": 0.0,
        "ignore_eos": true
    });
    let completion = post_completion(client, base_url, body).await?;
    completion["choices"][0]["text"]
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| anyhow!("completion has no text: {completion}"))
}

fn spawn_patterns(
    client: &Client,
    base_url: &str,
    count: usize,
) -> tokio::task::JoinSet<(usize, Result<String>)> {
    let mut tasks = tokio::task::JoinSet::new();
    for index in 0..count {
        let case = index % PATTERNS.len();
        let client = client.clone();
        let base_url = base_url.to_string();
        tasks.spawn(async move {
            let text = continue_pattern(&client, &base_url, PATTERNS[case].0).await;
            (case, text)
        });
    }
    tasks
}

async fn assert_patterns(
    mut tasks: tokio::task::JoinSet<(usize, Result<String>)>,
    references: &[String],
) -> Result<()> {
    while let Some(joined) = tasks.join_next().await {
        let (case, text) = joined.context("completion task panicked")?;
        let text = text?;
        anyhow::ensure!(
            text == references[case],
            "the output for {:?} changed:\n{text}\nexpected:\n{}",
            PATTERNS[case].0,
            references[case]
        );
    }
    Ok(())
}

/// Waits until only the neighbours run. If one ends first, either it failed or
/// the request that hung up is still holding its slot.
async fn wait_for_retirement(
    client: &Client,
    base_url: &str,
    neighbours: &mut tokio::task::JoinSet<(usize, Result<String>)>,
) -> Result<()> {
    tokio::select! {
        ended = neighbours.join_next() => bail!("a neighbour ended before the hang up retired: {ended:?}"),
        retired = wait_for_engine(client, base_url, "the hang up to retire", |engine| {
            engine["num_running_reqs"] == PATTERNS.len()
        }) => retired,
    }
}

async fn wait_for_engine(
    client: &Client,
    base_url: &str,
    state: &str,
    reached: impl Fn(&Value) -> bool,
) -> Result<()> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let metrics: Value = client
            .get(format!("{base_url}/pegainfer/metrics"))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        if reached(&metrics["engines"][0]) {
            return Ok(());
        }
        anyhow::ensure!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for {state}: {metrics}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// The last response can arrive just before the engine publishes its idle state.
async fn wait_for_clean_metrics(client: &Client, base_url: &str) -> Result<()> {
    wait_for_engine(client, base_url, "an idle engine", |engine| {
        engine["num_running_reqs"] == 0 && engine["kv_used_blocks"] == 0
    })
    .await?;
    assert_clean_metrics(client, base_url, 1).await
}

async fn run_dp_serving_smoke(tp_size: usize, dp_size: usize) -> Result<()> {
    let model_path = common::required_model_path();
    let frontend_model_path = PathBuf::from(common::model_fixture::required_frontend_model_path(
        &model_path,
    ));
    let engine_model_path = PathBuf::from(model_path);

    let server =
        spawn_ready_server(engine_model_path, frontend_model_path, tp_size, dp_size).await?;
    let client = test_client()?;

    assert_health_and_ready(&client, &server.base_url).await?;
    assert_models_endpoint(&client, &server.base_url).await?;
    assert_concurrent_completions(&client, &server.base_url, dp_size * 4).await?;
    assert_streaming_completion(&client, &server.base_url).await?;
    assert_clean_metrics(&client, &server.base_url, dp_size).await?;

    server.shutdown().await
}

async fn assert_clean_metrics(client: &Client, base_url: &str, dp_size: usize) -> Result<()> {
    let metrics: Value = client
        .get(format!("{base_url}/pegainfer/metrics"))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    if metrics["phase"] != "ready"
        || metrics["active_requests"].as_u64() != Some(0)
        || metrics["active_engine_requests"].as_u64() != Some(0)
        || metrics["queue_depth"].as_u64() != Some(0)
        || metrics["admission_rejected_full"].as_u64() != Some(0)
        || metrics["admission_rejected_engine"].as_u64() != Some(0)
        || metrics["admission_rejected_deadline"].as_u64() != Some(0)
    {
        bail!("unexpected post-load /pegainfer/metrics payload: {metrics}");
    }
    let engines = metrics["engines"]
        .as_array()
        .ok_or_else(|| anyhow!("missing engines array in /pegainfer/metrics: {metrics}"))?;
    if engines.len() != dp_size {
        bail!(
            "expected {dp_size} engine entries in /pegainfer/metrics, got {}: {metrics}",
            engines.len()
        );
    }
    for (idx, engine) in engines.iter().enumerate() {
        if engine["engine_index"].as_u64() != Some(idx as u64)
            || engine["phase"] != "ready"
            || !engine["failure"].is_null()
            || engine["num_running_reqs"].as_u64() != Some(0)
            || engine["num_waiting_reqs"].as_u64() != Some(0)
            || engine["kv_used_blocks"].as_u64() != Some(0)
            || engine["kv_total_blocks"].as_u64().unwrap_or(0) == 0
            || !engine["prefix_cache"].is_null()
        {
            bail!("unexpected per-replica metrics for engine {idx}: {engine}");
        }
    }
    Ok(())
}

fn prometheus_metric_value(body: &str, name: &str) -> Option<f64> {
    body.lines()
        .filter(|line| !line.starts_with('#'))
        .find_map(|line| {
            let rest = line.strip_prefix(name)?;
            if !rest.starts_with('{') && !rest.starts_with(' ') {
                return None;
            }
            line.split_whitespace().last()?.parse::<f64>().ok()
        })
}

async fn spawn_ready_server(
    engine_model_path: PathBuf,
    frontend_model_path: PathBuf,
    tp_size: usize,
    dp_size: usize,
) -> Result<Qwen35DpServer> {
    spawn_ready_server_with_prefix_cache(
        engine_model_path,
        frontend_model_path,
        tp_size,
        dp_size,
        0,
    )
    .await
}

async fn spawn_ready_server_with_prefix_cache(
    engine_model_path: PathBuf,
    frontend_model_path: PathBuf,
    tp_size: usize,
    dp_size: usize,
    prefix_cache_mib: usize,
) -> Result<Qwen35DpServer> {
    let engine = tokio::task::spawn_blocking(move || {
        let options = Qwen35LaunchOptions::new(0, tp_size, true, 8, 8, 1_024, prefix_cache_mib)
            .with_dp_size(dp_size);
        pegainfer_qwen35::launch_with_options(&engine_model_path, options, Qwen35DecodeOverlap::Off)
    })
    .await
    .context("Qwen3.5 DP engine loader thread panicked")??;
    anyhow::ensure!(
        engine.schedulers.len() == dp_size,
        "expected {dp_size} DP schedulers, got {}",
        engine.schedulers.len()
    );

    let port = reserve_loopback_port()?;
    let base_url = format!("http://127.0.0.1:{port}");
    let shutdown = CancellationToken::new();
    let server_shutdown = shutdown.clone();
    let mut task = tokio::spawn(async move {
        Box::pin(pegainfer_frontend::vllm::serve_with_engine_count(
            std::future::ready(Ok(pegainfer_frontend::engine::LaunchedEngine::Stepped(
                engine,
            ))),
            &frontend_model_path,
            vec![MODEL_NAME.to_string()],
            pegainfer_frontend::vllm::ParserSelection::Auto,
            port,
            None,
            dp_size,
            server_shutdown,
        ))
        .await
    });

    let client = test_client()?;
    let health_result = tokio::select! {
        result = wait_for_ready(&client, &base_url) => result,
        result = &mut task => {
            return match result {
                Ok(Ok(())) => Err(anyhow!("Qwen3.5 DP frontend exited before becoming ready")),
                Ok(Err(error)) => Err(error).context("Qwen3.5 DP frontend exited before becoming ready"),
                Err(error) => Err(error).context("Qwen3.5 DP frontend task panicked"),
            };
        }
    };

    if let Err(error) = health_result {
        shutdown.cancel();
        let _ = tokio::time::timeout(Duration::from_secs(30), task).await;
        return Err(error).context("Qwen3.5 DP frontend did not become ready");
    }

    Ok(Qwen35DpServer {
        base_url,
        shutdown,
        task,
    })
}

async fn assert_health_and_ready(client: &Client, base_url: &str) -> Result<()> {
    let health: Value = client
        .get(format!("{base_url}/health"))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    if health["status"] != "ok" || health["phase"] != "ready" {
        bail!("unexpected /health payload: {health}");
    }
    let ready: Value = client
        .get(format!("{base_url}/ready"))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    if ready["ready"] != true || ready["phase"] != "ready" {
        bail!("unexpected /ready payload: {ready}");
    }
    let metrics: Value = client
        .get(format!("{base_url}/pegainfer/metrics"))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    if metrics["phase"] != "ready" {
        bail!("unexpected /pegainfer/metrics payload: {metrics}");
    }
    Ok(())
}

async fn assert_models_endpoint(client: &Client, base_url: &str) -> Result<()> {
    let models: Value = client
        .get(format!("{base_url}/v1/models"))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    let advertised = models["data"]
        .as_array()
        .ok_or_else(|| anyhow!("/v1/models response has no data array: {models}"))?;
    if !advertised.iter().any(|model| model["id"] == MODEL_NAME) {
        bail!("/v1/models did not advertise {MODEL_NAME}: {models}");
    }
    Ok(())
}

async fn assert_concurrent_completions(
    client: &Client,
    base_url: &str,
    count: usize,
) -> Result<()> {
    let mut tasks = tokio::task::JoinSet::new();
    for idx in 0..count {
        let client = client.clone();
        let base_url = base_url.to_string();
        let body = if idx % 2 == 0 {
            completion_body(false, 4)
        } else {
            alternate_completion_body(false, 4)
        };
        tasks.spawn(async move { post_completion(&client, &base_url, body).await });
    }
    while let Some(joined) = tasks.join_next().await {
        let completion = joined.context("completion task panicked")??;
        let choice = &completion["choices"][0];
        let text = choice["text"]
            .as_str()
            .ok_or_else(|| anyhow!("completion has no text: {completion}"))?;
        if text.is_empty() {
            bail!("completion returned empty text: {completion}");
        }
        if choice["finish_reason"] != "length" {
            bail!("expected length finish_reason, got {completion}");
        }
        if completion["usage"]["completion_tokens"].as_u64() != Some(4) {
            bail!("unexpected completion_tokens in {completion}");
        }
    }
    Ok(())
}

async fn assert_streaming_completion(client: &Client, base_url: &str) -> Result<()> {
    let stream = client
        .post(format!("{base_url}/v1/completions"))
        .json(&completion_body(true, 4))
        .send()
        .await?
        .error_for_status()?
        .text()
        .await
        .context("failed to read streaming completion response")?;
    let data_lines: Vec<&str> = stream
        .lines()
        .filter(|line| line.starts_with("data: "))
        .collect();
    if !data_lines.iter().any(|line| line.trim() == "data: [DONE]") {
        bail!("streaming completion did not emit terminal data: [DONE]: {stream}");
    }
    if !data_lines
        .iter()
        .filter(|line| line.trim() != "data: [DONE]")
        .any(|line| line.contains("\"choices\""))
    {
        bail!("streaming completion did not emit any choice payloads: {stream}");
    }
    Ok(())
}

async fn post_completion(client: &Client, base_url: &str, body: Value) -> Result<Value> {
    client
        .post(format!("{base_url}/v1/completions"))
        .json(&body)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await
        .context("failed to parse completion response")
}

fn completion_body(stream: bool, max_tokens: usize) -> Value {
    json!({
        "model": MODEL_NAME,
        "prompt": [151_644, 872, 198, 9707, 151_645, 198, 151_644, 77091, 198],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": true,
        "stream": stream
    })
}

fn alternate_completion_body(stream: bool, max_tokens: usize) -> Value {
    json!({
        "model": MODEL_NAME,
        "prompt": [151_644, 872, 198, 3838, 374, 220, 17, 489, 220, 17, 30, 151_645, 198, 151_644, 77091, 198],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": true,
        "stream": stream
    })
}

async fn wait_for_ready(client: &Client, base_url: &str) -> Result<()> {
    let deadline = tokio::time::Instant::now() + HTTP_TIMEOUT;
    loop {
        if let Ok(response) = client.get(format!("{base_url}/ready")).send().await {
            if response.status().is_success() {
                return Ok(());
            }
        }
        if tokio::time::Instant::now() >= deadline {
            bail!("timed out waiting for {base_url}/ready");
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

fn reserve_loopback_port() -> Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0").context("failed to bind ephemeral port")?;
    Ok(listener.local_addr()?.port())
}

fn test_client() -> Result<Client> {
    Client::builder()
        .timeout(HTTP_TIMEOUT)
        .no_proxy()
        .build()
        .context("failed to build reqwest client")
}
