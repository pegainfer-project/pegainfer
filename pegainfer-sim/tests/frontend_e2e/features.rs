use std::fs;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use pegainfer_frontend::engine::EngineHandle;
use pegainfer_frontend::engine::FinishReason;
use pegainfer_frontend::engine::RequestFeatures;
use pegainfer_frontend::engine::SubmittedRequest;
use pegainfer_frontend::engine::TokenEvent;
use pegainfer_sim::SimulatedEngineConfig;
use reqwest::Client;
use reqwest::StatusCode;
use serde_json::Value;
use serde_json::json;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use super::SimServer;
use super::completion_body;
use super::model_dir_with_minimal_metadata;
use super::reserve_loopback_port;
use super::test_client;
use super::wait_for_health;

async fn post_completion(
    client: &Client,
    base_url: &str,
    body: &Value,
) -> Result<(StatusCode, Value)> {
    let response = client
        .post(format!("{base_url}/v1/completions"))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(body.to_string())
        .send()
        .await
        .context("failed to post /v1/completions")?;
    let status = response.status();
    let text = response.text().await?;
    let json: Value = serde_json::from_str(&text)
        .with_context(|| format!("response was not JSON (status {status}): {text}"))?;
    Ok((status, json))
}

async fn assert_refused(
    client: &Client,
    base_url: &str,
    body: &Value,
    expected_feature: &str,
) -> Result<()> {
    let (status, payload) = post_completion(client, base_url, body).await?;
    if status != StatusCode::BAD_REQUEST {
        bail!("expected 400 refusing {expected_feature}, got {status}: {payload}");
    }
    let message = payload
        .pointer("/error/message")
        .and_then(Value::as_str)
        .unwrap_or("");
    if !message.contains(expected_feature) {
        bail!("expected error naming {expected_feature:?}, got: {payload}");
    }
    Ok(())
}

async fn assert_served(client: &Client, base_url: &str, body: &Value) -> Result<()> {
    let (status, payload) = post_completion(client, base_url, body).await?;
    if status != StatusCode::OK {
        bail!("expected 200 OK, got {status}: {payload}");
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unsupported_features_are_refused_with_400_naming_the_feature() -> Result<()> {
    let config =
        SimulatedEngineConfig::new(0.0, 1000.0, 0.0, 1)?.with_features(RequestFeatures::default());
    let server = SimServer::spawn_with_config(
        model_dir_with_minimal_metadata()?,
        1,
        "pegainfer-sim-e2e-features-strict",
        config,
    )
    .await?;
    let client = test_client()?;

    // Plain greedy request is served.
    let plain = completion_body(&server.model_name, false);
    assert_served(&client, &server.base_url, &plain).await?;

    // top_k=1 is greedy even with positive temperature.
    let mut top_k_one = plain.clone();
    top_k_one["temperature"] = json!(0.7);
    top_k_one["top_k"] = json!(1);
    assert_served(&client, &server.base_url, &top_k_one).await?;

    // Explicit null kv_transfer_params is treated as absent.
    let mut kv_null = plain.clone();
    kv_null["vllm_xargs"] = json!({"kv_transfer_params": null});
    assert_served(&client, &server.base_url, &kv_null).await?;

    // Each unsupported feature is refused with HTTP 400 naming the feature.
    let mut stop_ids = plain.clone();
    stop_ids["stop_token_ids"] = json!([2]);
    assert_refused(&client, &server.base_url, &stop_ids, "stop_token_ids").await?;

    let mut sampled = plain.clone();
    sampled["temperature"] = json!(0.7);
    assert_refused(&client, &server.base_url, &sampled, "sampling").await?;

    let mut kv_transfer = plain.clone();
    kv_transfer["vllm_xargs"] = json!({"kv_transfer_params": {"do_remote_prefill": true}});
    assert_refused(
        &client,
        &server.base_url,
        &kv_transfer,
        "kv_transfer_params",
    )
    .await?;

    let mut logprobs = plain.clone();
    logprobs["logprobs"] = json!(1);
    assert_refused(&client, &server.base_url, &logprobs, "logprobs").await?;

    let mut prompt_logprobs = plain.clone();
    prompt_logprobs["prompt_logprobs"] = json!(1);
    assert_refused(
        &client,
        &server.base_url,
        &prompt_logprobs,
        "prompt_logprobs",
    )
    .await?;

    server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_eos_model_allows_normal_requests_while_refusing_explicit_stop_token_ids()
-> Result<()> {
    // Models like GLM5.2 and Kimi-K2 declare multiple EOS token IDs; vllm-server
    // lowers secondary EOS IDs into stop_token_ids when ignore_eos is false.
    // Verify both a checkpoint with a resolvable primary EOS and one without:
    // ordinary ignore_eos=false requests must pass while explicit client
    // stop_token_ids are refused.
    for (has_primary_eos, model_name) in [
        (true, "pegainfer-sim-e2e-features-multi-eos-primary"),
        (false, "pegainfer-sim-e2e-features-multi-eos-no-primary"),
    ] {
        let model_dir = model_dir_with_minimal_metadata()?;
        fs::write(
            model_dir.path().join("generation_config.json"),
            r#"{"eos_token_id": [0, 2]}"#,
        )
        .context("failed to write multi-EOS generation_config.json")?;
        if has_primary_eos {
            fs::write(
                model_dir.path().join("tokenizer_config.json"),
                r#"{"eos_token": "<unk>"}"#,
            )
            .context("failed to write tokenizer_config.json with eos_token")?;
        }

        let config = SimulatedEngineConfig::new(0.0, 1000.0, 0.0, 1)?
            .with_features(RequestFeatures::default());
        let server = SimServer::spawn_with_config(model_dir, 1, model_name, config).await?;
        let client = test_client()?;

        // completion_body sets ignore_eos=true by default; override to false so
        // vllm-server actually merges secondary EOS IDs into stop_token_ids.
        let mut normal = completion_body(&server.model_name, false);
        normal["ignore_eos"] = json!(false);
        assert_served(&client, &server.base_url, &normal).await?;

        let mut explicit_stop = normal.clone();
        explicit_stop["stop_token_ids"] = json!([1]);
        assert_refused(&client, &server.base_url, &explicit_stop, "stop_token_ids").await?;

        if has_primary_eos {
            let mut ignore_eos_stop = normal.clone();
            ignore_eos_stop["ignore_eos"] = json!(true);
            ignore_eos_stop["stop_token_ids"] = json!([2]);
            assert_refused(
                &client,
                &server.base_url,
                &ignore_eos_stop,
                "stop_token_ids",
            )
            .await?;
        }

        server.shutdown().await?;
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn declared_features_are_served_without_refusal() -> Result<()> {
    let config =
        SimulatedEngineConfig::new(0.0, 1000.0, 0.0, 1)?.with_features(RequestFeatures::ALL);
    let server = SimServer::spawn_with_config(
        model_dir_with_minimal_metadata()?,
        1,
        "pegainfer-sim-e2e-features-all",
        config,
    )
    .await?;
    let client = test_client()?;

    let mut body = completion_body(&server.model_name, false);
    body["temperature"] = json!(0.7);
    body["stop_token_ids"] = json!([2]);
    body["logprobs"] = json!(1);
    body["prompt_logprobs"] = json!(1);
    body["vllm_xargs"] = json!({"kv_transfer_params": {"do_remote_prefill": true}});
    assert_served(&client, &server.base_url, &body).await?;

    server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn legacy_handle_bridge_enforces_declared_request_features() -> Result<()> {
    // Mirrors GLM5.2 on the legacy EngineHandle bridge: sampling and KV transfer
    // are honoured while stop_token_ids and logprobs are refused at the bridge.
    let (submit_tx, mut submit_rx) = mpsc::unbounded_channel::<SubmittedRequest>();
    let join = std::thread::spawn(move || {
        while let Some((req, _prefix)) = submit_rx.blocking_recv() {
            let prompt_tokens = req.prompt_tokens.len();
            let _ = req.token_tx.send(TokenEvent::Token {
                id: 1,
                logprob: None,
            });
            let _ = req.token_tx.send(TokenEvent::Finished {
                finish_reason: FinishReason::Length,
                prompt_tokens,
                completion_tokens: 1,
            });
        }
    });
    let handle =
        EngineHandle::new_with_join_handle(submit_tx, join).with_features(RequestFeatures {
            request_stop_ids: false,
            sampling: true,
            kv_transfer: true,
            logprobs: false,
            prompt_logprobs: false,
        });

    let model_dir = model_dir_with_minimal_metadata()?;
    let port = reserve_loopback_port()?;
    let shutdown = CancellationToken::new();
    let model_name = "pegainfer-sim-e2e-features-legacy-handle";
    let task = tokio::spawn({
        let model_path = model_dir.path().to_path_buf();
        let shutdown = shutdown.clone();
        async move {
            pegainfer_frontend::vllm::serve_with_engine_count(
                std::future::ready(Ok(handle.into())),
                &model_path,
                vec![model_name.to_string()],
                pegainfer_frontend::vllm::ParserSelection::Auto,
                port,
                Some(128),
                1,
                shutdown,
            )
            .await
        }
    });
    let base_url = format!("http://127.0.0.1:{port}");
    let client = test_client()?;
    wait_for_health(&client, &base_url).await?;

    let mut honoured = completion_body(model_name, false);
    honoured["temperature"] = json!(0.7);
    honoured["vllm_xargs"] = json!({"kv_transfer_params": {"do_remote_prefill": true}});
    assert_served(&client, &base_url, &honoured).await?;

    let mut stop_ids = completion_body(model_name, false);
    stop_ids["stop_token_ids"] = json!([2]);
    assert_refused(&client, &base_url, &stop_ids, "stop_token_ids").await?;

    let mut logprobs = completion_body(model_name, false);
    logprobs["logprobs"] = json!(1);
    assert_refused(&client, &base_url, &logprobs, "logprobs").await?;

    let mut prompt_logprobs = completion_body(model_name, false);
    prompt_logprobs["prompt_logprobs"] = json!(1);
    assert_refused(&client, &base_url, &prompt_logprobs, "prompt_logprobs").await?;

    shutdown.cancel();
    task.await.context("legacy bridge server panicked")??;
    Ok(())
}
