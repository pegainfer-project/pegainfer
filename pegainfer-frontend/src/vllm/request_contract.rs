use anyhow::Context as _;
use axum::Json;
use axum::Router;
use axum::body::Body;
use axum::body::Bytes;
use axum::body::to_bytes;
use axum::extract::Request;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::response::Response;
use axum::routing::post;
use serde_json::Value;
use serde_json::json;
use tower::ServiceExt as _;
use vllm_server::DEFAULT_REQUEST_BODY_LIMIT_BYTES;

use super::reasoning_effort::body_read_error;

const REQUEST_BODY_LIMIT: usize = 16 * 1024 * 1024;

pub(crate) fn prefill_only_routes(vllm_router: Router) -> Router {
    Router::new()
        .route("/v1/completions", post(validate_prefill_only))
        .route("/v1/chat/completions", post(validate_prefill_only))
        .with_state(vllm_router.clone())
        .fallback_service(vllm_router)
}

async fn validate_prefill_only(
    axum::extract::State(vllm_router): axum::extract::State<Router>,
    request: Request,
) -> Response {
    match validate_prefill_only_inner(vllm_router, request).await {
        Ok(response) => response,
        Err(error) => (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": format!("{error:#}"),
                    "type": "invalid_request_error",
                    "code": "invalid_request_error"
                }
            })),
        )
            .into_response(),
    }
}

async fn validate_prefill_only_inner(
    vllm_router: Router,
    request: Request,
) -> anyhow::Result<Response> {
    let (mut parts, body) = request.into_parts();
    let body = to_bytes(body, REQUEST_BODY_LIMIT)
        .await
        .context("failed to read OpenAI request body")?;
    let value: serde_json::Value =
        serde_json::from_slice(&body).context("failed to parse OpenAI request JSON")?;
    let max_tokens = value.get("max_tokens").and_then(serde_json::Value::as_u64);
    let max_completion_tokens = value
        .get("max_completion_tokens")
        .and_then(serde_json::Value::as_u64);
    let is_chat = parts.uri.path() == "/v1/chat/completions";
    if is_chat
        && let (Some(max_tokens), Some(max_completion_tokens)) = (max_tokens, max_completion_tokens)
    {
        anyhow::ensure!(
            max_tokens == max_completion_tokens,
            "max_tokens ({max_tokens}) conflicts with max_completion_tokens \
             ({max_completion_tokens})"
        );
    }
    let effective_max_tokens = if is_chat {
        max_completion_tokens.or(max_tokens)
    } else {
        max_tokens
    };
    anyhow::ensure!(
        effective_max_tokens == Some(1),
        "prefill only routes require max_tokens=1, got {}",
        effective_max_tokens.map_or_else(|| "omitted".to_owned(), |value| value.to_string())
    );
    parts.headers.insert(
        axum::http::header::CONTENT_LENGTH,
        axum::http::HeaderValue::from_str(&body.len().to_string())
            .context("request body length is invalid")?,
    );
    vllm_router
        .oneshot(Request::from_parts(parts, Body::from(body)))
        .await
        .context("vLLM router failed to handle prefill-only request")
}

/// Reject early-stop combinations before vLLM's text-level renderer can
/// truncate a grammar-valid prefix and call it a completed structured output.
pub(crate) fn structured_output_routes(
    router: Router,
    supported: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> Router {
    Router::new()
        .route("/v1/completions", post(validate_structured_output))
        .route("/v1/chat/completions", post(validate_structured_output))
        .route("/v1/responses", post(validate_structured_output))
        .with_state((router.clone(), supported))
        .fallback_service(router)
}

async fn validate_structured_output(
    axum::extract::State((router, supported)): axum::extract::State<(
        Router,
        std::sync::Arc<std::sync::atomic::AtomicBool>,
    )>,
    request: Request,
) -> Response {
    match validate_structured_output_inner(router, supported, request).await {
        Ok(response) => response,
        Err(error) => (StatusCode::BAD_REQUEST, Json(json!({"error":{"message":format!("{error:#}"),"type":"invalid_request_error","code":"invalid_request_error"}}))).into_response(),
    }
}

async fn validate_structured_output_inner(
    router: Router,
    supported: std::sync::Arc<std::sync::atomic::AtomicBool>,
    request: Request,
) -> anyhow::Result<Response> {
    let (mut parts, body) = request.into_parts();
    let body = match to_bytes(body, DEFAULT_REQUEST_BODY_LIMIT_BYTES).await {
        Ok(bytes) => bytes,
        Err(error) => return Ok(body_read_error(error)),
    };
    let supported = supported.load(std::sync::atomic::Ordering::Acquire);
    let path = parts.uri.path();
    // Keep small ordinary requests on the fast path. Large bodies can take
    // several milliseconds to scan or parse, so leave the async runtime free.
    let body = if body.len() <= 64 * 1024 {
        prepare_structured_body(path, body, supported)?
    } else {
        let path = path.to_owned();
        tokio::task::spawn_blocking(move || prepare_structured_body(&path, body, supported))
            .await??
    };
    parts.headers.insert(
        axum::http::header::CONTENT_LENGTH,
        axum::http::HeaderValue::from_str(&body.len().to_string())?,
    );
    router
        .oneshot(Request::from_parts(parts, Body::from(body)))
        .await
        .context("vLLM router failed to handle structured-output request")
}

// An ordinary prompt needs no second JSON tree. A JSON key can spell ASCII
// letters with Unicode escapes, so always parse that case. False positives
// (e.g. a prompt discussing a parameter) only cost the normal validation pass.
fn prepare_structured_body(path: &str, body: Bytes, supported: bool) -> anyhow::Result<Bytes> {
    let raw = std::str::from_utf8(&body)?;
    let needs_validation = raw.contains(r"\u")
        || raw.contains("\"structured_outputs\"")
        || raw.contains("\"response_format\"")
        || raw.contains("\"guided_")
        || raw.contains("\"grammar\"")
        || raw.contains("\"format\"");
    if !needs_validation {
        return Ok(body);
    }
    let mut value: Value =
        serde_json::from_slice(&body).context("failed to parse OpenAI request JSON")?;
    for key in [
        "guided_json",
        "guided_json_object",
        "guided_regex",
        "guided_choice",
        "guided_grammar",
        "guided_decoding_backend",
        "guided_whitespace_pattern",
        "grammar",
    ] {
        anyhow::ensure!(
            value[key].is_null(),
            "{key} is unsupported, use structured_outputs instead"
        );
    }
    let (format, misplaced, hint) = if path == "/v1/responses" {
        (
            value.pointer("/text/format"),
            value.get("response_format"),
            "use text.format on /v1/responses",
        )
    } else {
        (
            value.get("response_format"),
            value.pointer("/text/format"),
            "use response_format on completions and chat",
        )
    };
    anyhow::ensure!(
        misplaced.is_none_or(|v| v.is_null() || v["type"] == "text"),
        "{hint}"
    );
    let constrained = !value["structured_outputs"].is_null()
        || format.is_some_and(|v| !v.is_null() && v["type"] != "text");
    if !constrained {
        return Ok(body);
    }

    if let Some(options) = value.get("structured_outputs") {
        anyhow::ensure!(
            options
                .get("disable_any_whitespace")
                .and_then(serde_json::Value::as_bool)
                != Some(true)
                && options
                    .get("disable_additional_properties")
                    .and_then(serde_json::Value::as_bool)
                    != Some(true)
                && options
                    .get("whitespace_pattern")
                    .is_none_or(serde_json::Value::is_null),
            "structured output option overrides are not supported; express restrictions in the JSON schema or grammar"
        );
    }
    anyhow::ensure!(
        supported,
        "structured outputs require single-GPU Qwen3 without decode overlap"
    );
    let stop_requested = value
        .get("stop")
        .is_some_and(|v| !v.is_null() && !v.as_array().is_some_and(Vec::is_empty));
    anyhow::ensure!(
        !stop_requested,
        "stop strings with structured outputs are not supported"
    );
    anyhow::ensure!(
        value.get("ignore_eos").and_then(serde_json::Value::as_bool) != Some(true),
        "ignore_eos with structured outputs is not supported"
    );
    anyhow::ensure!(
        value
            .get("stop_token_ids")
            .and_then(serde_json::Value::as_array)
            .is_none_or(Vec::is_empty),
        "custom stop token IDs with structured outputs are not supported"
    );

    let chat = path == "/v1/chat/completions";
    if chat {
        disable_structured_thinking(&mut value)?;
    }
    if lower_structural_tag(path, &mut value)? || chat {
        Ok(serde_json::to_vec(&value)?.into())
    } else {
        Ok(body)
    }
}

fn disable_structured_thinking(value: &mut Value) -> anyhow::Result<()> {
    // A prompt ending in <think> sends the entire answer to reasoning.
    // Grammar masking starts on the very first generated token.
    let kwargs = &mut value["chat_template_kwargs"];
    if kwargs.is_null() {
        *kwargs = json!({});
    }
    anyhow::ensure!(kwargs.is_object(), "chat_template_kwargs must be an object");
    anyhow::ensure!(
        kwargs["enable_thinking"].is_null() || kwargs["enable_thinking"] == false,
        "enable_thinking=true is incompatible with structured outputs"
    );
    kwargs["enable_thinking"] = false.into();
    Ok(())
}

fn lower_structural_tag(path: &str, value: &mut Value) -> anyhow::Result<bool> {
    // The pinned vLLM Guidance adapter accepts only legacy tags. Translate
    // modern tags into the same Lark rules used by direct Rust submissions.
    let tag = if path != "/v1/responses" && value["response_format"]["type"] == "structural_tag" {
        anyhow::ensure!(
            value["structured_outputs"].is_null(),
            "conflicting structured output formats"
        );
        Some(value["response_format"].take())
    } else if let Some(tag) = value["structured_outputs"]["structural_tag"].as_str() {
        anyhow::ensure!(
            value["structured_outputs"]
                .as_object()
                .is_some_and(|o| o.len() == 1)
                && value["response_format"].is_null()
                && value["text"]["format"].is_null(),
            "conflicting structural tag options or formats"
        );
        Some(serde_json::from_str(tag)?)
    } else {
        None
    };
    if let Some(tag) = tag {
        let lark = crate::sampler::structural::structural_lark(&tag)?;
        value["structured_outputs"] = json!({"grammar": lark});
        return Ok(true);
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(path: &str, body: impl Into<Body>) -> Request {
        Request::post(path)
            .header("content-type", "application/json")
            .body(body.into())
            .expect("request")
    }

    #[test]
    fn ordinary_requests_pass_through_and_escaped_keys_cannot_skip_validation() {
        let path = "/v1/chat/completions";
        for raw in [
            r#"{"messages":[]}"#,
            r#"{"response_format":{"type":"text"},"stop":"x"}"#,
            r#"{"messages":[{"content":"guided_json"}]}"#,
        ] {
            assert_eq!(
                prepare_structured_body(path, Bytes::from_static(raw.as_bytes()), false).unwrap(),
                raw
            );
        }
        for raw in [
            r#"{"guided_\u006ason":{}}"#,
            r#"{"structured_\u006futputs":{"regex":"a"},"stop":"x"}"#,
            r#"{"response_format":{"type":"json_object"},"chat_template_kwargs":{"enable_thinking":true}}"#,
        ] {
            assert!(
                prepare_structured_body(path, Bytes::from_static(raw.as_bytes()), true).is_err()
            );
        }
        let body = prepare_structured_body(
            path,
            Bytes::from_static(br#"{"structured_outputs":{"choice":["yes"]}}"#),
            true,
        )
        .unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["chat_template_kwargs"]["enable_thinking"], false);
    }

    #[test]
    fn constraints_on_the_wrong_endpoint_must_not_be_silently_ignored() {
        let chat_format = br#"{"response_format":{"type":"json_object"}}"#;
        let responses_format = br#"{"text":{"format":{"type":"json_object"}}}"#;
        for path in ["/v1/completions", "/v1/chat/completions", "/v1/responses"] {
            let (valid, misplaced): (&[u8], &[u8]) = if path == "/v1/responses" {
                (responses_format, chat_format)
            } else {
                (chat_format, responses_format)
            };
            assert!(prepare_structured_body(path, Bytes::from_static(valid), true).is_ok());
            assert!(prepare_structured_body(path, Bytes::from_static(misplaced), true).is_err());
        }
    }

    #[tokio::test]
    async fn responses_reject_stops_only_for_constrained_output() {
        let path = "/v1/responses";
        let app = structured_output_routes(
            Router::new().route(path, post(|| async { StatusCode::OK })),
            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)),
        );
        for (body, expected) in [
            (
                json!({"text":{"format":{"type":"json_schema","schema":{}}},"stop":[","]}),
                StatusCode::BAD_REQUEST,
            ),
            (
                json!({"structured_outputs":{"regex":"[a-z]+"},"stop":"x"}),
                StatusCode::BAD_REQUEST,
            ),
            (
                json!({"text":{"format":{"type":"text"}},"stop":[","]}),
                StatusCode::OK,
            ),
            (
                json!({"text":{"format":{"type":"json_object"}}}),
                StatusCode::OK,
            ),
        ] {
            let response = app
                .clone()
                .oneshot(request(path, body.to_string()))
                .await
                .unwrap();
            assert_eq!(response.status(), expected, "{body}");
        }
    }

    #[tokio::test]
    async fn structured_output_routes_preserve_server_body_limit() {
        let path = "/v1/completions";
        let app = structured_output_routes(
            Router::new().route(path, post(|| async { StatusCode::OK })),
            std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        );
        for (extra, expected) in [(0, StatusCode::OK), (1, StatusCode::PAYLOAD_TOO_LARGE)] {
            let mut body = br#"{"prompt":"ok"}"#.to_vec();
            body.resize(DEFAULT_REQUEST_BODY_LIMIT_BYTES + extra, b' ');
            let response = app.clone().oneshot(request(path, body)).await.unwrap();
            assert_eq!(response.status(), expected);
        }
    }

    #[tokio::test]
    async fn prefill_only_contract_accepts_chat_token_aliases() {
        let downstream =
            Router::new().route("/v1/chat/completions", post(|| async { StatusCode::OK }));
        for body in [
            r#"{"max_tokens":1}"#,
            r#"{"max_completion_tokens":1}"#,
            r#"{"max_tokens":1,"max_completion_tokens":1}"#,
        ] {
            let response = prefill_only_routes(downstream.clone())
                .oneshot(request("/v1/chat/completions", body))
                .await
                .expect("response");
            assert_eq!(response.status(), StatusCode::OK, "{body}");
        }
    }

    #[tokio::test]
    async fn prefill_only_contract_rejects_invalid_or_conflicting_limits() {
        let downstream = Router::new()
            .route("/v1/chat/completions", post(|| async { StatusCode::OK }))
            .route("/v1/completions", post(|| async { StatusCode::OK }));
        for (path, body) in [
            ("/v1/chat/completions", r#"{"max_tokens":2}"#),
            (
                "/v1/chat/completions",
                r#"{"max_tokens":1,"max_completion_tokens":2}"#,
            ),
            ("/v1/completions", r#"{"max_completion_tokens":1}"#),
        ] {
            let response = prefill_only_routes(downstream.clone())
                .oneshot(request(path, body))
                .await
                .expect("response");
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{body}");
        }
    }
}
