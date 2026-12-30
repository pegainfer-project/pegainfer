use anyhow::Context as _;
use axum::Json;
use axum::Router;
use axum::body::Body;
use axum::body::to_bytes;
use axum::extract::Request;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::response::Response;
use axum::routing::post;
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
    let value: serde_json::Value =
        serde_json::from_slice(&body).context("failed to parse OpenAI request JSON")?;
    let format = if parts.uri.path() == "/v1/responses" {
        value.pointer("/text/format/type")
    } else {
        value.pointer("/response_format/type")
    };
    let constrained = value
        .get("structured_outputs")
        .is_some_and(|v| !v.is_null())
        || format
            .and_then(serde_json::Value::as_str)
            .is_some_and(|t| t != "text");
    if constrained {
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
            supported.load(std::sync::atomic::Ordering::Acquire),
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
    }
    parts.headers.insert(
        axum::http::header::CONTENT_LENGTH,
        axum::http::HeaderValue::from_str(&body.len().to_string())?,
    );
    router
        .oneshot(Request::from_parts(parts, Body::from(body)))
        .await
        .context("vLLM router failed to handle structured-output request")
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
