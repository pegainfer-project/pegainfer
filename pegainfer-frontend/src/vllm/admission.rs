//! Bounded admission: caps in-flight generation requests and returns 429/503 when the queue times out.
//!
//! Two independent gates, because they bound two different things:
//!
//! - [`Admission::acquire`] caps *HTTP requests in flight*, and its permit
//!   lives until the response body ends. A slow client therefore cannot turn
//!   the queue into unbounded memory.
//! - [`Admission::try_acquire`] caps *engine submissions in flight*, one per
//!   request handed to a scheduler (`prompt[]`, `n`, scoring items expand one
//!   HTTP request into several). Its permit lives until the scheduler retires
//!   the request, so a cancelled or disconnected stream keeps its capacity
//!   until the engine is actually done with it.
//!
//! One HTTP upload holds one request permit and no engine permit, so a burst
//! of uploads cannot starve a completion submission (and vice versa).

use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::task::Context;
use std::task::Poll;
use std::time::Duration;

use axum::Json;
use axum::body::Body;
use axum::body::BodyDataStream;
use axum::body::Bytes;
use axum::extract::Request;
use axum::extract::State;
use axum::http::HeaderValue;
use axum::http::Method;
use axum::http::StatusCode;
use axum::http::header::RETRY_AFTER;
use axum::middleware::Next;
use axum::response::IntoResponse;
use axum::response::Response;
use futures::Stream;
use serde_json::json;
use tokio::sync::OwnedSemaphorePermit;
use tokio::sync::Semaphore;
use tokio::sync::TryAcquireError;

const MAX_ACTIVE_REQUESTS: usize = 256;
const MAX_ACTIVE_ENGINE_REQUESTS: usize = 256;
const MAX_WAITING_REQUESTS: usize = 256;
const ADMISSION_TIMEOUT: Duration = Duration::from_secs(30);
const RETRY_AFTER_FULL_SECS: u64 = 1;
const RETRY_AFTER_DEADLINE_SECS: u64 = 5;
const RETRY_AFTER_DRAINING_SECS: u64 = 5;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Reject {
    Full,
    Deadline,
    Draining,
}

pub(crate) struct Admission {
    /// HTTP requests in flight, released with the response body.
    requests: Arc<Semaphore>,
    /// Engine submissions in flight, released when the engine retires them.
    engine: Arc<Semaphore>,
    max_active_requests: usize,
    max_active_engine_requests: usize,
    max_waiting_requests: usize,
    waiting: AtomicUsize,
    accepting: AtomicBool,
    rejected_full: AtomicU64,
    rejected_deadline: AtomicU64,
    rejected_engine: AtomicU64,
}

impl Admission {
    #[cfg(test)]
    pub(crate) fn new() -> Arc<Self> {
        Self::for_engine_count(1)
    }

    /// Scale admission limits linearly with the number of frontend-visible
    /// engines so multi-replica data-parallel deployments do not bottleneck on
    /// a single-engine permit ceiling.
    pub(crate) fn for_engine_count(engine_count: usize) -> Arc<Self> {
        let scale = engine_count.max(1);
        let max_active_requests = MAX_ACTIVE_REQUESTS
            .saturating_mul(scale)
            .min(Semaphore::MAX_PERMITS);
        let max_active_engine_requests = MAX_ACTIVE_ENGINE_REQUESTS
            .saturating_mul(scale)
            .min(Semaphore::MAX_PERMITS);
        let max_waiting_requests = MAX_WAITING_REQUESTS.saturating_mul(scale);
        Arc::new(Self {
            requests: Arc::new(Semaphore::new(max_active_requests)),
            engine: Arc::new(Semaphore::new(max_active_engine_requests)),
            max_active_requests,
            max_active_engine_requests,
            max_waiting_requests,
            waiting: AtomicUsize::new(0),
            accepting: AtomicBool::new(true),
            rejected_full: AtomicU64::new(0),
            rejected_deadline: AtomicU64::new(0),
            rejected_engine: AtomicU64::new(0),
        })
    }

    pub(crate) fn active(&self) -> usize {
        self.max_active_requests
            .saturating_sub(self.requests.available_permits())
    }

    /// Engine submissions the schedulers have not retired yet.
    pub(crate) fn engine_active(&self) -> usize {
        self.max_active_engine_requests
            .saturating_sub(self.engine.available_permits())
    }

    pub(crate) fn waiting(&self) -> usize {
        self.waiting.load(Ordering::Acquire)
    }

    pub(crate) fn stop_accepting(&self) {
        self.accepting.store(false, Ordering::Release);
        // Wake queued waiters now instead of letting them sit until the 30s
        // deadline; the drain must not keep clients queued behind it. The
        // engine gate closes too, so no new submission joins a draining
        // scheduler; permits already held stay held until retirement.
        self.requests.close();
        self.engine.close();
    }

    pub(crate) fn is_accepting(&self) -> bool {
        self.accepting.load(Ordering::Acquire)
    }

    pub(crate) fn rejected_full(&self) -> u64 {
        self.rejected_full.load(Ordering::Acquire)
    }

    pub(crate) fn rejected_deadline(&self) -> u64 {
        self.rejected_deadline.load(Ordering::Acquire)
    }

    pub(crate) fn rejected_engine(&self) -> u64 {
        self.rejected_engine.load(Ordering::Acquire)
    }

    /// Reserve capacity for one engine request when the HTTP request expands
    /// into several of them (`prompt[]`, `n`, scoring items). The bridge calls
    /// this immediately before submitting; a full gate refuses only that
    /// engine request, so the scheduler never receives unbounded work.
    pub(crate) fn try_acquire(&self) -> Result<AdmissionPermit, Reject> {
        if !self.accepting.load(Ordering::Acquire) {
            return Err(Reject::Draining);
        }
        match self.engine.clone().try_acquire_owned() {
            Ok(permit) => Ok(AdmissionPermit { _permit: permit }),
            Err(TryAcquireError::NoPermits) => {
                self.rejected_engine.fetch_add(1, Ordering::AcqRel);
                Err(Reject::Full)
            }
            Err(TryAcquireError::Closed) => Err(Reject::Draining),
        }
    }

    async fn acquire(self: &Arc<Self>) -> Result<AdmissionPermit, Reject> {
        if !self.accepting.load(Ordering::Acquire) {
            return Err(Reject::Draining);
        }
        if self.waiting.load(Ordering::Acquire) == 0 {
            match self.requests.clone().try_acquire_owned() {
                Ok(permit) => return Ok(AdmissionPermit { _permit: permit }),
                Err(TryAcquireError::NoPermits) => {}
                Err(TryAcquireError::Closed) => return Err(Reject::Draining),
            }
        }

        if self.waiting.fetch_add(1, Ordering::AcqRel) >= self.max_waiting_requests {
            self.waiting.fetch_sub(1, Ordering::AcqRel);
            self.rejected_full.fetch_add(1, Ordering::AcqRel);
            return Err(Reject::Full);
        }
        // The client can disconnect while waiting; the guard releases the queue slot if the future is dropped.
        let waiting = WaitingGuard(&self.waiting);
        let acquired =
            tokio::time::timeout(ADMISSION_TIMEOUT, self.requests.clone().acquire_owned()).await;
        drop(waiting);
        match acquired {
            Ok(Ok(permit)) => Ok(AdmissionPermit { _permit: permit }),
            Ok(Err(_)) => Err(Reject::Draining),
            Err(_) => {
                self.rejected_deadline.fetch_add(1, Ordering::AcqRel);
                Err(Reject::Deadline)
            }
        }
    }
}

struct WaitingGuard<'a>(&'a AtomicUsize);

impl Drop for WaitingGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

pub(crate) struct AdmissionPermit {
    _permit: OwnedSemaphorePermit,
}

pub(crate) async fn admit(
    State(admission): State<Arc<Admission>>,
    request: Request,
    next: Next,
) -> Response {
    if !is_admitted(request.method(), request.uri().path()) {
        return next.run(request).await;
    }
    let permit = match admission.acquire().await {
        Ok(permit) => permit,
        Err(reject) => return reject_response(reject),
    };

    let response = next.run(request).await;
    let (parts, body) = response.into_parts();
    let body = Body::from_stream(PermitStream {
        inner: body.into_data_stream(),
        _permit: permit,
    });
    Response::from_parts(parts, body)
}

fn is_admitted(method: &Method, path: &str) -> bool {
    *method == Method::POST && (path.starts_with("/v1/") || path == "/generative_scoring")
}

fn reject_response(reject: Reject) -> Response {
    match reject {
        Reject::Full => rejection(
            StatusCode::SERVICE_UNAVAILABLE,
            RETRY_AFTER_FULL_SECS,
            "admission queue is full; retry later",
            "ServiceUnavailable",
        ),
        Reject::Deadline => {
            let message = format!(
                "admission queue wait exceeded {}s; retry later",
                ADMISSION_TIMEOUT.as_secs()
            );
            rejection(
                StatusCode::TOO_MANY_REQUESTS,
                RETRY_AFTER_DEADLINE_SECS,
                &message,
                "TooManyRequests",
            )
        }
        Reject::Draining => rejection(
            StatusCode::SERVICE_UNAVAILABLE,
            RETRY_AFTER_DRAINING_SECS,
            "server is draining; retry later",
            "ServiceUnavailable",
        ),
    }
}

fn rejection(status: StatusCode, retry_after_secs: u64, message: &str, kind: &str) -> Response {
    (
        status,
        [(RETRY_AFTER, HeaderValue::from(retry_after_secs))],
        Json(json!({
            "error": {
                "message": message,
                "type": kind,
            }
        })),
    )
        .into_response()
}

struct PermitStream {
    inner: BodyDataStream,
    _permit: AdmissionPermit,
}

impl Stream for PermitStream {
    type Item = Result<Bytes, axum::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        Pin::new(&mut this.inner).poll_next(cx)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use axum::Router;
    use axum::body::Body;
    use axum::body::to_bytes;
    use axum::http::Request;
    use axum::http::StatusCode;
    use axum::http::header::RETRY_AFTER;
    use axum::middleware::from_fn_with_state;
    use axum::response::Response;
    use axum::routing::post;
    use tower::ServiceExt;

    use super::ADMISSION_TIMEOUT;
    use super::Admission;
    use super::MAX_ACTIVE_ENGINE_REQUESTS;
    use super::MAX_ACTIVE_REQUESTS;
    use super::MAX_WAITING_REQUESTS;
    use super::RETRY_AFTER_DEADLINE_SECS;
    use super::RETRY_AFTER_DRAINING_SECS;
    use super::RETRY_AFTER_FULL_SECS;
    use super::Reject;

    fn test_app(admission: Arc<Admission>) -> Router {
        Router::new()
            .route("/v1/completions", post(|| async { StatusCode::OK }))
            .layer(from_fn_with_state(admission, super::admit))
    }

    async fn read_rejection(response: Response) -> (StatusCode, Option<String>, serde_json::Value) {
        let status = response.status();
        let retry_after = response
            .headers()
            .get(RETRY_AFTER)
            .map(|value| value.to_str().expect("valid Retry-After header").to_owned());
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("read rejection body");
        let json = serde_json::from_slice(&body).expect("parse rejection JSON");
        (status, retry_after, json)
    }

    #[tokio::test]
    async fn full_rejection_sets_retry_after_and_message() {
        let admission = Admission::new();
        let mut held = Vec::with_capacity(MAX_ACTIVE_REQUESTS);
        for _ in 0..MAX_ACTIVE_REQUESTS {
            held.push(admission.acquire().await.expect("fast path acquire"));
        }

        let mut waiters = Vec::with_capacity(MAX_WAITING_REQUESTS);
        for _ in 0..MAX_WAITING_REQUESTS {
            let admission = admission.clone();
            waiters.push(tokio::spawn(async move { admission.acquire().await }));
        }
        tokio::time::timeout(Duration::from_secs(5), async {
            while admission.waiting() < MAX_WAITING_REQUESTS {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("waiting queue should fill");

        let response = test_app(admission.clone())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .body(Body::empty())
                    .expect("build request"),
            )
            .await
            .expect("admit response");
        let (status, retry_after, body) = read_rejection(response).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(retry_after, Some(RETRY_AFTER_FULL_SECS.to_string()));
        assert_eq!(body["error"]["type"], "ServiceUnavailable");
        assert_eq!(
            body["error"]["message"],
            "admission queue is full; retry later"
        );
        assert_eq!(admission.rejected_full(), 1);

        admission.stop_accepting();
        for waiter in waiters {
            assert!(matches!(
                waiter.await.expect("waiter task"),
                Err(Reject::Draining)
            ));
        }
    }

    #[tokio::test]
    async fn draining_rejection_sets_retry_after_and_message() {
        let admission = Admission::new();
        admission.stop_accepting();

        let response = test_app(admission)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .body(Body::empty())
                    .expect("build request"),
            )
            .await
            .expect("admit response");
        let (status, retry_after, body) = read_rejection(response).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(retry_after, Some(RETRY_AFTER_DRAINING_SECS.to_string()));
        assert_eq!(body["error"]["type"], "ServiceUnavailable");
        assert_eq!(body["error"]["message"], "server is draining; retry later");
    }

    #[tokio::test]
    async fn deadline_rejection_sets_retry_after_and_timeout_message() {
        let response = super::reject_response(Reject::Deadline);
        let (status, retry_after, body) = read_rejection(response).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(retry_after, Some(RETRY_AFTER_DEADLINE_SECS.to_string()));
        assert_eq!(body["error"]["type"], "TooManyRequests");
        assert_eq!(
            body["error"]["message"],
            format!(
                "admission queue wait exceeded {}s; retry later",
                ADMISSION_TIMEOUT.as_secs()
            )
        );
    }

    #[tokio::test]
    async fn cancelled_waiter_releases_queue_slot() {
        let admission = Admission::new();
        let mut held = Vec::new();
        for _ in 0..MAX_ACTIVE_REQUESTS {
            held.push(admission.acquire().await.expect("fast path acquire"));
        }
        assert_eq!(admission.active(), MAX_ACTIVE_REQUESTS);

        let cancelled = tokio::time::timeout(Duration::from_millis(20), admission.acquire()).await;
        assert!(cancelled.is_err());
        assert_eq!(admission.waiting(), 0);
    }

    #[tokio::test]
    async fn stop_accepting_wakes_waiters_with_draining() {
        let admission = Admission::new();
        let mut held = Vec::new();
        for _ in 0..MAX_ACTIVE_REQUESTS {
            held.push(admission.acquire().await.expect("fast path acquire"));
        }

        let waiter = {
            let admission = admission.clone();
            tokio::spawn(async move { admission.acquire().await })
        };
        tokio::task::yield_now().await;
        assert_eq!(admission.waiting(), 1);

        admission.stop_accepting();
        let result = waiter.await.expect("waiter task");
        assert!(matches!(result, Err(Reject::Draining)));
        assert_eq!(admission.waiting(), 0);
    }

    #[tokio::test]
    async fn engine_gate_refuses_past_capacity() {
        let admission = Admission::new();
        let mut held = Vec::new();
        for _ in 0..MAX_ACTIVE_ENGINE_REQUESTS {
            held.push(admission.try_acquire().expect("engine permit"));
        }
        assert!(matches!(admission.try_acquire(), Err(Reject::Full)));
        assert_eq!(admission.engine_active(), MAX_ACTIVE_ENGINE_REQUESTS);
        assert_eq!(admission.rejected_engine(), 1);
    }

    /// The two gates bound different things: a queue of uploads holding every
    /// request slot must not stop a completion from submitting engine work.
    #[tokio::test]
    async fn a_full_request_gate_leaves_the_engine_gate_open() {
        let admission = Admission::new();
        let mut uploads = Vec::new();
        for _ in 0..MAX_ACTIVE_REQUESTS {
            uploads.push(admission.acquire().await.expect("request permit"));
        }
        assert_eq!(admission.active(), MAX_ACTIVE_REQUESTS);
        let engine = admission.try_acquire().expect("engine work still allowed");
        assert_eq!(admission.engine_active(), 1);
        drop(engine);
        assert_eq!(admission.engine_active(), 0);
    }

    #[tokio::test]
    async fn draining_gate_refuses_engine_work() {
        let admission = Admission::new();
        admission.stop_accepting();
        assert!(matches!(admission.try_acquire(), Err(Reject::Draining)));
    }

    #[test]
    fn scoring_path_is_gated() {
        use axum::http::Method;
        assert!(super::is_admitted(&Method::POST, "/generative_scoring"));
        assert!(super::is_admitted(&Method::POST, "/v1/completions"));
        assert!(!super::is_admitted(&Method::GET, "/v1/models"));
    }

    #[tokio::test]
    async fn engine_count_scales_request_and_engine_gates() {
        let engine_count = 4;
        let admission = Admission::for_engine_count(engine_count);

        let mut requests = Vec::with_capacity(MAX_ACTIVE_REQUESTS * engine_count);
        for _ in 0..(MAX_ACTIVE_REQUESTS * engine_count) {
            requests.push(admission.acquire().await.expect("scaled request permit"));
        }
        assert_eq!(admission.active(), MAX_ACTIVE_REQUESTS * engine_count);

        let mut engine = Vec::with_capacity(MAX_ACTIVE_ENGINE_REQUESTS * engine_count);
        for _ in 0..(MAX_ACTIVE_ENGINE_REQUESTS * engine_count) {
            engine.push(admission.try_acquire().expect("scaled engine permit"));
        }
        assert_eq!(
            admission.engine_active(),
            MAX_ACTIVE_ENGINE_REQUESTS * engine_count
        );
        assert!(matches!(admission.try_acquire(), Err(Reject::Full)));
        assert_eq!(admission.rejected_engine(), 1);
    }

    #[test]
    fn zero_engine_count_clamps_to_single_engine_limits() {
        let single = Admission::new();
        let clamped = Admission::for_engine_count(0);
        assert_eq!(clamped.max_active_requests, single.max_active_requests);
        assert_eq!(
            clamped.max_active_engine_requests,
            single.max_active_engine_requests
        );
        assert_eq!(clamped.max_waiting_requests, single.max_waiting_requests);
    }
}
