//! HTTP transport for the remote vector backend (LiteLLM pass-through).
//!
//! This module owns only the transport seam: request shaping, authentication,
//! URL joining, retries, timeouts and HTTP error classification. It knows no
//! Milvus operation semantics, no schema and no store lifecycle; C05 builds
//! those on top of [`VectorTransport`].
//!
//! Security properties:
//!
//! - The API key is resolved from the configured environment-variable **name**
//!   on every call. Its value is never stored, logged, serialised or put into
//!   an error, including when a server echoes it back in an error body.
//! - Redirects are disabled. A 3xx response is an explicit
//!   [`VectorTransportError::UnexpectedRedirect`]; `Authorization` can never be
//!   forwarded to another host.
//! - Error bodies are read with a size bound and reduced to a short, redacted
//!   diagnostic; a failure never turns into an empty success.

use crate::vectordb::config::VectorBackendConfig;
use async_trait::async_trait;
use reqwest::header::{ACCEPT, AUTHORIZATION, RETRY_AFTER};
use serde_json::Value;
use std::collections::VecDeque;
use std::fmt;
use std::future::Future;
use std::pin::pin;
use std::sync::{Arc, Mutex};
use std::task::Poll;
use std::time::{Duration, SystemTime};
use tokio_util::sync::CancellationToken;

/// Error-body bytes read from a failed response before the body is dropped.
const MAX_ERROR_BODY_BYTES: usize = 2048;
/// Characters of a failed response body kept for the diagnostic message.
const MAX_ERROR_MESSAGE_CHARS: usize = 512;
/// First backoff step; doubled per retry and capped at [`MAX_BACKOFF_MS`].
const BASE_BACKOFF_MS: u64 = 200;
const MAX_BACKOFF_MS: u64 = 8_000;
/// Jitter added to every backoff step (never to a server `Retry-After`).
const MAX_JITTER_MS: u64 = 99;

type Jitter = Arc<dyn Fn() -> u64 + Send + Sync>;

/// Whether a request may be retried after a transient failure.
///
/// Callers must mark a request [`RetrySafety::Idempotent`] only when repeating
/// it cannot duplicate a mutation (by-id upsert, search, get/query).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetrySafety {
    /// Safe to repeat; transient failures are retried within the limit.
    Idempotent,
    /// No transport-level retry. A 429 is still retried: the server rejected
    /// the request without processing it.
    NonIdempotent,
}

impl RetrySafety {
    fn permits(self, error: &VectorTransportError) -> bool {
        match self {
            Self::Idempotent => error.is_retryable(),
            Self::NonIdempotent => matches!(error, VectorTransportError::RateLimited { .. }),
        }
    }
}

/// One JSON POST against the vector service.
#[derive(Clone, Debug, PartialEq)]
pub struct PostRequest {
    /// Slash-separated path below the configured base URL. Empty segments are
    /// dropped, so `"milvus//entities/search"` joins without a double slash.
    pub path: String,
    pub body: Value,
    pub retry: RetrySafety,
    /// Non-2xx statuses treated as success (e.g. `404` for a lookup that maps
    /// a missing object to `Ok(Value::Null)`). The body is still validated.
    pub accept: Vec<u16>,
    /// Require a JSON body on an accepted status. When false, an empty or
    /// non-JSON accepted body yields `Ok(Value::Null)`.
    pub require_body: bool,
}

impl PostRequest {
    /// A request that may be retried after a transient failure.
    pub fn idempotent(path: impl Into<String>, body: Value) -> Self {
        Self {
            path: path.into(),
            body,
            retry: RetrySafety::Idempotent,
            accept: Vec::new(),
            require_body: true,
        }
    }

    /// A request that must not be retried by the transport.
    pub fn non_idempotent(path: impl Into<String>, body: Value) -> Self {
        Self {
            retry: RetrySafety::NonIdempotent,
            ..Self::idempotent(path, body)
        }
    }

    /// Treat an additional status as an accepted outcome.
    pub fn accepting(mut self, status: u16) -> Self {
        self.accept.push(status);
        self
    }

    /// An accepted status does not have to carry a JSON body.
    pub fn without_body(mut self) -> Self {
        self.require_body = false;
        self
    }
}

/// Structured transport failure. Distinct variants let callers branch without
/// matching error strings; the secret is never part of any variant.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum VectorTransportError {
    /// Misconfiguration (missing key variable, unusable base URL, invalid
    /// header value). Never contains the credential value.
    #[error("vector transport configuration error: {reason}")]
    Config { reason: String },
    /// Connection/DNS/TLS/request failure before an HTTP status was received.
    #[error("vector transport failure ({kind})")]
    Transport { kind: String },
    /// The configured total or connect timeout expired.
    #[error("vector transport timed out")]
    Timeout,
    /// The caller's cancellation token fired, before or during the request.
    #[error("vector transport cancelled")]
    Cancelled,
    /// HTTP 401.
    #[error("vector service rejected the credential (HTTP 401)")]
    Unauthorized,
    /// HTTP 403.
    #[error("vector service denied access (HTTP 403)")]
    Forbidden,
    /// HTTP 404 (unless the request accepted it).
    #[error("vector resource not found (HTTP 404)")]
    NotFound,
    /// HTTP 429.
    #[error("vector service rate limited the request (HTTP 429)")]
    RateLimited {
        retry_after: Option<Duration>,
        message: String,
    },
    /// HTTP 5xx.
    #[error("vector service failed (HTTP {status})")]
    Server {
        status: u16,
        retry_after: Option<Duration>,
        message: String,
    },
    /// A 3xx response. Redirects are disabled, so this is always an error.
    #[error("vector service redirected the request (HTTP {status}); redirects are disabled")]
    UnexpectedRedirect { status: u16 },
    /// Any other non-accepted 4xx.
    #[error("vector service rejected the request (HTTP {status}): {message}")]
    Client { status: u16, message: String },
    /// The operation is not available on this transport/backend.
    #[error("vector operation is not supported: {operation}")]
    Unsupported { operation: String },
    /// An accepted response was not the expected JSON.
    #[error("invalid vector service response: {reason}")]
    InvalidResponse { reason: String },
}

impl VectorTransportError {
    /// True for failures worth retrying on an idempotent request.
    pub fn is_retryable(&self) -> bool {
        matches!(
            self,
            Self::Transport { .. } | Self::Timeout | Self::RateLimited { .. } | Self::Server { .. }
        )
    }
}

/// Async JSON transport used by the remote vector backend.
#[async_trait]
pub trait VectorTransport: Send + Sync {
    /// Send `request` and return its accepted JSON body.
    ///
    /// Cancelling `cancel` aborts the request and any backoff sleep. The
    /// returned future must never be polled from a blocking runtime context;
    /// C05 owns the runtime, like [`crate::embed::openai`] does.
    async fn post_json(
        &self,
        request: PostRequest,
        cancel: &CancellationToken,
    ) -> Result<Value, VectorTransportError>;
}

/// Injectable clock so retry/backoff tests never sleep for real.
#[async_trait]
pub trait Sleeper: Send + Sync {
    /// Wait `delay`, or return `Err(())` once `cancel` fires.
    async fn sleep(&self, delay: Duration, cancel: &CancellationToken) -> Result<(), ()>;
}

/// Real clock used by [`LiteLlmTransport`].
#[derive(Debug, Default, Clone, Copy)]
pub struct TokioSleeper;

#[async_trait]
impl Sleeper for TokioSleeper {
    async fn sleep(&self, delay: Duration, cancel: &CancellationToken) -> Result<(), ()> {
        if delay.is_zero() {
            return if cancel.is_cancelled() {
                Err(())
            } else {
                Ok(())
            };
        }
        match tokio::time::timeout(delay, cancel.cancelled()).await {
            Ok(()) => Err(()),
            Err(_) => Ok(()),
        }
    }
}

/// Joins `path` onto `base` without double slashes, percent-encoding each
/// segment. Credentials, query and fragment are rejected.
pub fn build_url(base: &reqwest::Url, path: &str) -> Result<reqwest::Url, VectorTransportError> {
    let segments: Vec<&str> = path
        .split('/')
        .filter(|segment| !segment.is_empty())
        .collect();
    build_url_from_segments(base, &segments)
}

/// Segment-level variant of [`build_url`]; a segment containing `/` is encoded
/// as `%2F` instead of introducing a new path level.
pub fn build_url_from_segments(
    base: &reqwest::Url,
    segments: &[&str],
) -> Result<reqwest::Url, VectorTransportError> {
    if !matches!(base.scheme(), "http" | "https") {
        return Err(config_error("vector base URL must use HTTP or HTTPS"));
    }
    if !base.username().is_empty() || base.password().is_some() {
        return Err(config_error("vector base URL must not contain credentials"));
    }
    if base.query().is_some() || base.fragment().is_some() {
        return Err(config_error(
            "vector base URL must not contain a query or fragment",
        ));
    }
    let mut url = base.clone();
    url.set_query(None);
    url.set_fragment(None);
    let mut joined = url
        .path_segments_mut()
        .map_err(|_| config_error("vector base URL cannot carry path segments"))?;
    joined.pop_if_empty();
    for segment in segments {
        joined.push(segment);
    }
    drop(joined);
    Ok(url)
}

fn config_error(reason: &str) -> VectorTransportError {
    VectorTransportError::Config {
        reason: reason.to_owned(),
    }
}

/// Real reqwest-backed transport. One instance (and therefore one
/// `reqwest::Client`) should be reused per process/configuration.
pub struct LiteLlmTransport {
    client: reqwest::Client,
    base: reqwest::Url,
    api_key_env: String,
    retry_limit: u32,
    timeout: Duration,
    sleeper: Arc<dyn Sleeper>,
    jitter: Jitter,
}

impl fmt::Debug for LiteLlmTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Never include the key value: it is not stored in the first place.
        f.debug_struct("LiteLlmTransport")
            .field("base", &self.base.as_str())
            .field("api_key_env", &self.api_key_env)
            .field("retry_limit", &self.retry_limit)
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

impl LiteLlmTransport {
    /// Build the transport from the validated backend configuration.
    pub fn from_config(config: &VectorBackendConfig) -> Result<Self, VectorTransportError> {
        let base = config
            .vector_base_url
            .as_deref()
            .ok_or_else(|| config_error("vector base URL is not configured"))?;
        let base = reqwest::Url::parse(base)
            .map_err(|_| config_error("vector base URL is not a valid URL"))?;
        let api_key_env = config
            .vector_api_key_env
            .clone()
            .ok_or_else(|| config_error("no vector API-key environment variable is configured"))?;
        let timeout = Duration::from_secs(config.vector_timeout_secs);
        let connect_timeout = Duration::from_secs(config.vector_connect_timeout_secs);
        let client = reqwest::Client::builder()
            // No redirect is ever followed, so Authorization cannot leak to a
            // different host.
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(connect_timeout)
            .timeout(timeout)
            .build()
            .map_err(|_| config_error("cannot initialize the vector HTTP client"))?;
        Ok(Self::assemble(
            client,
            base,
            api_key_env,
            config.vector_retry_limit,
            timeout,
            Arc::new(TokioSleeper),
            Arc::new(|| rand::random::<u64>() % (MAX_JITTER_MS + 1)),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble(
        client: reqwest::Client,
        base: reqwest::Url,
        api_key_env: String,
        retry_limit: u32,
        timeout: Duration,
        sleeper: Arc<dyn Sleeper>,
        jitter: Jitter,
    ) -> Self {
        Self {
            client,
            base,
            api_key_env,
            retry_limit,
            timeout,
            sleeper,
            jitter,
        }
    }

    /// Read the key from the environment at call time. The returned pair is
    /// short-lived; the secret is only used to redact an echoed error body.
    fn resolve_auth(&self) -> Result<(reqwest::header::HeaderValue, String), VectorTransportError> {
        let value = std::env::var(&self.api_key_env).map_err(|_| {
            config_error(&format!(
                "environment variable {} is not set",
                self.api_key_env
            ))
        })?;
        if value.trim().is_empty() {
            return Err(config_error(&format!(
                "environment variable {} is empty",
                self.api_key_env
            )));
        }
        let header =
            reqwest::header::HeaderValue::from_str(&format!("Bearer {value}")).map_err(|_| {
                config_error(&format!(
                    "API key from {} contains characters that cannot be sent in a header",
                    self.api_key_env
                ))
            })?;
        Ok((header, value))
    }

    async fn send_once(
        &self,
        url: &reqwest::Url,
        auth: &reqwest::header::HeaderValue,
        request: &PostRequest,
        secret: &str,
        cancel: &CancellationToken,
    ) -> Result<Value, VectorTransportError> {
        let work = async {
            let response = self
                .client
                .post(url.clone())
                .header(AUTHORIZATION, auth.clone())
                .header(ACCEPT, "application/json")
                .timeout(self.timeout)
                .json(&request.body)
                .send()
                .await
                .map_err(|error| map_reqwest_error(&error))?;
            interpret(response, request, secret).await
        };
        // Race the request against cancellation without tokio's `select!`
        // macro, so the transport builds on tokio's core features alone.
        match race_cancellation(work, cancel).await {
            Some(result) => result,
            None => Err(VectorTransportError::Cancelled),
        }
    }
}

#[async_trait]
impl VectorTransport for LiteLlmTransport {
    async fn post_json(
        &self,
        request: PostRequest,
        cancel: &CancellationToken,
    ) -> Result<Value, VectorTransportError> {
        if cancel.is_cancelled() {
            return Err(VectorTransportError::Cancelled);
        }
        let (auth, secret) = self.resolve_auth()?;
        let url = build_url(&self.base, &request.path)?;
        let mut attempt = 0;
        loop {
            match self.send_once(&url, &auth, &request, &secret, cancel).await {
                Ok(value) => return Ok(value),
                Err(error) => {
                    if !request.retry.permits(&error) || attempt >= self.retry_limit {
                        return Err(error);
                    }
                    let delay = match &error {
                        VectorTransportError::RateLimited {
                            retry_after: Some(delay),
                            ..
                        }
                        | VectorTransportError::Server {
                            retry_after: Some(delay),
                            ..
                        } => *delay,
                        _ => backoff_delay(attempt, (self.jitter)()),
                    };
                    self.sleeper
                        .sleep(delay, cancel)
                        .await
                        .map_err(|()| VectorTransportError::Cancelled)?;
                    attempt += 1;
                }
            }
        }
    }
}

/// In-memory transport for tests of higher layers. Script responses with
/// [`MockTransport::push_error`] / [`MockTransport::push_ok`]; requests are
/// recorded for assertions.
#[derive(Debug, Default)]
pub struct MockTransport {
    responses: Mutex<VecDeque<Result<Value, VectorTransportError>>>,
    requests: Mutex<Vec<PostRequest>>,
}

impl MockTransport {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_ok(&self, value: Value) {
        self.responses.lock().unwrap().push_back(Ok(value));
    }

    pub fn push_error(&self, error: VectorTransportError) {
        self.responses.lock().unwrap().push_back(Err(error));
    }

    /// Requests seen so far, in call order.
    pub fn requests(&self) -> Vec<PostRequest> {
        self.requests.lock().unwrap().clone()
    }

    /// Remove and return the recorded requests.
    pub fn take_requests(&self) -> Vec<PostRequest> {
        std::mem::take(&mut *self.requests.lock().unwrap())
    }
}

#[async_trait]
impl VectorTransport for MockTransport {
    async fn post_json(
        &self,
        request: PostRequest,
        cancel: &CancellationToken,
    ) -> Result<Value, VectorTransportError> {
        if cancel.is_cancelled() {
            return Err(VectorTransportError::Cancelled);
        }
        self.requests.lock().unwrap().push(request);
        self.responses
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| {
                Err(VectorTransportError::Unsupported {
                    operation: "mock transport has no scripted response".to_owned(),
                })
            })
    }
}

async fn interpret(
    mut response: reqwest::Response,
    request: &PostRequest,
    secret: &str,
) -> Result<Value, VectorTransportError> {
    let status = response.status().as_u16();
    let accepted = (200..300).contains(&status) || request.accept.contains(&status);
    if accepted {
        if !request.require_body {
            let bytes = read_bounded(&mut response, MAX_ERROR_BODY_BYTES).await;
            if bytes.iter().all(u8::is_ascii_whitespace) {
                return Ok(Value::Null);
            }
            return Ok(serde_json::from_slice(&bytes).unwrap_or(Value::Null));
        }
        return response
            .json::<Value>()
            .await
            .map_err(|_| VectorTransportError::InvalidResponse {
                reason: "accepted response has no valid JSON body".to_owned(),
            });
    }

    let retry_after = response
        .headers()
        .get(RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .and_then(parse_retry_after);
    let bytes = read_bounded(&mut response, MAX_ERROR_BODY_BYTES).await;
    let message = redact(&error_message(&bytes), secret);
    Err(match status {
        401 => VectorTransportError::Unauthorized,
        403 => VectorTransportError::Forbidden,
        404 => VectorTransportError::NotFound,
        429 => VectorTransportError::RateLimited {
            retry_after,
            message,
        },
        300..=399 => VectorTransportError::UnexpectedRedirect { status },
        500..=599 => VectorTransportError::Server {
            status,
            retry_after,
            message,
        },
        _ => VectorTransportError::Client { status, message },
    })
}

fn map_reqwest_error(error: &reqwest::Error) -> VectorTransportError {
    if error.is_timeout() {
        VectorTransportError::Timeout
    } else if error.is_connect() {
        VectorTransportError::Transport {
            kind: "connect".to_owned(),
        }
    } else if error.is_body() {
        VectorTransportError::Transport {
            kind: "body".to_owned(),
        }
    } else if error.is_decode() {
        VectorTransportError::InvalidResponse {
            reason: "response decoding failed".to_owned(),
        }
    } else if error.is_request() {
        VectorTransportError::Transport {
            kind: "request".to_owned(),
        }
    } else {
        VectorTransportError::Transport {
            kind: "other".to_owned(),
        }
    }
}

/// Read at most `limit` body bytes, then drop the rest of the response.
async fn read_bounded(response: &mut reqwest::Response, limit: usize) -> Vec<u8> {
    let mut bytes = Vec::new();
    while bytes.len() < limit {
        match response.chunk().await {
            Ok(Some(chunk)) => {
                let take = (limit - bytes.len()).min(chunk.len());
                bytes.extend_from_slice(&chunk[..take]);
                if take < chunk.len() {
                    break;
                }
            }
            _ => break,
        }
    }
    bytes
}

fn error_message(bytes: &[u8]) -> String {
    if let Ok(value) = serde_json::from_slice::<Value>(bytes) {
        for key in ["message", "detail", "error"] {
            match value.get(key) {
                Some(Value::String(text)) => return bound_message(text),
                Some(other) if !other.is_null() => return bound_message(&other.to_string()),
                _ => {}
            }
        }
    }
    bound_message(&String::from_utf8_lossy(bytes))
}

fn bound_message(text: &str) -> String {
    text.trim()
        .chars()
        .take(MAX_ERROR_MESSAGE_CHARS)
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect()
}

/// Replace every occurrence of the live credential before it can reach a
/// log line or an error message. The reference is only used here.
fn redact(text: &str, secret: &str) -> String {
    if secret.is_empty() {
        text.to_owned()
    } else {
        text.replace(secret, "[redacted]")
    }
}

fn parse_retry_after(value: &str) -> Option<Duration> {
    value
        .trim()
        .parse::<u64>()
        .ok()
        .map(Duration::from_secs)
        .or_else(|| {
            httpdate::parse_http_date(value.trim())
                .ok()
                .map(|time| time.duration_since(SystemTime::now()).unwrap_or_default())
        })
}

/// Exponential backoff with jitter: `200ms * 2^attempt` (capped at 8s) plus
/// `jitter_ms` (0-99ms). With `jitter_ms == 0` it is deterministic.
fn backoff_delay(attempt: u32, jitter_ms: u64) -> Duration {
    let exponent = attempt.min(6);
    let step = BASE_BACKOFF_MS
        .saturating_mul(1 << exponent)
        .min(MAX_BACKOFF_MS);
    Duration::from_millis(step + jitter_ms.min(MAX_JITTER_MS))
}

/// Poll `future` until it completes or `cancel` fires. Returns `None` on
/// cancellation. The cancel future is polled first so a token that fires while
/// the request is pending wakes the task.
async fn race_cancellation<F: Future>(future: F, cancel: &CancellationToken) -> Option<F::Output> {
    let mut future = pin!(future);
    let mut cancelled = pin!(cancel.cancelled());
    std::future::poll_fn(move |cx| {
        if cancelled.as_mut().poll(cx).is_ready() {
            return Poll::Ready(None);
        }
        future.as_mut().poll(cx).map(Some)
    })
    .await
}

#[cfg(test)]
#[path = "transport_tests.rs"]
mod tests;
