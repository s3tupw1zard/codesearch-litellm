use super::*;
use crate::testing::EnvRestore;
use serde_json::json;
use serial_test::serial;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

const KEY: &str = "CODESEARCH_TEST_VECTOR_TRANSPORT_KEY";

fn block_on<F: Future>(future: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime")
        .block_on(future)
}

fn transport(
    base: &str,
    retry_limit: u32,
    timeout: Duration,
    sleeper: Arc<dyn Sleeper>,
) -> LiteLlmTransport {
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(timeout)
        .timeout(timeout)
        .build()
        .unwrap();
    LiteLlmTransport::assemble(
        client,
        reqwest::Url::parse(base).unwrap(),
        KEY.to_owned(),
        retry_limit,
        timeout,
        sleeper,
        Arc::new(|| 0),
    )
}

#[derive(Default)]
struct RecordingSleeper {
    delays: Mutex<Vec<Duration>>,
}

impl RecordingSleeper {
    fn delays(&self) -> Vec<Duration> {
        self.delays.lock().unwrap().clone()
    }
}

#[async_trait]
impl Sleeper for RecordingSleeper {
    async fn sleep(&self, delay: Duration, cancel: &CancellationToken) -> Result<(), ()> {
        if cancel.is_cancelled() {
            return Err(());
        }
        self.delays.lock().unwrap().push(delay);
        Ok(())
    }
}

#[derive(Clone)]
struct RawRequest {
    headers: String,
    body: Vec<u8>,
}

struct MockResponse {
    status: u16,
    headers: Vec<(String, String)>,
    body: String,
    delay: Option<Duration>,
}

fn response(status: u16, body: &str) -> MockResponse {
    MockResponse {
        status,
        headers: Vec::new(),
        body: body.to_owned(),
        delay: None,
    }
}

impl MockResponse {
    fn header(mut self, name: &str, value: &str) -> Self {
        self.headers.push((name.to_owned(), value.to_owned()));
        self
    }

    fn after(mut self, delay: Duration) -> Self {
        self.delay = Some(delay);
        self
    }
}

/// Minimal loopback HTTP/1.1 server: one queued response per request, closes
/// the connection after answering. Records raw request headers and bodies.
struct MockServer {
    base: String,
    hits: Arc<AtomicUsize>,
    requests: Arc<Mutex<Vec<RawRequest>>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl MockServer {
    fn new(responses: Vec<MockResponse>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let hits = Arc::new(AtomicUsize::new(0));
        let requests = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let seen = hits.clone();
        let captured = requests.clone();
        let stopped = stop.clone();
        let thread = std::thread::spawn(move || {
            let mut responses = responses.into_iter();
            while !stopped.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        stream
                            .set_read_timeout(Some(Duration::from_secs(2)))
                            .unwrap();
                        let Some(request) = read_request(&mut stream) else {
                            continue;
                        };
                        seen.fetch_add(1, Ordering::SeqCst);
                        captured.lock().unwrap().push(request);
                        let spec = responses.next().unwrap_or_else(|| response(500, ""));
                        if let Some(delay) = spec.delay {
                            std::thread::sleep(delay);
                        }
                        let mut extra = String::new();
                        for (name, value) in &spec.headers {
                            extra.push_str(&format!("{name}: {value}\r\n"));
                        }
                        let head = format!(
                            "HTTP/1.1 {} Mock\r\nContent-Type: application/json\r\n\
                             Content-Length: {}\r\nConnection: close\r\n{}\r\n",
                            spec.status,
                            spec.body.len(),
                            extra
                        );
                        let _ = stream.write_all(head.as_bytes());
                        let _ = stream.write_all(spec.body.as_bytes());
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });
        Self {
            base,
            hits,
            requests,
            stop,
            thread: Some(thread),
        }
    }

    fn hits(&self) -> usize {
        self.hits.load(Ordering::SeqCst)
    }

    fn request(&self) -> RawRequest {
        self.requests.lock().unwrap()[0].clone()
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn read_request(stream: &mut TcpStream) -> Option<RawRequest> {
    stream.set_nonblocking(false).ok()?;
    let mut data = Vec::new();
    let mut buffer = [0u8; 8192];
    loop {
        let read = stream.read(&mut buffer).ok()?;
        if read == 0 {
            return None;
        }
        data.extend_from_slice(&buffer[..read]);
        if let Some(end) = data.windows(4).position(|window| window == b"\r\n\r\n") {
            let headers = String::from_utf8(data[..end].to_vec()).ok()?;
            let length: usize = headers.lines().find_map(|line| {
                let (key, value) = line.split_once(':')?;
                key.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse().ok())
                    .flatten()
            })?;
            if data.len() >= end + 4 + length {
                return Some(RawRequest {
                    headers,
                    body: data[end + 4..end + 4 + length].to_vec(),
                });
            }
        }
    }
}

fn header<'a>(request: &'a RawRequest, name: &str) -> Option<&'a str> {
    request.headers.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        key.trim().eq_ignore_ascii_case(name).then(|| value.trim())
    })
}

// =========================================================================
// URL joining
// =========================================================================

#[test]
fn url_joining_normalizes_slashes_and_encodes_segments() {
    let base = reqwest::Url::parse("http://example.test/api/").unwrap();
    let url = build_url(&base, "/milvus//entities/search/").unwrap();
    assert_eq!(
        url.as_str(),
        "http://example.test/api/milvus/entities/search"
    );
    assert!(url.username().is_empty());
    assert!(url.password().is_none());

    let encoded = build_url_from_segments(&base, &["a b", "c/d", "e?f"]).unwrap();
    assert_eq!(encoded.path(), "/api/a%20b/c%2Fd/e%3Ff");
}

#[test]
fn url_joining_rejects_credentials_query_fragment_and_non_http() {
    let userinfo = reqwest::Url::parse("http://user:pass@example.test/").unwrap();
    assert!(matches!(
        build_url(&userinfo, "x"),
        Err(VectorTransportError::Config { .. })
    ));

    let query = reqwest::Url::parse("http://example.test/?token=1").unwrap();
    assert!(build_url(&query, "x").is_err());

    let fragment = reqwest::Url::parse("http://example.test/#frag").unwrap();
    assert!(build_url(&fragment, "x").is_err());

    let ftp = reqwest::Url::parse("ftp://example.test/").unwrap();
    assert!(build_url(&ftp, "x").is_err());
}

#[test]
fn backoff_is_exponential_jittered_and_capped() {
    assert_eq!(backoff_delay(0, 0), Duration::from_millis(200));
    assert_eq!(backoff_delay(1, 0), Duration::from_millis(400));
    assert_eq!(backoff_delay(2, 0), Duration::from_millis(800));
    assert_eq!(backoff_delay(0, 99), Duration::from_millis(299));
    assert_eq!(backoff_delay(6, 0), Duration::from_millis(8_000));
    assert_eq!(backoff_delay(30, 0), Duration::from_millis(8_000));
}

#[test]
fn retry_after_parses_seconds_and_rejects_garbage() {
    assert_eq!(parse_retry_after("2"), Some(Duration::from_secs(2)));
    assert_eq!(parse_retry_after(" 0 "), Some(Duration::ZERO));
    assert_eq!(parse_retry_after("soon"), None);
}

// =========================================================================
// Real transport against the loopback mock
// =========================================================================

#[test]
#[serial]
fn sends_bearer_header_and_json_body() {
    let _env = EnvRestore::set(&[(KEY, "s3cr3t-token")]);
    let server = MockServer::new(vec![response(200, r#"{"code":0,"data":[]}"#)]);
    let client = transport(
        &server.base,
        0,
        Duration::from_secs(5),
        Arc::new(RecordingSleeper::default()),
    );
    let value = block_on(client.post_json(
        PostRequest::idempotent("milvus/entities/search", json!({"collectionName": "x"})),
        &CancellationToken::new(),
    ))
    .unwrap();
    assert_eq!(value, json!({"code": 0, "data": []}));
    let request = server.request();
    assert_eq!(
        header(&request, "authorization"),
        Some("Bearer s3cr3t-token")
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&request.body).unwrap(),
        json!({"collectionName": "x"})
    );
}

#[test]
#[serial]
fn classifies_http_failures() {
    let _env = EnvRestore::set(&[(KEY, "k")]);
    let server = MockServer::new(vec![
        response(401, r#"{"message":"no"}"#),
        response(403, r#"{"message":"denied"}"#),
        response(404, r#"{"message":"missing"}"#),
        response(429, r#"{"message":"slow down"}"#).header("Retry-After", "0"),
        response(500, r#"{"message":"boom"}"#),
        response(302, "").header("Location", "http://elsewhere.test/x"),
        response(400, r#"{"message":"bad"}"#),
    ]);
    let client = transport(
        &server.base,
        0,
        Duration::from_secs(5),
        Arc::new(RecordingSleeper::default()),
    );
    let cancel = CancellationToken::new();
    let request = || PostRequest::idempotent("milvus/entities/search", json!({}));

    assert!(matches!(
        block_on(client.post_json(request(), &cancel)),
        Err(VectorTransportError::Unauthorized)
    ));
    assert!(matches!(
        block_on(client.post_json(request(), &cancel)),
        Err(VectorTransportError::Forbidden)
    ));
    assert!(matches!(
        block_on(client.post_json(request(), &cancel)),
        Err(VectorTransportError::NotFound)
    ));
    match block_on(client.post_json(request(), &cancel)) {
        Err(VectorTransportError::RateLimited { retry_after, .. }) => {
            assert_eq!(retry_after, Some(Duration::ZERO));
        }
        other => panic!("expected RateLimited, got {other:?}"),
    }
    assert!(matches!(
        block_on(client.post_json(request(), &cancel)),
        Err(VectorTransportError::Server { status: 500, .. })
    ));
    assert!(matches!(
        block_on(client.post_json(request(), &cancel)),
        Err(VectorTransportError::UnexpectedRedirect { status: 302 })
    ));
    match block_on(client.post_json(request(), &cancel)) {
        Err(VectorTransportError::Client { status, message }) => {
            assert_eq!(status, 400);
            assert_eq!(message, "bad");
        }
        other => panic!("expected Client, got {other:?}"),
    }
}

#[test]
#[serial]
fn retries_transient_failures_with_exponential_backoff() {
    let _env = EnvRestore::set(&[(KEY, "k")]);
    let server = MockServer::new(vec![
        response(503, ""),
        response(503, ""),
        response(200, r#"{"ok":true}"#),
    ]);
    let sleeper = Arc::new(RecordingSleeper::default());
    let client = transport(&server.base, 3, Duration::from_secs(5), sleeper.clone());
    let value = block_on(client.post_json(
        PostRequest::idempotent("milvus/entities/search", json!({})),
        &CancellationToken::new(),
    ))
    .unwrap();
    assert_eq!(value, json!({"ok": true}));
    assert_eq!(server.hits(), 3);
    assert_eq!(
        sleeper.delays(),
        vec![Duration::from_millis(200), Duration::from_millis(400)]
    );
}

#[test]
#[serial]
fn honours_retry_after_for_429() {
    let _env = EnvRestore::set(&[(KEY, "k")]);
    let server = MockServer::new(vec![
        response(429, "").header("Retry-After", "2"),
        response(200, r#"{"ok":true}"#),
    ]);
    let sleeper = Arc::new(RecordingSleeper::default());
    let client = transport(&server.base, 3, Duration::from_secs(5), sleeper.clone());
    block_on(client.post_json(
        PostRequest::idempotent("milvus/entities/search", json!({})),
        &CancellationToken::new(),
    ))
    .unwrap();
    assert_eq!(server.hits(), 2);
    assert_eq!(sleeper.delays(), vec![Duration::from_secs(2)]);
}

#[test]
#[serial]
fn retry_budget_bounds_attempts() {
    let _env = EnvRestore::set(&[(KEY, "k")]);
    let server = MockServer::new(vec![
        response(500, ""),
        response(500, ""),
        response(500, ""),
        response(500, ""),
    ]);
    let client = transport(
        &server.base,
        2,
        Duration::from_secs(5),
        Arc::new(RecordingSleeper::default()),
    );
    assert!(matches!(
        block_on(client.post_json(
            PostRequest::idempotent("milvus/entities/search", json!({})),
            &CancellationToken::new()
        )),
        Err(VectorTransportError::Server { status: 500, .. })
    ));
    assert_eq!(server.hits(), 3);
}

#[test]
#[serial]
fn never_retries_client_errors_except_429() {
    let _env = EnvRestore::set(&[(KEY, "k")]);
    let server = MockServer::new(vec![
        response(403, ""),
        response(500, ""),
        response(200, "{}"),
    ]);
    let client = transport(
        &server.base,
        3,
        Duration::from_secs(5),
        Arc::new(RecordingSleeper::default()),
    );
    let cancel = CancellationToken::new();
    assert!(matches!(
        block_on(client.post_json(
            PostRequest::idempotent("milvus/entities/search", json!({})),
            &cancel
        )),
        Err(VectorTransportError::Forbidden)
    ));
    assert_eq!(server.hits(), 1);

    // Non-idempotent: a 5xx is not retried, a 429 is (the server rejected it
    // without processing).
    assert!(matches!(
        block_on(client.post_json(
            PostRequest::non_idempotent("milvus/entities/upsert", json!({})),
            &cancel
        )),
        Err(VectorTransportError::Server { status: 500, .. })
    ));
    assert_eq!(server.hits(), 2);
}

#[test]
#[serial]
fn non_idempotent_request_retries_only_429() {
    let _env = EnvRestore::set(&[(KEY, "k")]);
    let server = MockServer::new(vec![response(429, ""), response(200, "{}")]);
    let client = transport(
        &server.base,
        3,
        Duration::from_secs(5),
        Arc::new(RecordingSleeper::default()),
    );
    block_on(client.post_json(
        PostRequest::non_idempotent("milvus/entities/upsert", json!({})),
        &CancellationToken::new(),
    ))
    .unwrap();
    assert_eq!(server.hits(), 2);
}

#[test]
#[serial]
fn timeout_is_distinct_from_transport_failure() {
    let _env = EnvRestore::set(&[(KEY, "k")]);
    let server = MockServer::new(vec![response(200, "{}").after(Duration::from_millis(400))]);
    let client = transport(
        &server.base,
        0,
        Duration::from_millis(80),
        Arc::new(RecordingSleeper::default()),
    );
    assert!(matches!(
        block_on(client.post_json(
            PostRequest::idempotent("milvus/entities/search", json!({})),
            &CancellationToken::new()
        )),
        Err(VectorTransportError::Timeout)
    ));
}

#[test]
fn cancellation_before_send_prevents_the_request() {
    let server = MockServer::new(vec![response(200, "{}")]);
    let client = transport(
        &server.base,
        0,
        Duration::from_secs(5),
        Arc::new(RecordingSleeper::default()),
    );
    let cancel = CancellationToken::new();
    cancel.cancel();
    assert!(matches!(
        block_on(client.post_json(
            PostRequest::idempotent("milvus/entities/search", json!({})),
            &cancel
        )),
        Err(VectorTransportError::Cancelled)
    ));
    assert_eq!(server.hits(), 0);
}

#[test]
#[serial]
fn cancellation_during_backoff_stops_retrying() {
    let _env = EnvRestore::set(&[(KEY, "k")]);
    let server = MockServer::new(vec![response(503, "")]);
    let client = transport(
        &server.base,
        3,
        Duration::from_secs(5),
        Arc::new(TokioSleeper),
    );
    let cancel = CancellationToken::new();
    let trigger = cancel.clone();
    let canceller = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(50));
        trigger.cancel();
    });
    let result = block_on(client.post_json(
        PostRequest::idempotent("milvus/entities/search", json!({})),
        &cancel,
    ));
    canceller.join().unwrap();
    assert!(matches!(result, Err(VectorTransportError::Cancelled)));
    assert_eq!(server.hits(), 1);
}

#[test]
#[serial]
fn redirect_is_an_error_and_not_followed_to_another_host() {
    let _env = EnvRestore::set(&[(KEY, "k")]);
    let target = MockServer::new(vec![response(200, "{}")]);
    let redirector = MockServer::new(vec![
        response(302, "").header("Location", &format!("{}/stolen", target.base))
    ]);
    let client = transport(
        &redirector.base,
        3,
        Duration::from_secs(5),
        Arc::new(RecordingSleeper::default()),
    );
    assert!(matches!(
        block_on(client.post_json(
            PostRequest::idempotent("milvus/entities/search", json!({})),
            &CancellationToken::new()
        )),
        Err(VectorTransportError::UnexpectedRedirect { status: 302 })
    ));
    assert_eq!(redirector.hits(), 1);
    assert_eq!(target.hits(), 0);
}

#[test]
#[serial]
fn echoed_secret_is_redacted_from_errors() {
    let _env = EnvRestore::set(&[(KEY, "s3cr3t-token")]);
    let server = MockServer::new(vec![response(400, r#"{"message":"bad key s3cr3t-token"}"#)]);
    let client = transport(
        &server.base,
        0,
        Duration::from_secs(5),
        Arc::new(RecordingSleeper::default()),
    );
    let error = block_on(client.post_json(
        PostRequest::idempotent("milvus/entities/search", json!({})),
        &CancellationToken::new(),
    ))
    .unwrap_err();
    let display = error.to_string();
    let debug = format!("{error:?}");
    assert!(!display.contains("s3cr3t-token"), "{display}");
    assert!(!debug.contains("s3cr3t-token"), "{debug}");
    assert!(display.contains("[redacted]"), "{display}");
}

#[test]
#[serial]
fn error_body_is_size_bounded() {
    let _env = EnvRestore::set(&[(KEY, "k")]);
    let server = MockServer::new(vec![response(400, &"A".repeat(10_000))]);
    let client = transport(
        &server.base,
        0,
        Duration::from_secs(5),
        Arc::new(RecordingSleeper::default()),
    );
    match block_on(client.post_json(
        PostRequest::idempotent("milvus/entities/search", json!({})),
        &CancellationToken::new(),
    )) {
        Err(VectorTransportError::Client { message, .. }) => {
            assert_eq!(message.chars().count(), MAX_ERROR_MESSAGE_CHARS);
        }
        other => panic!("expected Client, got {other:?}"),
    }
}

#[test]
#[serial]
fn missing_or_empty_key_variable_is_a_configuration_error() {
    let server = MockServer::new(vec![]);
    let client = transport(
        &server.base,
        0,
        Duration::from_secs(5),
        Arc::new(RecordingSleeper::default()),
    );
    {
        let _missing = EnvRestore::remove(&[KEY]);
        let error = block_on(client.post_json(
            PostRequest::idempotent("milvus/entities/search", json!({})),
            &CancellationToken::new(),
        ))
        .unwrap_err();
        assert!(matches!(error, VectorTransportError::Config { .. }));
        assert!(error.to_string().contains(KEY));
    }
    {
        let _empty = EnvRestore::set(&[(KEY, "")]);
        let error = block_on(client.post_json(
            PostRequest::idempotent("milvus/entities/search", json!({})),
            &CancellationToken::new(),
        ))
        .unwrap_err();
        assert!(matches!(error, VectorTransportError::Config { .. }));
        assert!(error.to_string().contains("empty"));
    }
    assert_eq!(server.hits(), 0);
}

#[test]
#[serial]
fn malformed_or_missing_success_body_is_invalid_response() {
    let _env = EnvRestore::set(&[(KEY, "k")]);
    let server = MockServer::new(vec![
        response(200, "not json"),
        response(200, ""),
        response(404, ""),
        response(200, "not json"),
    ]);
    let client = transport(
        &server.base,
        0,
        Duration::from_secs(5),
        Arc::new(RecordingSleeper::default()),
    );
    let cancel = CancellationToken::new();
    assert!(matches!(
        block_on(client.post_json(
            PostRequest::idempotent("milvus/entities/search", json!({})),
            &cancel
        )),
        Err(VectorTransportError::InvalidResponse { .. })
    ));
    assert!(matches!(
        block_on(client.post_json(
            PostRequest::idempotent("milvus/entities/search", json!({})),
            &cancel
        )),
        Err(VectorTransportError::InvalidResponse { .. })
    ));
    // An explicitly accepted 404 without a required body is a valid "absent".
    let absent = block_on(
        client.post_json(
            PostRequest::idempotent("milvus/entities/get", json!({}))
                .accepting(404)
                .without_body(),
            &cancel,
        ),
    )
    .unwrap();
    assert_eq!(absent, Value::Null);
    // Accepted status without a required body: non-JSON content is not an error.
    let loose = block_on(client.post_json(
        PostRequest::idempotent("milvus/entities/get", json!({})).without_body(),
        &cancel,
    ))
    .unwrap();
    assert_eq!(loose, Value::Null);
}

// =========================================================================
// In-memory transport
// =========================================================================

#[test]
fn mock_transport_records_requests_and_scripts_responses() {
    let mock = MockTransport::new();
    mock.push_ok(json!({"code": 0}));
    let cancel = CancellationToken::new();
    let value =
        block_on(mock.post_json(PostRequest::idempotent("a/b", json!({"x": 1})), &cancel)).unwrap();
    assert_eq!(value, json!({"code": 0}));
    let requests = mock.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].path, "a/b");
    assert_eq!(requests[0].body, json!({"x": 1}));

    let unscripted = block_on(mock.post_json(PostRequest::idempotent("c", json!({})), &cancel));
    assert!(matches!(
        unscripted,
        Err(VectorTransportError::Unsupported { .. })
    ));
}
