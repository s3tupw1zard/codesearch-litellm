//! MockTransport-only tests for the Milvus-backed [`RemoteAnn`].
//!
//! No test opens a socket: every request is shaped by the backend, recorded by
//! [`MockTransport`] and asserted field by field.

use super::*;
use crate::vectordb::transport::{MockTransport, RetrySafety};
use serde_json::json;
use std::collections::HashMap;

const COLLECTION: &str = "codesearch-chunks";
const NAMESPACE: &str = "project-a";
const MODEL_FP: &str = "fp-1";
const GENERATION: u64 = 7;

fn settings() -> RemoteAnnSettings {
    RemoteAnnSettings {
        collection: COLLECTION.to_owned(),
        namespace: NAMESPACE.to_owned(),
        generation: GENERATION,
        model_fp: MODEL_FP.to_owned(),
        dimensions: 2,
        batch_size: 2,
    }
}

#[derive(Default)]
struct TestMetadata(HashMap<u32, RemoteChunkMetadata>);

impl TestMetadata {
    fn with(mut self, id: u32, path: &str) -> Self {
        self.0.insert(
            id,
            RemoteChunkMetadata {
                project_id: "project-a".to_owned(),
                file_path: path.to_owned(),
                start_line: 10,
                end_line: 20,
                chunk_type: "function".to_owned(),
                language: "rust".to_owned(),
                symbol: "fn demo".to_owned(),
                content_hash: format!("hash-{id}"),
                updated_at: 1_700_000_000,
            },
        );
        self
    }
}

impl ChunkMetadataProvider for TestMetadata {
    fn metadata(&self, id: u32) -> Option<RemoteChunkMetadata> {
        self.0.get(&id).cloned()
    }
}

fn provider() -> Arc<dyn ChunkMetadataProvider> {
    Arc::new(TestMetadata::default().with(3, "src/search/mod.rs"))
}

fn ann(mock: &Arc<MockTransport>) -> RemoteAnn {
    RemoteAnn::new(mock.clone(), settings(), provider()).expect("valid settings")
}

fn ann_with_provider(
    mock: &Arc<MockTransport>,
    provider: Arc<dyn ChunkMetadataProvider>,
) -> RemoteAnn {
    RemoteAnn::new(mock.clone(), settings(), provider).expect("valid settings")
}

fn uid(id: u32) -> String {
    format!("{NAMESPACE}:{GENERATION}:{MODEL_FP}:{id}")
}

fn stored_row(id: u32, generation: u64, deleted: bool) -> Value {
    json!({
        "chunk_uid": format!("{NAMESPACE}:{generation}:{MODEL_FP}:{id}"),
        "chunk_id": id,
        "namespace": NAMESPACE,
        "generation": generation,
        "model_fp": MODEL_FP,
        "deleted": deleted,
        ANN_FIELD: [0.5, 0.5],
    })
}

fn ids_in(request: &PostRequest) -> Vec<u64> {
    request.body["data"]
        .as_array()
        .expect("data array")
        .iter()
        .map(|row| row["chunk_id"].as_u64().expect("chunk_id"))
        .collect()
}

#[test]
fn chunk_uid_is_namespace_generation_fingerprint_and_id() {
    let mock = Arc::new(MockTransport::new());
    let ann = ann(&mock);
    assert_eq!(ann.chunk_uid(42), "project-a:7:fp-1:42");
}

#[test]
fn upsert_row_carries_the_full_schema_and_no_banned_keys() {
    let mock = Arc::new(MockTransport::new());
    mock.push_ok(json!({"code": 0, "data": {}}));
    let ann = ann(&mock);

    ann.add(&[(3, vec![0.1, 0.2])]).expect("stage");
    assert_eq!(ann.state(), AnnState::Building);
    assert_eq!(ann.pending(), 1);
    ann.flush().expect("flush");

    assert_eq!(ann.state(), AnnState::Ready);
    assert_eq!(ann.pending(), 0);
    let requests = mock.requests();
    assert_eq!(requests.len(), 1);
    let request = &requests[0];
    assert_eq!(request.path, "milvus/v2/vectordb/entities/upsert");
    assert_eq!(request.retry, RetrySafety::Idempotent);
    assert!(request.body.get("filters").is_none());
    assert!(request.body.get("dbName").is_none());
    assert!(request.body.get("partitionName").is_none());
    assert!(request.body.get("partitionNames").is_none());
    assert_eq!(request.body["collectionName"], COLLECTION);

    let row = &request.body["data"][0];
    assert_eq!(row["chunk_uid"], uid(3));
    assert_eq!(row["chunk_id"], 3);
    assert_eq!(row["project_id"], "project-a");
    assert_eq!(row["namespace"], NAMESPACE);
    assert_eq!(row["generation"], GENERATION);
    assert_eq!(row["model_fp"], MODEL_FP);
    assert_eq!(row["file_path"], "src/search/mod.rs");
    assert_eq!(row["start_line"], 10);
    assert_eq!(row["end_line"], 20);
    assert_eq!(row["chunk_type"], "function");
    assert_eq!(row["language"], "rust");
    assert_eq!(row["symbol"], "fn demo");
    assert_eq!(row["content_hash"], "hash-3");
    assert_eq!(row["deleted"], false);
    assert_eq!(row["updated_at"], 1_700_000_000);
    assert_eq!(row[ANN_FIELD].as_array().unwrap().len(), 2);
    assert!((row[ANN_FIELD][0].as_f64().unwrap() - 0.1).abs() < 1e-6);
    assert!((row[ANN_FIELD][1].as_f64().unwrap() - 0.2).abs() < 1e-6);
}

#[test]
fn unknown_metadata_still_produces_all_scalars() {
    let mock = Arc::new(MockTransport::new());
    mock.push_ok(json!({"code": 0, "data": {}}));
    let ann = ann_with_provider(&mock, Arc::new(TestMetadata::default()));
    ann.add(&[(9, vec![1.0, 0.0])]).expect("stage");
    ann.flush().expect("flush");

    let row = &mock.requests()[0].body["data"][0];
    for key in [
        "project_id",
        "file_path",
        "chunk_type",
        "language",
        "symbol",
        "content_hash",
    ] {
        assert_eq!(row[key], "", "{key} must be an empty string, not missing");
    }
    assert_eq!(row["start_line"], 0);
    assert_eq!(row["end_line"], 0);
    assert_eq!(row["chunk_uid"], uid(9));
}

#[test]
fn flush_batches_upserts_by_vector_batch_size() {
    let mock = Arc::new(MockTransport::new());
    for _ in 0..3 {
        mock.push_ok(json!({"code": 0, "data": {}}));
    }
    let ann = ann(&mock);
    ann.add(&[
        (0, vec![0.0, 0.0]),
        (1, vec![0.1, 0.0]),
        (2, vec![0.2, 0.0]),
        (3, vec![0.3, 0.0]),
        (4, vec![0.4, 0.0]),
    ])
    .expect("stage");
    ann.flush().expect("flush");

    let requests = mock.requests();
    let sizes: Vec<usize> = requests
        .iter()
        .map(|request| request.body["data"].as_array().unwrap().len())
        .collect();
    assert_eq!(sizes, vec![2, 2, 1]);
    let all: Vec<u64> = requests.iter().flat_map(ids_in).collect();
    assert_eq!(all, vec![0, 1, 2, 3, 4]);
}

#[test]
fn a_failed_batch_keeps_the_unapplied_operations_for_retry() {
    let mock = Arc::new(MockTransport::new());
    mock.push_ok(json!({"code": 0, "data": {}}));
    mock.push_error(VectorTransportError::Server {
        status: 503,
        retry_after: None,
        message: "overloaded".to_owned(),
    });
    let ann = ann(&mock);
    ann.add(&[
        (0, vec![0.0, 0.0]),
        (1, vec![0.1, 0.0]),
        (2, vec![0.2, 0.0]),
    ])
    .expect("stage");

    let error = ann.flush().expect_err("second batch fails");
    assert!(format!("{error:#}").contains(ANN_UNAVAILABLE_MSG));
    assert_eq!(ann.state(), AnnState::Unavailable);
    assert_eq!(ann.pending(), 1);

    mock.push_ok(json!({"code": 0, "data": {}}));
    ann.flush().expect("retry succeeds");
    assert_eq!(ann.state(), AnnState::Ready);
    assert_eq!(ann.pending(), 0);

    let requests = mock.requests();
    assert_eq!(requests.len(), 3);
    assert_eq!(ids_in(&requests[0]), vec![0, 1]);
    assert_eq!(ids_in(&requests[2]), vec![2]);
}

#[test]
fn last_error_summary_survives_until_a_successful_flush() {
    let mock = Arc::new(MockTransport::new());
    mock.push_error(VectorTransportError::Server {
        status: 503,
        retry_after: None,
        message: "overloaded".to_owned(),
    });
    let ann = ann(&mock);
    ann.add(&[(1, vec![0.0, 0.0])]).expect("stage");
    assert!(ann.last_error().is_none(), "nothing failed yet");

    ann.flush().expect_err("outage");
    let summary = ann
        .last_error()
        .expect("a failed flush must leave a caller-facing cause");
    assert!(
        summary.contains(ANN_UNAVAILABLE_MSG) && summary.contains("503"),
        "got: {summary}"
    );

    mock.push_ok(json!({"code": 0, "data": {}}));
    ann.flush().expect("retry succeeds");
    assert!(
        ann.last_error().is_none(),
        "a confirmed flush clears the stale cause"
    );
}

#[test]
fn a_failed_search_marks_the_backend_unavailable_with_the_cause() {
    let mock = Arc::new(MockTransport::new());
    let ann = ann(&mock);
    ann.build().expect("ready");
    mock.push_error(VectorTransportError::Server {
        status: 500,
        retry_after: None,
        message: "backend down".to_owned(),
    });

    ann.search(&[0.0, 0.0], 5).expect_err("outage");
    assert_eq!(ann.state(), AnnState::Unavailable);
    // `explore similar` resolves the source embedding through the same gate.
    let embedding = ann.get_embedding(1).expect_err("outage");
    assert!(
        format!("{embedding:#}").contains(ANN_UNAVAILABLE_MSG),
        "an unavailable backend must not return `None` (reads as 'chunk missing')"
    );
    let summary = ann.last_error().expect("cause");
    assert!(
        summary.contains(ANN_UNAVAILABLE_MSG) && summary.contains("500"),
        "got: {summary}"
    );
}

#[test]
fn a_401_and_a_403_are_not_retried_and_never_return_an_empty_result() {
    for error in [
        VectorTransportError::Unauthorized,
        VectorTransportError::Forbidden,
    ] {
        let mock = Arc::new(MockTransport::new());
        mock.push_error(error.clone());
        let ann = ann(&mock);
        ann.add(&[(1, vec![0.0, 0.0])]).expect("stage");

        assert!(ann.flush().is_err(), "{error:?} must fail the flush");
        assert_eq!(mock.requests().len(), 1, "{error:?} must not be retried");
        assert_eq!(ann.pending(), 1);
        assert_eq!(ann.state(), AnnState::Unavailable);
        let search = ann.search(&[0.0, 0.0], 5).expect_err("outage is an error");
        assert!(format!("{search:#}").contains(ANN_UNAVAILABLE_MSG));
    }
}

#[test]
fn a_temporary_server_failure_stays_retryable() {
    let mock = Arc::new(MockTransport::new());
    mock.push_error(VectorTransportError::Server {
        status: 500,
        retry_after: None,
        message: "boom".to_owned(),
    });
    let ann = ann(&mock);
    ann.add(&[(1, vec![0.0, 0.0])]).expect("stage");
    assert!(ann.flush().is_err());
    assert_eq!(ann.pending(), 1);
    // Idempotent by-id upserts: the real transport may repeat this request, and
    // a caller retry resends exactly the unapplied batch.
    assert_eq!(mock.requests()[0].retry, RetrySafety::Idempotent);

    mock.push_ok(json!({"code": 0, "data": {}}));
    ann.flush().expect("retry");
    assert_eq!(ann.state(), AnnState::Ready);
}

#[test]
fn a_non_zero_milvus_code_is_an_error_not_an_empty_success() {
    let mock = Arc::new(MockTransport::new());
    mock.push_ok(json!({"code": 65535, "message": "collection not loaded"}));
    let ann = ann(&mock);
    ann.add(&[(1, vec![0.0, 0.0])]).expect("stage");
    let error = ann.flush().expect_err("non-zero code");
    assert!(format!("{error:#}").contains("collection not loaded"));
    assert_eq!(ann.state(), AnnState::Unavailable);
}

#[test]
fn not_built_and_unavailable_are_distinct_errors() {
    let mock = Arc::new(MockTransport::new());
    let ann = ann(&mock);
    assert_eq!(ann.state(), AnnState::NotBuilt);
    let error = ann.search(&[0.0, 0.0], 5).expect_err("not built");
    assert_eq!(
        error.to_string(),
        crate::vectordb::INDEX_NOT_BUILT_MSG,
        "first-build waits must keep working"
    );

    mock.push_error(VectorTransportError::Unauthorized);
    ann.add(&[(1, vec![0.0, 0.0])]).expect("stage");
    assert!(ann.flush().is_err());
    let error = ann.search(&[0.0, 0.0], 5).expect_err("outage");
    assert!(format!("{error:#}").contains(ANN_UNAVAILABLE_MSG));
    assert!(!format!("{error:#}").contains(crate::vectordb::INDEX_NOT_BUILT_MSG));
}

#[test]
fn build_with_no_pending_work_marks_the_backend_ready() {
    let mock = Arc::new(MockTransport::new());
    let ann = ann(&mock);
    ann.build().expect("empty build");
    assert_eq!(ann.state(), AnnState::Ready);
    assert!(mock.requests().is_empty());
}

#[test]
fn search_sends_the_central_filter_and_a_bounded_limit() {
    let mock = Arc::new(MockTransport::new());
    let ann = ann(&mock);
    ann.build().expect("ready");
    mock.push_ok(json!({"code": 0, "data": []}));

    ann.search(&[0.25, -0.5], 500).expect("search");
    let request = &mock.requests()[0];
    assert_eq!(request.path, "milvus/v2/vectordb/entities/search");
    let body = &request.body;
    assert_eq!(body["collectionName"], COLLECTION);
    assert_eq!(body["annsField"], ANN_FIELD);
    assert_eq!(body["data"], json!([[0.25, -0.5]]));
    assert_eq!(body["limit"], MAX_SEARCH_LIMIT);
    assert_eq!(body["searchParams"]["metric_type"], "COSINE");
    assert_eq!(
        body["filter"],
        "deleted == false and namespace == \"project-a\" and generation == 7 and model_fp == \"fp-1\""
    );
    assert!(body.get("filters").is_none());
    assert!(body.get("dbName").is_none());
    assert!(body.get("partitionName").is_none());
    assert!(body.get("partitionNames").is_none());
}

#[test]
fn search_maps_cosine_similarity_to_arroy_style_distance() {
    let mock = Arc::new(MockTransport::new());
    let ann = ann(&mock);
    ann.build().expect("ready");
    mock.push_ok(json!({
        "code": 0,
        "data": [
            {"chunk_id": 2, "distance": 0.9},
            {"chunk_id": 1, "distance": 0.2}
        ]
    }));

    let results = ann.search(&[1.0, 0.0], 10).expect("search");
    assert_eq!(results.len(), 2);
    // Milvus similarities 0.9 and 0.2 become arroy-style distances 0.1/0.8,
    // sorted ascending (closest first).
    assert_eq!(results[0].0, 2);
    assert!((results[0].1 - 0.1).abs() < 1e-6);
    assert_eq!(results[1].0, 1);
    assert!((results[1].1 - 0.8).abs() < 1e-6);
    // The store converts distance back to score = 1 - distance = similarity.
    assert!((1.0 - results[0].1 - 0.9).abs() < 1e-6);
}

#[test]
fn search_reads_the_nested_entity_shape_as_well() {
    let mock = Arc::new(MockTransport::new());
    let ann = ann(&mock);
    ann.build().expect("ready");
    mock.push_ok(json!({
        "code": 0,
        "data": {"results": [
            {"id": uid(4), "distance": 0.5, "entity": {"chunk_id": 4}}
        ]}
    }));

    let results = ann.search(&[1.0, 0.0], 10).expect("search");
    assert_eq!(results, vec![(4, 0.5)]);
}

#[test]
fn get_embedding_discards_tombstones_and_foreign_rows_client_side() {
    let mock = Arc::new(MockTransport::new());
    let ann = ann(&mock);
    ann.build().expect("ready");
    mock.push_ok(json!({
        "code": 0,
        "data": [
            stored_row(3, GENERATION, true),
            stored_row(9, GENERATION, false),
            stored_row(3, GENERATION + 1, false)
        ]
    }));

    assert_eq!(ann.get_embedding(3).expect("get"), None);
    let request = &mock.requests()[0];
    assert_eq!(request.path, "milvus/v2/vectordb/entities/get");
    assert_eq!(request.body["id"], json!([uid(3)]));
    // `get` cannot filter server-side, so the read carries no filter and the
    // tombstone is discarded in code (asserted above).
    assert!(request.body.get("filter").is_none());
}

#[test]
fn delete_tombstones_by_resending_the_full_row() {
    let mock = Arc::new(MockTransport::new());
    mock.push_ok(json!({"code": 0, "data": {}}));
    let ann = ann(&mock);
    ann.add(&[(3, vec![0.1, 0.2])]).expect("stage");
    ann.flush().expect("seed");

    mock.push_ok(json!({"code": 0, "data": [stored_row(3, GENERATION, false)]}));
    mock.push_ok(json!({"code": 0, "data": {}}));
    assert_eq!(ann.delete(&[3]).expect("stage delete"), 1);
    ann.flush().expect("tombstone");

    let requests = mock.requests();
    assert_eq!(requests.len(), 3);
    assert_eq!(requests[1].path, "milvus/v2/vectordb/entities/get");
    assert_eq!(requests[2].path, "milvus/v2/vectordb/entities/upsert");
    let row = &requests[2].body["data"][0];
    assert_eq!(row["chunk_uid"], uid(3));
    assert_eq!(row["deleted"], true);
    assert_eq!(row[ANN_FIELD], json!([0.5, 0.5]), "the full row is resent");
    assert!(requests[2].body.get("filters").is_none());
}

#[test]
fn deleting_a_missing_row_sends_no_upsert() {
    let mock = Arc::new(MockTransport::new());
    let ann = ann(&mock);
    ann.build().expect("ready");
    mock.push_ok(json!({"code": 0, "data": []}));

    ann.delete(&[5]).expect("stage");
    ann.flush().expect("nothing to tombstone");
    let requests = mock.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].path, "milvus/v2/vectordb/entities/get");
}

#[test]
fn clear_only_tombstones_its_own_namespace_and_generation() {
    let mock = Arc::new(MockTransport::new());
    let ann = ann(&mock);
    ann.build().expect("ready");

    mock.push_ok(json!({
        "code": 0,
        "data": [{"chunk_uid": uid(1)}, {"chunk_uid": format!("{NAMESPACE}:{}:{MODEL_FP}:2", GENERATION + 1)}]
    }));
    mock.push_ok(json!({
        "code": 0,
        "data": [stored_row(1, GENERATION, false), stored_row(2, GENERATION + 1, false)]
    }));
    mock.push_ok(json!({"code": 0, "data": {}}));

    ann.clear().expect("stage clear");
    assert_eq!(ann.state(), AnnState::Building);
    ann.flush().expect("clear");

    let requests = mock.requests();
    assert_eq!(requests.len(), 3);
    let query = &requests[0];
    assert_eq!(query.path, "milvus/v2/vectordb/entities/query");
    assert_eq!(query.body["filter"], ann.filter());
    assert!(query.body.get("filters").is_none());
    assert_eq!(query.body["outputFields"], json!(["chunk_uid"]));

    let upsert = &requests[2];
    let rows = upsert.body["data"].as_array().unwrap();
    assert_eq!(rows.len(), 1, "the other generation must stay untouched");
    assert_eq!(rows[0]["chunk_uid"], uid(1));
    assert_eq!(rows[0]["deleted"], true);
    assert_eq!(ann.state(), AnnState::NotBuilt);
}

#[test]
fn clear_drops_pending_upserts_of_the_same_generation() {
    let mock = Arc::new(MockTransport::new());
    let ann = ann(&mock);
    ann.add(&[(1, vec![0.0, 0.0])]).expect("stage");
    ann.clear().expect("stage clear");
    assert_eq!(ann.pending(), 1, "the clear replaces the pending upsert");
}

#[test]
fn add_rejects_a_dimension_mismatch_before_staging() {
    let mock = Arc::new(MockTransport::new());
    let ann = ann(&mock);
    let error = ann.add(&[(1, vec![0.0, 0.0, 0.0])]).expect_err("dims");
    assert!(format!("{error:#}").contains("dimension mismatch"));
    assert_eq!(ann.pending(), 0);
    assert_eq!(ann.state(), AnnState::NotBuilt);
}

#[test]
fn settings_validation_rejects_an_empty_alias() {
    let mut bad = settings();
    bad.collection = "  ".to_owned();
    assert!(bad.validate().is_err());
}

#[test]
fn filter_escapes_string_literals() {
    let mock = Arc::new(MockTransport::new());
    let mut settings = settings();
    settings.namespace = "pro\"ject\\a".to_owned();
    let ann = RemoteAnn::new(mock, settings, provider()).expect("settings");
    assert_eq!(
        ann.filter(),
        "deleted == false and namespace == \"pro\\\"ject\\\\a\" and generation == 7 and model_fp == \"fp-1\""
    );
}
