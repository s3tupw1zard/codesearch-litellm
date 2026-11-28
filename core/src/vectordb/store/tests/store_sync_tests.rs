//! Store-level remote sync tests.
//!
//! Every request is shaped by the store and recorded by `MockTransport`; no
//! test opens a socket or needs a live Milvus.

use super::*;
use crate::vectordb::transport::{MockTransport, VectorTransportError};
use serde_json::{json, Value};

const COLLECTION: &str = "codesearch_chunks";
const UPSERT: &str = "milvus/v2/vectordb/entities/upsert";
const GET: &str = "milvus/v2/vectordb/entities/get";
const QUERY: &str = "milvus/v2/vectordb/entities/query";

fn config() -> VectorBackendConfig {
    VectorBackendConfig {
        vector_backend: "litellm".into(),
        vector_base_url: Some("https://litellm.example.com".into()),
        vector_api_key_env: Some("CODESEARCH_TEST_LITELLM_KEY".into()),
        vector_store: Some(COLLECTION.into()),
        vector_provider: Some("milvus".into()),
        vector_namespace: "project-a".into(),
        ..VectorBackendConfig::default()
    }
}

fn open(db_path: &Path, mock: &Arc<MockTransport>) -> VectorStore {
    VectorStore::new_with_config_and_transport(db_path, 4, &config(), Some(mock.clone()))
        .expect("remote store opens without I/O")
}

fn ok() -> Value {
    json!({"code": 0, "data": {}})
}

fn metadata_field(db_path: &Path, key: &str) -> String {
    read_metadata(db_path)[key]
        .as_str()
        .unwrap_or_else(|| panic!("metadata key {key} must exist"))
        .to_owned()
}

fn model_fp(db_path: &Path) -> String {
    metadata_field(db_path, "vector_embedding_fingerprint")
}

fn uid(store: &VectorStore, db_path: &Path, id: u32) -> String {
    format!(
        "{}:{}:{}:{}",
        store.backend_namespace(),
        store.index_generation(),
        model_fp(db_path),
        id
    )
}

fn stored_row(store: &VectorStore, db_path: &Path, id: u32, deleted: bool) -> Value {
    json!({
        "chunk_uid": uid(store, db_path, id),
        "chunk_id": id,
        "namespace": store.backend_namespace(),
        "generation": store.index_generation(),
        "model_fp": model_fp(db_path),
        "deleted": deleted,
        crate::vectordb::remote::ANN_FIELD: [0.5, 0.5, 0.5, 0.5],
    })
}

fn rows_of(request: &crate::vectordb::transport::PostRequest) -> &Vec<Value> {
    request.body["data"].as_array().expect("data array")
}

#[test]
fn the_first_index_uploads_one_complete_row_per_chunk() {
    let temp_dir = tempdir().unwrap();
    let db_path = temp_dir.path().join("sync-first.db");
    let mock = Arc::new(MockTransport::new());
    mock.push_ok(ok());

    let mut store = open(&db_path, &mock);
    let chunks = vec![
        drift_chunk("src/a.rs", "fn a() { secret_body() }", 0),
        drift_chunk("src/b.rs", "fn b() { secret_body() }", 1),
    ];
    store.insert_chunks_with_ids(chunks).unwrap();
    store.build_index().unwrap();
    assert!(
        mock.requests().is_empty(),
        "staging under the write guard must not perform I/O"
    );
    store.flush_backend().unwrap();

    let requests = mock.requests();
    assert_eq!(requests.len(), 1);
    let request = &requests[0];
    assert_eq!(request.path, UPSERT);
    assert_eq!(request.body["collectionName"], COLLECTION);
    let rows = rows_of(request);
    assert_eq!(rows.len(), 2);

    let body = serde_json::to_string(&request.body).unwrap();
    assert!(
        !body.contains("secret_body"),
        "chunk text must never leave the machine: {body}"
    );
    assert!(
        !body.contains("\"content\""),
        "no content field in the schema"
    );

    let metadata = store.get_chunk(0).unwrap().expect("local chunk 0");
    let row = &rows[0];
    assert_eq!(row["chunk_uid"], uid(&store, &db_path, 0));
    assert_eq!(row["chunk_id"], 0);
    assert_eq!(
        row["project_id"],
        store.backend_namespace().rsplit('@').next().unwrap()
    );
    assert_eq!(row["namespace"], store.backend_namespace());
    assert_eq!(row["generation"], store.index_generation());
    assert_eq!(row["model_fp"], model_fp(&db_path));
    assert_eq!(row["file_path"], "src/a.rs");
    assert_eq!(row["start_line"], metadata.start_line);
    assert_eq!(row["end_line"], metadata.end_line);
    assert_eq!(row["chunk_type"], metadata.kind);
    assert_eq!(row["language"], "rust");
    assert_eq!(row["symbol"], metadata.signature.unwrap_or_default());
    assert_eq!(row["content_hash"], metadata.hash);
    assert_eq!(row["deleted"], false);
    assert!(
        row["updated_at"].as_i64().unwrap() > 0,
        "the row carries an epoch-seconds timestamp"
    );
    assert_eq!(
        row[crate::vectordb::remote::ANN_FIELD]
            .as_array()
            .unwrap()
            .len(),
        4
    );

    assert_eq!(store.pending_backend_changes(), 0);
}

#[test]
fn a_noop_flush_sends_nothing() {
    let temp_dir = tempdir().unwrap();
    let db_path = temp_dir.path().join("sync-noop.db");
    let mock = Arc::new(MockTransport::new());
    mock.push_ok(ok());

    let mut store = open(&db_path, &mock);
    store
        .insert_chunks_with_ids(vec![drift_chunk("src/a.rs", "fn a() {}", 0)])
        .unwrap();
    store.build_index().unwrap();
    store.flush_backend().unwrap();
    assert_eq!(mock.requests().len(), 1);

    // An up-to-date index produces no remote work at all.
    store.flush_backend().unwrap();
    store.flush_backend().unwrap();
    assert_eq!(mock.requests().len(), 1);
    assert_eq!(store.pending_backend_changes(), 0);
}

#[test]
fn a_modified_chunk_tombstones_the_old_id_and_upserts_the_new_one() {
    let temp_dir = tempdir().unwrap();
    let db_path = temp_dir.path().join("sync-modified.db");
    let mock = Arc::new(MockTransport::new());
    mock.push_ok(ok());

    let mut store = open(&db_path, &mock);
    store
        .insert_chunks_with_ids(vec![drift_chunk("src/a.rs", "fn a() { v1 }", 0)])
        .unwrap();
    store.build_index().unwrap();
    store.flush_backend().unwrap();

    mock.push_ok(json!({"code": 0, "data": [stored_row(&store, &db_path, 0, false)]}));
    mock.push_ok(ok());
    mock.push_ok(ok());

    store.delete_chunks(&[0]).unwrap();
    store
        .insert_chunks_with_ids(vec![drift_chunk("src/a.rs", "fn a() { v2 }", 1)])
        .unwrap();
    store.flush_backend().unwrap();

    let requests = mock.requests();
    assert_eq!(requests.len(), 4, "seed + get + tombstone + new upsert");
    assert_eq!(requests[1].path, GET);
    assert_eq!(requests[2].path, UPSERT);
    assert_eq!(requests[2].body["data"][0]["deleted"], true);
    assert_eq!(requests[3].path, UPSERT);
    assert_eq!(requests[3].body["data"][0]["chunk_id"], 1);
    assert_eq!(
        requests[3].body["data"][0]["chunk_uid"],
        uid(&store, &db_path, 1)
    );
}

#[test]
fn a_deleted_file_only_sends_tombstones() {
    let temp_dir = tempdir().unwrap();
    let db_path = temp_dir.path().join("sync-delete.db");
    let mock = Arc::new(MockTransport::new());
    mock.push_ok(ok());

    let mut store = open(&db_path, &mock);
    store
        .insert_chunks_with_ids(vec![
            drift_chunk("src/a.rs", "fn a() {}", 0),
            drift_chunk("src/a.rs", "fn b() {}", 1),
        ])
        .unwrap();
    store.build_index().unwrap();
    store.flush_backend().unwrap();

    mock.push_ok(json!({
        "code": 0,
        "data": [
            stored_row(&store, &db_path, 0, false),
            stored_row(&store, &db_path, 1, false)
        ]
    }));
    mock.push_ok(ok());
    store.delete_chunks(&[0, 1]).unwrap();
    store.flush_backend().unwrap();

    let requests = mock.requests();
    assert_eq!(requests.len(), 3);
    assert_eq!(requests[1].path, GET);
    assert_eq!(requests[2].path, UPSERT);
    let rows = rows_of(&requests[2]);
    assert_eq!(rows.len(), 2);
    for row in rows {
        assert_eq!(row["deleted"], true);
    }
    for request in requests {
        assert!(
            !request.path.contains("delete"),
            "there is no delete endpoint: {}",
            request.path
        );
    }
    assert_eq!(store.stats().unwrap().total_chunks, 0);
}

#[test]
fn a_rename_tombstones_the_old_uids_and_upserts_the_new_rows() {
    let temp_dir = tempdir().unwrap();
    let db_path = temp_dir.path().join("sync-rename.db");
    let mock = Arc::new(MockTransport::new());
    mock.push_ok(ok());

    let mut store = open(&db_path, &mock);
    store
        .insert_chunks_with_ids(vec![drift_chunk("src/old.rs", "fn a() {}", 0)])
        .unwrap();
    store.build_index().unwrap();
    store.flush_backend().unwrap();

    mock.push_ok(json!({"code": 0, "data": [stored_row(&store, &db_path, 0, false)]}));
    mock.push_ok(ok());
    mock.push_ok(ok());
    store.delete_chunks(&[0]).unwrap();
    store
        .insert_chunks_with_ids(vec![drift_chunk("src/new.rs", "fn a() {}", 1)])
        .unwrap();
    store.flush_backend().unwrap();

    let requests = mock.requests();
    assert_eq!(requests.len(), 4);
    assert_eq!(requests[2].body["data"][0]["deleted"], true);
    assert_eq!(requests[3].body["data"][0]["file_path"], "src/new.rs");
}

#[test]
fn a_crash_after_the_local_commit_replays_from_the_ledger_on_open() {
    let temp_dir = tempdir().unwrap();
    let db_path = temp_dir.path().join("sync-crash.db");
    let first_mock = Arc::new(MockTransport::new());

    {
        let mut store = open(&db_path, &first_mock);
        store
            .insert_chunks_with_ids(vec![drift_chunk("src/a.rs", "fn a() {}", 0)])
            .unwrap();
        store.build_index().unwrap();
        // Crash before the flush: the local commit and the ledger survived,
        // the remote never heard about the row.
        assert!(first_mock.requests().is_empty());
    }

    let replay_mock = Arc::new(MockTransport::new());
    replay_mock.push_ok(ok());
    let store = open(&db_path, &replay_mock);

    let requests = replay_mock.requests();
    assert_eq!(requests.len(), 1, "the reopen replayed the pending upsert");
    assert_eq!(requests[0].path, UPSERT);
    assert_eq!(requests[0].body["data"][0]["chunk_id"], 0);
    assert_eq!(store.pending_backend_changes(), 0);
}

#[test]
fn a_server_failure_keeps_every_mark_and_surfaces_the_outage() {
    let temp_dir = tempdir().unwrap();
    let db_path = temp_dir.path().join("sync-500.db");
    let mock = Arc::new(MockTransport::new());
    mock.push_ok(ok());

    let mut store = open(&db_path, &mock);
    store
        .insert_chunks_with_ids(vec![drift_chunk("src/a.rs", "fn a() {}", 0)])
        .unwrap();
    store.build_index().unwrap();
    store.flush_backend().unwrap();

    mock.push_error(VectorTransportError::Server {
        status: 500,
        retry_after: None,
        message: "boom".into(),
    });
    store
        .insert_chunks_with_ids(vec![drift_chunk("src/b.rs", "fn b() {}", 1)])
        .unwrap();
    let error = store.flush_backend().expect_err("remote outage");
    let rendered = format!("{error:#}");
    assert!(
        rendered.contains(crate::vectordb::ann::ANN_UNAVAILABLE_MSG),
        "{rendered}"
    );
    assert_eq!(store.backend_state(), AnnState::Unavailable);
    assert_eq!(
        store.pending_backend_changes(),
        1,
        "the failed upsert stays staged for the retry"
    );
    assert_eq!(
        store.stats().unwrap().total_chunks,
        2,
        "local state stays committed and complete"
    );

    // The retry sends exactly the unapplied batch, then clears the marks.
    mock.push_ok(ok());
    store.flush_backend().unwrap();
    assert_eq!(store.backend_state(), AnnState::Ready);
    assert_eq!(store.pending_backend_changes(), 0);
}

#[test]
fn auth_failures_are_distinct_from_missing_resources() {
    for (error, expected) in [
        (VectorTransportError::Unauthorized, "HTTP 401"),
        (VectorTransportError::Forbidden, "HTTP 403"),
        (VectorTransportError::NotFound, "HTTP 404"),
    ] {
        let temp_dir = tempdir().unwrap();
        let db_path = temp_dir.path().join("sync-auth.db");
        let mock = Arc::new(MockTransport::new());
        mock.push_error(error.clone());

        let mut store = open(&db_path, &mock);
        store
            .insert_chunks_with_ids(vec![drift_chunk("src/a.rs", "fn a() {}", 0)])
            .unwrap();
        let rendered = format!("{:#}", store.flush_backend().expect_err("auth error"));
        assert!(rendered.contains(expected), "{error:?}: {rendered}");
        assert_eq!(mock.requests().len(), 1, "{error:?} must not be retried");
        assert_eq!(store.pending_backend_changes(), 1);
    }
}

#[test]
fn namespaces_and_generations_never_collide() {
    let temp_dir = tempdir().unwrap();
    let db_a = temp_dir.path().join("worktree-a");
    let db_b = temp_dir.path().join("worktree-b");
    let mock = Arc::new(MockTransport::new());

    let mut store_a = open(&db_a, &mock);
    let mut store_b = open(&db_b, &mock);
    assert_ne!(
        store_a.backend_namespace(),
        store_b.backend_namespace(),
        "two checkouts of one project must not share remote ids"
    );

    store_a
        .insert_chunks_with_ids(vec![drift_chunk("src/a.rs", "fn a() {}", 0)])
        .unwrap();
    let generation = store_a.index_generation();
    let uid_before = uid(&store_a, &db_a, 0);
    store_a.clear().unwrap();
    store_a
        .insert_chunks_with_ids(vec![drift_chunk("src/a.rs", "fn a() {}", 0)])
        .unwrap();
    let uid_after = uid(&store_a, &db_a, 0);
    assert_eq!(store_a.index_generation(), generation + 1);
    assert_ne!(
        uid_before, uid_after,
        "a wiped generation may never be reused"
    );
    assert!(uid_after.contains(&format!(":{}:", generation + 1)));

    let _ = store_b.clear();
}

#[test]
fn a_clear_journals_one_tombstone_pass_for_the_wiped_generation() {
    let temp_dir = tempdir().unwrap();
    let db_path = temp_dir.path().join("sync-clear.db");
    let mock = Arc::new(MockTransport::new());
    mock.push_ok(ok());

    let mut store = open(&db_path, &mock);
    store
        .insert_chunks_with_ids(vec![drift_chunk("src/a.rs", "fn a() {}", 0)])
        .unwrap();
    store.build_index().unwrap();
    store.flush_backend().unwrap();
    let generation = store.index_generation();

    store.clear().unwrap();
    assert_eq!(store.index_generation(), generation + 1);
    assert_eq!(store.stats().unwrap().total_chunks, 0);
    assert_eq!(
        mock.requests().len(),
        1,
        "a clear stages its tombstone pass; it must not call out under the guard"
    );

    // The old generation has no rows left in the scripted remote.
    mock.push_ok(json!({"code": 0, "data": []}));
    store.flush_backend().unwrap();

    let requests = mock.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[1].path, QUERY);
    let filter = requests[1].body["filter"].as_str().unwrap();
    assert!(
        filter.contains(&format!("generation == {generation}")),
        "the wipe must target the generation that was wiped: {filter}"
    );
    assert!(
        !requests
            .iter()
            .any(|request| request.path.contains("delete")),
        "the wipe must tombstone rows; the entities/delete endpoint does not exist"
    );
}

#[test]
fn the_sync_report_counts_both_sides_without_writing() {
    let temp_dir = tempdir().unwrap();
    let db_path = temp_dir.path().join("sync-report.db");
    let mock = Arc::new(MockTransport::new());

    let mut store = open(&db_path, &mock);
    store
        .insert_chunks_with_ids(vec![
            drift_chunk("src/a.rs", "fn a() {}", 0),
            drift_chunk("src/b.rs", "fn b() {}", 1),
        ])
        .unwrap();
    store.build_index().unwrap();

    mock.push_ok(json!({
        "code": 0,
        "data": [{"chunk_uid": uid(&store, &db_path, 0)}]
    }));
    let report = store.sync_report().unwrap();
    assert_eq!(report.backend, "litellm");
    assert_eq!(report.namespace, store.backend_namespace());
    assert_eq!(report.generation, store.index_generation());
    assert_eq!(report.local_chunks, 2);
    assert_eq!(report.ledger_upserts, 2);
    assert_eq!(report.ledger_tombstones, 0);
    assert_eq!(report.ledger_clears, 0);
    assert_eq!(report.remote_rows, Some(1));
    assert_eq!(report.remote_error, None);
    assert_eq!(mock.requests().len(), 1, "read-only: one query, no writes");
    assert_eq!(mock.requests()[0].path, QUERY);

    // An unreachable remote is reported, not raised: the local numbers remain.
    mock.push_error(VectorTransportError::Timeout);
    let report = store.sync_report().unwrap();
    assert_eq!(report.remote_rows, None);
    assert!(
        report.remote_error.unwrap().contains("timed out"),
        "the outage is visible in the report"
    );
    assert_eq!(report.local_chunks, 2);
}

#[test]
fn a_read_only_open_reports_pending_work_as_unavailable() {
    let temp_dir = tempdir().unwrap();
    let db_path = temp_dir.path().join("sync-readonly.db");
    let mock = Arc::new(MockTransport::new());

    {
        let mut store = open(&db_path, &mock);
        store
            .insert_chunks_with_ids(vec![drift_chunk("src/a.rs", "fn a() {}", 0)])
            .unwrap();
        // Drop without flushing: the ledger holds work only a writer can send.
    }

    let reader_mock = Arc::new(MockTransport::new());
    let reader = VectorStore::open_readonly_with_config_and_transport(
        &db_path,
        4,
        &config(),
        Some(reader_mock.clone()),
    )
    .expect("read-only open");
    assert_eq!(reader.backend_state(), AnnState::Unavailable);
    assert!(
        reader_mock.requests().is_empty(),
        "a reader must never flush or probe the network on open"
    );
    let error = reader
        .search(&[1.0, 0.0, 0.0, 0.0], 5)
        .expect_err("stale remote");
    assert!(format!("{error:#}").contains(crate::vectordb::ann::ANN_UNAVAILABLE_MSG));
}

#[test]
fn a_ledger_mark_without_staged_work_is_replayed_before_the_flush() {
    let temp_dir = tempdir().unwrap();
    let db_path = temp_dir.path().join("sync-restage.db");
    let mock = Arc::new(MockTransport::new());
    mock.push_ok(ok());

    let mut store = open(&db_path, &mock);
    store
        .insert_chunks_with_ids(vec![drift_chunk("src/a.rs", "fn a() {}", 0)])
        .unwrap();
    assert_eq!(store.pending_backend_changes(), 1);

    // Simulate a process that committed the ledger mark but died before the
    // backend could stage it: the queue is empty, the mark is durable.
    let factory = store.remote.as_ref().expect("remote factory").clone();
    store.ann = Box::new(factory.build(store.index_generation()).unwrap());
    assert_eq!(store.pending_backend_changes(), 0);

    store.flush_backend().unwrap();

    let requests = mock.requests();
    assert_eq!(requests.len(), 1, "the mark must be replayed, not dropped");
    assert_eq!(requests[0].path, UPSERT);
    assert_eq!(rows_of(&requests[0]).len(), 1);

    store.flush_backend().unwrap();
    assert_eq!(mock.requests().len(), 1, "confirmed work clears the mark");
}

#[test]
fn a_local_store_reports_no_remote_side() {
    let temp_dir = tempdir().unwrap();
    let db_path = temp_dir.path().join("local-report.db");
    let config = VectorBackendConfig::default();

    let mut store = VectorStore::new_with_config(&db_path, 4, &config).unwrap();
    store
        .insert_chunks_with_ids(vec![drift_chunk("src/a.rs", "fn a() {}", 0)])
        .unwrap();

    let report = store.sync_report().unwrap();
    assert_eq!(report.backend, "local");
    assert_eq!(report.namespace, "default");
    assert_eq!(report.local_chunks, 1);
    assert_eq!(report.ledger_upserts, 0);
    assert_eq!(report.remote_rows, None);
    assert_eq!(report.remote_error, None);
}

#[test]
fn an_oversized_wipe_is_best_effort_and_never_blocks_later_flushes() {
    let temp_dir = tempdir().unwrap();
    let db_path = temp_dir.path().join("sync-oversized-clear.db");
    let mock = Arc::new(MockTransport::new());
    mock.push_ok(ok());

    let mut store = open(&db_path, &mock);
    store
        .insert_chunks_with_ids(vec![drift_chunk("src/a.rs", "fn a() {}", 0)])
        .unwrap();
    store.flush_backend().unwrap();
    assert_eq!(mock.requests().len(), 1);

    store.clear().unwrap();

    // The remote answers every page with a full page forever; the bound is
    // lowered so the test does not script the production page count.
    let _bound = crate::vectordb::remote::ClearPageBoundGuard::set(3);
    for page in 0..3 {
        let rows: Vec<Value> = (0..100)
            .map(|index| json!({ "chunk_uid": format!("stale-{page}-{index}") }))
            .collect();
        mock.push_ok(json!({"code": 0, "data": rows}));
    }
    // Each collected batch is fetched before tombstoning; no row belongs to
    // this backend, so nothing is re-upserted.
    for _ in 0..3 {
        mock.push_ok(json!({"code": 0, "data": []}));
    }

    store
        .flush_backend()
        .expect("an oversized wipe must not fail the flush");
    let after_clear = mock.requests().len();
    assert_eq!(after_clear, 7, "3 pages + 3 fetches + the first upsert");
    assert_eq!(mock.requests()[1].path, QUERY);

    // The clear mark is gone: another flush has nothing to resend.
    store.flush_backend().unwrap();
    assert_eq!(mock.requests().len(), after_clear);

    // And the wiped generation no longer blocks new work.
    mock.push_ok(ok());
    store
        .insert_chunks_with_ids(vec![drift_chunk("src/b.rs", "fn b() {}", 1)])
        .unwrap();
    store.flush_backend().unwrap();
    let requests = mock.requests();
    assert_eq!(requests.len(), after_clear + 1);
    assert_eq!(requests.last().unwrap().path, UPSERT);
    assert_eq!(rows_of(requests.last().unwrap()).len(), 1);
    assert_eq!(
        requests.last().unwrap().body["data"][0]["generation"],
        store.index_generation()
    );
}
