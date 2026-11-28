//! Ledger and row-mapping tests.
//!
//! Every test uses its own temporary LMDB environment; none touches a socket.

use super::*;
use crate::lmdb_registry::{create_named_db, BASE_ENV_FLAGS};
use heed::EnvOpenOptions;

fn ledger_env() -> (tempfile::TempDir, heed::Env) {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut opts = EnvOpenOptions::new();
    opts.map_size(8 * 1024 * 1024).max_dbs(4);
    // SAFETY: the tests own the directory and never reopen it concurrently.
    unsafe { opts.flags(BASE_ENV_FLAGS) };
    let env = unsafe { opts.open(dir.path()) }.expect("env");
    (dir, env)
}

fn ledger(env: &heed::Env, writable: bool) -> SyncLedger {
    let db: SyncDatabase = create_named_db(env, SYNC_DB_NAME).expect("sync db");
    SyncLedger::new(db, writable)
}

fn chunk_metadata() -> ChunkMetadata {
    ChunkMetadata {
        content: "fn demo() { /* code text stays local */ }".to_owned(),
        path: "core/src/lib.rs".to_owned(),
        start_line: 11,
        end_line: 14,
        kind: "Function".to_owned(),
        signature: Some("fn demo()".to_owned()),
        docstring: Some("Demo.".to_owned()),
        context: None,
        hash: "a".repeat(64),
        context_prev: None,
        context_next: None,
        searchable_text: "fn demo()".to_owned(),
    }
}

#[test]
fn local_namespace_is_returned_unchanged() {
    let config = VectorBackendConfig {
        vector_namespace: "project-a".to_owned(),
        ..VectorBackendConfig::default()
    };
    assert_eq!(
        effective_namespace(BackendKind::Local, &config, Path::new("/tmp/x")).unwrap(),
        "project-a",
        "local identity must stay byte-identical to what is already on disk"
    );
}

#[test]
fn remote_namespace_suffixes_a_stable_project_key() {
    let config = VectorBackendConfig {
        vector_namespace: "project-a".to_owned(),
        ..VectorBackendConfig::default()
    };
    let first = effective_namespace(BackendKind::Litellm, &config, Path::new("/work/repo"))
        .expect("namespace");
    let again = effective_namespace(BackendKind::Litellm, &config, Path::new("/work/repo"))
        .expect("namespace");
    let worktree = effective_namespace(BackendKind::Litellm, &config, Path::new("/work/wt"))
        .expect("namespace");

    assert_eq!(
        first, again,
        "the same checkout always yields the same namespace"
    );
    assert_ne!(
        first, worktree,
        "a worktree and its main checkout must never share remote ids"
    );
    assert!(first.starts_with("project-a@"), "{first}");
    let key = first.trim_start_matches("project-a@");
    assert_eq!(key.len(), 16);
    assert!(key.chars().all(|c| c.is_ascii_hexdigit()), "{key}");
    assert!(!key.contains('/'), "the key must not leak the path");
}

#[test]
fn remote_namespace_rejects_a_blank_configured_namespace() {
    let config = VectorBackendConfig {
        vector_namespace: "   ".to_owned(),
        ..VectorBackendConfig::default()
    };
    assert!(effective_namespace(BackendKind::Litellm, &config, Path::new("/work/repo")).is_err());
}

#[test]
fn language_is_derived_from_the_relative_path() {
    let cases = [
        ("src/main.rs", "rust"),
        ("app/page.tsx", "typescript"),
        ("ui/App.razor", "razor"),
        ("pkg/handler.go", "go"),
        ("scripts/run.sh", "shell"),
        ("README", ""),
        ("LICENSE.txt", ""),
    ];
    for (path, expected) in cases {
        assert_eq!(language_for(path), expected, "{path}");
    }
}

#[test]
fn remote_metadata_maps_every_field_and_never_copies_content() {
    let meta = chunk_metadata();
    let row = remote_metadata(&meta, "project-key", 1_700_000_123);

    assert_eq!(row.project_id, "project-key");
    assert_eq!(row.file_path, "core/src/lib.rs");
    assert_eq!(row.start_line, 11);
    assert_eq!(row.end_line, 14);
    assert_eq!(row.chunk_type, "Function");
    assert_eq!(row.language, "rust");
    assert_eq!(row.symbol, "fn demo()");
    assert_eq!(row.content_hash, "a".repeat(64));
    assert_eq!(row.updated_at, 1_700_000_123);

    let rendered = format!("{row:?}");
    assert!(
        !rendered.contains("code text stays local"),
        "chunk text must never enter the remote contract"
    );
}

#[test]
fn ledger_round_trips_upserts_tombstones_and_clears() {
    let (_dir, env) = ledger_env();
    let ledger = ledger(&env, true);

    let mut wtxn = env.write_txn().expect("wtxn");
    ledger
        .put_upsert(&mut wtxn, "ns:1:fp:7", 7, vec![0.25, 0.5], "hash-7", 100)
        .expect("upsert");
    ledger
        .put_tombstone(&mut wtxn, "ns:1:fp:8", 8, 101)
        .expect("tombstone");
    ledger
        .put_clear_for(&mut wtxn, "ns", "fp", 2)
        .expect("clear");
    wtxn.commit().expect("commit");

    let rtxn = env.read_txn().expect("rtxn");
    let entries = ledger.entries(&rtxn).expect("entries");
    assert_eq!(entries.len(), 3);
    assert_eq!(ledger.counts(&rtxn).expect("counts"), (1, 1, 1));
    assert!(!ledger.is_empty(&rtxn).expect("empty check"));
    assert!(entries.iter().any(|(key, entry)| {
        *key == "ns:1:fp:7"
            && *entry
                == SyncEntry::Upsert {
                    chunk_id: 7,
                    embedding: vec![0.25, 0.5],
                    content_hash: "hash-7".to_owned(),
                    updated_at: 100,
                }
    }));
}

#[test]
fn an_upsert_is_replaced_by_its_tombstone_under_the_same_key() {
    let (_dir, env) = ledger_env();
    let ledger = ledger(&env, true);
    let key = "ns:1:fp:7";

    let mut wtxn = env.write_txn().expect("wtxn");
    ledger
        .put_upsert(&mut wtxn, key, 7, vec![0.5], "hash", 100)
        .expect("upsert");
    ledger
        .put_tombstone(&mut wtxn, key, 7, 200)
        .expect("tombstone");
    wtxn.commit().expect("commit");

    let rtxn = env.read_txn().expect("rtxn");
    assert_eq!(ledger.counts(&rtxn).expect("counts"), (0, 1, 0));
    let entries = ledger.entries(&rtxn).expect("entries");
    assert_eq!(
        entries[0].1,
        SyncEntry::Tombstone {
            chunk_id: 7,
            updated_at: 200
        }
    );
}

#[test]
fn removing_one_mark_keeps_the_others() {
    let (_dir, env) = ledger_env();
    let ledger = ledger(&env, true);

    let mut wtxn = env.write_txn().expect("wtxn");
    ledger
        .put_upsert(&mut wtxn, "ns:1:fp:1", 1, vec![0.0], "h1", 1)
        .expect("first");
    ledger
        .put_upsert(&mut wtxn, "ns:1:fp:2", 2, vec![0.0], "h2", 2)
        .expect("second");
    ledger.remove_uid(&mut wtxn, "ns:1:fp:1").expect("remove");
    wtxn.commit().expect("commit");

    let rtxn = env.read_txn().expect("rtxn");
    let entries = ledger.entries(&rtxn).expect("entries");
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].0, "ns:1:fp:2");
}

#[test]
fn clear_all_empties_the_ledger() {
    let (_dir, env) = ledger_env();
    let ledger = ledger(&env, true);

    let mut wtxn = env.write_txn().expect("wtxn");
    ledger
        .put_upsert(&mut wtxn, "ns:1:fp:1", 1, vec![0.0], "h1", 1)
        .expect("upsert");
    ledger
        .put_clear_for(&mut wtxn, "ns", "fp", 3)
        .expect("clear");
    ledger.clear_all(&mut wtxn).expect("clear all");
    wtxn.commit().expect("commit");

    let rtxn = env.read_txn().expect("rtxn");
    assert!(ledger.is_empty(&rtxn).expect("empty"));
    assert_eq!(ledger.counts(&rtxn).expect("counts"), (0, 0, 0));
}

#[test]
fn a_read_only_ledger_refuses_writes() {
    let (_dir, env) = ledger_env();
    let ledger = ledger(&env, false);

    let mut wtxn = env.write_txn().expect("wtxn");
    let error = ledger
        .put_upsert(&mut wtxn, "ns:1:fp:1", 1, vec![0.0], "h1", 1)
        .expect_err("read-only ledger");
    assert!(format!("{error:#}").contains("read-only"));
}

#[test]
fn clear_key_is_one_record_per_generation() {
    assert_eq!(clear_key(0), "clear:0");
    assert_eq!(clear_key(9), "clear:9");
}
