//! Durable synchronisation ledger between the local chunk catalogue and the
//! remote (LiteLLM → Milvus) ANN backend.
//!
//! The local LMDB catalogue stays the source of truth. Every remote-relevant
//! chunk change is journalled in the `sync` database inside the SAME write
//! transaction that commits the catalogue change. The entry therefore exists
//! exactly when the local change exists: a crash between the local commit and
//! the remote request is replayed on the next open, and the entry is removed
//! only after a confirmed remote response.
//!
//! Keys are self-describing:
//! - upsert/tombstone: [`super::remote::chunk_uid`] of the current generation;
//! - clear: `clear:<generation>`, carrying its own namespace, fingerprint and
//!   generation, so a replay can still tombstone the generation that was wiped
//!   instead of losing the pass to a crash.
//!
//! See `.docs/remote-sync-notes.md` for the full crash matrix.

use super::config::{BackendKind, VectorBackendConfig};
use super::remote::RemoteChunkMetadata;
use super::store::ChunkMetadata;
use anyhow::{anyhow, bail, Result};
use heed::types::{SerdeBincode, Str};
use heed::Database;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// LMDB named database holding the pending remote synchronisation work.
pub(crate) const SYNC_DB_NAME: &str = "sync";

/// One unit of pending remote work.
///
/// The embedding is journalled with the upsert because a remote-only vector
/// cannot be re-derived from the local catalogue without re-embedding the
/// chunk — the local arroy database may not hold it (and does not, for a
/// remote backend).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) enum SyncEntry {
    Upsert {
        chunk_id: u32,
        embedding: Vec<f32>,
        content_hash: String,
        updated_at: i64,
    },
    Tombstone {
        chunk_id: u32,
        updated_at: i64,
    },
    /// A generation that was cleared locally and still has to be tombstoned
    /// remotely. Carries its own identity so it survives the generation bump
    /// that follows the local clear.
    Clear {
        namespace: String,
        model_fp: String,
        generation: u64,
    },
}

/// Codec used by the `sync` named database.
pub(crate) type SyncDatabase = Database<'static, Str, SerdeBincode<SyncEntry>>;

/// Handle over the `sync` database for one namespace/generation.
///
/// Cheap to clone (`heed::Database` is `Copy`). `writable` is false for a
/// read-only store open: reads and counting work, staging fails explicitly
/// instead of attempting an LMDB write on a read-only environment.
#[derive(Clone, Copy)]
pub(crate) struct SyncLedger {
    db: SyncDatabase,
    writable: bool,
}

impl std::fmt::Debug for SyncLedger {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SyncLedger")
            .field("writable", &self.writable)
            .finish_non_exhaustive()
    }
}

impl SyncLedger {
    pub(crate) fn new(db: SyncDatabase, writable: bool) -> Self {
        Self { db, writable }
    }

    fn ensure_writable(&self) -> Result<()> {
        if !self.writable {
            bail!("The remote synchronisation ledger is read-only in this open mode");
        }
        Ok(())
    }

    /// Stage an upsert. Replaces any pending tombstone for the same chunk, so
    /// insert-then-delete in one pass ends as a tombstone and delete-then-
    /// reinsert ends as an upsert.
    pub(crate) fn put_upsert(
        &self,
        wtxn: &mut heed::RwTxn,
        uid: &str,
        chunk_id: u32,
        embedding: Vec<f32>,
        content_hash: impl Into<String>,
        updated_at: i64,
    ) -> Result<()> {
        self.ensure_writable()?;
        self.db.put(
            wtxn,
            uid,
            &SyncEntry::Upsert {
                chunk_id,
                embedding,
                content_hash: content_hash.into(),
                updated_at,
            },
        )?;
        Ok(())
    }

    /// Stage a soft delete (remote tombstone). Replaces a pending upsert of the
    /// same chunk: the row must not be created just to be tombstoned.
    pub(crate) fn put_tombstone(
        &self,
        wtxn: &mut heed::RwTxn,
        uid: &str,
        chunk_id: u32,
        updated_at: i64,
    ) -> Result<()> {
        self.ensure_writable()?;
        self.db.put(
            wtxn,
            uid,
            &SyncEntry::Tombstone {
                chunk_id,
                updated_at,
            },
        )?;
        Ok(())
    }

    /// Stage the tombstone pass for a cleared generation. The entry names its
    /// own remote identity so a replay after a crash still tombstones the rows
    /// the cleared generation wrote, even though the local generation has
    /// already moved on.
    pub(crate) fn put_clear_for(
        &self,
        wtxn: &mut heed::RwTxn,
        namespace: &str,
        model_fp: &str,
        generation: u64,
    ) -> Result<()> {
        self.ensure_writable()?;
        self.db.put(
            wtxn,
            &clear_key(generation),
            &SyncEntry::Clear {
                namespace: namespace.to_owned(),
                model_fp: model_fp.to_owned(),
                generation,
            },
        )?;
        Ok(())
    }

    pub(crate) fn remove_uid(&self, wtxn: &mut heed::RwTxn, uid: &str) -> Result<()> {
        self.ensure_writable()?;
        let _ = self.db.delete(wtxn, uid)?;
        Ok(())
    }

    pub(crate) fn delete_key(&self, wtxn: &mut heed::RwTxn, key: &str) -> Result<()> {
        self.ensure_writable()?;
        let _ = self.db.delete(wtxn, key)?;
        Ok(())
    }

    /// Drop every pending entry. Only called in the write transaction that
    /// commits a confirmed remote flush or a full local clear.
    pub(crate) fn clear_all(&self, wtxn: &mut heed::RwTxn) -> Result<()> {
        self.ensure_writable()?;
        let keys: Vec<String> = self
            .db
            .iter(wtxn)?
            .map(|entry| entry.map(|(key, _)| key.to_owned()))
            .collect::<std::result::Result<_, _>>()?;
        for key in keys {
            self.db.delete(wtxn, &key)?;
        }
        Ok(())
    }

    pub(crate) fn entries(&self, rtxn: &heed::RoTxn) -> Result<Vec<(String, SyncEntry)>> {
        self.db
            .iter(rtxn)?
            .map(|entry| {
                let (key, value) = entry?;
                Ok((key.to_owned(), value))
            })
            .collect()
    }

    pub(crate) fn is_empty(&self, rtxn: &heed::RoTxn) -> Result<bool> {
        Ok(self.db.first(rtxn)?.is_none())
    }

    /// `(upserts, tombstones, clears)`.
    pub(crate) fn counts(&self, rtxn: &heed::RoTxn) -> Result<(usize, usize, usize)> {
        let mut upserts = 0;
        let mut tombstones = 0;
        let mut clears = 0;
        for entry in self.db.iter(rtxn)? {
            match entry?.1 {
                SyncEntry::Upsert { .. } => upserts += 1,
                SyncEntry::Tombstone { .. } => tombstones += 1,
                SyncEntry::Clear { .. } => clears += 1,
            }
        }
        Ok((upserts, tombstones, clears))
    }
}

/// Ledger key of a cleared generation.
pub(crate) fn clear_key(generation: u64) -> String {
    format!("clear:{generation}")
}

/// Namespace the remote backend records in every row.
///
/// The local backend keeps the configured namespace byte-for-byte (its stored
/// identity must not change). The remote backend appends a short, stable
/// project key derived from the database path: a worktree and its main checkout
/// are separate indexes and must never collide in remote object ids, and the
/// key does not leak the absolute path.
pub(crate) fn effective_namespace(
    backend: BackendKind,
    config: &VectorBackendConfig,
    db_path: &Path,
) -> Result<String> {
    match backend {
        BackendKind::Local => Ok(config.vector_namespace.clone()),
        BackendKind::Litellm => {
            let namespace = config.vector_namespace.trim();
            if namespace.is_empty() {
                bail!("vector namespace must not be empty");
            }
            Ok(format!("{}@{}", namespace, project_key(db_path)?))
        }
    }
}

/// Stable 16-hex-character key of a database path (SHA-256 prefix).
///
/// Uses the project-normalised path so Windows prefixes, MSYS paths and
/// separator differences map to the same key, and a symlinked duplicate of the
/// same checkout does not fork the index.
pub(crate) fn project_key(db_path: &Path) -> Result<String> {
    let absolute = match crate::cache::safe_canonicalize(db_path) {
        Ok(path) => path,
        Err(_) => {
            if db_path.is_absolute() {
                db_path.to_path_buf()
            } else {
                std::env::current_dir()
                    .map_err(|e| anyhow!("cannot resolve {}: {e}", db_path.display()))?
                    .join(db_path)
            }
        }
    };
    let normalized = crate::cache::normalize_path(&absolute);
    let digest = Sha256::digest(normalized.as_bytes());
    Ok(digest
        .iter()
        .take(8)
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

/// Current wall-clock time in epoch seconds, for the `updated_at` column.
pub(crate) fn now_epoch_seconds() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| i64::try_from(elapsed.as_secs()).unwrap_or(i64::MAX))
        .unwrap_or(0)
}

/// Language recorded for a chunk, derived from its path extension.
///
/// The local catalogue does not store a language; schema v1 asks for one, so
/// the remote row carries the file's language where the extension is known and
/// an empty string otherwise (never a guessed value from chunk content).
pub(crate) fn language_for(path: &str) -> String {
    let extension = Path::new(path)
        .extension()
        .and_then(|value| value.to_str())
        .map(str::to_ascii_lowercase);
    let language = match extension.as_deref() {
        Some("rs") => "rust",
        Some("ts") | Some("tsx") | Some("mts") | Some("cts") => "typescript",
        Some("js") | Some("jsx") | Some("mjs") | Some("cjs") => "javascript",
        Some("py") | Some("pyi") => "python",
        Some("go") => "go",
        Some("java") => "java",
        Some("cs") => "csharp",
        Some("cpp") | Some("cc") | Some("cxx") | Some("hpp") | Some("hh") | Some("h") => "cpp",
        Some("c") => "c",
        Some("rb") => "ruby",
        Some("php") => "php",
        Some("swift") => "swift",
        Some("kt") | Some("kts") => "kotlin",
        Some("scala") => "scala",
        Some("sh") | Some("bash") | Some("zsh") => "shell",
        Some("ps1") => "powershell",
        Some("sql") => "sql",
        Some("proto") => "protobuf",
        Some("md") | Some("markdown") => "markdown",
        Some("razor") | Some("cshtml") => "razor",
        Some("dart") => "dart",
        Some("lua") => "lua",
        Some("r") => "r",
        Some("vue") => "vue",
        _ => "",
    };
    language.to_owned()
}

/// Remote row metadata for one local chunk.
///
/// Only fields the local catalogue actually knows are filled; no chunk content
/// is ever copied into a remote request (schema v1 stores metadata, the code
/// text stays local).
pub(crate) fn remote_metadata(
    meta: &ChunkMetadata,
    project_id: &str,
    updated_at: i64,
) -> RemoteChunkMetadata {
    RemoteChunkMetadata {
        project_id: project_id.to_owned(),
        file_path: meta.path.clone(),
        start_line: i64::try_from(meta.start_line).unwrap_or(i64::MAX),
        end_line: i64::try_from(meta.end_line).unwrap_or(i64::MAX),
        chunk_type: meta.kind.clone(),
        language: language_for(&meta.path),
        symbol: meta.signature.clone().unwrap_or_default(),
        content_hash: meta.hash.clone(),
        updated_at,
    }
}

/// Dry-run synchronisation report (`codesearch index sync`).
///
/// Reports what is local, what is still pending in the ledger and what the
/// remote store currently answers for this namespace/generation. It never
/// writes, never flushes and never creates or deletes a collection.
#[derive(Clone, Debug, Serialize)]
pub struct SyncReport {
    pub backend: String,
    pub namespace: String,
    pub generation: u64,
    pub local_chunks: usize,
    pub ledger_upserts: usize,
    pub ledger_tombstones: usize,
    pub ledger_clears: usize,
    /// Live remote rows for this namespace/generation, when the remote backend
    /// was reachable. `None` with `remote_error` set means the query failed.
    pub remote_rows: Option<usize>,
    pub remote_error: Option<String>,
}

#[cfg(test)]
#[path = "sync_tests.rs"]
mod tests;
