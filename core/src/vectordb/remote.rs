//! Milvus-backed [`AnnBackend`] over the LiteLLM pass-through transport.
//!
//! This module owns Milvus operation semantics only: request shaping, the
//! metadata row (schema v1), the central read filter, batching, the lifecycle
//! state machine and response mapping. All HTTP work goes through
//! [`VectorTransport`]; there is no direct Milvus client and no direct HTTP
//! call here. The synchronous [`AnnBackend`] seam is bridged to the async
//! transport on a dedicated runtime, exactly like `OpenAIEmbedder`.
//!
//! Design decisions (see `.docs/milvus-store-notes.md`):
//!
//! - `collectionName` is always the **registered index alias** from
//!   [`RemoteAnnSettings::collection`]. The real Milvus collection is filled in
//!   by LiteLLM; codesearch never sends it and never sends `dbName` or a
//!   partition name.
//! - Every read carries the same central filter: `deleted == false and
//!   namespace == … and generation == … and model_fp == …`. The OpenAI-style
//!   `filters` dict is never sent (LiteLLM would drop it or Milvus would
//!   reject it).
//! - Deletes are **soft**: the row is re-upserted with `deleted = true`. No
//!   `entities/delete` request exists on this key.
//! - `clear()` only tombstones rows of its own namespace + generation +
//!   embedding fingerprint, never another project's or generation's rows.
//!
//! Crash durability and reconciliation between the local catalogue and the
//! remote store are **not** implemented here; that is C08. A failed flush keeps
//! the unapplied operations staged and reports the backend as unavailable, so a
//! retry can resend them idempotently.

use crate::vectordb::ann::{AnnBackend, AnnState, ANN_UNAVAILABLE_MSG};
use crate::vectordb::transport::{PostRequest, VectorTransport, VectorTransportError};
use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::future::Future;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use tokio_util::sync::CancellationToken;
use tracing::warn;

/// Vector field of the externally provisioned collection. Sent as `annsField`
/// on every search; never let the server embed.
pub const ANN_FIELD: &str = "embedding";

/// Milvus caps top-k per deployment; the contract recommends `limit <= 100`.
pub const MAX_SEARCH_LIMIT: usize = 100;

/// `query` page size used by `clear()` before the row fetch/tombstone pass.
const CLEAR_PAGE_LIMIT: usize = 100;
/// Hard bound on `clear()` pages so a broken server cannot loop forever.
const CLEAR_MAX_PAGES: usize = 10_000;

/// Test-only override of the `clear()` page bound.
///
/// Proving the best-effort bound path must not script ten thousand responses,
/// so unit tests lower the bound for the duration of one guard.
#[cfg(test)]
static CLEAR_PAGE_BOUND: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(CLEAR_MAX_PAGES);

fn clear_page_bound() -> usize {
    #[cfg(test)]
    {
        CLEAR_PAGE_BOUND.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        CLEAR_MAX_PAGES
    }
}

/// Restores the production `clear()` page bound when dropped.
#[cfg(test)]
pub(crate) struct ClearPageBoundGuard(usize);

#[cfg(test)]
impl ClearPageBoundGuard {
    pub(crate) fn set(pages: usize) -> Self {
        let previous = CLEAR_PAGE_BOUND.swap(pages, Ordering::Relaxed);
        Self(previous)
    }
}

#[cfg(test)]
impl Drop for ClearPageBoundGuard {
    fn drop(&mut self) {
        CLEAR_PAGE_BOUND.store(self.0, Ordering::Relaxed);
    }
}

/// LiteLLM pass-through paths, resolved against the configured base URL.
const PATH_UPSERT: &str = "milvus/v2/vectordb/entities/upsert";
const PATH_SEARCH: &str = "milvus/v2/vectordb/entities/search";
const PATH_GET: &str = "milvus/v2/vectordb/entities/get";
const PATH_QUERY: &str = "milvus/v2/vectordb/entities/query";

/// Canonical remote object id: namespace, generation, embedding fingerprint
/// and chunk id. The durable sync ledger derives its keys from the same
/// function, so a ledger entry can never describe a row under another id.
pub(crate) fn chunk_uid(namespace: &str, generation: u64, model_fp: &str, id: u32) -> String {
    format!("{namespace}:{generation}:{model_fp}:{id}")
}

/// Static configuration of one remote index. Everything here is non-secret.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteAnnSettings {
    /// Registered LiteLLM index alias, never the real Milvus collection.
    pub collection: String,
    pub namespace: String,
    pub generation: u64,
    /// Active embedding-model fingerprint (`EmbeddingModel::backend_fingerprint`).
    pub model_fp: String,
    pub dimensions: usize,
    /// Vectors per upsert/tombstone request.
    pub batch_size: usize,
}

impl RemoteAnnSettings {
    /// Reject an unusable configuration before any request is shaped.
    pub fn validate(&self) -> Result<()> {
        if self.collection.trim().is_empty() {
            bail!("Remote ANN collection alias must not be empty");
        }
        if self.namespace.trim().is_empty() {
            bail!("Remote ANN namespace must not be empty");
        }
        if self.model_fp.trim().is_empty() {
            bail!("Remote ANN embedding fingerprint must not be empty");
        }
        if self.dimensions == 0 {
            bail!("Remote ANN dimensions must be positive");
        }
        if self.batch_size == 0 {
            bail!("Remote ANN batch size must be positive");
        }
        Ok(())
    }
}

/// Chunk metadata stored next to the vector (schema v1). Fields the local
/// catalogue does not know (language, project id) stay empty strings.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RemoteChunkMetadata {
    pub project_id: String,
    pub file_path: String,
    pub start_line: i64,
    pub end_line: i64,
    pub chunk_type: String,
    pub language: String,
    pub symbol: String,
    pub content_hash: String,
    pub updated_at: i64,
}

/// Source of the per-chunk metadata that a remote backend must resend with
/// every upsert. The local catalogue stays authoritative: the store passes a
/// lookup over its own `chunks` database (C06 wiring), and a missing entry
/// degrades to empty strings rather than inventing data.
pub trait ChunkMetadataProvider: Send + Sync {
    fn metadata(&self, id: u32) -> Option<RemoteChunkMetadata>;
}

impl<F> ChunkMetadataProvider for F
where
    F: Fn(u32) -> Option<RemoteChunkMetadata> + Send + Sync,
{
    fn metadata(&self, id: u32) -> Option<RemoteChunkMetadata> {
        self(id)
    }
}

enum PendingOp {
    Upsert { id: u32, vector: Vec<f32> },
    Tombstone { uid: String },
    Clear,
}

fn runtime() -> &'static tokio::runtime::Runtime {
    static RUNTIME: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("vector transport runtime")
    })
}

/// Run one transport future on the dedicated runtime and block the sync caller.
fn block_on_transport<F>(future: F) -> Result<Value, VectorTransportError>
where
    F: Future<Output = Result<Value, VectorTransportError>> + Send + 'static,
{
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    runtime().spawn(async move {
        let _ = tx.send(future.await);
    });
    rx.recv().map_err(|_| VectorTransportError::Transport {
        kind: "transport runtime closed".to_owned(),
    })?
}

/// Remote ANN backend for one namespace + generation + embedding fingerprint.
pub struct RemoteAnn {
    transport: Arc<dyn VectorTransport>,
    settings: RemoteAnnSettings,
    provider: Arc<dyn ChunkMetadataProvider>,
    cancel: CancellationToken,
    state: AtomicU8,
    pending: Mutex<VecDeque<PendingOp>>,
    flush_guard: Mutex<()>,
    /// Last failure that took the backend out of service, surfaced in status.
    last_error: Mutex<Option<String>>,
}

impl RemoteAnn {
    pub fn new(
        transport: Arc<dyn VectorTransport>,
        settings: RemoteAnnSettings,
        provider: Arc<dyn ChunkMetadataProvider>,
    ) -> Result<Self> {
        settings.validate()?;
        Ok(Self {
            transport,
            settings,
            provider,
            cancel: CancellationToken::new(),
            state: AtomicU8::new(AnnState::NotBuilt.encode()),
            pending: Mutex::new(VecDeque::new()),
            flush_guard: Mutex::new(()),
            last_error: Mutex::new(None),
        })
    }

    /// Identifier shared by the local chunk id and the remote row.
    pub fn chunk_uid(&self, id: u32) -> String {
        chunk_uid(
            &self.settings.namespace,
            self.settings.generation,
            &self.settings.model_fp,
            id,
        )
    }

    /// The one read filter. Every search/query path uses it; callers cannot
    /// override or extend it.
    pub fn filter(&self) -> String {
        format!(
            "deleted == false and namespace == \"{}\" and generation == {} and model_fp == \"{}\"",
            escape_literal(&self.settings.namespace),
            self.settings.generation,
            escape_literal(&self.settings.model_fp)
        )
    }

    fn set_state(&self, state: AnnState) {
        self.state.store(state.encode(), Ordering::Release);
    }

    /// Record why the backend left service. Kept separate from the state flag
    /// so a status read never has to reconstruct the cause from logs.
    fn record_error(&self, message: String) {
        if let Ok(mut slot) = self.last_error.lock() {
            *slot = Some(message);
        }
    }

    fn clear_error(&self) {
        if let Ok(mut slot) = self.last_error.lock() {
            *slot = None;
        }
    }

    /// Force the unavailable state without any I/O.
    ///
    /// A read-only store open uses this when the durable ledger still holds
    /// unsynchronised work it cannot flush: serving the previous remote state
    /// would silently answer from a stale index.
    pub(crate) fn mark_unavailable(&self) {
        self.set_state(AnnState::Unavailable);
        self.record_error(
            "remote vector sync pending at a read-only open; reopen read-write to flush it"
                .to_string(),
        );
    }

    /// A new mutation invalidates a ready graph; an outage stays visible until
    /// a flush succeeds.
    fn mark_pending(&self) {
        if self.state() != AnnState::Unavailable {
            self.set_state(AnnState::Building);
        }
    }

    fn post(&self, request: PostRequest) -> Result<Value, VectorTransportError> {
        let transport = Arc::clone(&self.transport);
        let cancel = self.cancel.clone();
        block_on_transport(async move { transport.post_json(request, &cancel).await })
    }

    /// Metadata row for one chunk. Every scalar is present; unknown values are
    /// empty strings/zero.
    fn row(&self, id: u32, embedding: &[f32]) -> Value {
        let metadata = self.provider.metadata(id).unwrap_or_default();
        json!({
            "chunk_uid": self.chunk_uid(id),
            "chunk_id": i64::from(id),
            "project_id": metadata.project_id,
            "namespace": self.settings.namespace,
            "generation": self.settings.generation,
            "model_fp": self.settings.model_fp,
            "file_path": metadata.file_path,
            "start_line": metadata.start_line,
            "end_line": metadata.end_line,
            "chunk_type": metadata.chunk_type,
            "language": metadata.language,
            "symbol": metadata.symbol,
            "content_hash": metadata.content_hash,
            "deleted": false,
            "updated_at": metadata.updated_at,
            ANN_FIELD: embedding,
        })
    }

    /// True when a row returned by the server belongs to this backend identity.
    fn owns_row(&self, row: &Value) -> bool {
        row.get("namespace").and_then(Value::as_str) == Some(self.settings.namespace.as_str())
            && row.get("generation").and_then(Value::as_u64) == Some(self.settings.generation)
            && row.get("model_fp").and_then(Value::as_str) == Some(self.settings.model_fp.as_str())
    }

    fn is_tombstone(row: &Value) -> bool {
        row.get("deleted").and_then(Value::as_bool).unwrap_or(false)
    }

    fn upsert_batch(&self, rows: &[Value]) -> Result<()> {
        let body = json!({
            "collectionName": self.settings.collection,
            "data": rows,
        });
        let value = self
            .post(PostRequest::idempotent(PATH_UPSERT, body))
            .map_err(unavailable)?;
        // A 200 response can still carry a Milvus error code; never treat it
        // as success.
        rows_of(&value).map(|_| ())
    }

    /// Fetch full rows (including the vector) for tombstoning. Uses `get`
    /// because it is the only by-id read on the restricted key; the central
    /// filter cannot be applied server-side here, so identity and the tombstone
    /// flag are checked client-side.
    fn fetch_rows(&self, uids: &[String]) -> Result<Vec<Value>> {
        if uids.is_empty() {
            return Ok(Vec::new());
        }
        let body = json!({
            "collectionName": self.settings.collection,
            "id": uids,
            "outputFields": ["*"],
        });
        let value = self
            .post(PostRequest::idempotent(PATH_GET, body))
            .map_err(unavailable)?;
        rows_of(&value)
    }

    fn tombstone_batch(&self, uids: &[String]) -> Result<()> {
        let rows = self.fetch_rows(uids)?;
        let updated_at = crate::vectordb::sync::now_epoch_seconds();
        let mut tombstones = Vec::new();
        for mut row in rows {
            if !self.owns_row(&row) || Self::is_tombstone(&row) {
                continue;
            }
            row["deleted"] = Value::Bool(true);
            // The deletion is itself a change: bump the row's timestamp so a
            // reader can tell a freshly tombstoned row from its last write.
            row["updated_at"] = Value::from(updated_at);
            tombstones.push(row);
        }
        if tombstones.is_empty() {
            return Ok(());
        }
        self.upsert_batch(&tombstones)
    }

    /// `clear()` body: page through this generation's live rows, then
    /// tombstone them in batches. Only ids matching the central filter are
    /// touched. The list is collected before the first tombstone, because
    /// tombstoning changes the filtered result set and would make offset
    /// pagination skip rows.
    ///
    /// A wipe is already invisible to every read (the central filter pins the
    /// generation), so this pass is **best effort**: when the page bound or an
    /// oversized response is hit, the rows seen so far are tombstoned, a
    /// warning names the rows that stay for the external compaction job, and
    /// the clear reports success. Failing here instead would keep the durable
    /// clear mark alive and block every later flush (upserts included) behind
    /// one oversized generation.
    fn clear_generation(&self) -> Result<()> {
        let bound = clear_page_bound();
        let mut offset = 0usize;
        let mut pages = 0usize;
        let mut uids: Vec<String> = Vec::new();
        let mut bounded = false;
        loop {
            if pages >= bound {
                bounded = true;
                break;
            }
            pages += 1;
            let body = json!({
                "collectionName": self.settings.collection,
                "filter": self.filter(),
                "outputFields": ["chunk_uid"],
                "limit": CLEAR_PAGE_LIMIT,
                "offset": offset,
            });
            let value = self
                .post(PostRequest::idempotent(PATH_QUERY, body))
                .map_err(unavailable)?;
            let rows = rows_of(&value)?;
            // A server that ignores `limit` must not blow up the collected
            // set or the request count; take one page and stop.
            let oversized = rows.len() > CLEAR_PAGE_LIMIT;
            uids.extend(
                rows.iter()
                    .take(CLEAR_PAGE_LIMIT)
                    .filter_map(|row| row.get("chunk_uid").and_then(Value::as_str))
                    .map(str::to_owned),
            );
            if oversized {
                bounded = true;
                break;
            }
            if rows.len() < CLEAR_PAGE_LIMIT {
                break;
            }
            offset += rows.len();
        }
        let collected = uids.len();
        for batch in uids.chunks(self.settings.batch_size) {
            self.tombstone_batch(batch)?;
        }
        if bounded {
            warn!(
                "Remote ANN clear stopped after {pages} page(s) ({collected} row(s) tombstoned): \
                 the rest of the wiped generation stays in the collection until the external \
                 compaction job removes it"
            );
        }
        Ok(())
    }

    /// Apply pending work in order, batching consecutive upserts and
    /// tombstones. On the first failing batch, that batch and everything after
    /// it go back to the front of the queue; applied batches are dropped. A
    /// retry of `flush` therefore resends only what may be missing, and every
    /// request is an idempotent by-id upsert.
    fn flush_locked(&self) -> Result<()> {
        let ops: Vec<PendingOp> = {
            let mut pending = self.pending.lock().unwrap_or_else(|p| p.into_inner());
            pending.drain(..).collect()
        };
        if ops.is_empty() {
            return Ok(());
        }

        let mut index = 0usize;
        while index < ops.len() {
            let result = match &ops[index] {
                PendingOp::Upsert { .. } => {
                    let end = contiguous_upserts(&ops, index, self.settings.batch_size);
                    let rows: Vec<Value> = ops[index..end]
                        .iter()
                        .filter_map(|op| match op {
                            PendingOp::Upsert { id, vector } => Some(self.row(*id, vector)),
                            _ => None,
                        })
                        .collect();
                    let batch_result = self.upsert_batch(&rows);
                    if batch_result.is_ok() {
                        index = end;
                    }
                    batch_result
                }
                PendingOp::Tombstone { .. } => {
                    let end = contiguous_tombstones(&ops, index, self.settings.batch_size);
                    let uids: Vec<String> = ops[index..end]
                        .iter()
                        .filter_map(|op| match op {
                            PendingOp::Tombstone { uid } => Some(uid.clone()),
                            _ => None,
                        })
                        .collect();
                    let batch_result = self.tombstone_batch(&uids);
                    if batch_result.is_ok() {
                        index = end;
                    }
                    batch_result
                }
                PendingOp::Clear => {
                    let batch_result = self.clear_generation();
                    if batch_result.is_ok() {
                        index += 1;
                    }
                    batch_result
                }
            };

            if let Err(error) = result {
                let mut pending = self.pending.lock().unwrap_or_else(|p| p.into_inner());
                for op in ops.into_iter().skip(index) {
                    pending.push_front(op);
                }
                drop(pending);
                self.set_state(AnnState::Unavailable);
                self.record_error(format!("{error:#}"));
                return Err(error);
            }
        }

        // A clear leaves the generation empty and not searchable until the next
        // build; any other successful flush makes the index ready.
        self.clear_error();
        self.set_state(if matches!(ops.last(), Some(PendingOp::Clear)) {
            AnnState::NotBuilt
        } else {
            AnnState::Ready
        });
        Ok(())
    }

    fn pending_len(&self) -> usize {
        self.pending.lock().unwrap_or_else(|p| p.into_inner()).len()
    }
}

fn contiguous_upserts(ops: &[PendingOp], start: usize, batch_size: usize) -> usize {
    let mut end = start;
    while end < ops.len()
        && end - start < batch_size
        && matches!(ops[end], PendingOp::Upsert { .. })
    {
        end += 1;
    }
    end
}

fn contiguous_tombstones(ops: &[PendingOp], start: usize, batch_size: usize) -> usize {
    let mut end = start;
    while end < ops.len()
        && end - start < batch_size
        && matches!(ops[end], PendingOp::Tombstone { .. })
    {
        end += 1;
    }
    end
}

impl AnnBackend for RemoteAnn {
    fn add(&self, items: &[(u32, Vec<f32>)]) -> Result<()> {
        for (_, embedding) in items {
            if embedding.len() != self.settings.dimensions {
                bail!(
                    "Embedding dimension mismatch: expected {}, got {}",
                    self.settings.dimensions,
                    embedding.len()
                );
            }
        }
        if items.is_empty() {
            return Ok(());
        }
        {
            let mut pending = self.pending.lock().unwrap_or_else(|p| p.into_inner());
            for (id, vector) in items {
                pending.push_back(PendingOp::Upsert {
                    id: *id,
                    vector: vector.clone(),
                });
            }
        }
        self.mark_pending();
        Ok(())
    }

    fn delete(&self, ids: &[u32]) -> Result<usize> {
        if ids.is_empty() {
            return Ok(0);
        }
        {
            let mut pending = self.pending.lock().unwrap_or_else(|p| p.into_inner());
            for id in ids {
                pending.push_back(PendingOp::Tombstone {
                    uid: self.chunk_uid(*id),
                });
            }
        }
        self.mark_pending();
        // Soft delete: the row is tombstoned on flush. Report the staged count;
        // the backend cannot know the physical outcome before the request.
        Ok(ids.len())
    }

    fn build(&self) -> Result<()> {
        let _guard = self.flush_guard.lock().unwrap_or_else(|p| p.into_inner());
        self.flush_locked()?;
        self.clear_error();
        self.set_state(AnnState::Ready);
        Ok(())
    }

    fn search(&self, query: &[f32], limit: usize) -> Result<Vec<(u32, f32)>> {
        if query.len() != self.settings.dimensions {
            bail!(
                "Query embedding dimension mismatch: expected {}, got {}",
                self.settings.dimensions,
                query.len()
            );
        }
        match self.state() {
            AnnState::Unavailable => bail!(ANN_UNAVAILABLE_MSG),
            AnnState::NotBuilt | AnnState::Building => {
                bail!(crate::vectordb::INDEX_NOT_BUILT_MSG)
            }
            AnnState::Ready => {}
        }
        let limit = limit.clamp(1, MAX_SEARCH_LIMIT);
        let body = json!({
            "collectionName": self.settings.collection,
            "data": [query],
            "annsField": ANN_FIELD,
            "limit": limit,
            "filter": self.filter(),
            "outputFields": ["chunk_id"],
            "searchParams": {"metric_type": "COSINE", "params": {}},
        });
        let value = match self.post(PostRequest::idempotent(PATH_SEARCH, body)) {
            Ok(value) => value,
            Err(error) => {
                let error = unavailable(error);
                self.set_state(AnnState::Unavailable);
                self.record_error(format!("{error:#}"));
                return Err(error);
            }
        };
        let hits = rows_of(&value)?;
        let mut results = Vec::with_capacity(hits.len());
        for hit in hits {
            let Some(id) = hit_chunk_id(&hit) else {
                continue;
            };
            let Some(similarity) = hit
                .get("distance")
                .and_then(Value::as_f64)
                .or_else(|| hit.get("score").and_then(Value::as_f64))
            else {
                continue;
            };
            // Milvus COSINE returns similarity (higher = closer); arroy (and
            // the store) use distance (lower = closer). Same convention as
            // LocalAnn, so `score = 1 - distance` keeps working unchanged.
            let distance = 1.0 - similarity as f32;
            results.push((id, distance));
        }
        results.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        results.truncate(limit);
        Ok(results)
    }

    fn get_embedding(&self, id: u32) -> Result<Option<Vec<f32>>> {
        match self.state() {
            AnnState::Unavailable => bail!(ANN_UNAVAILABLE_MSG),
            AnnState::NotBuilt | AnnState::Building => return Ok(None),
            AnnState::Ready => {}
        }
        let body = json!({
            "collectionName": self.settings.collection,
            "id": [self.chunk_uid(id)],
            "outputFields": ["*"],
        });
        let value = self
            .post(PostRequest::idempotent(PATH_GET, body))
            .map_err(unavailable)?;
        let rows = rows_of(&value)?;
        let wanted = self.chunk_uid(id);
        Ok(rows
            .into_iter()
            .find(|row| {
                row.get("chunk_uid").and_then(Value::as_str) == Some(wanted.as_str())
                    && self.owns_row(row)
                    && !Self::is_tombstone(row)
            })
            .and_then(|row| row.get(ANN_FIELD).cloned())
            .and_then(|value| serde_json::from_value::<Vec<f32>>(value).ok()))
    }

    fn clear(&self) -> Result<()> {
        {
            let mut pending = self.pending.lock().unwrap_or_else(|p| p.into_inner());
            // Pending upserts of this generation would be tombstoned right
            // after they land; drop them instead of paying for both.
            pending.clear();
            pending.push_back(PendingOp::Clear);
        }
        self.mark_pending();
        Ok(())
    }

    fn state(&self) -> AnnState {
        AnnState::decode(self.state.load(Ordering::Acquire))
    }

    fn pending(&self) -> usize {
        self.pending_len()
    }

    fn last_error(&self) -> Option<String> {
        self.last_error.lock().ok().and_then(|slot| slot.clone())
    }

    fn flush(&self) -> Result<()> {
        let _guard = self.flush_guard.lock().unwrap_or_else(|p| p.into_inner());
        self.flush_locked()
    }

    fn remote_row_count(&self) -> Result<Option<usize>> {
        let mut offset = 0usize;
        let mut pages = 0usize;
        let mut total = 0usize;
        loop {
            if pages >= CLEAR_MAX_PAGES {
                bail!("Remote ANN row count exceeded the page bound; aborting");
            }
            pages += 1;
            let body = json!({
                "collectionName": self.settings.collection,
                "filter": self.filter(),
                "outputFields": ["chunk_uid"],
                "limit": CLEAR_PAGE_LIMIT,
                "offset": offset,
            });
            let value = self
                .post(PostRequest::idempotent(PATH_QUERY, body))
                .map_err(unavailable)?;
            let rows = rows_of(&value)?;
            total += rows.len();
            if rows.len() < CLEAR_PAGE_LIMIT {
                break;
            }
            offset += rows.len();
        }
        Ok(Some(total))
    }
}

fn unavailable(error: VectorTransportError) -> anyhow::Error {
    anyhow!("{ANN_UNAVAILABLE_MSG} ({error})")
}

/// Escape a value for a double-quoted Milvus string literal.
fn escape_literal(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            _ => escaped.push(ch),
        }
    }
    escaped
}

/// Extract `data` rows from a Milvus REST v2 body, including the nested
/// `data.results` shape some versions use. A non-zero `code` is an error even
/// on HTTP 200, so it never becomes an empty result.
fn rows_of(value: &Value) -> Result<Vec<Value>> {
    if let Some(code) = value.get("code").and_then(Value::as_i64) {
        if code != 0 {
            let message = value
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("no message");
            bail!("Remote ANN backend rejected the request (code {code}): {message}");
        }
    }
    let data = value.get("data");
    let rows = match data {
        Some(Value::Array(rows)) => rows.clone(),
        Some(Value::Object(object)) => object
            .get("results")
            .or_else(|| object.get("data"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default(),
        Some(Value::Null) | None => Vec::new(),
        Some(_) => bail!("Remote ANN backend returned an unexpected response shape"),
    };
    Ok(rows
        .into_iter()
        .map(|row| match row {
            // Search hits carry their scalar fields under `entity`.
            Value::Object(mut object) => match object.remove("entity") {
                Some(Value::Object(entity)) => {
                    for (key, value) in entity {
                        object.entry(key).or_insert(value);
                    }
                    Value::Object(object)
                }
                _ => Value::Object(object),
            },
            other => other,
        })
        .collect())
}

fn hit_chunk_id(hit: &Value) -> Option<u32> {
    let raw = hit.get("chunk_id")?;
    raw.as_u64()
        .or_else(|| {
            raw.as_i64()
                .and_then(|value| u32::try_from(value).ok())
                .map(u64::from)
        })
        .or_else(|| {
            raw.as_str()
                .and_then(|text| text.parse::<u32>().ok())
                .map(u64::from)
        })
        .and_then(|value| u32::try_from(value).ok())
}

#[cfg(test)]
#[path = "remote_tests.rs"]
mod tests;
