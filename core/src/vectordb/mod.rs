pub mod ann;
pub mod compact;
pub mod config;
pub(crate) mod identity;
pub mod remote;
pub(crate) mod store;
pub(crate) mod sync;
pub mod transport;

pub use ann::{AnnBackend, AnnState, LocalAnn};
pub use config::{
    active_config, configure, save_defaults, BackendKind, OfflineMode, VectorBackendConfig,
    VectorBackendError,
};
pub use identity::is_backend_metadata_key;
pub use remote::{ChunkMetadataProvider, RemoteAnn, RemoteAnnSettings, RemoteChunkMetadata};
pub(crate) use store::INDEX_NOT_BUILT_MSG;
pub use store::{
    atomic_write_json, merge_metadata_atomic, ChunkMetadata, SearchResult, StoreStats, VectorStore,
    PATH_REWRITE_BATCH,
};
pub use sync::SyncReport;

// Crash-atomic JSON writers outside this module (`FileMetaStore::save`)
// reuse the same transient-rename classification and retry budget instead
// of duplicating the raw-error-code list per call site.
