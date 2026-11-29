# Remote vector backend

codesearch is local-first: the text index, chunk metadata, BM25 ranking and
embedding cache live on your machine. The **remote vector backend** is an
optional addition that keeps the vectors (the HNSW/ANN side) in a server-side
vector database reached through a LiteLLM proxy, while everything else stays
local.

It is meant for setups where several machines or agents should share one ANN
index, or where the machine running codesearch should not carry a large vector
index itself. It is not a hosted codesearch service: there is no cloud account,
no repository upload, and no remote text index.

- **Optional.** The default backend (`local`) uses arroy/ONNX on disk and
  behaves exactly as before.
- **Vectors and chunk metadata only.** File contents stay local unless you also
  select a remote embedding provider (see [Security](#security-model)).
- **One registered collection alias per configuration.** codesearch never
  creates, provisions, renames or deletes collections, indexes or partitions.
- **Not live-verified when it landed.** See [Verification status](#verification-status)
  for the exact claims that still need a real deployment.

## What it is, and what it is not

| It is | It is not |
|---|---|
| A second implementation of the vector side (`--vector-backend litellm`) that stores chunk rows in a Milvus-compatible collection through a LiteLLM proxy | A remote copy of the whole index; Tantivy/BM25, chunk text and the embedding cache remain local |
| A durable, crash-safe synchronisation ledger for upserts and tombstones | A transaction across the local DB and the remote store; the remote side is eventually consistent |
| Compatible with the existing `search`, `find`, `explore`, `get_chunk` and `status` tools | A new set of tools or endpoints; the CLI and MCP surface are unchanged |
| Read/write through a least-privilege virtual key scoped to one collection alias | An admin integration: it never uses `LITELLM_MASTER_KEY`, `PROXY_ADMIN`, or direct database credentials |

The backend also cannot do the following, by design:

- **No chunk delete through LiteLLM.** LiteLLM's pass-through does not allow
  `entities/delete` for a restricted key. Removal is a *tombstone*: the row is
  fetched and re-upserted with `deleted: true`.
- **No collection or index lifecycle.** Schema creation, index build, load,
  dimension changes and physical cleanup are the infrastructure owner's job.
- **No auto-create.** `--vector-auto-create-stores` is accepted for
  compatibility but does nothing in this build.
- **No physical compaction.** Tombstoned rows and rows from older generations
  stay on disk until an external compaction job removes them. Search filters
  them out; they still consume storage.
- **No remote path rewrite.** `rewrite_chunk_paths` (used when a repository
  moves) does not change chunk UIDs or vectors, so a remote row's `file_path`
  stays stale until that chunk is upserted again.

## Requirements

- A LiteLLM proxy at **1.111.0**. Other versions are untested: the integration
  depends on the proxy's Milvus pass-through route and its index-grant checks.
- One registered LiteLLM vector-store index whose real collection is a Milvus
  collection with the schema described in
  [Row schema](#row-schema-and-identity), including a vector field named
  `embedding` with the same dimension as the active embedding model.
- A restricted virtual key with read and write grants on exactly that index.
- An embedding endpoint if you use remote embeddings. Local fastembed works
  with the remote vector backend too, but then every machine that queries the
  index must run the same local model.

### Why Milvus and not `/v1/vector_stores`

codesearch computes its own embeddings, so it needs a store that accepts
precomputed vectors and lets it upsert and filter its own rows. At 1.111.0 the
native `/v1/vector_stores` API does not fit:

- its search takes text only and embeds server-side; there is no
  `query_embedding` input;
- the files API is available only for the `OPENAI` provider;
- there is no document upsert or delete;
- creating an index requires `PROXY_ADMIN`.

The supported path is LiteLLM's Milvus pass-through: codesearch sends
`{ "collectionName": "<registered index alias>", ... }` to the proxy's
Milvus route, and the proxy checks the key's grants, rewrites the alias to the
real collection and forwards the raw body. The operations codesearch uses are
`search`, `get`, `query` (read) and `insert`/`upsert` (write). Everything else
is refused for a restricted key.

## Installation and upgrade

There is no separate package. The remote backend ships in the normal
`codesearch` binary; nothing is downloaded or installed at runtime.

1. Build or install codesearch as usual.
2. Register the collection, index and virtual key with your LiteLLM
   deployment (an infrastructure task, not a codesearch command).
3. Configure the backend (below) and run `codesearch index sync` to confirm
   the connection before writing anything.
4. Index a repository with the remote backend active.

Upgrading codesearch follows the normal upgrade path. The local index records
the vector backend, namespace, dimensions, embedding fingerprint and generation
in `metadata.json`. An index built with an incompatible configuration is
rejected with an error that names the stored and active values and asks for
`--force`; it is never silently mixed. An index that records none of those
fields predates the remote backend and is adopted as a legacy index with
generation 0, so it can be read before it is rebuilt. Upgrading the proxy or
the vector database does not migrate remote rows: rebuild the index with
`--force`, which bumps the generation and leaves old rows for the external
compaction job.

## Configuration

All vector and embedding flags are **global**: they are accepted by every
subcommand (`index`, `serve`, `search`, `mcp`, `doctor`, `setup`,
`index sync`), and they must be supplied on every invocation or exported as
environment variables. No command in this build persists vector defaults to
`~/.codesearch/vector-defaults.json`; if such a file exists it is read, but
codesearch never writes it.

### Vector backend flags

| Flag | Environment variable | Default | Meaning |
|---|---|---|---|
| `--vector-backend` | `CODESEARCH_VECTOR_BACKEND` | `local` | `local` (arroy on disk) or `litellm` (remote through the proxy) |
| `--vector-base-url` | `CODESEARCH_VECTOR_BASE_URL` | none | Proxy base URL, HTTP(S) only, without credentials, query or fragment. codesearch appends `milvus/v2/vectordb/entities/{upsert,search,get,query}` |
| `--vector-api-key-env` | `CODESEARCH_VECTOR_API_KEY_ENV` | none | **Name** of the environment variable that holds the virtual key; the value is read at request time and never stored or logged |
| `--vector-store` | `CODESEARCH_VECTOR_STORE` | none | The registered LiteLLM **index alias** (`1`–`255` characters, letters, digits, `_` and `-`), not the real Milvus collection name |
| `--vector-provider` | `CODESEARCH_VECTOR_PROVIDER` | none | Only `milvus` is accepted |
| `--vector-namespace` | `CODESEARCH_VECTOR_NAMESPACE` | `default` | Logical namespace prefix; see [Namespace](#namespace-and-worktrees) |
| `--vector-batch-size` | `CODESEARCH_VECTOR_BATCH_SIZE` | `128` | Rows per upsert, tombstone and search-page batch |
| `--vector-timeout-secs` | `CODESEARCH_VECTOR_TIMEOUT_SECS` | `60` | Whole-request timeout |
| `--vector-connect-timeout-secs` | `CODESEARCH_VECTOR_CONNECT_TIMEOUT_SECS` | `10` | TCP/TLS connect timeout |
| `--vector-retry-limit` | `CODESEARCH_VECTOR_RETRY_LIMIT` | `3` | Retries after the first attempt (`3` means up to four attempts) |
| `--vector-embedding-api-key-env` | `CODESEARCH_VECTOR_EMBEDDING_API_KEY_ENV` | none | Accepted and validated, but **has no effect** in this build; use `--embed-api-key-env` |
| `--vector-max-concurrency` | `CODESEARCH_VECTOR_MAX_CONCURRENCY` | `4` | Accepted and validated, but **has no effect**; flushes are sequential |
| `--vector-offline` | `CODESEARCH_VECTOR_OFFLINE` | `error` | Accepted (`error`/`queue`), but **has no effect**; outage handling is always the durable ledger described below |
| `--vector-auto-create-stores` | `CODESEARCH_VECTOR_AUTO_CREATE_STORES` | `false` | Accepted, but **has no effect**; codesearch never creates collections |

When `--vector-backend litellm` is selected, validation requires a base URL,
an API-key variable name, a store alias and `--vector-provider milvus`.
Missing values fail before any request is made, with a message naming the
missing flag.

### Embedding flags

Remote embeddings are independent of the vector backend: you can use local
fastembed with remote vectors, or remote embeddings with the local vector
backend. The following flags apply to the remote embedding path.

| Flag | Environment variable | Default | Meaning |
|---|---|---|---|
| `--embed-provider` | `CODESEARCH_EMBED_PROVIDER` | `fastembed` | `fastembed`, `openai` or `litellm`; `litellm` uses the same OpenAI-compatible transport with a distinct fingerprint identity |
| `--embed-base-url` | `CODESEARCH_EMBED_BASE_URL` | none | Embedding base URL including the API prefix (`/v1`); codesearch appends `/embeddings` |
| `--model` | – | none | Remote model name, always supplied by configuration; required for remote providers |
| `--embed-dimensions` | `CODESEARCH_EMBED_DIMENSIONS` | discovered | Expected vector dimension; when unset it is discovered by a probe and must be greater than zero |
| `--embed-api-key-env` | `CODESEARCH_EMBED_API_KEY_ENV` | `CODESEARCH_EMBED_API_KEY` | Name of the variable holding the embedding key; the key itself is never a flag |
| `--embed-batch-size` | `CODESEARCH_EMBED_BATCH_SIZE` | `32` | Inputs per embedding request |
| `--embed-timeout-secs` | `CODESEARCH_EMBED_TIMEOUT_SECS` | `30` | Per-request timeout |
| `--embed-concurrency` | `CODESEARCH_EMBED_CONCURRENCY` | `2` | Concurrent embedding requests |
| `--embed-query-prefix` | `CODESEARCH_EMBED_QUERY_PREFIX` | empty | Prefix applied to queries |
| `--embed-document-prefix` | `CODESEARCH_EMBED_DOCUMENT_PREFIX` | empty | Prefix applied to indexed chunks |
| `--embed-max-input-bytes` | `CODESEARCH_EMBED_MAX_INPUT_BYTES` | `24000` | UTF-8 byte cap per input, prefix included; longer inputs are truncated at a character boundary |

Provider, model, dimension, both prefixes and the input cap are part of the
embedding fingerprint recorded in the index. Changing any of them makes the
existing index incompatible: rebuild it with `--force`.

### Example configuration

The following is a generic local example. The collection alias
`codesearch_docs` is the name registered in LiteLLM; the real Milvus collection
name is never configured in codesearch.

```bash
# Vector side: LiteLLM proxy -> registered Milvus collection
export CODESEARCH_VECTOR_BACKEND=litellm
export CODESEARCH_VECTOR_PROVIDER=milvus
export CODESEARCH_VECTOR_BASE_URL=http://127.0.0.1:4000
export CODESEARCH_VECTOR_STORE=codesearch_docs
export CODESEARCH_VECTOR_API_KEY_ENV=CODESEARCH_VECTOR_API_KEY
export CODESEARCH_VECTOR_API_KEY='<restricted virtual key>'
export CODESEARCH_VECTOR_NAMESPACE=docs

# Embedding side: an embedding deployment behind the same proxy
export CODESEARCH_EMBED_PROVIDER=litellm
export CODESEARCH_EMBED_BASE_URL=http://127.0.0.1:4000/v1
export CODESEARCH_EMBED_API_KEY_ENV=CODESEARCH_EMBED_API_KEY
export CODESEARCH_EMBED_API_KEY='<embedding key>'
export CODESEARCH_EMBED_DIMENSIONS=4096

codesearch --model go-qwen3-embedding-8b index /path/to/project --force
codesearch --model go-qwen3-embedding-8b search "request routing"
```

The 4096 dimension is an example, not a default: it must match both the
embedding model and the Milvus collection's vector field. A mismatch shows up
as a refused upsert or search rather than a silent mix.

## Permissions

codesearch expects a **restricted virtual key**, not an administrative one.

- The key's metadata grants `read` and `write` on exactly one registered index
  (for example `allowed_vector_store_indexes: [{ "index_name": "codesearch_docs",
  "index_permissions": ["read", "write"] }]`).
- Read grants cover `search`, `get` and `query`; write grants cover
  `insert` and `upsert`.
- The key must not be `LITELLM_MASTER_KEY` and must not have `PROXY_ADMIN`.
  codesearch never needs them, and they would let a compromised client change
  registrations or delete data.
- codesearch never connects to Milvus directly and never receives database
  credentials. The proxy holds the store's `api_base` and key.
- If two tenants must be isolated at the database level rather than by
  namespace filtering, give each LiteLLM store its own Milvus user and token.
  Namespaces are a client-side convention, not an access-control boundary.

`--vector-store` is the LiteLLM alias. The real collection, the schema, the
index type and the load state are owned by the infrastructure side and are
registered once, outside codesearch.

## Embedding provider

`--embed-provider litellm` selects the OpenAI-compatible HTTP transport but
records `litellm` as the provider identity. This matters for the fingerprint:
an index built through LiteLLM is never confused with one built against a
direct OpenAI-compatible endpoint, even when both use the same model name.

- The model name always comes from `--model`; it is never compiled in.
- `setup` probes the endpoint once and saves the non-secret strategy to
  `~/.codesearch/embedding-defaults.json`: provider, base URL, model, prefixes,
  batching settings and, when configured, the dimension. No key is written.
  Later runs merge the saved strategy with explicit flags. Vector flags behave
  differently: they are not persisted by any command.
- Dimensions are discovered by the probe unless `--embed-dimensions` is set.
  The discovered value must agree with the Milvus collection's vector field.
- The fingerprint covers provider, transport family, model, dimensions, query
  prefix, document prefix and maximum input bytes. Normalization is not part of
  it.
- Editing any of those values, or switching between local and remote
  embeddings, requires `--force` on every affected repository. The error is:

  ```text
  Embedding strategy mismatch; rebuild this index with --force using the
  active provider, model and input configuration
  ```

With remote embeddings, one strategy is active per process. This differs from
local fastembed, where each repository's recorded model is resolved
individually. `serve --model` only sets the default for newly created local
indexes.

Privacy note: remote embeddings send chunk text and query text to the
embedding endpoint. That is the only path by which source text leaves the
machine; vectors and chunk metadata go to the vector store, but not the text
itself.

## Remote indexing lifecycle

### Dirty-set ledger

Writes are recorded in a durable LMDB database (`sync`) in the same local
transaction that changes the chunk store. An entry is either an **upsert**
(chunk id, embedding, content hash, timestamp) or a **tombstone** (chunk id,
timestamp). The embedding is journaled because a remote-only vector cannot be
re-derived from the chunk afterwards.

After the local transaction commits, the batch is flushed to the vector store.
A mark is removed only after a confirmed successful response. On failure the
batch is re-queued, the marks stay, and the backend is marked unavailable. An
insert followed by a delete before the flush collapses to a single tombstone.

This means the remote store is eventually consistent with the local one, and
a crash between commit and flush loses nothing: the marks are replayed on the
next writable open.

### Tombstones and generations

- Deleting a chunk upserts the full existing row with `deleted: true`. There is
  no physical delete request.
- `--force` (or `clear`) bumps the index generation. New rows carry the new
  generation; old rows remain in the collection and are filtered out by
  `generation == N`.
- Search always applies the central filter:

  ```text
  deleted == false and namespace == "<namespace>"
    and generation == <generation> and model_fp == "<fingerprint>"
  ```

  Callers cannot weaken or override it.
- Physical removal of tombstoned and old-generation rows belongs to an
  external compaction job. codesearch does not run it and cannot trigger it.

### Namespace and worktrees

The effective remote namespace is not just `--vector-namespace`:

- local backend: the configured namespace, byte for byte;
- remote backend: `<configured>@<project_key>`, where `project_key` is the
  first 16 hex characters of a SHA-256 over the normalized absolute database
  path.

A main checkout and each linked worktree therefore get distinct namespaces and
distinct chunk UIDs, without exposing an absolute path. This keeps parallel
worktrees from overwriting each other's rows. Because the namespace is derived
from the path, moving a repository changes it; the moved index is rebuilt
locally and the old remote rows are reclaimed by compaction.

### Row schema and identity

The remote row (schema v1) contains:

| Field | Purpose |
|---|---|
| `chunk_uid` | `<namespace>:<generation>:<model_fp>:<chunk_id>` |
| `chunk_id`, `project_id`, `namespace`, `generation`, `model_fp` | Identity and filtering |
| `file_path`, `start_line`, `end_line`, `chunk_type`, `language`, `symbol` | Navigation metadata |
| `content_hash`, `deleted`, `updated_at` | Change tracking and soft deletion |
| `embedding` | The vector; the ANN field is always `embedding` |

There is no text/content field. Search requests use `COSINE` similarity and
request only `chunk_id`; the local store supplies the text.

### Crash replay and read-only opens

On a writable open, pending ledger entries for the current generation are
staged and flushed. An empty ledger with local chunks present means the remote
side is already current, so no request is made. A remote outage never blocks
opening the local index.

A read-only open (a second process, or a client that only queries) cannot
flush. If the ledger is non-empty, the backend is marked unavailable and
semantic search returns an error instead of serving stale remote data. Nothing
is written in that state.

## Migrating from a local index

No data is moved automatically, and no local index is deleted.

1. **Inspect first.** `codesearch index sync` is a dry run: it opens the local
   index read-only, prints the backend, namespace, generation, local chunk
   count, pending upserts/tombstones/clears and the number of remote rows (or
   the connection error). It writes nothing.

   ```bash
   codesearch index sync /path/to/project
   codesearch index sync /path/to/project --json
   ```

2. **Rebuild against the remote backend.** Switching backend, namespace,
   dimensions or embedding strategy requires an explicit rebuild:

   ```bash
   codesearch --vector-backend litellm ... index /path/to/project --force
   ```

   The rebuild bumps the generation, journals the new rows and flushes them.
   The local index remains fully usable and is not deleted.

3. **Verify.** Run `index sync` again: pending counts should return to zero and
   remote rows should be non-zero. A non-zero pending count with an
   `unavailable` remote error means the local side accepted the work but the
   remote flush has not succeeded yet; retry when the service recovers.

4. **Return to local.** Set `--vector-backend local` and rebuild with
   `--force`. Local arroy vectors are rebuilt from the chunks; the remote rows
   are left for compaction and are not queried. Nothing in the remote store is
   deleted by codesearch.

A repository indexed with the local backend keeps working during the
migration; the remote copy becomes authoritative only after the forced
rebuild completes.

## Security model

- **What leaves the machine.** With local fastembed and the remote vector
  backend: chunk metadata (paths, symbols, line ranges, content hashes),
  vectors and queries as vectors. File text stays local. With remote
  embeddings: chunk text and query text also go to the embedding endpoint.
  There is no other outbound path.
- **What does not leave.** The Tantivy text index, the embedding cache, the
  local LMDB store and repository configuration remain local.
- **The `deleted == false` filter is a client convention.** codesearch always
  applies it, but LiteLLM does not inject it and the vector database does not
  enforce it. Another client with write access to the same collection can
  insert rows that ignore the convention, and a client that omits the filter
  can read tombstoned rows. Treat the collection as trusted-tenant data.
- **Least privilege.** Use a restricted virtual key per collection alias, with
  read and write only. Do not give codesearch an admin or master key, and do
  not give it direct database credentials. If stronger isolation is required,
  separate Milvus users and tokens per LiteLLM store are the boundary;
  namespaces are not.
- **The key scope is not a hard boundary.** LiteLLM 1.111.0 authorizes the
  Milvus pass-through on the raw request path and normalizes it only
  afterwards, so a path that contains a read fragment plus a dot segment (for
  example `entities/search/../delete`) can pass a read-only index grant and
  reach the upstream endpoint. Give the underlying Milvus user no delete, drop
  or schema rights, and keep one collection set per trust domain; that
  database-level separation, not the virtual-key grant, is the real isolation.
  codesearch itself never builds such paths — it sends fixed endpoints — but
  the proxy behaviour means key scope alone cannot be relied on.
- **Credentials.** Only the *name* of the environment variable is configured.
  The value is read at request time, never persisted, and redacted from error
  output. Error bodies are truncated before they reach logs or agent output.
- **Transport.** Redirects are not followed; base URLs with embedded
  credentials, query strings or fragments are rejected. TLS is whatever the
  configured base URL uses, so use an `https://` proxy endpoint outside a
  trusted network.

## Cost control

- **Embedding calls dominate.** Indexing a repository costs one embedding pass
  over its chunks; each uncached query costs one embedding request. Re-indexing
  without changes costs almost nothing because the local embedding cache is
  reused; `--force` re-embeds.
- **Vector requests are batched.** Upserts and tombstones use
  `--vector-batch-size` rows per request (128 by default), and search pages at
  100 hits. Raising the batch size reduces request count but increases the
  size of each retry.
- **No background polling.** codesearch does not poll the proxy or the vector
  store. Requests happen during indexing, flushing and queries only. An idle
  repository generates no traffic.
- **Generation growth costs storage, not queries.** Each `--force` leaves the
  previous generation in place until compaction. Budget for roughly two
  generations during a rebuild window.
- **Retries are bounded.** Transport failures and 5xx responses are retried up
  to `--vector-retry-limit` with exponential backoff capped at eight seconds;
  429 and 503 honour `Retry-After`. A sustained outage fails the flush and
  keeps the work queued locally rather than retrying forever.
- **Tune concurrency at the proxy.** `--vector-max-concurrency` has no effect
  in this build; limit load with the proxy's own rate limits and key budgets.

## Offline and degraded behaviour

Two states are deliberately distinguishable:

| State | What it means | What you see |
|---|---|---|
| **Not built** | The repository has no vector index yet (for example during its first build) | Semantic search reports that the index is not built; hybrid search returns FTS-only results with a warning that the vector index is still on its first build |
| **Unavailable** | The backend exists but cannot serve right now | `Vector backend unavailable. The ANN backend cannot serve searches right now; retry after it recovers.` plus the transport error |

Behaviour by entry point:

- **MCP `search`, semantic mode:** returns an error when the vector backend is
  unavailable. It does not silently return lexical results labelled as
  semantic.
- **MCP `search`, hybrid/auto mode:** degrades to BM25-only and adds the
  warning `vector search failed: <error>`. Results are still useful, and the
  warning says why they are incomplete.
- **MCP `search`, literal mode:** never touches vectors or embeddings, so it
  works fully offline.
- **CLI `search`:** hybrid search propagates the vector error; use
  `codesearch search --literal` when the backend is down.
- **Indexing:** a failed flush never fails the local index update. The batch
  stays in the ledger, the backend is marked unavailable, and the next
  writable open or flush retries it.
- **Read-only opens:** a non-empty ledger means the remote side may be behind;
  semantic search errors instead of serving stale rows.

A failed remote flush is never silently dropped. There is no command that
discards ledger marks; they clear only on a confirmed remote response.

## Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| `The litellm vector backend requires --vector-base-url` | Flag or environment variable missing | Set `--vector-base-url` / `CODESEARCH_VECTOR_BASE_URL` on every invocation |
| `... requires --vector-api-key-env naming the environment variable that holds the API key` | Variable **name** not configured | Set `--vector-api-key-env`; export the key under that name |
| `... requires --vector-store (collection name)` | No registered index alias | Set `--vector-store` to the LiteLLM index alias, not the Milvus collection |
| `Unsupported vector provider '<x>'; the litellm backend supports milvus` | Another provider was requested | Use `--vector-provider milvus` |
| `Vector store name may contain only letters, digits, '_' and '-'` | Alias contains `/`, `.` or spaces | Use the alias exactly as registered (1–255 characters) |
| `Vector backend unavailable. ...` with HTTP 401 | Key missing, wrong, or not exported in the serve process | Export the key in the environment that starts `codesearch serve` |
| HTTP 403 | Key lacks read/write grant on this alias, or the operation is admin-only | Check the key's `allowed_vector_store_indexes`; codesearch never needs admin |
| HTTP 404 | Alias is not registered, or the proxy route is not mounted | Verify the LiteLLM index registration and the proxy version (1.111.0) |
| HTTP 429 / 503 | Proxy or store throttling | codesearch honours `Retry-After`; the batch stays queued and is retried |
| `Embedding strategy mismatch; rebuild this index with --force ...` | Provider, model, dimension, prefixes or input cap changed | Rebuild the affected repository with `--force` |
| `Remote embeddings require an explicit --model` | Remote provider selected without a model | Pass `--model <name>` |
| Dimension error on upsert/search | Embedding dimension differs from the collection's vector field | Fix `--embed-dimensions` and the collection schema, then rebuild with `--force` |
| `index sync` shows pending counts that never reach zero | Remote flush is failing; the ledger is retaining work | Read the reported transport error, fix it, then run any writable command to replay |
| Search returns nothing but `index sync` shows remote rows | Generation or namespace mismatch after a move or a rebuild | Rebuild with `--force`; check the reported namespace |
| Remote `file_path` is stale after a repository move | `rewrite_chunk_paths` does not touch remote rows | Re-upsert the affected chunks; a normal reindex picks them up |

For deeper diagnosis, `codesearch doctor` checks the active provider and probes
remote inference; `codesearch index sync --json` gives the machine-readable
view of the ledger and row count.

## OpenCode V2 integration

The OpenCode V2 plugin talks to the codesearch serve hub over streamable HTTP
MCP; it does not know about the vector backend. Enabling the backend is
therefore a matter of starting the hub with the right environment.

1. Export the vector and embedding variables in the environment that launches
   the hub, or add them to the plugin's `startCommand`.
2. Restart the hub so the new environment is picked up; a running process does
   not re-read exported variables.
3. Confirm with `codesearch index sync` and a hybrid `search` through the
   plugin. If the hub cannot reach the proxy, hybrid results degrade to
   BM25-only with a warning rather than failing the tool call.
4. Worktree sessions are safe: the derived namespace separates a worktree's
   rows from the main checkout's rows, and the plugin's `cwd`/scope resolution
   continues to select the right project.

The plugin's fail-open behaviour is unchanged: a dead hub or an unavailable
vector backend never blocks the editor, it only narrows the result quality and
surfaces the reason. See
[`integrations/opencode/README.md`](../integrations/opencode/README.md) for
plugin setup and environment variables.

## Verification status

**This feature was documented without a deployed LiteLLM + Milvus instance.**
The following claims are contract-level and source-level only; confirm each
against a real deployment before relying on it in production:

- the exact response shape of the Milvus pass-through for `search`, `get`,
  `query`, `upsert` and `insert`;
- that `get` with `outputFields: ["*"]` returns the embedding, so a tombstone
  can be built by re-upserting the fetched row;
- pagination caps and `offset` limits for `query`, and therefore whether
  `clear`'s paging bound is reached on large collections;
- that a restricted key may upsert a full tombstone row and that `deleted` is
  preserved as a scalar field;
- metric and dimension agreement between the collection's index and
  `COSINE`/`--embed-dimensions`;
- bearer-token tolerance of the proxy route and the exact 401/403 boundary for
  read versus write grants;
- whether a newly created `/v1/indexes` registration is visible without a
  proxy restart;
- behaviour of the vector store under concurrent flushes from several
  machines.

What is verified in source and tests: flag names, environment variables,
defaults, validation messages, fingerprint inputs, the central filter, the
ledger format and flush ordering, generation and namespace derivation, and the
degradation paths described above. The end-to-end network behaviour is not.
