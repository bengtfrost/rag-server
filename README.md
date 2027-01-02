# 🚀 Sovereign RAG MCP Server (Rust) — v3.2.2

[![CI/CD Pipeline](https://github.com/bengtfrost/rag-server/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/bengtfrost/rag-server/actions/workflows/ci-cd.yml)
[![Container](https://img.shields.io/badge/ghcr.io-rag--server-blue?logo=docker)](https://github.com/bengtfrost/rag-server/pkgs/container/rag-server)
[![Multi-arch](https://img.shields.io/badge/platform-linux%2Famd64%20%7C%20linux%2Farm64-blueviolet)](https://github.com/bengtfrost/rag-server/pkgs/container/rag-server)

> **High-Performance Legal & Code Intelligence for the Terminal.**

A "Native & Lean" implementation of a Retrieval-Augmented Generation (RAG) server written in **Rust**. Exposes high-precision search logic via the **Model Context Protocol (MCP)**, optimized for **Void GNU/Linux** and **Intel iGPU (Vulkan)** hardware.

By bypassing the "PCIe dinosaur" and utilizing **Unified Memory Architecture (UMA)**, this server provides the lightning-fast "memory" required for autonomous agents like **Goose** and **Aider**.

> **Binary name.** The Cargo package and binary are `rag-server-mcp` (see `Cargo.toml`). If your Goose config or shell aliases still point at `rag-server`, either update them or add a symlink:
>
> ```bash
> ln -s ~/.config/rag-server/target/release/rag-server-mcp \
>       ~/.config/rag-server/target/release/rag-server
> ```

---

## 📡 Communication Model

The Rust RAG server is **not an HTTP server**. It has three distinct communication paths, and only one of them speaks MCP:

| Mode                     | Transport                     | Protocol                                                                                                    |
| ------------------------ | ----------------------------- | ----------------------------------------------------------------------------------------------------------- |
| **MCP Server Mode**      | STDIO (stdin/stdout)          | JSON-RPC 2.0 framed as NDJSON (one JSON object per line) over stdin/stdout; all logs go strictly to stderr. |
| **CLI Mode**             | `argv` subcommands            | Direct OS process execution — arguments, env vars, plain-text stdout/stderr, standard exit codes.           |
| **Outbound Inference**   | HTTP (outbound only, reqwest) | REST over HTTP to llama.cpp / OpenAI-compatible endpoints. Not JSON-RPC, not MCP.                           |

### MCP Server Mode (stdio)

Started as a subprocess by Goose (or any MCP client). stdin and stdout carry **JSON-RPC 2.0 (NDJSON)** — one message per line — while tracing logs are written **only to stderr** so they can never corrupt the protocol stream. Request lines are capped at 1 MiB and invalid UTF-8 is answered with a `-32700` parse error rather than terminating the server.

Both client styles are supported on the same transport:

- **Stateless MCP 2026-07-28** — `tools/list`, `tools/call`, `server/discover` and `ping` are answered immediately on the first request; no `initialize` handshake is required. `server/discover` returns a `DiscoverResult`: `resultType: "complete"`, `supportedVersions: ["2026-07-28"]`, `capabilities: { "tools": {} }`, an `instructions` string, `ttlMs: 0`, `cacheScope: "public"`, and server identity in `_meta["io.modelcontextprotocol/serverInfo"]`. (Answering it with the `initialize` shape — `protocolVersion` + top-level `serverInfo` — makes typed clients such as Goose's rmcp-based handshake deserialise it as an `initialize` result and reject the extension.) Optional `params._meta` objects (`io.modelcontextprotocol/protocolVersion`, `io.modelcontextprotocol/clientCapabilities`, `io.modelcontextprotocol/clientInfo`, custom trace keys) are accepted and traced on stderr.
- **Legacy stateful clients** — `initialize` is still answered with `protocolVersion` negotiation (`2026-07-28` by default, or the echoed legacy revision such as `2025-06-18` / `2025-03-26` / `2024-11-05` when explicitly requested), `capabilities: { "tools": {} }` and `serverInfo`. `notifications/*` (including `notifications/initialized`) are accepted as silent no-ops with no stdout output.

Quick stdio probes (one JSON object per line; responses on stdout, logs on stderr):

```bash
# Stateless probe — answered without initialize
printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"server/discover"}' \
  | rag-server-mcp

# Legacy stateful probe — protocolVersion is negotiated/echoed
printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"probe","version":"1.0"}}}' \
  | rag-server-mcp
```

### CLI Mode (`argv`)

Run directly from the terminal or a shell with positional subcommands (e.g. `rag-server-mcp query`, `rag-server-mcp ingest-file`). It takes OS arguments and environment variables, prints plain text (results on stdout, logs on stderr), and returns standard Unix exit codes. CLI mode does **not** use JSON-RPC, MCP, or the in-memory MCP query cache.

### Outbound Inference (HTTP)

**HTTP is only used outbound** — the RAG server calls *whichever* OpenAI-compatible endpoints you configure:

- **Embed** — compiled default `http://localhost:11435/v1/embeddings`, model `bge-m3`
- **Rerank** — compiled default `http://localhost:11436/rerank`, model `bge-reranker-v2-m3`
- **Expand** — compiled default `http://localhost:4000/v1/chat/completions`

The **reference stack** is llama.cpp on those ports; that's what the compiled defaults and CI smoke tests reflect. Ollama, vLLM, and OpenAI-compatible cloud APIs also work — see `env.example`'s **Backends** section for ready-to-uncomment recipes. To see which endpoints a running configuration actually uses, run `rag-server-mcp config`.

The RAG server never serves HTTP — it only consumes.

---

## 🏗 Architecture: The Zero-Proxy Stack

```mermaid
graph TD
    A[Goose / Aider / CLI] -->|STDIO| B(Rust RAG Server)
    B -->|HTTP| C[LLM Server :11434]
    B -->|HTTP| D[BGE-M3 :11435]
    B -->|HTTP| E[Reranker :11436/11437]
    B -->|Dynamic Loading| F[vec0.so Extension]
    F <--> G[(SQLite-Vec DB)]
    B -->|FTS5| H[(BM25 Index)]
    B -->|Cache| I[(Query Cache)]
    J[Agentgateway :4000] -.->|HTTP Proxy| C
    J -.->|HTTP Proxy| D
    J -.->|HTTP Proxy| E
```

- **LLM Server (:11434 / :4000):** Query expansion — synonyms and related terms to improve recall.
- **BGE-M3 (:11435):** High-quality multilingual embeddings for semantic search.
- **Reranker (:11436 / :11437):** Cross-encoder models for precision reranking (BGE for Swedish, Mxbai for English).
- **SQLite-Vec + FTS5:** Vector search + BM25 keyword search in the same database.
- **Coarse int8 index (opt-in):** Collections created with `--rescore` (or opted in later via `enable-rescore`) maintain a `vectors_coarse` table and route queries through two-stage coarse-KNN + exact-rescore. The coarse copy is int8-quantised f32 — roughly 1/32 the storage of the exact vectors — and the fork's own benchmarks report ~24× retrieval speedup.
- **Query Cache:** In-memory LRU cache with 5-minute TTL. Keyed on the full query tuple (collection, raw query, hybrid flag, weights, rerank candidates, rescore oversample, embed model). Since v3.0.0 a cache hit skips **both** the query expander and the embedder — only the reranker still runs.
- **Agentgateway (:4000):** Optional HTTP proxy; **not required** for the RAG server to function.

---

## 🔧 Installation & Compilation

### 1. Prerequisites

```bash
# Sync the XBPS package repository index
sudo xbps-install -S

# Install system dependencies
sudo xbps-install -y base-devel rust cargo sqlite-devel poppler-utils \
                   curl wget git
```

### 1a. Install the sqlite-vec extension

Since v2.6.0 the bundled `vec0.so` comes from the
[photostructure/sqlite-vec](https://github.com/photostructure/sqlite-vec)
fork (v2.1.1). Upstream asg017 has been stalled since 2026-03-31; the
fork is actively maintained, ships the `vec_quantize_int8` /
`vec_normalize` primitives that the opt-in rescore feature depends on,
and publishes prebuilt binaries for Linux x64/arm64 (glibc and musl),
macOS, and Windows to npm.

**Option A — extract the prebuilt binary from npm (recommended).**
No Node runtime required — just `curl` + `tar`.

```bash
VERSION=2.1.1
mkdir -p /tmp/ps-vec && cd /tmp/ps-vec
curl -fsSL -o sqlite-vec.tgz \
  "https://registry.npmjs.org/@photostructure/sqlite-vec/-/sqlite-vec-${VERSION}.tgz"
tar -xzf sqlite-vec.tgz

# linux-x64 is the common case; swap for your platform:
#   linux-x64, linux-arm64, linux-x64-musl, darwin-x64, darwin-arm64,
#   win32-x64, win32-arm64
cp package/dist/linux-x64/vec0.so \
   ~/.config/rag-server/resources/extensions/vec0.so
```

**Option B — build from source (unsupported by upstream, but works).**
Requires `git`, `make`, a C toolchain, and network access for the
vendored SQLite amalgamation.

```bash
git clone --depth 1 --branch v2.1.1 \
  https://github.com/photostructure/sqlite-vec.git /tmp/ps-vec
cd /tmp/ps-vec
./scripts/vendor.sh      # downloads the SQLite amalgamation
make loadable            # produces dist/vec0.so
cp dist/vec0.so ~/.config/rag-server/resources/extensions/vec0.so
```

**Verify the swap** before continuing:

```bash
sqlite3 :memory: \
  ".load $HOME/.config/rag-server/resources/extensions/vec0.so sqlite3_vec_init" \
  "SELECT vec_quantize_int8('[1.0, 0.5, -0.5]', 'unit');"
```

Expected output: `x'7e3fc0'` (an int8 blob of `[126, 63, -64]`). If
this errors with `no such function: vec_quantize_int8`, you are still
on the pre-2.6 upstream asg017 binary — re-run Option A and copy
again.

> **`vec0.so` is gitignored.** A fresh `git clone` does **not** include
> it — install it once as above, or set `RAG_VEC0_EXTENSION_PATH` to
> wherever you keep it. The server refuses to start with a clear error
> if it can't find the extension.

### 2. Tokenizer Setup

The BGE-M3 tokenizer is **tracked in the repo** at `resources/tokenizer.json`. A fresh `git clone` already includes it — no download step needed for source checkouts.

If you need to fetch it manually:

```bash
wget https://huggingface.co/BAAI/bge-m3/resolve/main/tokenizer.json \
     -O resources/tokenizer.json
```

### 3. Build the Binary

```bash
cd ~/.config/rag-server
cargo build --release

# Optional: build with CPU-specific optimizations (not portable)
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

The resulting binary is `./target/release/rag-server-mcp`. The release profile uses `lto = "thin"`, `codegen-units = 1`, and `strip = "symbols"` — first builds take a few minutes, later builds are fast.

### 4. Migrate an Existing Database (pre-v2.3 only)

If you have a database from before v2.3, populate the FTS5 mirror of `docs` so BM25 keyword search works:

```bash
sqlite3 ~/.config/rag-server/vectors.db \
  "INSERT OR IGNORE INTO docs_fts(rowid, id, collection, text)
   SELECT rowid, id, collection, text FROM docs;"
```

### 5. Migrate from v2.9.x to v3.0.0 (doc_id change)

v3.0.0 changed how `ingest-directory` derives `doc_id` — from the
**absolute path** to the path **relative to `--directory-path`**
(case-preserved). Existing collections still hold their old
absolute-path docs; they remain searchable but are not touched by new
ingests. To migrate a collection to the new scheme:

```bash
# 1. Note the collection's current state (optional)
./target/release/rag-server-mcp list-collections

# 2. Delete and re-ingest
./target/release/rag-server-mcp delete-collection --name <collection>
./target/release/rag-server-mcp create-collection --name <collection>
./target/release/rag-server-mcp ingest-directory \
  --collection <collection> \
  --directory-path <path> \
  --extensions <exts>
```

Re-ingesting **without** deleting leaves both copies — the old
absolute-path doc is orphaned (not deleted), so search returns
duplicates until you `delete-documents` the old ids or re-ingest
cleanly.

`ingest-file` and `add-documents` are unaffected by the change —
their `doc_id` is user-controlled (see the CLI sections for details).

---

## ⚙️ Configuration

The **compiled defaults** in `config.rs` are universal-safe and work on any hardware. A **tracked `env.example`** at the repo root provides hardware presets (small iGPU, mid iGPU, discrete GPU) plus recommended defaults for each class — copy it to `~/.config/rag-server/env`, `chmod 600`, and `source` it before launching. The template defaults to the **small-iGPU preset** (Intel Gen9 / AMD Vega / 15–28 W), which also works well on most 16 GB systems with a browser open.

### Runtime overrides (`~/.config/rag-server/env`)

```bash
# ~/.config/rag-server/env — cp env.example and go. These are the shipped defaults
# (small-iGPU preset: Intel Gen9 / AMD Vega / 15-28 W — also fine on most 16 GB systems).

export RAG_CHUNK_SIZE=512
export RAG_CHUNK_OVERLAP=75
export RAG_MAX_CONCURRENT_REQUESTS=2
export RAG_RERANK_K=5
export RAG_RERANK_MODEL=local-llama-server-rerank-2   # mxbai (English, ~2x faster)

# For Swedish legal queries, override to the multilingual BGE reranker:
#   export RAG_RERANK_MODEL=local-llama-server-rerank

# Aggressive small-iGPU, mid-iGPU, and discrete-GPU presets are documented at
# the bottom of env.example. Observability: logs go to stderr; stdout is the wire.
# export RUST_LOG="rag_server_mcp=debug,info"
```

### `env.example` (tracked template)

```bash
cp env.example ~/.config/rag-server/env
chmod 600 ~/.config/rag-server/env
$EDITOR ~/.config/rag-server/env
```

### Environment Variables Reference

> **Note:** an empty value (`RAG_EMBED_URL=`) is treated as unset for every
> variable, so it falls back to the default instead of becoming an empty
> endpoint or model name.
>
> **Note:** the table shows **compiled-in defaults** (`config.rs`). The tracked
> `env.example` ships with a **small-iGPU preset** that overrides several of
> these for lower latency on 15–28 W hardware: `RAG_CHUNK_SIZE=512`,
> `RAG_CHUNK_OVERLAP=75`, `RAG_RERANK_K=5`, `RAG_RERANK_MODEL=local-llama-server-rerank-2`
> (mxbai, English-optimised). See the presets section at the bottom of
> `env.example` for the full list and mid-iGPU / discrete-GPU alternatives.

| Variable                      | Default Value                                                                                           | Description                                                                                                                                  |
| ----------------------------- | ------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `RAG_RESOURCES_DIR`           | `$RAG_RESOURCES_DIR` → `<exe_dir>/resources` → `<crate_root>/resources`                                 | Root of the bundled resources (`tokenizer.json`, `extensions/`).                                                                             |
| `RAG_VEC0_EXTENSION_PATH`     | `$RAG_RESOURCES_DIR/extensions/vec0.{so,dylib,dll}` → `./extensions/vec0.*` → `vec0` (system loader)    | Path to the `sqlite-vec` extension. Canonical name; platform-aware suffix.                                                                   |
| `SQLITE_VEC_PATH`             | _(legacy alias for `RAG_VEC0_EXTENSION_PATH`)_                                                          | Still honoured, checked second.                                                                                                             |
| `RAG_TOKENIZER_PATH`          | `$RAG_RESOURCES_DIR/tokenizer.json` → `./tokenizer.json` → `$XDG_CONFIG_HOME/rag-server/tokenizer.json` | Path to the BGE-M3 `tokenizer.json`. Tracked in git, so a fresh clone needs no setup.                                                       |
| `RAG_DB_PATH`                 | `$XDG_CONFIG_HOME/rag-server/vectors.db`                                                                | Path to the SQLite database.                                                                                                                |
| `RAG_EMBED_URL`               | `http://localhost:11435/v1/embeddings`                                                                  | HTTP endpoint for embedding server.                                                                                                         |
| `RAG_EMBED_MODEL`             | `bge-m3`                                                                                                | Model name sent to the embedder.                                                                                                            |
| `RAG_RERANK_URL`              | `http://localhost:11436/rerank`                                                                         | HTTP endpoint for reranker server.                                                                                                          |
| `RAG_RERANK_MODEL`            | `bge-reranker-v2-m3`                                                                                    | Model name sent to the reranker.                                                                                                            |
| `RAG_EXPAND_URL`              | `http://localhost:4000/v1/chat/completions`                                                             | OpenAI-compatible endpoint for query expansion.                                                                                             |
| `RAG_EXPAND_MODEL`            | `local-llama-server`                                                                                    | Model name sent to the expander.                                                                                                            |
| `RAG_EXPAND_AUTH_TOKEN`       | _(unset → no `Authorization` header)_                                                                   | Bearer token for the expander endpoint.                                                                                                     |
| `RAG_TIMEOUT_SECS`            | `14400`                                                                                                 | HTTP request timeout for embed / rerank calls.                                                                                              |
| `RAG_EXPAND_TIMEOUT_SECS`     | `3`                                                                                                     | Per-request timeout for the query-expander endpoint. Must be > 0.                                                                           |
| `RAG_CHUNK_SIZE`              | `1024`                                                                                                  | Max tokens per segment. Must be > 0.                                                                                                        |
| `RAG_CHUNK_OVERLAP`           | `150`                                                                                                   | Token overlap for context. Warned if >= `RAG_CHUNK_SIZE`.                                                                                   |
| `RAG_BATCH_SIZE`              | `8`                                                                                                     | Embedding batch size for API requests. Must be > 0.                                                                                         |
| `RAG_RERANK_K`                | `15`                                                                                                    | Number of ANN candidates retrieved before reranking.                                                                                        |
| `RAG_RERANK_MIN_SCORE`        | `0.3`                                                                                                   | Minimum relevance score to keep.                                                                                                            |
| `RAG_MAX_CONCURRENT_FILES`    | `4`                                                                                                     | Parallelism when ingesting directories.                                                                                                     |
| `RAG_MAX_CONCURRENT_REQUESTS` | `2`                                                                                                     | Max parallel HTTP requests for embeddings. Must be > 0.                                                                                     |
| `RAG_RERANK_MIN_CANDIDATES`   | `3`                                                                                                     | Skip reranking if fewer candidates (adaptive). Must be > 0.                                                                                 |
| `RAG_EMBED_MAX_RETRIES`       | `3`                                                                                                     | Retry attempts for failed embed / rerank HTTP requests (5xx / 429 / network). 0 = no retries.                                               |
| `RAG_RESCORE_OVERSAMPLE`      | `8`                                                                                                     | Shortlist multiplier for per-collection int8 rescore (v2.6.0+). Only consulted for collections with rescore enabled. Coarse pass returns `top_k * RAG_RESCORE_OVERSAMPLE` candidates, then exact f32 rescore keeps `top_k`. Must be > 0. |
| `RAG_HTTP_POOL_MAX_IDLE_PER_HOST` | `10`                                                                                                | `reqwest` idle-connection pool size per host.                                                                                               |
| `RAG_HTTP_POOL_IDLE_TIMEOUT_SECS` | `30`                                                                                                | `reqwest` idle-connection timeout, in seconds.                                                                                              |
| `RUST_LOG`                    | `rag_server_mcp=debug,info`                                                                             | `tracing` filter. Set to `info`, `debug`, `trace`, or a per-target filter.                                                                  |

### Path resolution

**For a standard source checkout, you don't need to set anything.** The binary finds `resources/tokenizer.json` and `resources/extensions/vec0.{so,dylib,dll}` by walking three well-known locations:

1. `$RAG_RESOURCES_DIR` (explicit override)
2. `<dir of current_exe>/resources` (installed binary, container)
3. `<crate root>/resources` (dev build)

The resolved paths are logged at startup under `RUST_LOG=info`:

```
INFO resolved resource paths tokenizer_path=… vec0_extension_path=…
```

Since v2.4.5 the server **warns** at startup if the tokenizer is missing (query/delete/list don't need it); ingest commands fail with an actionable error at point of use.

### Reading the `config` dump

`rag-server-mcp config` (and the `config_dump` MCP tool) prints every `Config` field with a `[source]` marker naming the step that actually produced the value:

| Marker | Meaning |
| ------ | ------- |
| `[env]` | The environment variable was set and its value is in use. |
| `[default]` | The variable is unset; the compiled default applies. |
| `[default (env invalid)]` | The variable is set but did not parse, so the default is what runs (a `WARN` is logged too). |
| `[default (env empty)]` | The variable is set but empty — treated as unset, mirroring `${VAR:-default}` in the shipped `env` file. |
| `[env RAG_DB_PATH]`, `[env RAG_TOKENIZER_PATH]`, `[env RAG_VEC0_EXTENSION_PATH]`, `[env SQLITE_VEC_PATH (legacy alias)]` | Explicit path overrides. |
| `[resources dir]`, `[cwd]`, `[config dir (fallback)]`, `[./extensions]`, `[system loader]` | Which step of the path-resolution chain matched. |
| `[env RAG_RESOURCES_DIR]`, `[exe-dir/resources]`, `[crate-root/resources]`, `[none (not found)]` | How the `resources/` directory itself was located (shown on the `resources_dir` row). |
| `[-]` | Not applicable (unset auth token). |

Auth tokens are printed as `<set>` / `<unset>`, never in clear. Both columns are sized from the widest key and value present, so a long path widens the table instead of knocking its own `[source]` marker out of alignment.

---

## 🔌 Usage with Goose Agent

### Global Environment (`.zshenv`)

Only `OPENAI_*` needs to be set — resource paths auto-resolve.

```bash
# ~/.zshenv
export OPENAI_API_KEY="sk-unused"
export OPENAI_BASE_URL="http://localhost:4000/v1"
export OPENAI_TIMEOUT=7200
```

### Goose Configuration (`~/.config/goose/config.yaml`)

```yaml
extensions:
  rag:
    enabled: true
    name: rag
    type: stdio
    cmd: $HOME/.config/rag-server/target/release/rag-server-mcp
    args: []
    env:
      # Keep stderr diagnostics clean during Goose sessions.
      RUST_LOG: "rag_server_mcp=info,warn"
    timeout: 7200
```

For non-standard layouts (containers, packaged installs), point Goose at the resources dir explicitly:

```yaml
extensions:
  rag:
    enabled: true
    name: rag
    type: stdio
    cmd: $HOME/.config/rag-server/target/release/rag-server-mcp
    env:
      RAG_RESOURCES_DIR: /usr/local/share/rag-server/resources
    timeout: 7200
```

---

## 🛠 MCP Tools (available to Goose)

- `create_collection` — Initializes a new knowledge base (e.g. `juridik` or `rust-src`). Pass `rescore: true` to opt the collection into int8 rescore from the start.
- `enable_rescore` — Opt an existing collection into int8 rescore and build its coarse int8 index. Idempotent. New in v2.6.0.
- `ingest_file` — Chunks, tokenizes, and indexes a file via the iGPU.
- `ingest_directory` — Bulk-ingests all matching files in a directory with parallel processing. Pass `no_recursive: true` to limit the walk to the top level (matches the CLI `--no-recursive` flag; added to the MCP schema in v3.0.0).
- `add_documents` — Indexes raw text strings directly. Set force: true to stage a new generation for already-indexed IDs; roll back via rollback_document.
- `query` — Hybrid semantic + BM25 keyword search with reranking. Uses the coarse + exact two-stage path on rescored collections automatically.
- `list_collections` — Displays all local libraries, with chunk counts, chunk size, and rescore flag per collection.
- `delete_documents` — Deletes one or more documents from a collection.
- `delete_collection` — Removes an entire collection and all its data.
- `clear_cache` — Clears the in-memory query cache.
- `config_dump` — Print the fully resolved configuration with source annotations (v2.8.0+).
- `rollback_document` — Roll back a document to a previous indexed generation. Omit `generation` to flip to the immediately-previous one. Requires the document to have more than one generation (from `--force` re-ingest). New in v2.9.0.
- `prune_generations` — Delete old index generations from a collection, keeping the most-recent `keep_last` per parent. Never deletes the currently-active generation. New in v2.9.0.

---

## 🖥 CLI Usage

The same binary acts as a full-featured command-line tool. Run without arguments to start the MCP server; pass a subcommand to perform operations directly.

```bash
# Global help
./target/release/rag-server-mcp --help

# Subcommand help
./target/release/rag-server-mcp ingest-directory --help

# Print the fully resolved configuration (endpoints, models, chunk size, paths)
# with source annotations — useful for diagnosing backend connection issues
./target/release/rag-server-mcp config
```

### Collection management

```bash
./target/release/rag-server-mcp create-collection --name juridik
./target/release/rag-server-mcp list-collections
./target/release/rag-server-mcp delete-collection --name juridik

# Delete specific documents from a collection (by doc_id)
./target/release/rag-server-mcp delete-documents \
  --collection notes \
  --ids doc1 --ids doc2

# Opt into int8 rescore at creation time (new in v2.6.0)
./target/release/rag-server-mcp create-collection --name juridik --rescore

# Or enable rescore on an existing collection later (idempotent)
./target/release/rag-server-mcp enable-rescore --collection juridik

# Re-run to rebuild the coarse index (e.g. after restoring vectors.db
# from a backup that predates the opt-in)
./target/release/rag-server-mcp enable-rescore --collection juridik
```

### 📥 Ingesting files — `ingest-file`

Index a single file into a collection.

```bash
# Basic: ingest one PDF
./target/release/rag-server-mcp ingest-file \
  --collection juridik \
  --file-path ~/dokument/lag.pdf

# Ingest a Markdown file
./target/release/rag-server-mcp ingest-file \
  --collection notes \
  --file-path ./docs/README.md

# Force re-index (replaces existing chunks for the same doc_id)
./target/release/rag-server-mcp ingest-file \
  --collection juridik \
  --file-path ~/dokument/lag.pdf \
  --force
```

> **Tip:** `--force` stages a new *generation* of chunks for that document and flips the active pointer. The previous generation stays in the DB — invisible to search, available via `rollback-document`. Without `--force` the ingest is a no-op if the document is already present.

> **doc_id note (v3.0.0):** `ingest_file` uses an explicit `--document-id` verbatim if supplied; otherwise `doc_id` is derived from `--file-path` via `std::path::absolute(...).to_lowercase()` (absolute, case-folded). `ingest_directory` (v3.0.0+) uses paths **relative to `--directory-path`**, case-preserved. If you ingest the same file through both tools, use consistent paths — otherwise you will get duplicate docs for the same file. To migrate a v2.9.x collection, `delete-collection` + re-ingest.

> **Encoding (v3.1.1):** `--encoding` / the MCP `encoding` field now actually decodes the file. Supported: `utf-8` (default), `latin1` / `iso-8859-1`, `utf-16` (BOM sniffed), `utf-16le`, and `utf-16be`; a leading BOM is stripped. PDFs continue to be extracted as text regardless of `encoding`.

### 📚 Ingesting directories — `ingest-directory`

Recursively walk a directory and ingest every matching file (parallel workers controlled by `RAG_MAX_CONCURRENT_FILES`).

```bash
# Basic: ingest every .rs file under src/
./target/release/rag-server-mcp ingest-directory \
  --collection rust-src \
  --directory-path ./src \
  --extensions rs

# Multiple extensions (comma-separated)
./target/release/rag-server-mcp ingest-directory \
  --collection juridik \
  --directory-path ~/dokument \
  --extensions txt,pdf,md

# Force re-index everything
./target/release/rag-server-mcp ingest-directory \
  --collection rust-src \
  --directory-path ./src \
  --extensions rs \
  --force

# Non-recursive (top level only)
./target/release/rag-server-mcp ingest-directory \
  --collection rust-src \
  --directory-path ./src \
  --extensions rs \
  --no-recursive
```

Typical output:

```
Directory indexing complete. 18 files · 42 chunks · collection: 'rag-server-mcp-files'
  ✓ db.rs: 8 segments re-indexed
  ✓ tools/query.rs: 1 segment re-indexed
  ...
```

> **Tip:** `ingest-directory` uses paths **relative to `--directory-path`** as `doc_id`s (v3.0.0+), so files with the same basename in different subdirectories do not collide *and* the DB is portable across machines and directory moves. Files indexed by v2.9.x and earlier retain their absolute-path `doc_id`; to migrate those, `delete-collection` + re-ingest. Re-run with `--force` after code changes to refresh the index. Under v2.9.0+ `--force` stages a new generation per file and flips the active pointer; the previous generation stays in the DB — invisible to search, available via `rollback-document`.

### 📝 Adding raw text — `add-documents`

Index text strings directly without a file on disk. Useful for one-off additions, scripted text ingestion, or testing without crafting files.

```bash
# Index two documents from literal strings
./target/release/rag-server-mcp add-documents \
  --collection notes \
  --ids doc1 --ids doc2 \
  --documents "First document body" --documents "Second document body"

# Pull content from files via command substitution
./target/release/rag-server-mcp add-documents \
  --collection notes \
  --ids file1 --ids file2 \
  --documents "$(cat file1.txt)" --documents "$(cat file2.txt)"

# Force re-index existing IDs (stages a new generation)
./target/release/rag-server-mcp add-documents \
  --collection notes \
  --ids doc1 \
  --documents "Updated content" \
  --force
```

> **Tip:** `--force` stages a new generation and flips the active pointer. The previous generation stays in the DB — invisible to search, available via `rollback-document`. Without `--force`, an existing ID is skipped.

### 🔄 Versioning & rollback (v2.9.0+)

Every `--force` re-ingest creates a new *generation* of chunks for that document. The previous generation stays in the DB — invisible to search, available for rollback via a pointer flip. Useful when a chunk-size change, embedder swap, or chunker regression turns out worse than the previous version.

```bash
# Roll back the most-recent document to its previous generation
./target/release/rag-server-mcp rollback-document \
  --collection juridik \
  --parent-id ~/dokument/lag.pdf

# Roll back to a specific generation number
./target/release/rag-server-mcp rollback-document \
  --collection juridik \
  --parent-id ~/dokument/lag.pdf \
  --generation 2

# Delete old generations beyond the retention window (per-document)
./target/release/rag-server-mcp prune-generations \
  --collection juridik \
  --keep-last 2
```

> **Note:** the currently-active generation is always kept, even if it isn't in the top `keep_last` by generation number. After a rollback, pruning won't remove the version you just rolled back to.

### Query & search

```bash
# Vector-only
./target/release/rag-server-mcp query \
  --collection juridik --query "vad är regeringsformen?" --top-k 3

# Hybrid (BM25 + vector)
./target/release/rag-server-mcp query \
  --collection juridik --query "tolkningsregler" --hybrid

# Hybrid with custom weights
./target/release/rag-server-mcp query \
  --collection juridik --query "tolkningsregler" --hybrid \
  --vector-weight 0.4 --bm25-weight 0.6

# Per-query reranker override
./target/release/rag-server-mcp query \
  --collection juridik --query "constitutional law" \
  --rerank-url http://127.0.0.1:11437/rerank

# Bypass the cache
./target/release/rag-server-mcp query \
  --collection juridik --query "tolkningsregler" --hybrid --no-cache
```

> **Cache behaviour (v3.0.0+):** a cache hit skips *both* the query expander (LLM call, 3 s default timeout) and the embedder (HTTP call to `RAG_EMBED_URL`). The reranker still runs — `top_k` and `--rerank-url` can vary per query and are not part of the cache key. Use `--no-cache` to force a fresh pipeline (useful for debugging or after the expander was fixed).

### Cache management

The query cache lives inside the MCP server process. From a fresh CLI invocation there is no cache to clear — the `clear-cache` subcommand only prints an explanatory note. To actually clear a running server's cache, call the `clear_cache` **MCP tool** from Goose (or any MCP client).

---

## 🏁 Performance Insights

- **800 % speedup:** Indexing 700 project chunks dropped from 45+ min (CPU) to ~5 min (iGPU).
- **Instant repeated queries:** LRU query cache serves identical queries instantly. Since v3.0.0 a cache hit skips the expander and embedder as well — only the reranker runs.
- **Linguistic precision:** Handles Swedish legal nuances and complex Rust traits without semantic drift.
- **Zero leakage:** 100 % of data remains on local silicon.
- **Hybrid search recall:** BM25 + vector search significantly improves recall for both exact keywords and semantic concepts.
- **Opt-in rescore:** Collections that opt in via `--rescore` use a two-stage retrieval path — int8 coarse KNN produces a `top_k × RAG_RESCORE_OVERSAMPLE` shortlist, then exact f32 cosine rescores and keeps `top_k`. The coarse copy is int8-quantised f32, roughly 1/32 the storage of the exact vectors. The fork's own benchmarks report ~24× retrieval speedup and recall ≈ 1.000 at `oversample ≥ 4`; those figures have not been independently verified at iGPU scale. Collections that don't opt in are unchanged from v2.5.1.

---

## 🩺 Troubleshooting

### Nothing is logged

`RUST_LOG` isn't being honoured. Check:

```bash
RUST_LOG=debug ./target/release/rag-server-mcp list-collections 2>&1 | head
```

Logs go to **stderr** — stdout is the JSON-RPC wire.

### Which resource paths did the binary actually load?

Run with `RUST_LOG=info` and look for:

```
INFO resolved resource paths tokenizer_path=… vec0_extension_path=…
```

Override with `RAG_RESOURCES_DIR` to force a specific root.

### `Error: vec0 extension not found at '<path>'`

The server fails at startup with this message when `vec0` can't be located. The message includes the path the resolver settled on. Check in order:

1. **File exists at that path?** Install it per [Installation §1a](#1a-install-the-sqlite-vec-extension) into `resources/extensions/`.
2. **Stale env var?** `env | grep -i vec` — unset `SQLITE_VEC_PATH` / `RAG_VEC0_EXTENSION_PATH` if they point at an old location. A standard source checkout needs **no env var at all**.
3. **Unusual layout?** Set `RAG_RESOURCES_DIR` to the directory containing `tokenizer.json` and `extensions/`.

### `Tokenizer error: No such file or directory`

The tokenizer wasn't found. Resolution order:

1. `$RAG_TOKENIZER_PATH`
2. `<resources>/tokenizer.json`
3. `./tokenizer.json` (CWD, legacy)
4. `$XDG_CONFIG_HOME/rag-server/tokenizer.json` (legacy)

The tokenizer ships tracked in `resources/tokenizer.json` — a fresh clone should not need step 4. Check `RUST_LOG=info` startup output, then either populate the resolved path or set `RAG_TOKENIZER_PATH`.

### `chunk_overlap >= chunk_size` warning

You set `RAG_CHUNK_OVERLAP` >= `RAG_CHUNK_SIZE`. Lower `RAG_CHUNK_OVERLAP`.

### `<VAR> must be > 0`

Hard fail by design. `RAG_CHUNK_SIZE`, `RAG_BATCH_SIZE`, `RAG_TIMEOUT_SECS`, `RAG_EXPAND_TIMEOUT_SECS`, `RAG_MAX_CONCURRENT_REQUESTS`, `RAG_RERANK_MIN_CANDIDATES`, and `RAG_RESCORE_OVERSAMPLE` bail at startup with a clear message if set to 0. `RAG_RERANK_K` must be between 1 and 10000 (0 silently returned no results; huge values overflowed the SQLite KNN limit).

### Duplicate results for one document after upgrading to v3.0.0

The `doc_id` scheme for `ingest-directory` changed (see
[Installation §5](#5-migrate-from-v29x-to-v300-doc_id-change)). Old
absolute-path docs and new relative-path docs coexist. Fix:
`delete-collection` + re-ingest, or `delete-documents` the old
absolute-path ids.

### `no such function: vec_quantize_int8`

You're on the pre-2.6 upstream asg017 binary. The opt-in rescore feature requires `vec_quantize_int8` and `vec_normalize`, which only ship in the PhotoStructure fork. Fix: re-run [Installation §1a](#1a-install-the-sqlite-vec-extension) to replace `resources/extensions/vec0.so`, then verify:

```bash
sqlite3 :memory: \
  ".load ./resources/extensions/vec0.so sqlite3_vec_init" \
  "SELECT vec_quantize_int8('[1.0, 0.5, -0.5]', 'unit');"
```

Collection creation without `--rescore` and query on non-rescored collections still work on the old binary — this only blocks the new feature.

### FTS5 `MATCH` errors on special characters

Fixed in v2.4.5. Each whitespace-delimited token is quoted as a literal FTS5 phrase (embedded `"` escaped as `""`), so queries like `C++` or `rust -traits` work correctly.

---

## 🔄 CI/CD Pipeline

The project is continuously built, tested, and published via GitHub Actions.

| Stage            | Description                                                                                                                                            |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Preflight**    | Verifies base images and `vec0.so` download URLs (since v2.6.0: the PhotoStructure npm tarball). Fails fast before the ~15 min build.                  |
| **Lint & Test**  | `cargo fmt --all --check`, `cargo clippy --all-targets --locked -- -W clippy::pedantic -D warnings` (warnings are errors), and `cargo test --locked --all-targets` (unit + stdio integration tests). |
| **Build & Push** | Multi-stage `Containerfile` based on **Debian Trixie**. Builds multi-arch Rust binary and pushes to GHCR.                                              |
| **Smoke Tests**  | Pulls `sha-<commit>` tag and asserts binary presence and CLI **output**, not just exit code.                                                           |
| **Cleanup**      | Weekly. Keeps the 10 most recent tagged images, protects `latest` and `vX.Y.Z`.                                                                        |

### Multi-architecture support

| Platform  | Use case                                                 |
| --------- | -------------------------------------------------------- |
| **amd64** | Most servers, desktops, CI/CD runners, cloud VMs         |
| **arm64** | Apple Silicon (M1/M2/M3), AWS Graviton, Raspberry Pi     |

### Image tags

| Tag            | Description                                          |
| -------------- | ---------------------------------------------------- |
| `latest`       | Most recent build from `master`.                     |
| `sha-<commit>` | Exact commit hash for pinpoint rollbacks.            |
| `vX.Y.Z`       | Semantic version (e.g. `v3.2.2`).                    |

### How to use the container

```bash
# Pull the latest image (auto-selects your architecture)
docker pull ghcr.io/bengtfrost/rag-server:latest

# Pull a specific version
docker pull ghcr.io/bengtfrost/rag-server:v3.2.2

# Run the binary
docker run --rm ghcr.io/bengtfrost/rag-server:latest --help

# Run in foreground (STDIO MCP server mode)
docker run --rm -i ghcr.io/bengtfrost/rag-server:latest
```

---

## 📝 Changelog

### v3.2.2 — 2027-01-02

Bug-fix release — **the `server/discover` result now matches the MCP
2026-07-28 `DiscoverResult` schema**, which unblocks stateless clients
such as Goose 1.64.0. **No breaking changes** — CLI flags, MCP tool
schemas, and database layouts are unchanged, and the legacy `initialize`
handshake is untouched. **104 tests pass** (100 unit + 4 stdio
integration, up from 100), and `cargo fmt --all --check` and
`cargo clippy --all-targets --locked -- -W clippy::pedantic -D warnings`
are clean.

#### Protocol

- **`server/discover` answers with the documented shape.** It now returns
  `resultType: "complete"`, `supportedVersions: ["2026-07-28"]`,
  `capabilities`, `instructions`, `ttlMs: 0`, `cacheScope: "public"` and
  `_meta["io.modelcontextprotocol/serverInfo"]`, instead of the
  `initialize`-style `{ protocolVersion, capabilities, serverInfo }`.
  With the old payload, rmcp-based clients deserialised the reply as an
  `InitializeResult` and quoted it back as a handshake failure
  (`expect initialized result, but received: Some(InitializeResult { … })`),
  which is what Goose 1.64.0 did on every session start — the `rag`
  extension was skipped with `Failed to start extension 'rag' …
  continuing without it`. Verified against a captured Goose session:
  `server/discover` → `tools/list` now yields the 13 tools.
- The legacy `initialize` path keeps its version negotiation: `2025-06-18`,
  `2025-03-26` and `2024-11-05` are still echoed back when a client asks
  for them.

#### Diagnostics — `rag-server-mcp config`

- **Source annotations no longer over-claim.** `[env]` is printed only
  when the variable was present *and* actually used; a value that failed
  to parse shows `[default (env invalid)]` and an empty value shows
  `[default (env empty)]`. Previously both were reported as `[env]`
  next to the default that really took effect.
- **Path provenance replaces the meaningless `[-]` marker.** Each path
  row now names the resolution step that matched — `[env RAG_TOKENIZER_PATH]`,
  `[env RAG_VEC0_EXTENSION_PATH]`, `[env SQLITE_VEC_PATH (legacy alias)]`,
  `[resources dir]`, `[cwd]`, `[config dir (fallback)]`, `[./extensions]`,
  `[system loader]` — and a new `resources_dir` row records where the
  bundled resources were found (`[env RAG_RESOURCES_DIR]`,
  `[exe-dir/resources]`, `[crate-root/resources]`, `[none (not found)]`).
- **Column alignment is computed, not hard-coded.** Widths come from the
  widest key and value actually printed, so a long `RAG_DB_PATH` widens
  the table instead of pushing its own `[source]` marker out of column.
- **Empty env values fall back to the default.** `RAG_EMBED_URL=` and
  friends are treated as unset (matching `${VAR:-default}` in `env`),
  instead of silently producing an empty endpoint or model name.

#### Internal

- New unit tests: empty-means-unset and invalid-value source rules
  (exercised through pure helpers, no process-env mutation), table column
  alignment with a long value, and path-provenance rows.
- The `server/discover` assertions in `src/main.rs` and
  `tests/stdio_protocol.rs` now pin the `DiscoverResult` shape, including
  the absence of a top-level `protocolVersion` / `serverInfo`.

#### Container

```bash
docker pull ghcr.io/bengtfrost/rag-server:v3.2.2
```

### v3.2.1 — 2027-01-01

Test-only release — **no production behavior changes** — the server
binary, CLI flags, MCP tool schemas, and database layouts are unchanged.
**100 tests pass** (96 unit + 4 stdio integration), and
`cargo fmt --all --check` and
`cargo clippy --all-targets --locked -- -W clippy::pedantic -D warnings`
are clean.

#### Internal

- **Stdio integration tests are now hermetic.** `tests/stdio_protocol.rs`
  pins `RAG_RESOURCES_DIR` to the checkout's `resources/` directory, so
  the spawned server always finds `tokenizer.json` and
  `extensions/vec0.so` regardless of where the binary was compiled from.
  Previously a `cargo package` verification build (whose embedded
  `CARGO_MANIFEST_DIR` is the packaged copy under `target/package/`,
  which has no gitignored `vec0.so`) could leave a debug binary that
  failed at startup with `vec0.so: cannot open shared object file: No
  such file or directory`, causing all four integration tests to fail
  with an opaque `server closed stdout`.
- **Early-exit diagnostics.** Integration-test failures now include the
  server's captured stderr on timeout, on premature stdout close, and on
  non-zero exit, so startup errors are actionable instead of a bare
  channel-closed panic.

#### Container

```bash
docker pull ghcr.io/bengtfrost/rag-server:v3.2.1
```

### v3.2.0 — 2027-01-01

MCP protocol release — **stateless MCP 2026-07-28 support** plus full
backwards compatibility for legacy stateful clients. **No breaking
changes** — CLI flags, MCP tool schemas, and database layouts are
unchanged, and clients that still send `initialize` keep the exact
handshake they had before. **100 tests pass** (96 unit + 4 stdio
integration, up from 86), and `cargo fmt --all --check` and
`cargo clippy --all-targets --locked -- -W clippy::pedantic -D warnings`
are clean.

#### Protocol

- **Stateless-first dispatch.** `tools/list`, `tools/call`,
  `server/discover` and `ping` are answered on the very first JSON-RPC
  request over stdio — no `initialize` or `notifications/initialized`
  handshake required, and no session-state gate anywhere in the loop.
- **`server/discover` implemented.** Returns `protocolVersion:
  "2026-07-28"`, `capabilities: { "tools": {} }` and `serverInfo`
  (`name: "rag-server-mcp"`, `version` from `Cargo.toml`).
- **Protocol version negotiation.** `initialize` answers `2026-07-28`
  when requested or unspecified, and echoes supported legacy revisions
  (`2025-06-18`, `2025-03-26`, `2024-11-05`) when a legacy client
  explicitly asks for one. `serverInfo.name` is now `rag-server-mcp`
  (was `sovereign-rag-rust`) in both `initialize` and `server/discover`.
- **`params._meta` tolerated and traced.** MCP 2026-07-28 `_meta`
  objects (`io.modelcontextprotocol/protocolVersion`,
  `io.modelcontextprotocol/clientCapabilities`,
  `io.modelcontextprotocol/clientInfo`, custom trace keys) are accepted
  on every request; client name and protocol version are recorded in
  debug tracing and on the `tool_call` span (stderr only).
- **Silent notifications.** `notifications/initialized` and any other
  `notifications/*` (with or without an `id`) are accepted as no-ops
  with zero stdout output.
- **Hardening preserved.** 1 MiB input-line cap, invalid UTF-8 /
  oversized-line `-32700` recovery, and stderr-only logging are
  unchanged and covered end-to-end.

#### Documentation

- **Communication Model rewritten** to distinguish the three paths:
  MCP Server Mode (stdio, JSON-RPC 2.0 NDJSON, stateless + legacy
  stateful), CLI Mode (`argv`, plain text, exit codes — no MCP), and
  Outbound Inference (REST over HTTP via reqwest — not JSON-RPC/MCP).
  Includes ready-to-run stateless and legacy stdio probes.
- Goose configuration example updated with the `env: RUST_LOG` block;
  CI/CD table now lists the `cargo test` stage and matches the `--locked`
  clippy invocation.

#### Tests

- 10 new unit tests in `src/main.rs`: stateless `tools/list` and
  `tools/call`, `server/discover` schema, `ping`, `_meta` tolerance and
  extraction, legacy `initialize → notifications/initialized →
  tools/list → tools/call` flow, version negotiation, notification
  silence, and `-32601` for unknown methods.
- New `tests/stdio_protocol.rs` (4 integration tests) driving the real
  binary over NDJSON: stateless probe with no `initialize`, legacy
  handshake, invalid UTF-8 + oversized-line recovery with silent
  notifications, and `_meta` over the wire.

#### Container

```bash
docker pull ghcr.io/bengtfrost/rag-server:v3.2.0
```

### v3.1.4 — 2026-12-30

Test-only release — **no production behavior changes** — CLI flags, MCP tool
schemas, and database layouts are unchanged. **86 tests pass** (up from 80),
and `cargo fmt --all --check` and
`cargo clippy --all-targets --locked -- -W clippy::pedantic -D warnings`
are clean.

#### Internal

- **Regression coverage for the v3.1.3 KNN-widening fix** — new
  `#[cfg(test)] mod knn_widening` in `src/db/search.rs` with six tests:
  - brute-force and rescore search are not starved by inactive generations
    (3×10 inactive chunks + 5 active chunks);
  - healthy collections fetch only `k` (widening does not trigger when
    nothing is filtered out);
  - widening is bounded by the collection's row count (10 inactive + 2
    active, `knn_fetch <= 12`);
  - exactly `k` active rows are recovered after widening (1 inactive + 5
    active);
  - an all-inactive collection returns an empty result instead of erroring
    or looping forever.
- **Test-only observability seam:** a `#[cfg(test)]` thread-local
  (`LAST_KNN_FETCH`) records the final KNN fetch width requested from vec0;
  it is compiled out of non-test builds.

### v3.1.3 — 2026-12-30

Bug-fix and hardening release following a fourth-pass audit of v3.1.2.
**No breaking changes** — CLI flags, MCP tool schemas, and database
layouts are unchanged. **80 tests pass** (up from 70), and
`cargo clippy --all-targets --locked -- -W clippy::pedantic -D warnings`
is clean.

#### Correctness

- **Vector search no longer starved by inactive generations.** sqlite-vec
  applies `k = ?` during the `vec0` scan, before the `docs.active = 1`
  join, so inactive-generation chunks matching the query could consume
  the whole limit and yield “Found nothing relevant.” even when active
  matches existed. Brute-force and rescore search now widen the KNN
  fetch iteratively (bounded by the collection's row count) until `k`
  active rows are found or the collection is exhausted; healthy
  collections still fetch only `k`.
- **Stdin request lines bounded to 1 MiB.** Oversized lines are drained
  up to their newline and answered with a JSON-RPC `-32700` parse error
  instead of buffering unbounded memory; the next request is still read.
- **FTS queries capped** at 256 tokens and 128 characters per token to
  keep pathological MATCH expressions from stalling FTS5.

#### Observability

- `tool_call` spans and tool completion/error/shutdown logs now record
  the target `collection` when present in the request arguments.

#### Internal

- `list_collections` now runs via the blocking `run_db` wrapper; the
  remaining synchronous `lock_db` helper was removed.
- **Tests:** FTS5 `integrity-check` is asserted after delete, replace,
  prune, rollback, and legacy-trigger migration paths; added coverage
  for `clear_collection`, bounded stdin reading (exact limit and
  oversized-line draining), FTS query caps, empty/whitespace query
  rejection, and `top_k: usize::MAX` deserialization.

### v3.1.2 — 2026-12-29

Bug-fix release for oversized chunks when ingesting code.

**No breaking changes** — CLI flags, MCP tool schemas, and database
layouts are unchanged. **70 tests pass** (up from 68).

#### Correctness

- **Oversized sentence splitting fixed.** Code files often contain few
  `. Uppercase` sentence boundaries, so the chunker could emit a single
  “sentence” far beyond `max_tokens`. For example, `src/db/tests.rs`
  previously produced 2747-token chunks that the embedding backend
  rejected with `HTTP 400: input is too large to process`.
  Sentences larger than `max_tokens` are now split at tokenizer token
  boundaries, and each slice is re-tokenized and shrunk if needed so
  every emitted chunk is guaranteed to be at most `max_tokens` tokens.
- **Overlap is capped** so carried-over context cannot push a chunk over
  `max_tokens`.
- **Regression tests** cover a real code file (`src/db/tests.rs`) at
  `max_tokens=512` and a single long unpunctuated sentence at
  `max_tokens=50` with overlap.

### v3.1.1 — 2026-12-29

Bug-fix and hardening release following a second-pass audit of v3.1.0.
**No breaking changes** — CLI flags, MCP tool schemas, and database
layouts are unchanged. Existing databases are migrated automatically on
first open. **68 tests pass** (up from 50), and
`cargo clippy --all-targets --locked -- -W clippy::pedantic -D warnings`
is clean.

#### Correctness

- **FTS5 external-content triggers fixed.** `docs_ad` / `docs_au` now
  issue the FTS5 `'delete'` command with the old column values instead
  of `DELETE FROM docs_fts WHERE rowid = old.rowid`, which corrupted the
  FTS index. Deleting a document could previously make later BM25/hybrid
  queries fail with `fts5: missing row from content table` /
  `database disk image is malformed`.
- **Automatic FTS migration + rebuild.** On open, legacy triggers are
  detected in `sqlite_master`, replaced, and `docs_fts` rebuilt from
  `docs`. The shipped `vectors.db` is healed on first start with no
  manual migration.
- **Composite chunk-ID collisions fixed.** `%` and `:` are
  percent-escaped in collection / parent components of `{collection}:{parent}_g{gen}_ch{i}`,
  so IDs containing colons cannot collide.
- **Unknown collections now error** instead of silently reporting
  “Found nothing relevant.” / “Pruned 0” for query, delete, rollback,
  rescore, and prune paths.
- **Empty/whitespace queries rejected** before any expander/embedder
  HTTP calls.
- **FTS query sanitisation strips control characters/NUL**, avoiding
  FTS5 “unterminated string” errors.

#### Robustness

- **Malformed UTF-8 stdin no longer kills the server.** A byte-oriented
  `read_until` loop returns JSON-RPC `-32700` for an invalid UTF-8 line
  and continues serving.
- **SIGTERM handler installation no longer panics**; failure falls back
  cleanly to SIGINT.
- **Rerank response validation** rejects out-of-range or duplicate
  indices, missing fields, and non-finite scores instead of silently
  dropping/duplicating candidates.
- **`--encoding` now decodes files** (`utf-8`, `latin1`/`iso-8859-1`,
  `utf-16`, `utf-16le`, `utf-16be`) rather than being ignored.
- **Large `IN (...)` lists are chunked** (500 bind params) in
  existence checks, chunk-text fetch, vector deletes, and pruning.
- **Large batch ingests are bounded**: `add_documents` processes docs
  in batches of 16; `ingest_directory` processes files in bounded
  batches (`max_concurrent_files × 4`, clamped 8–64).
- **Config validation:** `RAG_RERANK_K` must be 1..=10000; `describe()`
  now prints the real `rerank_min_candidates` value instead of
  `max_concurrent_requests`. `saturating_mul` used for doubled candidate
  counts.
- **Tool error messages truncated to 512 chars** so giant SQLite errors
  cannot bloat JSON-RPC responses or logs.

#### MCP / tools

- **Serde defaults added** for optional MCP arguments (`query.hybrid`,
  `vector_weight`, `bm25_weight`, `no_cache`, `prune_generations.keep_last`),
  so schema-minimal argument objects work.
- **Slow DB tool operations moved to the blocking pool** via `run_db`.
- **Observability:** per-tool timing + `tool_call` span, `tool` and
  `elapsed_ms` on completion/error logs, collection/query fields on
  cache hit/miss logs, completion logs for ingest operations, and query
  cache stats in `list_collections`.
- **`delete-documents` with an empty `ids` list** is documented in CLI
  help as clearing the collection and reports total document count.
- **`delete_documents` uses batched existence checks** instead of one
  query per ID.

#### Docs & CI

- README updated for v3.1.1, encoding support, config bounds, and
  changelog.
- Whitespace cleanup in the CI workflow test step.

### v3.1.0 — 2026-12-25

An audit-driven optimization pass addressing concurrency, memory, and
correctness findings from a full-source review. **No breaking changes**
— all CLI flags, MCP tool schemas, and database layouts are unchanged.

**50 tests pass** (up from 39), and `cargo clippy --all-targets -- -W clippy::pedantic`
is clean.

#### Performance

- **Prepared statements for chunk staging.** `stage_chunks_inner` now
  uses `prepare_cached` for the `docs` / `vectors` / `vectors_coarse`
  inserts instead of re-parsing the SQL on every chunk in a bulk ingest.
- **Blocking DB work offloaded to `spawn_blocking`.** A new `run_db`
  helper wraps `std::sync::Mutex` acquisition inside
  `tokio::task::spawn_blocking`, so slow `rusqlite` calls (search,
  hybrid search, `insert_chunks`, `replace_chunks_batch`,
  `get_chunk_texts`) no longer block Tokio worker threads under
  concurrent load.
- **`Db` mutex switched from `tokio::sync::Mutex` to `std::sync::Mutex`.**
  A new `lock_db` helper converts poison (a prior panic while holding
  the lock) into an `anyhow::Error` rather than panicking the caller's
  thread. Seven tool functions that had only been `async` to `.await`
  the old lock became sync — `cargo clippy -- -W clippy::pedantic`
  had been flagging them as `unused_async`.
- **Collection-scoped cache invalidation.** The 8 mutation methods
  (`insert_chunks`, `replace_chunks_batch`, `delete_documents`,
  `delete_collection`, `clear_collection`, `enable_rescore`,
  `rollback_document`, `prune_generations`) now call
  `QUERY_CACHE.invalidate_collection(name)` instead of
  `QUERY_CACHE.clear()`. A write to collection B no longer wipes cached
  queries for collection A. The `clear_cache` MCP tool still does the
  intentional global wipe.
- **Semaphore permit scoped to HTTP only.** `ingest_directory`'s Phase
  2 now holds its `RAG_MAX_CONCURRENT_FILES` permit only around the
  embedding HTTP call, not across the SQLite write. SQLite lock
  contention no longer throttles outbound embedding throughput.

#### Reliability

- **Embedding response validation.** `get_embeddings` now checks the
  returned vector count matches the batch size (a truncated response
  would otherwise silently misalign chunks and vectors) and validates
  that response `index` fields form a 0..n-1 permutation (or are
  uniformly absent). Rejects mixed presence, gaps, and duplicates.
- **Serialized JSON-RPC stdout.** Responses go through a bounded
  `tokio::sync::mpsc::channel(64)` drained by a dedicated writer task.
  Future concurrent tool execution can no longer interleave bytes on
  the JSON-RPC transport.
- **Async stdin.** The main loop now uses
  `BufReader::new(tokio::io::stdin()).lines()` instead of the blocking
  `std::io::stdin().lock().lines()`.
- **Graceful SIGINT/SIGTERM shutdown.** A broadcast channel fans the
  signal out to both the outer stdin loop and the inner `tools/call`
  await — a signal during a long tool call exits without waiting for it
  to complete.
- **`to_similarity` epsilon floor.** Hybrid-search min-max normalization
  now treats ranges below `1e-8` as "all tied" (all → 1.0). Two cosine
  distances differing by 1e-12 no longer produce a NaN or unstable 0/1
  split.
- **Empty-line stdin skip.** Whitespace-only lines on stdin are now
  skipped silently rather than being sent to the JSON parser as a
  `-32700` parse error.

#### Structural

- **`db.rs` split into 6 submodules** — `db/mod.rs`,
  `db/collection.rs`, `db/rescore.rs`, `db/search.rs`,
  `db/versioning.rs`, `db/tests.rs`. `Db`'s inherent `impl` blocks work
  across modules in the same crate, so no call sites changed. The only
  visibility change is `query_rescore_enabled` → `pub(super)`.
- **`uninlined_format_args` fixed** in the embedding-batch validation
  error message.

#### CI

- **CI clippy allowance dropped.** The lint step no longer needs
  `-A clippy::module_name_repetitions` — the crate is now clean under
  strict `-W clippy::pedantic` with no `-A` allowances. `-D warnings` is
  still in place.

#### Docs

- **`env.example`:** fixed a double-comment typo (`# # Max parallel…`)
  on the `RAG_MAX_CONCURRENT_REQUESTS` line.
- **`README.md`:** corrected the `ingest_file` doc_id note — `--file-path`
  is canonicalised via `std::path::absolute(...).to_lowercase()`, not used 
  verbatim; only an explicit `--document-id` is verbatim.  

#### Tests

50 total, up from 39:

- +1 cache — `invalidate_collection_preserves_other_collections`
- +1 embedder — `embedding_batch_count_mismatch_errors`
- +4 embedder — `valid_index_permutation_passes`,
  `non_contiguous_indices_error`, `missing_indices_pass`,
  `mixed_index_presence_errors`
- +1 embedder integration — `get_embeddings_rejects_truncated_response`
  (raw TCP listener; no new dependencies)
- +2 db — `rescore_on_empty_collection_returns_empty`,
  `concurrent_insert_chunks_no_duplicate_active`
- +2 db — `near_identical_scores_are_treated_as_tied`,
  `single_element_is_perfect_match`

#### Toolchain

- Rust 1.101.0 required (MSRV bump from 1.100). `Cargo.lock` updated
  via `cargo update` (semver-compatible).

---

### v3.0.0 — 2026-12-19

A breaking-change release. The `doc_id` scheme for `ingest-directory`
changed, `Config`'s `max_concurrent_requests` and `rerank_min_candidates`
fields became non-optional, and the query cache key is now a struct.

**All 39 tests pass** (`cargo test`), and CI runs
`cargo fmt --all --check` plus
`cargo clippy --all-targets -- -W clippy::pedantic -A clippy::module_name_repetitions -D warnings`
clean.

### Migration

- **`doc_id` for `ingest-directory` changed** from
  `std::path::absolute(path).to_string_lossy().to_lowercase()` to the
  file's path **relative to `--directory-path`**, case-preserved.
  Existing collections still hold their old absolute-path docs; they
  remain searchable but are not touched by new ingests. To migrate:
  `delete-collection` + re-ingest. Re-ingesting without deleting
  leaves both copies — the old absolute-path doc is orphaned, not
  deleted. See [Installation §5](#5-migrate-from-v29x-to-v300-doc_id-change).
- **`CacheKey` is now a structured type**, not a `:`-delimited string.
  The cache is in-memory, so no migration is needed — a restart
  clears it.
- **`Config::max_concurrent_requests` and `Config::rerank_min_candidates`**
  are now `usize`, not `Option<usize>`. `Config::from_env` always
  populates them (defaults 2 / 3). `Config::describe()` shows the
  effective value instead of `-` for unset.

### Fixes

- **Query preview no longer panics on multibyte UTF-8.** The previous
  `&q[..80]` slice panicked when byte 80 straddled a char boundary —
  any non-ASCII query longer than 80 bytes crashed. Now truncated by
  `char`.
- **Cache key no longer collides on `:`** in collection names or
  queries. `collection="a:b", query="c"` and `collection="a",
  query="b:c"` produced identical keys before. `CacheKey` is a
  struct now.
- **Cache key now includes `rescore_oversample`** — it affects
  retrieval (shortlist multiplier) and was previously missing.
- **Cache hit now skips expansion + embedding.** The cache lookup
  moved to before the embedding HTTP call, so repeat queries no
  longer pay for `get_embeddings`. The cached `optimized_query` is
  reused for reranking so hit/miss rerank with identical input.
  Note: reranking still runs on every query (top_k and rerank_url can
  vary per call), so a cache hit costs one HTTP call instead of three.
- **Reranker now retries transient HTTP failures** the same way the
  embedder does (5xx / 429 / network, exponential backoff). Shared
  `post_with_retry` helper in `embedder.rs`.
- **`Db::delete_documents` is transactional** — a mid-loop failure
  no longer leaves a partial delete.
- **`verify_generation_inner` checks `vectors_coarse` count** for
  rescore-enabled collections (previously only checked NULL).
- **MCP `ingest_directory` schema now includes `no_recursive`**,
  matching the CLI `--no-recursive` flag.
- **Cache eviction loop guarantees `len <= max_size`** under
  concurrent inserts (previously could overshoot by more than one).
- **`run_cli` log message corrected** from "Sovereign Rust RAG Server
  listening on stdio" to "rag-server-mcp CLI" — the message was
  copied from `run_server` and misleading in CLI mode.

### New config

- `RAG_HTTP_POOL_MAX_IDLE_PER_HOST` (default 10)
- `RAG_HTTP_POOL_IDLE_TIMEOUT_SECS` (default 30)

### Tests

39 total (up from 18 at v2.9.0): 10 cache, 3 chunker, 15 db
rescore/versioning, 4 db sanitise, 2 expander, 5 `query_preview`.
New test modules: `cache::tests` (10), `chunker::tests` (3),
`db::rescore_tests::to_similarity_tests` (3),
`tools::query::tests` (5).

---

**Author:** [Bengt Frost](https://github.com/bengtfrost)

**Philosophy:** Native & Lean | Unified Memory | Sovereign AI

**License:** MIT
