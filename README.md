# 🚀 Sovereign RAG MCP Server (Rust) — v2.9.0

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

The Rust RAG server is **not an HTTP server**. It communicates via:

| Mode                | Protocol     | Description                                                                                        |
| ------------------- | ------------ | -------------------------------------------------------------------------------------------------- |
| **MCP Server Mode** | STDIO        | Started as a subprocess by Goose (or any MCP client). Uses stdin/stdout for JSON-RPC 2.0 messages. |
| **CLI Mode**        | Command-line | Run directly from the terminal with subcommands (e.g. `query`, `ingest-file`).                     |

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
- **Query Cache:** In-memory LRU cache with 5-minute TTL.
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
| `RAG_EXPAND_AUTH_TOKEN`       | _(unset → no `Authorization` header)_                                                                   | Bearer token for the expander endpoint.                                                                                                     |
| `RAG_TIMEOUT_SECS`            | `14400`                                                                                                 | HTTP request timeout for embed / rerank calls.                                                                                              |
| `RAG_EXPAND_TIMEOUT_SECS`     | `3`                                                                                                     | Per-request timeout for the query-expander endpoint. Must be > 0.                                                                           |
| `RAG_CHUNK_SIZE`              | `1024`                                                                                                  | Max tokens per segment. Must be > 0.                                                                                                        |
| `RAG_CHUNK_OVERLAP`           | `150`                                                                                                   | Token overlap for context. Warned if >= `RAG_CHUNK_SIZE`.                                                                                   |
| `RAG_BATCH_SIZE`              | `8`                                                                                                     | Embedding batch size for API requests. Must be > 0.                                                                                         |
| `RAG_RERANK_K`                | `15`                                                                                                    | Number of ANN candidates retrieved before reranking.                                                                                        |
| `RAG_RERANK_MIN_SCORE`        | `0.3`                                                                                                   | Minimum relevance score to keep.                                                                                                            |
| `RAG_MAX_CONCURRENT_FILES`    | `4`                                                                                                     | Parallelism when ingesting directories.                                                                                                     |
| `RAG_MAX_CONCURRENT_REQUESTS` | `2`                                                                                                     | Max parallel HTTP requests for embeddings. Must be > 0 if set.                                                                              |
| `RAG_RERANK_MIN_CANDIDATES`   | `3`                                                                                                     | Skip reranking if fewer candidates (adaptive). Must be > 0 if set.                                                                          |
| `RAG_RESCORE_OVERSAMPLE`      | `8`                                                                                                     | Shortlist multiplier for per-collection int8 rescore (v2.6.0+). Only consulted for collections with rescore enabled. Coarse pass returns `top_k * RAG_RESCORE_OVERSAMPLE` candidates, then exact f32 rescore keeps `top_k`. Must be > 0. |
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
- `ingest_directory` — Bulk-ingests all matching files in a directory with parallel processing.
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

> **Tip:** `ingest-directory` uses **absolute paths** as `doc_id`s, so files with the same basename in different directories do not collide. Re-run with `--force` after code changes to refresh the index. Under v2.9.0+ `--force` stages a new generation per file and flips the active pointer; the previous generation stays in the DB — invisible to search, available via `rollback-document`.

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

### Cache management

The query cache lives inside the MCP server process. From a fresh CLI invocation there is no cache to clear — the `clear-cache` subcommand only prints an explanatory note. To actually clear a running server's cache, call the `clear_cache` **MCP tool** from Goose (or any MCP client).

---

## 🏁 Performance Insights

- **800 % speedup:** Indexing 700 project chunks dropped from 45+ min (CPU) to ~5 min (iGPU).
- **Instant repeated queries:** LRU query cache serves identical queries instantly.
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

Hard fail by design. `RAG_CHUNK_SIZE`, `RAG_BATCH_SIZE`, `RAG_TIMEOUT_SECS`, `RAG_EXPAND_TIMEOUT_SECS`, `RAG_MAX_CONCURRENT_REQUESTS`, `RAG_RERANK_MIN_CANDIDATES`, and `RAG_RESCORE_OVERSAMPLE` all bail at startup with a clear message if set to 0.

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
| **Lint**         | `cargo fmt --all --check` and `cargo clippy --all-targets -- -W clippy::pedantic -A clippy::module_name_repetitions -D warnings`. Warnings are errors. |
| **Build & Push** | Multi-stage `Containerfile` based on **Debian Trixie**. Builds multi-arch Rust binary and pushes to GHCR.                                              |
| **Smoke Tests**  | Pulls `sha-<commit>` tag and asserts **output**, not just exit code.                                                                                   |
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
| `vX.Y.Z`       | Semantic version (e.g. `v2.9.0`).                    |

### How to use the container

```bash
# Pull the latest image (auto-selects your architecture)
docker pull ghcr.io/bengtfrost/rag-server:latest

# Pull a specific version
docker pull ghcr.io/bengtfrost/rag-server:v2.9.0

# Run the binary
docker run --rm ghcr.io/bengtfrost/rag-server:latest --help

# Run in foreground (STDIO MCP server mode)
docker run --rm -i ghcr.io/bengtfrost/rag-server:latest
```

---

## 📝 Changelog

### v2.9.0 — 2026-12-16

Two features: visible expander failures at query time, and versioned indexing
with staged cutover + rollback at ingest time. No new dependencies, no
mandatory migration, no mandatory re-ingest. External feedback on the v2.8.0
announcement motivated both changes.

- **Expander fallback visibility (query time).** Previously, when query
  expansion failed (HTTP 4xx, timeout, or network error), the fallback to
  the original query was logged only at `debug!` and was invisible to
  callers — indistinguishable from "no useful synonyms found". A permanent
  misconfiguration (e.g. wrong `RAG_EXPAND_MODEL` on an ollama/vLLM setup)
  silently degraded recall and added 3 s per broad query, observable only
  via latency. v2.9.0:
  - Expander failure now logs at `warn!` (visible at default `RUST_LOG`).
  - `expand_query` returns `(String, ExpandOutcome)` where `ExpandOutcome`
    distinguishes `Ok` from `Failed { reason }` — the reason is a short
    diagnostic (`HTTP 400`, `timeout`, `connection refused`, or a truncated
    server message).
  - Query responses on the failure path are prefixed with
    `⚠ Expander failed (<reason>): using fallback query`. Success-path
    responses are byte-identical to v2.8.0 — no format change for the
    common case.
  - Failed queries are no longer cached. The cache key already differs
    between success and failure (different `optimized_query`), but
    caching a failure under the fallback-query key meant a subsequent
    successful expander run would still serve the stale prefix from
    cache for up to 5 min. Gate the cache insert on `ExpandOutcome::Ok`.

- **Versioned indexing with staged cutover and rollback (ingest time).**
  Previously, `--force` re-ingest deleted the old chunks and inserted the
  new ones inside one transaction — atomic on failure (DB rollback), but
  once committed there was no way to revert if the new chunks turned out
  worse than the old ones (e.g. after a chunk-size change, embedder swap,
  or a regression in the chunker). v2.9.0:
  - New `docs.generation INTEGER DEFAULT 1` and `docs.active INTEGER
    DEFAULT 1` columns (additive `ALTER TABLE` migration, no re-ingest,
    no data migration; existing rows get gen 1 active 1).
  - New chunk-ID format `{collection}:{parent}_g{generation}_ch{i}`.
    Old pre-v2.9.0 IDs keep the `_ch{i}` shape and continue working —
    the `active=1` filter doesn't care about ID shape.
  - `insert_chunks` now stages the new generation with `active=0`,
    runs a verification pass (`verify_generation_inner`: row-count match
    between `docs` / `vectors` / `vectors_coarse`, NULL-embedding check),
    and only then flips `active=1` on the new generation and `active=0`
    on older ones. Verification failure rolls back the whole transaction
    — old active chunks untouched.
  - Search paths (`search_brute_force`, `search_with_rescore`,
    `bm25_search`) all filter `WHERE d.active = 1`. `list_collections`
    and `get_collection_stats` count active only (otherwise force-reingest
    would double the reported chunk count).
  - New CLI subcommands `rollback-document` and `prune-generations`
    (with matching MCP tools). `rollback-document` flips `active` back
    to the previous generation — a pointer flip, two UPDATEs, cheap and
    reversible. `prune-generations` deletes old generations beyond a
    per-collection `keep_last` retention window (the currently-active
    generation is always kept, even after rollback).

- **Unit tests.** Two new tests in `src/expander.rs`:
  `expand_query_fallback_on_unreachable_url` and
  `expand_query_no_expansion_needed`. Seven new tests in `src/db.rs`:
  five for the versioning path (`insert_creates_generation_1_for_new_doc`,
  `force_reingest_preserves_old_generation`,
  `rollback_flips_active_generation`, `prune_removes_old_generations`,
  `search_returns_only_active_generation`) plus two for the stats/prune
  refinements found during the smoke test
  (`total_stats_counts_all_generations`,
  `prune_keeps_active_generation_even_after_rollback`). `cargo test`
  now runs **18 tests** (was 9 at v2.8.0).

### v2.8.0 — 2026-12-14

Backend-agnostic documentation, `config` subcommand, and a CI-friendly
config-dump tool. No breaking changes, no new dependencies.

- **`env.example` rewritten to lead with backend recipes.** The
  compiled defaults point at the reference stack (llama.cpp on :11435
  embed, :11436 BGE rerank, :4000 expand) — users on that stack need
  no config. For ollama, vLLM, OpenAI-compatible cloud APIs, or
  llama.cpp with a different model, `env.example` now provides
  ready-to-uncomment recipes instead of a single universal template.
  Addresses the "the defaults look universal but they're not" gap —
  the compiled values were always the reference stack, not a
  universal claim. Hardware presets at the bottom now tune only
  tuning values (chunk size, batch size, rerank K, concurrency);
  model selection lives in the Backends section.

- **New `config` CLI subcommand and `config_dump` MCP tool.** Prints
  the fully resolved configuration — endpoints, models, chunk size,
  timeouts, paths — with source annotations (`env` if the underlying
  env var was set, `default` otherwise). Auth tokens are shown as
  `<set>`/`<unset>`, never printed. Solves "why can't I connect to
  my backend?" — the current `RUST_LOG=info` startup line shows paths
  but not endpoints or models. Output covers all 21 `Config` fields:
  `[Embed]` includes `max_retries`, and a dedicated `[Timeouts]`
  section separates `http_timeout_secs` (the main 4 h default) from
  `expand_timeout_secs` (3 s).

- **`RAG_EXPAND_MODEL` — new env var.** The expander previously sent a
  hardcoded `"local-llama-server"` model name, matching the reference
  Agentgateway config. Ollama, vLLM, and cloud-proxy users whose chat
  model is named differently would get a 400 from the expander on every
  query (graceful failure — the query succeeds without synonyms, but
  the expander is silently disabled). Now configurable; default stays
  `"local-llama-server"` so existing setups see no change.
  `config` output now includes the model under `[Expand]`, bringing the
  field count to 22.

- **README Communication Model clarified.** The "HTTP is only used
  outbound" section now names the compiled defaults per endpoint
  explicitly and points at `env.example`'s Backends section for
  switching. Previously the README implied the RAG server bundled a
  specific stack — it doesn't; it's a client.

- **Stale `goose-<name>` comment in `env.example` fixed.** The old
  comment said `goose-<name>` passes BGE (Swedish). Actual behaviour
  after the v2.7.0 zshrc fix: `goose-<name>` = default mxbai,
  `goose-<name>-en` = alias of default, `goose-<name>-sv` = BGE.
  Documentation-only.

### v2.7.0 — 2026-12-13

Chunk-size tracking, `list-collections` enhancement, and CI test coverage.
New schema column and new warnings, no API changes to existing commands,
no new dependencies.

- **Chunk-size tracking per collection.** New column
  `collections.chunk_size INTEGER` (added via `ALTER TABLE` on upgrade,
  no data migration; existing collections start at NULL since we can't
  retroactively know their ingestion size). Populated on first ingest
  into an empty collection. Subsequent ingests compare the configured
  `RAG_CHUNK_SIZE` against the stored value and emit a warning when
  they differ — mixed-size chunks within one collection degrade
  retrieval quality (embedding distribution shifts, chunk-boundary
  context differs, reranker calibration is off between short and long
  chunks) in ways that don't fail tests but do hurt recall. Passing
  `--force` re-ingests all files at the current size, resolving the
  mismatch.

- **`list-collections` shows rescore state and chunk size.** Output is
  now `• name: N documents (M chunks, Kt) [brute-force|rescore]`.
  Both the chunk size (`?` for empty/pre-2.7.0 collections) and the
  rescore flag become visible without SQL.

- **`create-collection` message clarified.** Running it on an existing
  collection now says `already existed` rather than `is now ready`,
  which was misleading. Behaviour is unchanged — the operation was and
  remains idempotent.

- **Unit tests for the rescore path.** Five new tests in `src/db.rs`:
  `get_chunk_texts` order preservation, `enable_rescore` idempotency,
  brute-force dispatch when rescore is disabled, `search_with_rescore`
  id-join, and `chunk_size` first-ingest-only semantics. CI now runs
  `cargo test --locked` in the lint job (it previously did not) and
  installs `vec0.so` into `resources/extensions/` before the test step
  so the extension load path is actually exercised. These are the
  tests that would have caught the three pre-existing bugs that 2.6.x
  fixed.

- **CI smoke test extended to `vec_normalize`.** The existing
  `vec_quantize_int8(x, 'unit')` assertion covers the rescore search
  path; `vec_normalize` is exercised by both the `enable_rescore`
  backfill and the `search_with_rescore` MATCH clause. A fork build
  that dropped it would silently break rescore while leaving
  `search_brute_force` working. The smoke test now asserts both.

- **`env.example` chunk-size comment rewritten.** The previous text
  conflated two failure modes. Within a single document, re-ingesting
  with `--force` always deletes old chunks first — no coexistence. The
  real risk is mixed chunk sizes *across* documents in one collection,
  which happens silently when `RAG_CHUNK_SIZE` changes without
  `--force`. The rewritten comment names the actual failure mode and
  points at the new v2.7.0 tracking.

Known limitations deferred to a later release:
- Batched `ingest_directory` (single `get_embeddings` call across
  files). Still deferred from v2.5.0; needs a per-file fallback path
  to preserve error granularity.
- Real at-scale benchmark of rescore vs brute-force. README still
  attributes the fork's ~24× figure as unverified at iGPU scale.

### v2.6.1 — 2026-12-12

Republish of v2.6.0 under a fresh version number. No code changes.
The v2.6.0 crate was published to crates.io before the final README
and CI preflight fixes were committed, so this release supersedes it
with the same feature set. The v2.6.0 version on crates.io is yanked;
new installs should use v2.6.1. References to "since v2.6.0" in this
document remain accurate — v2.6.0 and v2.6.1 ship identical code.

### v2.6.0 — 2026-12-12

Opt-in int8 rescore, and a switch to the actively-maintained PhotoStructure
fork of `sqlite-vec`. No new Rust dependencies, no `rusqlite` /
`libsqlite3-sys` bump, no mandatory migration, no mandatory re-ingest.
Existing collections keep the v2.5.1 brute-force path byte-for-byte.

- **Bundled `vec0.so` is now the [photostructure/sqlite-vec][psv] fork (v2.1.1).** Upstream asg017 has been stalled since 2026-03-31 (255 open issues, pre-v1 warning); the fork is actively maintained, ships the int8 quantisation primitives, and is built with ASan/Valgrind/UBSan. The extension is pure C against SQLite's public loadable-extension API, so the existing `rusqlite 0.43` / `libsqlite3-sys` versions load it without a bump. Prebuilt binaries for Linux x64/arm64 (glibc and musl), macOS, and Windows come from the fork's npm package; README §1a documents both the npm extraction path (primary) and a source build (unsupported by upstream, but works).

- **Opt-in per-collection int8 rescore.** New schema column `collections.rescore_enabled INTEGER DEFAULT 0` (added via `ALTER TABLE` on upgrade, no data migration). New CLI subcommands:
  - `create-collection --rescore` — opt in at creation time.
  - `enable-rescore --collection X` — opt in an existing collection, or rebuild the coarse index for an already-opted-in one. Idempotent.
  - Equivalent MCP tool: `enable_rescore`.
  When a collection is opted in, the server maintains a `vectors_coarse` vec0 table holding int8-quantised copies of every chunk's embedding, and `query` routes through two-stage retrieval: coarse int8 KNN produces a `top_k × RAG_RESCORE_OVERSAMPLE` shortlist, then exact `vec_distance_cosine` on the f32 copy rescores and keeps `top_k`. Collections without the flag use the pre-2.6 `search_brute_force` path byte-for-byte.

- **`RAG_RESCORE_OVERSAMPLE`** — new env var, default 8. Shortlist multiplier for rescored collections. Must be > 0. Ignored elsewhere.

- **Fix: `ingest-file` clap short-flag collision.** `file_path` and `force` both claimed `-f`, causing a startup panic in debug builds and undefined flag behaviour in release. `file_path` now uses `-p`; `--force`/`-f` is unchanged. Pre-existing bug, surfaced by 2.6.0's smoke tests.

- **Fix: `Db::get_chunk_texts` returned rows in doc-id order, not query order.** SQLite's `WHERE id IN (...)` returns rows in index/key order, not in the order the IDs appear in the argument list. Callers (`query`, `hybrid_search`) assumed order preservation, so small collections — where reranking is skipped because candidate count ≤ `RAG_RERANK_MIN_CANDIDATES` — rendered results in doc-id order, which looked unrelated to similarity. Now reordered back to `chunk_ids` order. Pre-existing bug, masked on larger collections by the reranker's own sort.

- **Fix: `search_with_rescore` joins on `id`, not `rowid`.** `vectors` and `vectors_coarse` are independent vec0 tables with independent internal rowid sequences. The first design compared rowids; the fork's vec0 build doesn't expose `rowid` on tables with a TEXT primary key. Correct join is on `id` — the semantic chunk key that both tables share.

[psv]: https://github.com/photostructure/sqlite-vec

### v2.5.1 — 2026-12-11

Performance and correctness follow-ups to `ingest_directory`. Fixes the item deferred from v2.5.0. No API changes, no new dependencies, transaction boundaries unchanged.

- **Phase 1 (extract + chunk) now runs in parallel across files** via `rayon::par_iter().map().collect()`. Order is preserved — the resulting `prepared` Vec is byte-identical to the sequential version, so output ordering, error capture, and downstream logging are unchanged. Wall-clock savings scale with file count and per-file extraction cost: on an 18-file Rust source corpus Phase 1 finishes in ~0.6 s of a 4:40 total run (negligible), but PDF-heavy or many-file ingests spend meaningfully more time in this phase and see a proportional win.
- **Batched existence pre-check** — one `existing_doc_ids` call for the whole directory replaces N `doc_exists` calls (one per file, each briefly holding the `Mutex<Db>`). The resulting `Arc<HashSet<String>>` is checked per-task without touching the DB lock. Removes lock contention from the spawn loop's hot path.
- **`--force` short-circuits the existence check entirely.** Previously `doc_exists` ran even with `--force`, discarding the result. Now the check is `existing.contains(..) && !force` — same behaviour, one fewer reason to hold the lock.

Benchmarked on Intel Comet Lake Gen9 / 16 GB with a target-cpu=native release build: 3 PDFs (12 chunks) in 39 s, 18 Rust files (58 chunks) in 4 m 40 s. Phase 2 (embedding) dominates both — the bottleneck is and remains the embedder, not the chunker.

Known limitation (unchanged): SQLite's `SQLITE_MAX_VARIABLE_NUMBER` caps `existing_doc_ids` at ~32 k files per directory. Larger trees return a clean "too many SQL variables" error — split the ingest if that's hit.

### v2.5.0 — 2026-12-11

Four SQLite-level changes in `src/db.rs`. No API surface changes, no new dependencies, transaction boundaries unchanged.

- **WAL journal + `synchronous=NORMAL`** — `journal_mode = WAL` and `synchronous = NORMAL` set on connection open. Readers no longer block during writes; the long-lived MCP server sees consistent query latency even mid-ingest. The relaxed synchronous mode is safe for an index that can be rebuilt from source.
- **Query-cache invalidation on every write path** — `insert_chunks`, `replace_chunks_batch`, `delete_documents`, `delete_collection`, and `clear_collection` now call `QUERY_CACHE.clear()` **after commit**. Previously `cache.rs` exposed `clear()` with no caller, so the 5-minute TTL was the only thing preventing stale hits; writes within the TTL could return outdated results.
- **Page-cache and mmap tuning** — `PRAGMA cache_size = -32000` (32 MB) and `PRAGMA mmap_size = 268435456` (256 MB) on open. Hot pages stay in RAM and the kernel serves reads via mmap, cutting page-fault cost on repeated queries. Both pragmas are per-connection and silently no-op on platforms without mmap support.
- **`prepare_cached()` on read paths** — `search`, `bm25_search`, `hybrid_search`, `get_chunk_texts`, and `existing_doc_ids` no longer re-parse SQL on every call. Fixed-shape queries (`search`, `bm25_search`) hit the statement cache 100 % after warmup; variable-arity queries (`get_chunk_texts`, `existing_doc_ids`) key on placeholder count and stay warm for typical `k` values.

Deferred to a later release: batched `ingest_directory` (single `get_embeddings` across files). Needs a per-file fallback path to preserve error granularity — out of scope for this cut.

---

**Author:** [Bengt Frost](https://github.com/bengtfrost)

**Philosophy:** Native & Lean | Unified Memory | Sovereign AI

**License:** MIT
