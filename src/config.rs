use anyhow::{Result, bail};
use dirs::config_dir;
use std::env;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use tracing::{info, warn};

// 4 hours by default — generous because ingest batches hit slow local
// embedding backends. Override with RAG_TIMEOUT_SECS if you know your
// backend is faster; the value is also used as the reqwest client's
// request timeout, so a runaway HTTP call is bounded by this.
const DEFAULT_TIMEOUT_SECS: u64 = 14_400;

// 3 seconds is deliberate: query expansion is a best-effort hint, not a
// critical path. Reusing RAG_TIMEOUT_SECS (4 h) here would let a stalled
// expander endpoint block every query. Override with
// RAG_EXPAND_TIMEOUT_SECS if your expander is slower.
const DEFAULT_EXPAND_TIMEOUT_SECS: u64 = 3;

const DEFAULT_DB_FILENAME: &str = "vectors.db";
const DEFAULT_TOKENIZER_FILENAME: &str = "tokenizer.json";
/// Subdirectory of the resources dir holding `vec0.{so,dylib,dll}`.
const VEC0_EXTENSION_SUBDIR: &str = "extensions";
/// Sentinel: "don't load a bundled file — let the system dynamic loader
/// resolve `vec0` itself" (for system-installed sqlite-vec).
pub const VEC0_SYSTEM_LOADER: &str = "vec0";

const DEFAULT_EMBED_URL: &str = "http://localhost:11435/v1/embeddings";
const DEFAULT_RERANK_URL: &str = "http://localhost:11436/rerank";
const DEFAULT_EXPAND_URL: &str = "http://localhost:4000/v1/chat/completions";
const DEFAULT_EXPAND_MODEL: &str = "local-llama-server";
const DEFAULT_EMBED_MODEL: &str = "bge-m3";
const DEFAULT_RERANK_MODEL: &str = "bge-reranker-v2-m3";

#[derive(Debug, Clone)]
pub struct Config {
    pub db_path: String,
    pub tokenizer_path: String,
    /// Path to `vec0.{so,dylib,dll}` (SQLite vector-search extension), or
    /// [`VEC0_SYSTEM_LOADER`] meaning "let the system dynamic loader find it".
    pub vec0_extension_path: String,

    /// Resolved `resources/` directory, or the empty string when none of
    /// the candidates existed. Shown by `describe()` so the tokenizer and
    /// vec0 paths can be traced back to a directory.
    pub resources_dir: String,
    /// Which resolution step produced `resources_dir`.
    pub resources_dir_source: &'static str,
    /// Which resolution step produced `tokenizer_path`.
    pub tokenizer_path_source: &'static str,
    /// Which resolution step produced `vec0_extension_path`.
    pub vec0_extension_path_source: &'static str,

    pub embed_url: String,
    pub rerank_url: String,
    /// OpenAI-compatible chat-completions endpoint used by `expander.rs`.
    /// Empty token (see `expand_auth_token`) means no auth header is sent.
    pub expand_url: String,
    /// Model name sent to `expand_url`. Defaults to `"local-llama-server"`,
    /// which is the reference Agentgateway config. Set this when your
    /// gateway/ollama/vLLM expects a different chat-model name — otherwise
    /// the expander request 400s (fails gracefully, still a wasted 3 s).
    pub expand_model: String,

    pub embed_model: String,
    pub rerank_model: String,

    pub chunk_size: usize,
    pub chunk_overlap: usize,
    pub embed_batch_size: usize,
    pub rerank_candidates: usize,

    pub timeout_secs: u64,
    pub expand_timeout_secs: u64,
    pub rerank_min_score: f64,
    pub max_concurrent_files: usize,

    // v3.0: these are `usize` (non-optional). `from_env` always
    // populates them; the old `unwrap_or(2)` / `unwrap_or(3)` in
    // embedder.rs / reranker.rs are gone.
    pub max_concurrent_requests: usize,
    pub rerank_min_candidates: usize,

    /// `reqwest::Client::pool_max_idle_per_host`. Compiled default: 10.
    pub http_pool_max_idle_per_host: usize,
    /// `reqwest::Client::pool_idle_timeout`. Compiled default: 30s.
    pub http_pool_idle_timeout_secs: u64,

    /// Number of retry attempts for failed embedding HTTP requests
    /// (5xx / 429 / network). 0 = no retries. Capped wait per attempt
    /// is 10 s. New in v2.4.7.
    pub embed_max_retries: u32,

    /// Shortlist multiplier for per-collection int8 rescore (v2.6.0+).
    /// Only used when the target collection has `rescore_enabled = 1`.
    /// Coarse pass returns `k * rescore_oversample` candidates, then the
    /// exact f32 pass re-ranks and keeps `k`. Default 8.
    pub rescore_oversample: usize,

    /// Bearer token sent to `expand_url`. `None` = no `Authorization`
    /// header.
    pub expand_auth_token: Option<String>,
}

impl Config {
    pub fn from_env() -> Result<Self> {
        // Base directory for defaults. Created best-effort: if it can't
        // be created (read-only FS, sandbox, etc.) we still succeed as
        // long as the user supplied explicit paths via env vars.
        let base_dir =
            config_dir().map_or_else(|| PathBuf::from(".rag-server"), |p| p.join("rag-server"));
        let _ = std::fs::create_dir_all(&base_dir);

        let db_path = env_path("RAG_DB_PATH").unwrap_or_else(|| base_dir.join(DEFAULT_DB_FILENAME));
        let (tokenizer_path, tokenizer_path_source) = resolve_tokenizer_path_with_source(&base_dir);
        let (vec0_extension_path, vec0_extension_path_source) =
            resolve_vec0_extension_path_with_source();
        let (resources_dir, resources_dir_source) = resources_dir_with_source();

        let cfg = Self {
            db_path: db_path.to_string_lossy().into_owned(),
            tokenizer_path: tokenizer_path.to_string_lossy().into_owned(),
            vec0_extension_path,
            resources_dir: resources_dir
                .map_or_else(String::new, |d| d.to_string_lossy().into_owned()),
            resources_dir_source,
            tokenizer_path_source,
            vec0_extension_path_source,

            embed_url: env_string("RAG_EMBED_URL", DEFAULT_EMBED_URL),
            rerank_url: env_string("RAG_RERANK_URL", DEFAULT_RERANK_URL),
            expand_url: env_string("RAG_EXPAND_URL", DEFAULT_EXPAND_URL),
            expand_model: env_string("RAG_EXPAND_MODEL", DEFAULT_EXPAND_MODEL),

            embed_model: env_string("RAG_EMBED_MODEL", DEFAULT_EMBED_MODEL),
            rerank_model: env_string("RAG_RERANK_MODEL", DEFAULT_RERANK_MODEL),

            chunk_size: env_parse("RAG_CHUNK_SIZE", 1024),
            chunk_overlap: env_parse("RAG_CHUNK_OVERLAP", 150),
            embed_batch_size: env_parse("RAG_BATCH_SIZE", 8),
            rerank_candidates: env_parse("RAG_RERANK_K", 15),

            timeout_secs: env_parse("RAG_TIMEOUT_SECS", DEFAULT_TIMEOUT_SECS),
            expand_timeout_secs: env_parse("RAG_EXPAND_TIMEOUT_SECS", DEFAULT_EXPAND_TIMEOUT_SECS),
            rerank_min_score: env_parse("RAG_RERANK_MIN_SCORE", 0.3),
            max_concurrent_files: env_parse("RAG_MAX_CONCURRENT_FILES", 4),

            max_concurrent_requests: env_parse("RAG_MAX_CONCURRENT_REQUESTS", 2),
            rerank_min_candidates: env_parse("RAG_RERANK_MIN_CANDIDATES", 3),
            embed_max_retries: env_parse("RAG_EMBED_MAX_RETRIES", 3),
            rescore_oversample: env_parse("RAG_RESCORE_OVERSAMPLE", 8),
            expand_auth_token: env_nonempty("RAG_EXPAND_AUTH_TOKEN"),
            http_pool_max_idle_per_host: env_parse("RAG_HTTP_POOL_MAX_IDLE_PER_HOST", 10),
            http_pool_idle_timeout_secs: env_parse("RAG_HTTP_POOL_IDLE_TIMEOUT_SECS", 30),
        };

        info!(
            tokenizer_path = %cfg.tokenizer_path,
            vec0_extension_path = %cfg.vec0_extension_path,
            "resolved resource paths"
        );

        cfg.validate()?;
        Ok(cfg)
    }

    /// `true` if the vec0 extension is loadable. Returns `true` when we've
    /// fallen back to the system loader (can't `stat` that) and when the
    /// resolved path exists on disk.
    pub fn vec0_extension_available(&self) -> bool {
        if self.vec0_extension_path == VEC0_SYSTEM_LOADER {
            return true;
        }
        Path::new(&self.vec0_extension_path).is_file()
    }

    /// Human-readable dump of the fully resolved configuration, with
    /// source annotations naming the step that actually produced each
    /// value: `env` (variable present and used), `default` (variable
    /// absent), `default (env invalid)` / `default (env empty)` when a
    /// present variable was rejected, and for the resolved paths the
    /// resolution step itself (env var, resources dir, cwd, config dir,
    /// system loader). Auth tokens are shown as `<set>`/`<unset>` —
    /// never printed. Useful for diagnosing "why can't I connect to my
    /// backend?" — the `RUST_LOG=info` startup line shows paths but not
    /// endpoints or models.
    ///
    /// Consumed by the `config` CLI subcommand and the `config_dump` MCP
    /// tool. Every field of [`Config`] is printed — if you add a field
    /// to the struct, add it here too (the unit-less `describe` tests
    /// would not catch a missing line, so this doc comment is the
    /// contract).
    ///
    /// Both columns are sized from the widest key and value actually
    /// present, so a long path widens the table for every row instead of
    /// knocking its own `[source]` marker out of alignment.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn describe(&self) -> String {
        let str_src = |v: &str| v.to_string();
        let db_src = if env_path("RAG_DB_PATH").is_some() {
            "env RAG_DB_PATH"
        } else {
            "config dir default"
        };
        let tok_disp = |v: &Option<String>| {
            if v.is_some() { "<set>" } else { "<unset>" }
        };
        let resources_disp = if self.resources_dir.is_empty() {
            "<none>".to_string()
        } else {
            self.resources_dir.clone()
        };

        // (key, value, source) rows grouped under section headers.
        let sections: Vec<(&str, Vec<(&str, String, &str)>)> = vec![
            (
                "[HTTP pool]",
                vec![
                    (
                        "max_idle_per_host",
                        self.http_pool_max_idle_per_host.to_string(),
                        env_parsed_src::<usize>("RAG_HTTP_POOL_MAX_IDLE_PER_HOST"),
                    ),
                    (
                        "idle_timeout_secs",
                        self.http_pool_idle_timeout_secs.to_string(),
                        env_parsed_src::<u64>("RAG_HTTP_POOL_IDLE_TIMEOUT_SECS"),
                    ),
                ],
            ),
            (
                "[Embed]",
                vec![
                    (
                        "url",
                        self.embed_url.clone(),
                        env_string_src("RAG_EMBED_URL"),
                    ),
                    (
                        "model",
                        self.embed_model.clone(),
                        env_string_src("RAG_EMBED_MODEL"),
                    ),
                    (
                        "max_retries",
                        self.embed_max_retries.to_string(),
                        env_parsed_src::<u32>("RAG_EMBED_MAX_RETRIES"),
                    ),
                ],
            ),
            (
                "[Rerank]",
                vec![
                    (
                        "url",
                        self.rerank_url.clone(),
                        env_string_src("RAG_RERANK_URL"),
                    ),
                    (
                        "model",
                        self.rerank_model.clone(),
                        env_string_src("RAG_RERANK_MODEL"),
                    ),
                    (
                        "k",
                        self.rerank_candidates.to_string(),
                        env_parsed_src::<usize>("RAG_RERANK_K"),
                    ),
                    (
                        "min_score",
                        self.rerank_min_score.to_string(),
                        env_parsed_src::<f64>("RAG_RERANK_MIN_SCORE"),
                    ),
                    (
                        "min_candidates",
                        self.rerank_min_candidates.to_string(),
                        env_parsed_src::<usize>("RAG_RERANK_MIN_CANDIDATES"),
                    ),
                ],
            ),
            (
                "[Expand]",
                vec![
                    (
                        "url",
                        self.expand_url.clone(),
                        env_string_src("RAG_EXPAND_URL"),
                    ),
                    (
                        "model",
                        self.expand_model.clone(),
                        env_string_src("RAG_EXPAND_MODEL"),
                    ),
                    (
                        "auth_token",
                        str_src(tok_disp(&self.expand_auth_token)),
                        if env_nonempty("RAG_EXPAND_AUTH_TOKEN").is_some() {
                            "env (value not shown)"
                        } else {
                            "-"
                        },
                    ),
                ],
            ),
            (
                "[Timeouts]",
                vec![
                    (
                        "http_timeout_secs",
                        self.timeout_secs.to_string(),
                        env_parsed_src::<u64>("RAG_TIMEOUT_SECS"),
                    ),
                    (
                        "expand_timeout_secs",
                        self.expand_timeout_secs.to_string(),
                        env_parsed_src::<u64>("RAG_EXPAND_TIMEOUT_SECS"),
                    ),
                ],
            ),
            (
                "[Chunking]",
                vec![
                    (
                        "chunk_size",
                        self.chunk_size.to_string(),
                        env_parsed_src::<usize>("RAG_CHUNK_SIZE"),
                    ),
                    (
                        "chunk_overlap",
                        self.chunk_overlap.to_string(),
                        env_parsed_src::<usize>("RAG_CHUNK_OVERLAP"),
                    ),
                ],
            ),
            (
                "[Concurrency]",
                vec![
                    (
                        "max_concurrent_files",
                        self.max_concurrent_files.to_string(),
                        env_parsed_src::<usize>("RAG_MAX_CONCURRENT_FILES"),
                    ),
                    (
                        "embed_batch_size",
                        self.embed_batch_size.to_string(),
                        env_parsed_src::<usize>("RAG_BATCH_SIZE"),
                    ),
                    (
                        "max_concurrent_requests",
                        self.max_concurrent_requests.to_string(),
                        env_parsed_src::<usize>("RAG_MAX_CONCURRENT_REQUESTS"),
                    ),
                ],
            ),
            (
                "[Rescore]",
                vec![(
                    "oversample",
                    self.rescore_oversample.to_string(),
                    env_parsed_src::<usize>("RAG_RESCORE_OVERSAMPLE"),
                )],
            ),
            (
                "[Paths]",
                vec![
                    ("db_path", self.db_path.clone(), db_src),
                    ("resources_dir", resources_disp, self.resources_dir_source),
                    (
                        "tokenizer_path",
                        self.tokenizer_path.clone(),
                        self.tokenizer_path_source,
                    ),
                    (
                        "vec0_extension_path",
                        self.vec0_extension_path.clone(),
                        self.vec0_extension_path_source,
                    ),
                ],
            ),
        ];

        let key_w = sections
            .iter()
            .flat_map(|(_, rows)| rows.iter().map(|(k, _, _)| k.len()))
            .max()
            .unwrap_or_default();
        let val_w = sections
            .iter()
            .flat_map(|(_, rows)| rows.iter().map(|(_, v, _)| v.len()))
            .max()
            .unwrap_or_default();

        let mut out = String::from("Resolved configuration:");
        for (header, rows) in &sections {
            out.push_str("\n\n");
            out.push_str(header);
            for (key, value, source) in rows {
                let _ = write!(out, "\n  {key:<key_w$} = {value:<val_w$} [{source}]");
            }
        }
        out
    }

    fn validate(&self) -> Result<()> {
        // Hard-fail at 0: each of these panics at runtime, produces silent
        // empty results, or hangs the pipeline when left at its zero value.
        if self.chunk_size == 0 {
            bail!("RAG_CHUNK_SIZE must be > 0 (got 0)");
        }
        if self.embed_batch_size == 0 {
            bail!("RAG_BATCH_SIZE must be > 0 (got 0)");
        }
        if self.timeout_secs == 0 {
            bail!("RAG_TIMEOUT_SECS must be > 0 (got 0)");
        }
        if self.expand_timeout_secs == 0 {
            bail!("RAG_EXPAND_TIMEOUT_SECS must be > 0 (got 0)");
        }

        // v3.0: these were Option<usize>. Now plain usize with a default of
        // 2/3 — so 0 is always a "user explicitly set 0" case, not "unset".
        if self.max_concurrent_requests == 0 {
            bail!("RAG_MAX_CONCURRENT_REQUESTS must be > 0 (got 0)");
        }
        if self.rerank_min_candidates == 0 {
            bail!("RAG_RERANK_MIN_CANDIDATES must be > 0 (got 0)");
        }
        // 0 would make the coarse pass return 0 candidates (`k * 0`), so
        // every rescored query would come back empty. Hard-fail at startup.
        if self.rescore_oversample == 0 {
            bail!("RAG_RESCORE_OVERSAMPLE must be > 0 (got 0)");
        }
        // 0 silently returns "Found nothing relevant." for every query.
        // Very large values overflow k * 2 / k as i64 and hit sqlite-vec
        // errors; cap well above any realistic query while keeping the
        // bound safely representable.
        if self.rerank_candidates == 0 {
            bail!("RAG_RERANK_K must be > 0 (got 0)");
        }
        if self.rerank_candidates > 10_000 {
            bail!(
                "RAG_RERANK_K must be <= 10000 (got {})",
                self.rerank_candidates
            );
        }

        // Valid but usually a mistake; the chunker still works, it just
        // produces degenerate overlap. Warn loudly, don't fail.
        if self.chunk_overlap >= self.chunk_size {
            warn!(
                chunk_size = self.chunk_size,
                chunk_overlap = self.chunk_overlap,
                "chunk_overlap >= chunk_size — overlap will not fit in a chunk; \
                 expect repeated/empty chunks. Lower RAG_CHUNK_OVERLAP."
            );
        }

        // Not a hard-fail: `list-collections`, `delete-collection`,
        // `delete-documents`, and `query` don't need the tokenizer — only
        // ingest operations do. Those fail with a clear message at the
        // point of use (see `chunker::load_tokenizer`). We warn here so
        // the startup log reveals the misconfiguration before the first
        // ingest attempt.
        if !Path::new(&self.tokenizer_path).is_file() {
            warn!(
                tokenizer_path = %self.tokenizer_path,
                "tokenizer.json not found — ingest will fail. Since v2.4.2 it \
                 ships tracked at resources/tokenizer.json; a fresh clone \
                 should not hit this. Re-download with: curl -L \
                 https://huggingface.co/BAAI/bge-m3/resolve/main/tokenizer.json \
                 -o resources/tokenizer.json"
            );
        }

        if !self.vec0_extension_available() {
            bail!(
                "vec0 extension not found at '{}'. Since v2.4.2 it is gitignored \
         and must be downloaded into resources/extensions/ once (see \
         README §1), installed sqlite-vec system-wide, or pointed at \
         explicitly via RAG_VEC0_EXTENSION_PATH.",
                self.vec0_extension_path
            );
        }

        Ok(())
    }
}

// ===== env helpers =====

/// String env var. An empty value is treated as unset (mirrors the
/// `${VAR:-default}` semantics of the shipped `env` file), so
/// `RAG_EMBED_URL=` falls back to the compiled default instead of
/// silently producing an empty endpoint.
fn env_string(var: &str, default: &str) -> String {
    env_string_of(env::var(var).ok().as_deref(), default)
}

/// Pure core of [`env_string`] — split out so the empty-value rule is
/// unit-testable without mutating process-wide environment state.
fn env_string_of(raw: Option<&str>, default: &str) -> String {
    match raw {
        Some(v) if !v.is_empty() => v.to_string(),
        _ => default.to_string(),
    }
}

/// Source annotation for an [`env_string`] field.
fn env_string_src(var: &str) -> &'static str {
    env_string_src_of(env::var(var).ok().as_deref())
}

/// Pure core of [`env_string_src`].
fn env_string_src_of(raw: Option<&str>) -> &'static str {
    match raw {
        Some("") => "default (env empty)",
        Some(_) => "env",
        None => "default",
    }
}

fn env_nonempty(var: &str) -> Option<String> {
    env::var(var).ok().filter(|s| !s.is_empty())
}

fn env_path(var: &str) -> Option<PathBuf> {
    env::var(var)
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

/// Source annotation for an [`env_parse`] field: `env` only when the
/// variable was present *and* parsed; `default (env invalid)` when a
/// present value was rejected and the default is what actually took
/// effect. Claiming `env` for a rejected value would be a lie in the
/// diagnostics dump.
fn env_parsed_src<T: std::str::FromStr>(var: &str) -> &'static str {
    env_parsed_src_of::<T>(env::var(var).ok().as_deref())
}

/// Pure core of [`env_parsed_src`] — split out so the invalid-value rule
/// is unit-testable without mutating process-wide environment state.
fn env_parsed_src_of<T: std::str::FromStr>(raw: Option<&str>) -> &'static str {
    match raw {
        Some(v) if v.parse::<T>().is_ok() => "env",
        Some(_) => "default (env invalid)",
        None => "default",
    }
}

/// Parse an env var, falling back to `default` if missing *or* invalid.
/// Invalid values emit a `warn!` so silent fallbacks are impossible.
fn env_parse<T>(var: &str, default: T) -> T
where
    T: std::str::FromStr + std::fmt::Display + Copy,
{
    match env::var(var) {
        Ok(s) => {
            if let Ok(v) = s.parse::<T>() {
                v
            } else {
                warn!(
                    var,
                    value = %s,
                    default = %default,
                    "Invalid env value; using default"
                );
                default
            }
        }
        Err(_) => default,
    }
}

// ===== resource resolution =====

/// Locate the bundled `resources/` directory. Resolution order:
///   1. `$RAG_RESOURCES_DIR` — explicit override.
///   2. `<dir of current_exe>/resources` — installed binary.
///   3. `<crate root>/resources` — `cargo run` from a checkout.
fn resources_dir() -> Option<PathBuf> {
    resources_dir_with_source().0
}

/// [`resources_dir`] plus the step of the resolution chain that matched,
/// for the provenance column of `describe()`.
fn resources_dir_with_source() -> (Option<PathBuf>, &'static str) {
    if let Some(dir) = env_path("RAG_RESOURCES_DIR") {
        return (Some(dir), "env RAG_RESOURCES_DIR");
    }
    if let Ok(exe) = env::current_exe()
        && let Some(parent) = exe.parent()
    {
        let candidate = parent.join("resources");
        if candidate.is_dir() {
            return (Some(candidate), "exe-dir/resources");
        }
    }
    let candidate = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("resources");
    if candidate.is_dir() {
        return (Some(candidate), "crate-root/resources");
    }
    (None, "none (not found)")
}

/// Resolve the tokenizer path. Priority:
/// 1. `RAG_TOKENIZER_PATH` — explicit override (used as-is, even if missing).
/// 2. `<resources>/tokenizer.json` — new canonical location.
/// 3. `./tokenizer.json` — pre-move checkout.
/// 4. `<config_dir>/rag-server/tokenizer.json` — legacy installed layout.
fn resolve_tokenizer_path_with_source(base_dir: &Path) -> (PathBuf, &'static str) {
    if let Some(p) = env_path("RAG_TOKENIZER_PATH") {
        return (p, "env RAG_TOKENIZER_PATH");
    }
    if let Some(dir) = resources_dir() {
        let p = dir.join(DEFAULT_TOKENIZER_FILENAME);
        if p.is_file() {
            return (p, "resources dir");
        }
    }
    let cwd = PathBuf::from(DEFAULT_TOKENIZER_FILENAME);
    if cwd.is_file() {
        return (cwd, "cwd");
    }
    (
        base_dir.join(DEFAULT_TOKENIZER_FILENAME),
        "config dir (fallback)",
    )
}

/// Resolve the vec0 extension path.
///
/// Public — `db.rs` calls this so it does not have to thread `Config` in.
///
/// Order:
/// 1. `RAG_VEC0_EXTENSION_PATH` — explicit override (new name).
/// 2. `SQLITE_VEC_PATH` — legacy override (the name `db.rs` used).
/// 3. `<resources>/extensions/vec0.{so,dylib,dll}` — canonical bundled location.
/// 4. `./extensions/vec0.{so,dylib,dll}` — legacy CWD-relative checkout.
/// 5. `"vec0"` — let the system dynamic loader find a system-installed copy.
pub fn resolve_vec0_extension_path() -> String {
    resolve_vec0_extension_path_with_source().0
}

/// [`resolve_vec0_extension_path`] plus the step of the resolution chain
/// that matched, for the provenance column of `describe()`.
fn resolve_vec0_extension_path_with_source() -> (String, &'static str) {
    for var in ["RAG_VEC0_EXTENSION_PATH", "SQLITE_VEC_PATH"] {
        if let Ok(path) = env::var(var)
            && !path.is_empty()
        {
            let source = if var == "RAG_VEC0_EXTENSION_PATH" {
                "env RAG_VEC0_EXTENSION_PATH"
            } else {
                "env SQLITE_VEC_PATH (legacy alias)"
            };
            return (path, source);
        }
    }
    if let Some(dir) = resources_dir()
        && let Some(path) = find_vec0_in(&dir.join(VEC0_EXTENSION_SUBDIR))
    {
        return (path, "resources dir");
    }
    if let Some(path) = find_vec0_in(Path::new(VEC0_EXTENSION_SUBDIR)) {
        return (path, "./extensions");
    }
    (VEC0_SYSTEM_LOADER.to_string(), "system loader")
}

fn find_vec0_in(dir: &Path) -> Option<String> {
    let p = dir.join(vec0_extension_filename());
    if p.is_file() {
        Some(p.to_string_lossy().into_owned())
    } else {
        None
    }
}

const fn vec0_extension_filename() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "vec0.dylib"
    }
    #[cfg(windows)]
    {
        "vec0.dll"
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        "vec0.so"
    }
}

#[cfg(test)]
impl Config {
    /// Test-only `Config` with all fields populated and no dependence on
    /// env vars. `expand_url` points at an unreachable port so expander
    /// tests don't need a running server. Construct via `mut cfg =
    /// Config::test_default(); cfg.field = override;` in tests.
    pub fn test_default() -> Self {
        Self {
            db_path: ":memory:".to_string(),
            tokenizer_path: "/nonexistent".to_string(),
            vec0_extension_path: "vec0".to_string(),
            resources_dir: "/nonexistent/resources".to_string(),
            resources_dir_source: "test",
            tokenizer_path_source: "test",
            vec0_extension_path_source: "test",
            embed_url: "http://127.0.0.1:1/v1/embeddings".to_string(),
            rerank_url: "http://127.0.0.1:1/rerank".to_string(),
            expand_url: "http://127.0.0.1:1/not-here".to_string(),
            expand_model: "test".to_string(),
            embed_model: "test".to_string(),
            rerank_model: "test".to_string(),
            chunk_size: 512,
            chunk_overlap: 75,
            embed_batch_size: 8,
            rerank_candidates: 5,
            timeout_secs: 1,
            expand_timeout_secs: 1,
            rerank_min_score: 0.3,
            max_concurrent_files: 4,
            max_concurrent_requests: 2,
            rerank_min_candidates: 3,
            embed_max_retries: 0,
            rescore_oversample: 8,
            expand_auth_token: None,
            http_pool_max_idle_per_host: 10,
            http_pool_idle_timeout_secs: 30,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Config;

    #[test]
    fn describe_prints_rerank_min_candidates_not_max_concurrent_requests() {
        let mut cfg = Config::test_default();
        cfg.rerank_min_candidates = 7;
        cfg.max_concurrent_requests = 9;
        let out = cfg.describe();
        let line = out
            .lines()
            .find(|l| l.contains("min_candidates"))
            .expect("min_candidates line");
        assert!(line.contains("= 7"), "unexpected line: {line}");
    }

    #[test]
    fn describe_columns_align_even_with_arg_long_value() {
        let mut cfg = Config::test_default();
        cfg.db_path = "/home/someone/.config/rag-server/backups/2027-01-01-pre-upgrade/vectors.db"
            .to_string();
        let out = cfg.describe();
        // Every `key = value [source]` line puts its `[source]` marker in
        // the same column; a long path widens the table rather than
        // shifting its own marker right.
        let columns: Vec<usize> = out
            .lines()
            .filter(|l| l.starts_with("  ") && l.contains(" = "))
            .map(|l| l.rfind(" [").expect("source marker"))
            .collect();
        assert!(columns.len() > 20, "expected the full table: {out}");
        assert!(
            columns.iter().all(|c| *c == columns[0]),
            "misaligned source markers: {columns:?}\n{out}"
        );
    }

    #[test]
    fn describe_shows_path_resolution_provenance() {
        let mut cfg = Config::test_default();
        cfg.resources_dir = "/home/someone/.config/rag-server/resources".to_string();
        cfg.resources_dir_source = "env RAG_RESOURCES_DIR";
        cfg.tokenizer_path_source = "resources dir";
        cfg.vec0_extension_path_source = "system loader";
        let out = cfg.describe();
        assert!(out.contains("[env RAG_RESOURCES_DIR]"), "{out}");
        assert!(out.contains("[resources dir]"), "{out}");
        assert!(out.contains("[system loader]"), "{out}");
        // The old meaningless marker is gone from the path rows.
        assert!(
            !out.lines()
                .filter(|l| l.contains("_path"))
                .any(|l| l.trim_end().ends_with("[-]")),
            "path rows still carry an uninformative marker:\n{out}"
        );
    }

    #[test]
    fn env_string_treats_empty_value_as_unset() {
        use super::{env_string_of, env_string_src_of};
        // Matches the `${VAR:-default}` semantics of the shipped env file:
        // an empty export must not become an empty endpoint.
        assert_eq!(env_string_of(Some(""), "fallback"), "fallback");
        assert_eq!(env_string_of(None, "fallback"), "fallback");
        assert_eq!(env_string_of(Some("http://x"), "fallback"), "http://x");
        assert_eq!(env_string_src_of(Some("")), "default (env empty)");
        assert_eq!(env_string_src_of(None), "default");
        assert_eq!(env_string_src_of(Some("v")), "env");
    }

    #[test]
    fn env_source_annotation_never_claims_env_for_a_rejected_value() {
        use super::env_parsed_src_of;
        assert_eq!(
            env_parsed_src_of::<usize>(Some("abc")),
            "default (env invalid)"
        );
        assert_eq!(
            env_parsed_src_of::<usize>(Some("")),
            "default (env invalid)"
        );
        assert_eq!(env_parsed_src_of::<usize>(Some("512")), "env");
        assert_eq!(env_parsed_src_of::<usize>(None), "default");
        assert_eq!(env_parsed_src_of::<f64>(Some("0.3")), "env");
    }

    #[test]
    fn validate_rejects_zero_and_huge_rerank_candidates() {
        let mut cfg = Config::test_default();
        cfg.rerank_candidates = 0;
        assert!(cfg.validate().is_err());
        cfg.rerank_candidates = 10_001;
        assert!(cfg.validate().is_err());
        cfg.rerank_candidates = 10_000;
        assert!(cfg.validate().is_ok());
    }
}
