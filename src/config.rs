use anyhow::{Result, bail};
use dirs::config_dir;
use std::env;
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
        let tokenizer_path = resolve_tokenizer_path(&base_dir);
        let vec0_extension_path = resolve_vec0_extension_path();

        let cfg = Self {
            db_path: db_path.to_string_lossy().into_owned(),
            tokenizer_path: tokenizer_path.to_string_lossy().into_owned(),
            vec0_extension_path,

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
    /// source annotations (`env` if the underlying env var was set,
    /// `default` otherwise). Auth tokens are shown as `<set>`/`<unset>`
    /// — never printed. Useful for diagnosing "why can't I connect to
    /// my backend?" — the `RUST_LOG=info` startup line shows paths but
    /// not endpoints or models.
    ///
    /// Consumed by the `config` CLI subcommand and the `config_dump` MCP
    /// tool. Every field of [`Config`] is printed — if you add a field
    /// to the struct, add it here too (the unit-less `describe` tests
    /// would not catch a missing line, so this doc comment is the
    /// contract).
    ///
    /// Value column is padded to 60 chars — enough for the longest
    /// resolved path on a standard install. If a value exceeds 60 the
    /// `[source]` marker on that line shifts right but the rest of the
    /// columns stay aligned.
    #[must_use]
    #[allow(clippy::vec_init_then_push)]
    pub fn describe(&self) -> String {
        // Imperative Vec::new() + push() rather than `vec![...]` for
        // readability: 50+ pushes interleaved with section headers and
        // blank-line separators. A vec! literal would be one 50-line
        // expression where inserting a new field (or a future
        // conditional line) is awkward. clippy prefers the literal
        // form; this opts out.
        let env_set = |var: &str| env::var(var).is_ok();
        let src = |var: &str| if env_set(var) { "env" } else { "default" };

        let fmt_line = |k: &str, v: &str, s: &str| format!("  {k:<28} = {v:<60} [{s}]");
        let tok_disp = |v: &Option<String>| {
            if v.is_some() {
                "<set>".to_string()
            } else {
                "<unset>".to_string()
            }
        };

        let mut lines: Vec<String> = Vec::new();
        lines.push("Resolved configuration:".to_string());

        lines.push(String::new());
        lines.push("[HTTP pool]".to_string());
        lines.push(fmt_line(
            "max_idle_per_host",
            &self.http_pool_max_idle_per_host.to_string(),
            src("RAG_HTTP_POOL_MAX_IDLE_PER_HOST"),
        ));
        lines.push(fmt_line(
            "idle_timeout_secs",
            &self.http_pool_idle_timeout_secs.to_string(),
            src("RAG_HTTP_POOL_IDLE_TIMEOUT_SECS"),
        ));

        lines.push(String::new());
        lines.push("[Embed]".to_string());
        lines.push(fmt_line("url", &self.embed_url, src("RAG_EMBED_URL")));
        lines.push(fmt_line("model", &self.embed_model, src("RAG_EMBED_MODEL")));
        lines.push(fmt_line(
            "max_retries",
            &self.embed_max_retries.to_string(),
            src("RAG_EMBED_MAX_RETRIES"),
        ));

        lines.push(String::new());
        lines.push("[Rerank]".to_string());
        lines.push(fmt_line("url", &self.rerank_url, src("RAG_RERANK_URL")));
        lines.push(fmt_line(
            "model",
            &self.rerank_model,
            src("RAG_RERANK_MODEL"),
        ));
        lines.push(fmt_line(
            "k",
            &self.rerank_candidates.to_string(),
            src("RAG_RERANK_K"),
        ));
        lines.push(fmt_line(
            "min_score",
            &self.rerank_min_score.to_string(),
            src("RAG_RERANK_MIN_SCORE"),
        ));
        lines.push(fmt_line(
            "min_candidates",
            &self.rerank_min_candidates.to_string(),
            src("RAG_RERANK_MIN_CANDIDATES"),
        ));

        lines.push(String::new());
        lines.push("[Expand]".to_string());
        lines.push(fmt_line("url", &self.expand_url, src("RAG_EXPAND_URL")));
        lines.push(fmt_line(
            "model",
            &self.expand_model,
            src("RAG_EXPAND_MODEL"),
        ));
        lines.push(fmt_line(
            "auth_token",
            &tok_disp(&self.expand_auth_token),
            "-",
        ));

        lines.push(String::new());
        lines.push("[Timeouts]".to_string());
        lines.push(fmt_line(
            "http_timeout_secs",
            &self.timeout_secs.to_string(),
            src("RAG_TIMEOUT_SECS"),
        ));
        lines.push(fmt_line(
            "expand_timeout_secs",
            &self.expand_timeout_secs.to_string(),
            src("RAG_EXPAND_TIMEOUT_SECS"),
        ));

        lines.push(String::new());
        lines.push("[Chunking]".to_string());
        lines.push(fmt_line(
            "chunk_size",
            &self.chunk_size.to_string(),
            src("RAG_CHUNK_SIZE"),
        ));
        lines.push(fmt_line(
            "chunk_overlap",
            &self.chunk_overlap.to_string(),
            src("RAG_CHUNK_OVERLAP"),
        ));

        lines.push(String::new());
        lines.push("[Concurrency]".to_string());
        lines.push(fmt_line(
            "max_concurrent_files",
            &self.max_concurrent_files.to_string(),
            src("RAG_MAX_CONCURRENT_FILES"),
        ));
        lines.push(fmt_line(
            "embed_batch_size",
            &self.embed_batch_size.to_string(),
            src("RAG_BATCH_SIZE"),
        ));
        lines.push(fmt_line(
            "max_concurrent_requests",
            &self.max_concurrent_requests.to_string(),
            src("RAG_MAX_CONCURRENT_REQUESTS"),
        ));

        lines.push(String::new());
        lines.push("[Rescore]".to_string());
        lines.push(fmt_line(
            "oversample",
            &self.rescore_oversample.to_string(),
            src("RAG_RESCORE_OVERSAMPLE"),
        ));

        lines.push(String::new());
        lines.push("[Paths]".to_string());
        lines.push(fmt_line("db_path", &self.db_path, src("RAG_DB_PATH")));
        lines.push(fmt_line("tokenizer_path", &self.tokenizer_path, "-"));
        lines.push(fmt_line(
            "vec0_extension_path",
            &self.vec0_extension_path,
            "-",
        ));

        lines.join("\n")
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

fn env_string(var: &str, default: &str) -> String {
    env::var(var).unwrap_or_else(|_| default.to_string())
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
    if let Some(dir) = env_path("RAG_RESOURCES_DIR") {
        return Some(dir);
    }
    if let Ok(exe) = env::current_exe()
        && let Some(parent) = exe.parent()
    {
        let candidate = parent.join("resources");
        if candidate.is_dir() {
            return Some(candidate);
        }
    }
    let candidate = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("resources");
    if candidate.is_dir() {
        return Some(candidate);
    }
    None
}

/// Resolve the tokenizer path. Priority:
/// 1. `RAG_TOKENIZER_PATH` — explicit override (used as-is, even if missing).
/// 2. `<resources>/tokenizer.json` — new canonical location.
/// 3. `./tokenizer.json` — pre-move checkout.
/// 4. `<config_dir>/rag-server/tokenizer.json` — legacy installed layout.
fn resolve_tokenizer_path(base_dir: &Path) -> PathBuf {
    if let Some(p) = env_path("RAG_TOKENIZER_PATH") {
        return p;
    }
    if let Some(dir) = resources_dir() {
        let p = dir.join(DEFAULT_TOKENIZER_FILENAME);
        if p.is_file() {
            return p;
        }
    }
    let cwd = PathBuf::from(DEFAULT_TOKENIZER_FILENAME);
    if cwd.is_file() {
        return cwd;
    }
    base_dir.join(DEFAULT_TOKENIZER_FILENAME)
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
    for var in ["RAG_VEC0_EXTENSION_PATH", "SQLITE_VEC_PATH"] {
        if let Ok(path) = env::var(var)
            && !path.is_empty()
        {
            return path;
        }
    }
    if let Some(dir) = resources_dir()
        && let Some(path) = find_vec0_in(&dir.join(VEC0_EXTENSION_SUBDIR))
    {
        return path;
    }
    if let Some(path) = find_vec0_in(Path::new(VEC0_EXTENSION_SUBDIR)) {
        return path;
    }
    VEC0_SYSTEM_LOADER.to_string()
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
