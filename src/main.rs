#![allow(
    // Casts: all in this crate are bounded by the caller's own inputs.
    // `i as i64` for chunk index (n_chunks < i64::MAX always), `k as i64`
    // for LIMIT (k comes from a usize argument), u128→u64 millis (post-1970
    // process uptime), f64↔f32 for embedding precision (source is f32),
    // usize→f64 for progress-bar math. `try_from` + `unwrap` would only
    // add noise. `cast_lossless` (f32→f64) is still fixed by clippy.
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,

    // Structural: splitting these functions would hurt readability more
    // than it helps. `list_tools` in particular is a flat data table.
    clippy::too_many_lines,
    clippy::type_complexity,

    // Passing `Vec<f32>` by value so the callee owns it is deliberate —
    // the caller builds it fresh and does not reuse it. Changing to
    // `&[f32]` would force `.to_owned()` at every callsite.
    clippy::needless_pass_by_value,
)]

mod cache;
mod chunker;
mod config;
mod db;
mod embedder;
mod expander;
mod extractor;
mod reranker;
mod tools;

use clap::{Parser, Subcommand};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::mpsc;
use tracing::{Instrument, debug, info, warn};
use tracing_subscriber::{EnvFilter, fmt};

use crate::config::Config;
use crate::db::Db;
use crate::tools::{
    AddDocumentsArgs, CreateCollectionArgs, DeleteCollectionArgs, DeleteDocumentsArgs,
    EnableRescoreArgs, IngestDirectoryArgs, IngestFileArgs, PruneGenerationsArgs, QueryArgs,
    RollbackDocumentArgs, add_documents, call_tool, create_collection, delete_collection,
    delete_documents, enable_rescore, ingest_directory, ingest_file, list_collections, list_tools,
    prune_generations, query, rollback_document,
};

#[derive(Parser)]
#[command(name = "rag-server")]
#[command(about = "Sovereign Rust RAG Server with local embedding and reranking")]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    #[command(about = "Create a new collection")]
    CreateCollection(CreateCollectionArgs),
    #[command(about = "Index a single file")]
    IngestFile(IngestFileArgs),
    #[command(about = "Index all files in a directory")]
    IngestDirectory(IngestDirectoryArgs),
    #[command(about = "Index raw text strings directly (no file on disk)")]
    AddDocuments(AddDocumentsArgs),
    #[command(about = "Search a collection")]
    Query(QueryArgs),
    #[command(about = "List all collections")]
    ListCollections,
    #[command(about = "Remove documents from a collection")]
    DeleteDocuments(DeleteDocumentsArgs),
    #[command(about = "Delete an entire collection")]
    DeleteCollection(DeleteCollectionArgs),
    #[command(about = "Enable int8 rescore for an existing collection (v2.6.0+)")]
    EnableRescore(EnableRescoreArgs),
    #[command(about = "Clear cache")]
    ClearCache,
    #[command(about = "Print the fully resolved configuration with source annotations")]
    Config,
    #[command(about = "Roll back a document to a previous generation (v2.9.0+)")]
    RollbackDocument(RollbackDocumentArgs),
    #[command(about = "Prune old generations from a collection (v2.9.0+)")]
    PruneGenerations(PruneGenerationsArgs),
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Logs MUST go to stderr — stdout is the JSON-RPC transport.
    // `println!` on stdout is line-buffered, so every JSON-RPC response is
    // flushed automatically; any stray log line on stdout would corrupt
    // the protocol.
    fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("rag_server_mcp=debug,info")),
        )
        .with_writer(std::io::stderr)
        .with_target(false)
        .init();

    // `JoinError`'s Display impl shows the panic payload but not the
    // source location — record it here so a panic in a tool has an
    // actionable file:line:col in stderr.
    std::panic::set_hook(Box::new(|info| {
        let location = info.location().map_or_else(
            || "<unknown>".to_string(),
            |l| format!("{}:{}:{}", l.file(), l.line(), l.column()),
        );
        let payload = info
            .payload()
            .downcast_ref::<&str>()
            .map(std::string::ToString::to_string)
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "<non-string panic payload>".to_string());
        eprintln!("[PANIC] {location}: {payload}");
    }));

    let cli = Cli::parse();
    if let Some(command) = cli.command {
        run_cli(command).await?;
    } else {
        run_server().await?;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum ShutdownReason {
    Interrupt,
    Terminate,
}

/// Resolve on SIGINT (all platforms) or SIGTERM (Unix). Returns which
/// signal fired so the caller can log it.
async fn wait_for_shutdown_signal() -> ShutdownReason {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        match signal(SignalKind::terminate()) {
            Ok(mut sigterm) => tokio::select! {
                _ = tokio::signal::ctrl_c() => ShutdownReason::Interrupt,
                _ = sigterm.recv() => ShutdownReason::Terminate,
            },
            Err(e) => {
                warn!(
                    error = %e,
                    "Failed to install SIGTERM handler; falling back to SIGINT only"
                );
                let _ = tokio::signal::ctrl_c().await;
                ShutdownReason::Interrupt
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
        ShutdownReason::Interrupt
    }
}

/// Maximum size of one JSON-RPC request line (1 MiB). Lines are buffered
/// whole before parsing; without a bound a client could stream an
/// unbounded line and exhaust server memory.
const MAX_REQUEST_LINE_BYTES: usize = 1024 * 1024;

/// Latest MCP protocol revision implemented by this server. Requests that
/// do not negotiate a legacy revision (including stateless clients that
/// never send `initialize`) are answered against this revision.
const MCP_PROTOCOL_VERSION: &str = "2026-07-28";

/// Legacy protocol revisions still honoured for stateful clients. An
/// `initialize` request that explicitly asks for one of these gets it
/// echoed back, so pre-2026 clients keep the revision they negotiated.
const LEGACY_PROTOCOL_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];

/// `serverInfo.name` advertised in `initialize` and `server/discover`.
const SERVER_INFO_NAME: &str = "rag-server-mcp";

/// `resultType` value for a successfully completed MCP 2026-07-28 result.
const RESULT_TYPE_COMPLETE: &str = "complete";

/// Natural-language guidance returned by `server/discover`.
const DISCOVER_INSTRUCTIONS: &str = "Local RAG server over stdio. Call list_collections to see \
     available collections, then query with a collection name for hybrid vector + BM25 retrieval \
     and cross-encoder reranking. Ingest files with ingest_file or ingest_directory.";

/// Pick the protocol revision to answer with. Legacy revisions are echoed
/// only when the client explicitly names one; anything else (including no
/// version at all, as in stateless 2026-07-28 dispatch) gets the current
/// revision.
fn negotiate_protocol_version(requested: Option<&str>) -> &'static str {
    requested
        .and_then(|v| LEGACY_PROTOCOL_VERSIONS.iter().copied().find(|&c| c == v))
        .unwrap_or(MCP_PROTOCOL_VERSION)
}

fn server_capabilities() -> Value {
    json!({ "tools": {} })
}

fn server_info() -> Value {
    json!({
        "name": SERVER_INFO_NAME,
        "version": env!("CARGO_PKG_VERSION")
    })
}

/// `initialize` result. Stateless clients skip this entirely; stateful
/// clients still get a full, version-negotiated handshake.
fn initialize_result(req: &Value) -> Value {
    let requested = req["params"]["protocolVersion"].as_str();
    json!({
        "protocolVersion": negotiate_protocol_version(requested),
        "capabilities": server_capabilities(),
        "serverInfo": server_info()
    })
}

/// `server/discover` result (MCP 2026-07-28): the stateless equivalent of
/// an `initialize` response — no session state implied.
///
/// The wire shape is `DiscoverResult`, which extends `CacheableResult`:
/// `resultType` plus `supportedVersions` (a list, not a single
/// `protocolVersion` — clients pick from it for subsequent requests),
/// `capabilities`, `instructions`, `ttlMs` and `cacheScope`. Server
/// identity travels in `_meta` under `io.modelcontextprotocol/serverInfo`.
/// Answering with the `InitializeResult` shape instead makes typed clients
/// deserialise it as an `initialize` response and reject the handshake.
fn discover_result() -> Value {
    json!({
        "resultType": RESULT_TYPE_COMPLETE,
        "supportedVersions": [MCP_PROTOCOL_VERSION],
        "capabilities": server_capabilities(),
        "instructions": DISCOVER_INSTRUCTIONS,
        "ttlMs": 0,
        "cacheScope": "public",
        "_meta": { "io.modelcontextprotocol/serverInfo": server_info() }
    })
}

/// Extract the optional MCP 2026-07-28 `_meta` client hints from a
/// request's `params`. Missing or malformed keys are tolerated and yield
/// `None` — they only feed debug tracing, never dispatch.
fn meta_client_info(req: &Value) -> (Option<&str>, Option<&str>) {
    let meta = &req["params"]["_meta"];
    let client_name = meta["io.modelcontextprotocol/clientInfo"]["name"].as_str();
    let protocol_version = meta["io.modelcontextprotocol/protocolVersion"].as_str();
    (client_name, protocol_version)
}

/// Outcome of dispatching one JSON-RPC request, before any I/O.
///
/// Split out from the stdin loop so the protocol layer — stateless-first
/// dispatch, legacy `initialize`, `server/discover`, notifications — can
/// be unit-tested without spawning a server or opening a database.
#[derive(Debug)]
enum Dispatch {
    /// Nothing to write to stdout (notifications, unknown notifications).
    Silent,
    /// A complete JSON-RPC response ready to frame onto stdout.
    Respond(Value),
    /// A tool invocation for the async tool path.
    ToolCall {
        name: String,
        args: Value,
        id: Value,
        is_notification: bool,
    },
}

fn respond_or_silent(is_notification: bool, id: Value, result: Value) -> Dispatch {
    if is_notification {
        Dispatch::Silent
    } else {
        Dispatch::Respond(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": result
        }))
    }
}

/// Dispatch a parsed JSON-RPC request.
///
/// Stateless-first: `tools/list`, `tools/call`, `server/discover` and
/// `ping` all work on the very first message, with no prior `initialize`
/// or `notifications/initialized`. Legacy stateful clients keep working
/// because `initialize` is still answered (with version negotiation) and
/// `notifications/*` are accepted as silent no-ops.
fn dispatch(req: &Value) -> Dispatch {
    let method = req["method"].as_str().unwrap_or("");
    // JSON-RPC 2.0 §4.1: notifications are requests without an `id`
    // member. They never receive a response.
    let is_notification = req.get("id").is_none();
    let id = req.get("id").cloned().unwrap_or(Value::Null);

    match method {
        "initialize" => {
            if is_notification {
                Dispatch::Silent
            } else {
                Dispatch::Respond(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": initialize_result(req)
                }))
            }
        }
        "server/discover" => respond_or_silent(is_notification, id, discover_result()),
        "ping" => respond_or_silent(is_notification, id, json!({})),
        "tools/list" => respond_or_silent(is_notification, id, json!({ "tools": list_tools() })),
        "tools/call" => Dispatch::ToolCall {
            name: req["params"]["name"].as_str().unwrap_or("").to_string(),
            args: req["params"]["arguments"].clone(),
            id,
            is_notification,
        },
        // `notifications/initialized` and any other `notifications/*` are
        // accepted as no-ops with no stdout output.
        m if m.starts_with("notifications/") => Dispatch::Silent,
        other => {
            if is_notification {
                Dispatch::Silent
            } else {
                // JSON-RPC 2.0 §5.1: unknown method with an id → -32601.
                Dispatch::Respond(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": {
                        "code": -32601,
                        "message": format!("Method not found: {other}")
                    }
                }))
            }
        }
    }
}

#[derive(Debug)]
enum StdinLine {
    Line(Vec<u8>),
    TooLong,
    Eof,
}

/// Read one `\n`-terminated line from stdin as raw bytes, bounded to
/// `MAX_REQUEST_LINE_BYTES`. Returns `StdinLine::Eof` at EOF. Reading
/// bytes (rather than `.lines()` which decodes UTF-8 and errors) lets the
/// caller answer a malformed or oversized line with a JSON-RPC parse
/// error instead of exiting the server. An oversized line is consumed and
/// discarded up to its newline so the next request is read cleanly.
async fn read_stdin_line<R: tokio::io::AsyncBufRead + Unpin>(
    stdin: &mut R,
) -> std::io::Result<StdinLine> {
    let mut buf = Vec::new();
    loop {
        let chunk = stdin.fill_buf().await?;
        if chunk.is_empty() {
            return Ok(if buf.is_empty() {
                StdinLine::Eof
            } else {
                StdinLine::Line(buf)
            });
        }
        let newline = chunk.iter().position(|&b| b == b'\n');
        let take = newline.map_or(chunk.len(), |pos| pos + 1);
        if buf.len() + take > MAX_REQUEST_LINE_BYTES {
            stdin.consume(take);
            if newline.is_some() {
                // The current chunk already contained the terminating
                // newline; it has been consumed above, so the stream is
                // positioned at the start of the next request.
                return Ok(StdinLine::TooLong);
            }
            loop {
                let rest = stdin.fill_buf().await?;
                if rest.is_empty() {
                    return Ok(StdinLine::TooLong);
                }
                if let Some(pos) = rest.iter().position(|&b| b == b'\n') {
                    stdin.consume(pos + 1);
                    return Ok(StdinLine::TooLong);
                }
                let n = rest.len();
                stdin.consume(n);
            }
        }
        let done = newline.is_some();
        buf.extend_from_slice(&chunk[..take]);
        stdin.consume(take);
        if done {
            return Ok(StdinLine::Line(buf));
        }
    }
}

/// Truncate an error message to 512 characters (UTF-8 safe) so a giant
/// SQL error echoed from SQLite cannot bloat JSON-RPC responses/logs.
fn truncate_error_message(s: &str) -> String {
    const MAX_CHARS: usize = 512;
    if s.chars().count() <= MAX_CHARS {
        return s.to_string();
    }
    let mut out: String = s.chars().take(MAX_CHARS).collect();
    out.push_str("… [truncated]");
    out
}

async fn run_server() -> anyhow::Result<()> {
    let cfg = Arc::new(Config::from_env()?);
    let db = Arc::new(Mutex::new(Db::new(&cfg.db_path)?));

    let client = Arc::new(
        reqwest::Client::builder()
            .timeout(Duration::from_secs(cfg.timeout_secs))
            .pool_max_idle_per_host(cfg.http_pool_max_idle_per_host)
            .pool_idle_timeout(Duration::from_secs(cfg.http_pool_idle_timeout_secs))
            .build()?,
    );

    info!(
        db = %cfg.db_path,
        tokenizer = %cfg.tokenizer_path,
        embed_url = %cfg.embed_url,
        rerank_url = %cfg.rerank_url,
        expand_url = %cfg.expand_url,
        timeout_secs = cfg.timeout_secs,
        pool_max_idle_per_host = cfg.http_pool_max_idle_per_host,
        pool_idle_timeout_secs = cfg.http_pool_idle_timeout_secs,
        "Sovereign Rust RAG Server listening on stdio"
    );

    // Serialized JSON-RPC responses. A dedicated writer task drains this
    // channel, so no two tasks can interleave bytes on stdout.
    let (resp_tx, mut resp_rx) = mpsc::channel::<String>(64);

    let writer_handle = tokio::spawn(async move {
        let mut stdout = tokio::io::stdout();
        while let Some(frame) = resp_rx.recv().await {
            if stdout.write_all(frame.as_bytes()).await.is_err() {
                break;
            }
            if stdout.write_all(b"\n").await.is_err() {
                break;
            }
            let _ = stdout.flush().await;
        }
    });

    let mut stdin = BufReader::new(tokio::io::stdin());

    // Broadcast channel: one signal task fans out to every select that
    // needs to preempt (outer loop + inner tools/call).
    let (shutdown_tx, _) = tokio::sync::broadcast::channel::<ShutdownReason>(1);
    let shutdown_tx_sig = shutdown_tx.clone();
    tokio::spawn(async move {
        let reason = wait_for_shutdown_signal().await;
        let _ = shutdown_tx_sig.send(reason);
    });
    let mut shutdown_rx = shutdown_tx.subscribe();
    let mut shutdown_rx_inner = shutdown_tx.subscribe();

    loop {
        let req_text = tokio::select! {
            biased;
            reason = shutdown_rx.recv() => {
                match reason {
                    Ok(r) => info!(?r, "Shutdown signal received"),
                    Err(e) => info!(error = %e, "Shutdown channel closed"),
                }
                break;
            }
            line = read_stdin_line(&mut stdin) => match line {
                Ok(StdinLine::Line(bytes)) => match std::str::from_utf8(&bytes) {
                    Ok(s) => {
                        let trimmed = s.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        trimmed.to_string()
                    }
                    Err(e) => {
                        warn!(
                            error = %e,
                            "Invalid UTF-8 request line — returning parse error"
                        );
                        let resp = json!({
                            "jsonrpc": "2.0",
                            "id": Value::Null,
                            "error": {
                                "code": -32700,
                                "message": "Parse error: request line is not valid UTF-8"
                            }
                        });
                        let _ = resp_tx.send(resp.to_string()).await;
                        continue;
                    }
                },
                Ok(StdinLine::TooLong) => {
                    warn!(
                        max_bytes = MAX_REQUEST_LINE_BYTES,
                        "JSON-RPC request line exceeds size limit — returning parse error"
                    );
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": Value::Null,
                        "error": {
                            "code": -32700,
                            "message": format!(
                                "Parse error: request line exceeds {MAX_REQUEST_LINE_BYTES} bytes"
                            )
                        }
                    });
                    let _ = resp_tx.send(resp.to_string()).await;
                    continue;
                }
                Ok(StdinLine::Eof) => break,
                Err(e) => {
                    warn!(error = %e, "Failed reading stdin");
                    break;
                }
            },
        };

        let req: Value = match serde_json::from_str(&req_text) {
            Ok(v) => v,
            Err(e) => {
                // JSON-RPC 2.0 §5.1: parse errors return -32700 with id=null.
                warn!(error = %e, "Malformed JSON-RPC line — returning parse error");
                let resp = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": {
                        "code": -32700,
                        "message": format!("Parse error: {e}")
                    }
                });
                let _ = resp_tx.send(resp.to_string()).await;
                continue;
            }
        };

        let method = req["method"].as_str().unwrap_or("");
        // JSON-RPC 2.0 §4.1: notifications are requests without an `id`
        // member. They never receive a response.
        let is_notification = req.get("id").is_none();
        let (client_name, client_protocol) = meta_client_info(&req);
        debug!(
            method,
            is_notification,
            client = client_name.unwrap_or(""),
            protocol_version = client_protocol.unwrap_or(""),
            "Received JSON-RPC request"
        );

        match dispatch(&req) {
            Dispatch::Silent => {
                if method == "notifications/initialized" {
                    info!(
                        client = client_name.unwrap_or(""),
                        protocol_version = client_protocol.unwrap_or(""),
                        "Client completed MCP initialization handshake"
                    );
                } else {
                    debug!(method, "Ignoring notification (no response)");
                }
            }
            Dispatch::Respond(resp) => {
                let _ = resp_tx.send(resp.to_string()).await;
            }
            Dispatch::ToolCall {
                name: tool_name,
                args,
                id,
                is_notification,
            } => {
                // Collection-level tools use `collection`; create/delete
                // collection use `name`. Record it on the span and on the
                // completion/error logs so multi-collection logs stay
                // attributable.
                let target_collection = args["collection"]
                    .as_str()
                    .or_else(|| args["name"].as_str())
                    .unwrap_or("")
                    .to_string();

                let cfg = Arc::clone(&cfg);
                let db = Arc::clone(&db);
                let client = Arc::clone(&client);

                let started = std::time::Instant::now();
                info!(
                    tool = %tool_name,
                    collection = %target_collection,
                    "Executing tool call"
                );
                let tool_name_log = tool_name.clone();
                let span = tracing::info_span!(
                    "tool_call",
                    tool = %tool_name,
                    collection = %target_collection,
                    client = client_name.unwrap_or(""),
                    client_protocol = client_protocol.unwrap_or("")
                );
                let tool_name_task = tool_name.clone();

                let handle = tokio::spawn(
                    async move { call_tool(&tool_name_task, args, &cfg, &db, &client).await }
                        .instrument(span),
                );

                // Inner select: a signal during a long tool call must not
                // wait for the tool to finish. `break` exits the outer loop;
                // any `spawn_blocking` DB work inside `call_tool` continues
                // on the blocking pool and is drained when the runtime drops.
                let handle_result = tokio::select! {
                    biased;
                    _ = shutdown_rx_inner.recv() => {
                        info!(
                            tool = %tool_name_log,
                            collection = %target_collection,
                            "Shutdown signal during tool execution"
                        );
                        break;
                    }
                    result = handle => result,
                };

                let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
                let resp = match handle_result {
                    Ok(Ok(result_text)) => {
                        info!(
                            tool = %tool_name_log,
                            collection = %target_collection,
                            elapsed_ms,
                            "Tool call completed"
                        );
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "content": [{"type": "text", "text": result_text}]
                            }
                        })
                    }
                    Ok(Err(e)) => {
                        let msg = truncate_error_message(&e.to_string());
                        warn!(
                            tool = %tool_name_log,
                            collection = %target_collection,
                            elapsed_ms,
                            error = %msg,
                            "Tool call returned an error"
                        );
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": {
                                "code": -32000,
                                "message": msg
                            }
                        })
                    }
                    Err(join_err) => {
                        let msg = truncate_error_message(&format!("Internal error: {join_err}"));
                        warn!(
                            tool = %tool_name_log,
                            collection = %target_collection,
                            elapsed_ms,
                            error = %join_err,
                            "Tool call task failed (panic or cancellation)"
                        );
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": {
                                "code": -32603,
                                "message": msg
                            }
                        })
                    }
                };
                if !is_notification {
                    let _ = resp_tx.send(resp.to_string()).await;
                }
            }
        }
    }

    // Close the response channel; the writer task drains any remaining
    // queued frames and exits, then we log shutdown stats.
    drop(resp_tx);
    let _ = writer_handle.await;

    info!("Main loop exited; shutting down cleanly");

    // Emit final cache stats — exercises `stats()`, `len()`, `is_empty()`
    // (which would otherwise be dead code) and helps operators see whether
    // the TTL / capacity are calibrated for their workload.
    let (hits, misses, evictions) = cache::QUERY_CACHE.stats();
    info!(
        hits,
        misses,
        evictions,
        len = cache::QUERY_CACHE.len(),
        is_empty = cache::QUERY_CACHE.is_empty(),
        "query cache stats at shutdown"
    );
    cache::QUERY_CACHE.clear();

    Ok(())
}

async fn run_cli(command: Commands) -> anyhow::Result<()> {
    let cfg = Config::from_env()?;

    // `config` only needs `cfg` — skip constructing the DB and HTTP client
    // so it still works when vec0.so is missing or the client can't build.
    // A user running this command is often diagnosing *why* something
    // failed to load, so making it depend on the load succeeding would
    // defeat the purpose.
    if matches!(command, Commands::Config) {
        println!("{}", cfg.describe());
        return Ok(());
    }

    let db = Arc::new(Mutex::new(Db::new(&cfg.db_path)?));
    // No `Arc` needed: reqwest::Client is already internally Arc'd, and
    // CLI mode passes it by reference to a single tool function. The
    // outer `Arc` in `run_server` is required because the client is
    // cloned into a spawned task that may outlive the current scope.
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(cfg.timeout_secs))
        .pool_max_idle_per_host(cfg.http_pool_max_idle_per_host)
        .pool_idle_timeout(Duration::from_secs(cfg.http_pool_idle_timeout_secs))
        .build()?;

    // CLI mode is not a server. Do not say "listening on stdio" — the
    // process executes one command and exits. The default log filter
    // shows INFO on stderr, so this tells the user which config is in
    // effect without pretending to be an MCP server.
    info!(
        db = %cfg.db_path,
        tokenizer = %cfg.tokenizer_path,
        embed_url = %cfg.embed_url,
        rerank_url = %cfg.rerank_url,
        expand_url = %cfg.expand_url,
        timeout_secs = cfg.timeout_secs,
        pool_max_idle_per_host = cfg.http_pool_max_idle_per_host,
        pool_idle_timeout_secs = cfg.http_pool_idle_timeout_secs,
        "rag-server-mcp CLI"
    );

    match command {
        Commands::CreateCollection(args) => {
            let result = create_collection::create_collection(&db, args).await?;
            println!("{result}");
        }
        Commands::IngestFile(args) => {
            let result = ingest_file::ingest_file(&db, &cfg, &client, args).await?;
            println!("{result}");
        }
        Commands::IngestDirectory(args) => {
            let result = ingest_directory::ingest_directory(&db, &cfg, &client, args).await?;
            println!("{result}");
        }
        Commands::AddDocuments(args) => {
            let result = add_documents::add_documents(&db, &cfg, &client, args).await?;
            println!("{result}");
        }
        Commands::Query(args) => {
            let result = query::query(&db, &cfg, &client, args).await?;
            println!("{result}");
        }
        Commands::ListCollections => {
            let result = list_collections::list_collections(&db).await?;
            println!("{result}");
        }
        Commands::DeleteDocuments(args) => {
            let result = delete_documents::delete_documents(&db, args).await?;
            println!("{result}");
        }
        Commands::DeleteCollection(args) => {
            let result = delete_collection::delete_collection(&db, args).await?;
            println!("{result}");
        }
        Commands::EnableRescore(args) => {
            let result = enable_rescore::enable_rescore(&db, args).await?;
            println!("{result}");
        }
        Commands::ClearCache => {
            println!(
                "Note: 'clear-cache' has no effect from the CLI — the query \
                 cache is per-process in-memory state, not on-disk. Use the \
                 'clear_cache' MCP tool against a running server to clear its \
                 cache."
            );
        }
        // `Config` was handled by the early-return above. This arm is
        // unreachable but must exist to keep the match exhaustive.
        Commands::Config => unreachable!("Commands::Config handled by early return"),
        Commands::RollbackDocument(args) => {
            let result = rollback_document::rollback_document(&db, args).await?;
            println!("{result}");
        }
        Commands::PruneGenerations(args) => {
            let result = prune_generations::prune_generations(&db, args).await?;
            println!("{result}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        Dispatch, MAX_REQUEST_LINE_BYTES, MCP_PROTOCOL_VERSION, SERVER_INFO_NAME, StdinLine,
        dispatch, meta_client_info, negotiate_protocol_version, read_stdin_line,
    };
    use serde_json::{Value, json};
    use tokio::io::BufReader;

    /// Dispatch a request and unwrap the expected `Respond` outcome.
    fn respond(req: &Value) -> Value {
        match dispatch(req) {
            Dispatch::Respond(v) => v,
            other => panic!("expected Respond, got {other:?}"),
        }
    }

    #[test]
    fn stateless_tools_list_works_without_initialize() {
        // Fresh connection, no `initialize`, no `notifications/initialized`:
        // MCP 2026-07-28 stateless-first dispatch answers immediately.
        let v = respond(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list"
        }));
        assert_eq!(v["jsonrpc"], "2.0");
        assert_eq!(v["id"], 1);
        let tools = v["result"]["tools"].as_array().expect("tools array");
        let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
        for expected in [
            "query",
            "ingest_file",
            "ingest_directory",
            "add_documents",
            "delete_documents",
            "rollback_document",
            "list_collections",
            "config_dump",
        ] {
            assert!(names.contains(&expected), "missing tool {expected}");
        }
    }

    #[test]
    fn stateless_tools_call_works_without_initialize() {
        let d = dispatch(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "list_collections",
                "arguments": {}
            }
        }));
        match d {
            Dispatch::ToolCall {
                name,
                args,
                id,
                is_notification,
            } => {
                assert_eq!(name, "list_collections");
                assert_eq!(args, json!({}));
                assert_eq!(id, 2);
                assert!(!is_notification);
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    #[test]
    fn server_discover_response_schema() {
        let v = respond(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "server/discover"
        }));
        assert_eq!(v["id"], 3);
        // MCP 2026-07-28 `DiscoverResult`: `resultType` plus a
        // `supportedVersions` list. The initialize-shaped payload
        // (`protocolVersion` + `serverInfo` in the body) is rejected by
        // typed clients such as Goose's rmcp-based handshake.
        assert_eq!(v["result"]["resultType"], "complete");
        assert_eq!(
            v["result"]["supportedVersions"],
            json!([MCP_PROTOCOL_VERSION])
        );
        assert_eq!(v["result"]["supportedVersions"], json!(vec!["2026-07-28"]));
        assert_eq!(v["result"]["capabilities"], json!({ "tools": {} }));
        assert!(v["result"].get("protocolVersion").is_none());
        assert!(v["result"].get("serverInfo").is_none());
        let info = &v["result"]["_meta"]["io.modelcontextprotocol/serverInfo"];
        assert_eq!(info["name"], SERVER_INFO_NAME);
        assert_eq!(info["name"], "rag-server-mcp");
        assert_eq!(info["version"], env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn ping_works_without_initialize() {
        let v = respond(&json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "ping"
        }));
        assert_eq!(v["result"], json!({}));
    }

    #[test]
    fn params_meta_is_tolerated_and_extracted() {
        let req = json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/list",
            "params": {
                "_meta": {
                    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                    "io.modelcontextprotocol/clientCapabilities": { "tools": {} },
                    "io.modelcontextprotocol/clientInfo": {
                        "name": "goose",
                        "version": "1.64.0"
                    },
                    "traceparent": "00-abc-def-01"
                }
            }
        });
        // `_meta` must never break dispatch.
        let v = respond(&req);
        assert!(v["result"]["tools"].as_array().is_some());
        let (client, protocol) = meta_client_info(&req);
        assert_eq!(client, Some("goose"));
        assert_eq!(protocol, Some("2026-07-28"));

        // Omitted `_meta` is equally fine.
        let bare = json!({"jsonrpc": "2.0", "id": 6, "method": "tools/list"});
        assert!(respond(&bare)["result"]["tools"].as_array().is_some());
        assert_eq!(meta_client_info(&bare), (None, None));

        // Partially-populated / weirdly-typed `_meta` degrades to None.
        let odd = json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/list",
            "params": { "_meta": { "io.modelcontextprotocol/clientInfo": "not-an-object" } }
        });
        assert!(respond(&odd)["result"]["tools"].as_array().is_some());
        assert_eq!(meta_client_info(&odd), (None, None));
    }

    #[test]
    fn legacy_stateful_handshake_flow() {
        // initialize → notifications/initialized → tools/list → tools/call
        let init = respond(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": { "name": "legacy-client", "version": "1.0" }
            }
        }));
        assert_eq!(init["result"]["protocolVersion"], "2025-06-18");
        assert_eq!(init["result"]["capabilities"], json!({ "tools": {} }));
        assert_eq!(init["result"]["serverInfo"]["name"], "rag-server-mcp");
        assert_eq!(
            init["result"]["serverInfo"]["version"],
            env!("CARGO_PKG_VERSION")
        );

        // Notification: no id, and no stdout output.
        assert!(matches!(
            dispatch(&json!({
                "jsonrpc": "2.0",
                "method": "notifications/initialized"
            })),
            Dispatch::Silent
        ));

        let list = respond(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list"
        }));
        assert!(list["result"]["tools"].as_array().is_some());

        match dispatch(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": { "name": "query", "arguments": { "collection": "c", "query": "q" } }
        })) {
            Dispatch::ToolCall { name, id, .. } => {
                assert_eq!(name, "query");
                assert_eq!(id, 3);
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
    }

    #[test]
    fn protocol_version_negotiation() {
        assert_eq!(negotiate_protocol_version(None), "2026-07-28");
        assert_eq!(negotiate_protocol_version(Some("2026-07-28")), "2026-07-28");
        assert_eq!(negotiate_protocol_version(Some("2025-06-18")), "2025-06-18");
        assert_eq!(negotiate_protocol_version(Some("2025-03-26")), "2025-03-26");
        assert_eq!(negotiate_protocol_version(Some("2024-11-05")), "2024-11-05");
        // Unknown revisions fall forward to the current protocol.
        assert_eq!(negotiate_protocol_version(Some("1999-01-01")), "2026-07-28");
        assert_eq!(negotiate_protocol_version(Some("")), "2026-07-28");
    }

    #[test]
    fn initialize_without_protocol_version_defaults_to_current() {
        let init = respond(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "capabilities": {}, "clientInfo": { "name": "x", "version": "1" } }
        }));
        assert_eq!(init["result"]["protocolVersion"], "2026-07-28");
    }

    #[test]
    fn notifications_produce_no_response() {
        // `notifications/*` never write to stdout, with or without params.
        for method in [
            "notifications/initialized",
            "notifications/cancelled",
            "notifications/progress",
            "notifications/roots/list_changed",
        ] {
            assert!(
                matches!(
                    dispatch(&json!({ "jsonrpc": "2.0", "method": method })),
                    Dispatch::Silent
                ),
                "{method} should be silent"
            );
        }
        // A notification-style call to a request method is also silent.
        assert!(matches!(
            dispatch(&json!({ "jsonrpc": "2.0", "method": "tools/list" })),
            Dispatch::Silent
        ));
        assert!(matches!(
            dispatch(&json!({ "jsonrpc": "2.0", "method": "server/discover" })),
            Dispatch::Silent
        ));
        assert!(matches!(
            dispatch(&json!({
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": { "name": "clear_cache", "arguments": {} }
            })),
            Dispatch::ToolCall {
                is_notification: true,
                ..
            }
        ));
        // Unknown method as a notification: no -32601 frame.
        assert!(matches!(
            dispatch(&json!({ "jsonrpc": "2.0", "method": "bogus/method" })),
            Dispatch::Silent
        ));
    }

    #[test]
    fn unknown_method_with_id_returns_method_not_found() {
        let v = respond(&json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "bogus/method"
        }));
        assert_eq!(v["error"]["code"], -32601);
    }

    #[tokio::test]
    async fn reads_newline_terminated_lines_then_eof() {
        let input = b"a\nb\n";
        let mut reader = BufReader::new(&input[..]);
        assert!(matches!(
            read_stdin_line(&mut reader).await.unwrap(),
            StdinLine::Line(ref b) if b == b"a\n"
        ));
        assert!(matches!(
            read_stdin_line(&mut reader).await.unwrap(),
            StdinLine::Line(ref b) if b == b"b\n"
        ));
        assert!(matches!(
            read_stdin_line(&mut reader).await.unwrap(),
            StdinLine::Eof
        ));
    }

    #[tokio::test]
    async fn returns_unterminated_final_line_then_eof() {
        let input = b"abc";
        let mut reader = BufReader::new(&input[..]);
        assert!(matches!(
            read_stdin_line(&mut reader).await.unwrap(),
            StdinLine::Line(ref b) if b == b"abc"
        ));
        assert!(matches!(
            read_stdin_line(&mut reader).await.unwrap(),
            StdinLine::Eof
        ));
    }

    #[tokio::test]
    async fn accepts_line_at_exact_limit_across_small_buffers() {
        let mut input = vec![b'a'; MAX_REQUEST_LINE_BYTES - 1];
        input.push(b'\n');
        let mut reader = BufReader::with_capacity(64, &input[..]);
        let line = read_stdin_line(&mut reader).await.unwrap();
        match line {
            StdinLine::Line(bytes) => assert_eq!(bytes.len(), MAX_REQUEST_LINE_BYTES),
            other => panic!("expected Line, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn oversized_line_is_drained_and_next_line_is_read() {
        let mut input = vec![b'a'; MAX_REQUEST_LINE_BYTES + 1];
        input.push(b'\n');
        input.extend_from_slice(b"ok\n");
        let mut reader = BufReader::with_capacity(64, &input[..]);
        assert!(matches!(
            read_stdin_line(&mut reader).await.unwrap(),
            StdinLine::TooLong
        ));
        assert!(matches!(
            read_stdin_line(&mut reader).await.unwrap(),
            StdinLine::Line(ref b) if b == b"ok\n"
        ));
        assert!(matches!(
            read_stdin_line(&mut reader).await.unwrap(),
            StdinLine::Eof
        ));
    }
}
