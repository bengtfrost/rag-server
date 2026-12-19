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
use std::io::{self, BufRead};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;
use tracing::{debug, info, warn};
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

    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let req_text = line?;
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
                println!("{resp}");
                continue;
            }
        };

        let method = req["method"].as_str().unwrap_or("");
        // JSON-RPC 2.0 §4.1: notifications are requests without an `id`
        // member. They never receive a response.
        let is_notification = req.get("id").is_none();
        debug!(method, is_notification, "Received JSON-RPC request");

        match method {
            "initialize" => {
                let resp = json!({
                    "jsonrpc": "2.0",
                    "id": &req["id"],
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": { "tools": {} },
                        "serverInfo": {
                            "name": "sovereign-rag-rust",
                            "version": env!("CARGO_PKG_VERSION")
                        }
                    }
                });
                if !is_notification {
                    println!("{resp}");
                }
            }
            "notifications/initialized" => {
                info!("Client completed MCP initialization handshake");
            }
            "tools/list" => {
                let resp = json!({
                    "jsonrpc": "2.0",
                    "id": &req["id"],
                    "result": { "tools": list_tools() }
                });
                if !is_notification {
                    println!("{resp}");
                }
            }
            "tools/call" => {
                let tool_name = req["params"]["name"].as_str().unwrap_or("").to_string();
                let args = req["params"]["arguments"].clone();
                let id = req["id"].clone();

                let cfg = Arc::clone(&cfg);
                let db = Arc::clone(&db);
                let client = Arc::clone(&client);

                info!(tool = %tool_name, "Executing tool call");

                let handle =
                    tokio::spawn(
                        async move { call_tool(&tool_name, args, &cfg, &db, &client).await },
                    );

                let resp = match handle.await {
                    Ok(Ok(result_text)) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{"type": "text", "text": result_text}]
                        }
                    }),
                    Ok(Err(e)) => {
                        warn!(error = %e, "Tool call returned an error");
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": {
                                "code": -32000,
                                "message": e.to_string()
                            }
                        })
                    }
                    Err(join_err) => {
                        warn!(error = %join_err, "Tool call task failed (panic or cancellation)");
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": {
                                "code": -32603,
                                "message": format!("Internal error: {}", join_err)
                            }
                        })
                    }
                };
                if !is_notification {
                    println!("{resp}");
                }
            }
            other => {
                debug!(method = other, "Unknown method");
                // JSON-RPC 2.0 §5.1: unknown method with an id → -32601.
                // Notifications get no response.
                if !is_notification {
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": &req["id"],
                        "error": {
                            "code": -32601,
                            "message": format!("Method not found: {other}")
                        }
                    });
                    println!("{resp}");
                }
            }
        }
    }

    info!("stdin closed; shutting down cleanly");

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
