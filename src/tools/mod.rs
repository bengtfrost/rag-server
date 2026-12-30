use anyhow::Result;
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::Mutex;

use crate::config::Config;
use crate::db::Db;

pub mod add_documents;
pub mod create_collection;
pub mod delete_collection;
pub mod delete_documents;
pub mod enable_rescore;
pub mod ingest_directory;
pub mod ingest_file;
pub mod list_collections;
pub mod prune_generations;
pub mod query;
pub mod rollback_document;

pub use add_documents::AddDocumentsArgs;
pub use create_collection::CreateCollectionArgs;
pub use delete_collection::DeleteCollectionArgs;
pub use delete_documents::DeleteDocumentsArgs;
pub use enable_rescore::EnableRescoreArgs;
pub use ingest_directory::IngestDirectoryArgs;
pub use ingest_file::IngestFileArgs;
pub use prune_generations::PruneGenerationsArgs;
pub use query::QueryArgs;
pub use rollback_document::RollbackDocumentArgs;

/// Ensure the collection exists and record/warn about its chunk size.
/// Runs the DB work on Tokio's blocking pool via [`crate::db::run_db`].
pub(crate) async fn prepare_collection(
    db: &Arc<Mutex<Db>>,
    collection: String,
    chunk_size: usize,
) -> Result<()> {
    crate::db::run_db(db, move |locked| {
        locked.insert_collection(&collection)?;
        locked.check_ingest_chunk_size(&collection, chunk_size)?;
        Ok(())
    })
    .await
}

/// Human-readable duration used by ingest/query summaries.
pub(crate) fn format_duration(d: std::time::Duration) -> String {
    let secs = d.as_secs();
    if secs < 60 {
        format!("{secs}s")
    } else {
        format!("{}m {}s", secs / 60, secs % 60)
    }
}

pub fn list_tools() -> Vec<serde_json::Value> {
    vec![
        tool_descriptor(
            "create_collection",
            "Create a new RAG collection",
            json!({
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "rescore": {"type": "boolean", "default": false}
                },
                "required": ["name"]
            }),
        ),
        tool_descriptor(
            "enable_rescore",
            "Enable int8 rescore for an existing collection (v2.6.0+). Builds a coarse int8 index; subsequent queries on the collection use two-stage coarse+exact retrieval. Idempotent.",
            json!({
                "type": "object",
                "properties": { "collection": {"type": "string"} },
                "required": ["collection"]
            }),
        ),
        tool_descriptor(
            "ingest_file",
            "Read and index a file directly from disk. Set force=true to force re-indexing.",
            json!({
                "type": "object",
                "properties": {
                    "collection": {"type": "string"},
                    "file_path": {"type": "string"},
                    "document_id": {"type": "string"},
                    "encoding": {"type": "string"},
                    "force": {"type": "boolean"},
                },
                "required": ["collection", "file_path"]
            }),
        ),
        tool_descriptor(
            "ingest_directory",
            "Index all matching files in a directory using parallel processing.",
            json!({
                "type": "object",
                "properties": {
                    "collection": {"type": "string"},
                    "directory_path": {"type": "string"},
                    "file_extensions": {"type": "array", "items": {"type": "string"}},
                    "encoding": {"type": "string"},
                    "force": {"type": "boolean"},
                    // v3.0: this was exposed on the CLI (`--no-recursive`) but
                    // not in the MCP schema, so MCP clients could not request
                    // non-recursive ingest.
                    "no_recursive": {"type": "boolean", "default": false}
                },
                "required": ["collection", "directory_path"]
            }),
        ),
        tool_descriptor(
            "add_documents",
            "Index raw text strings directly.",
            json!({
                "type": "object",
                "properties": {
                    "collection": {"type": "string"},
                    "ids": {"type": "array", "items": {"type": "string"}},
                    "documents": {"type": "array", "items": {"type": "string"}},
                    "force": {"type": "boolean"}
                },
                "required": ["collection", "ids", "documents"]
            }),
        ),
        tool_descriptor(
            "query",
            "Search the collection using hybrid search (BM25 + vector) and reranking",
            json!({
                "type": "object",
                "properties": {
                    "collection": {"type": "string"},
                    "query": {"type": "string"},
                    "top_k": {"type": "integer", "default": 5},
                    "rerank_url": {"type": "string"},
                    "hybrid": {"type": "boolean", "default": false},
                    "vector_weight": {"type": "number", "default": 0.7},
                    "bm25_weight": {"type": "number", "default": 0.3},
                    "no_cache": {"type": "boolean", "default": false}
                },
                "required": ["collection", "query"]
            }),
        ),
        tool_descriptor(
            "list_collections",
            "List all collections in the database",
            json!({ "type": "object", "properties": {} }),
        ),
        tool_descriptor(
            "delete_documents",
            "Delete one or more indexed documents from a collection. Empty list = clear the entire collection.",
            json!({
                "type": "object",
                "properties": {
                    "collection": {"type": "string"},
                    "ids": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["collection", "ids"]
            }),
        ),
        tool_descriptor(
            "delete_collection",
            "Delete an entire collection including all documents, chunks, and metadata.",
            json!({
                "type": "object",
                "properties": { "name": {"type": "string"} },
                "required": ["name"]
            }),
        ),
        tool_descriptor(
            "clear_cache",
            "Clear the query cache (TTL-based cache with LRU eviction)",
            json!({ "type": "object", "properties": {} }),
        ),
        tool_descriptor(
            "config_dump",
            "Print the fully resolved configuration with source annotations. Useful for debugging backend connectivity issues (wrong URL, missing model name, etc.). Auth tokens are shown as <set>/<unset>, never printed.",
            json!({ "type": "object", "properties": {} }),
        ),
        tool_descriptor(
            "rollback_document",
            "Roll back a document to a previous indexed generation. Omit `generation` to flip to the immediately-previous one. Requires the document to have more than one generation (from --force re-ingest). New in v2.9.0.",
            json!({
                "type": "object",
                "properties": {
                    "collection": {"type": "string"},
                    "parent_id": {"type": "string"},
                    "generation": {"type": "integer"}
                },
                "required": ["collection", "parent_id"]
            }),
        ),
        tool_descriptor(
            "prune_generations",
            "Delete old index generations from a collection, keeping the most-recent `keep_last` per parent. Never deletes the currently-active generation. New in v2.9.0.",
            json!({
                "type": "object",
                "properties": {
                    "collection": {"type": "string"},
                    "keep_last": {"type": "integer", "default": 2}
                },
                "required": ["collection"]
            }),
        ),
    ]
}

fn tool_descriptor(
    name: &str,
    description: &str,
    input_schema: serde_json::Value,
) -> serde_json::Value {
    json!({
        "name": name,
        "description": description,
        "inputSchema": input_schema
    })
}

pub async fn call_tool(
    name: &str,
    args: Value,
    cfg: &Config,
    db: &Arc<Mutex<Db>>,
    client: &reqwest::Client,
) -> Result<String> {
    match name {
        "create_collection" => {
            let args: create_collection::CreateCollectionArgs = serde_json::from_value(args)
                .map_err(|e| anyhow::anyhow!(
                    "Invalid arguments for 'create_collection'. Expected {{ name: string }}. Error: {e}"))?;
            create_collection::create_collection(db, args).await
        }
        "enable_rescore" => {
            let args: enable_rescore::EnableRescoreArgs =
                serde_json::from_value(args).map_err(|e| {
                    anyhow::anyhow!("Invalid arguments for 'enable_rescore'. Error: {e}")
                })?;
            enable_rescore::enable_rescore(db, args).await
        }
        "ingest_file" => {
            let args: ingest_file::IngestFileArgs = serde_json::from_value(args)
                .map_err(|e| anyhow::anyhow!("Invalid arguments for 'ingest_file'. Error: {e}"))?;
            ingest_file::ingest_file(db, cfg, client, args).await
        }
        "ingest_directory" => {
            let args: ingest_directory::IngestDirectoryArgs = serde_json::from_value(args)
                .map_err(|e| {
                    anyhow::anyhow!("Invalid arguments for 'ingest_directory'. Error: {e}")
                })?;
            ingest_directory::ingest_directory(db, cfg, client, args).await
        }
        "add_documents" => {
            let args: add_documents::AddDocumentsArgs =
                serde_json::from_value(args).map_err(|e| {
                    anyhow::anyhow!("Invalid arguments for 'add_documents'. Error: {e}")
                })?;
            add_documents::add_documents(db, cfg, client, args).await
        }
        "query" => {
            let args: query::QueryArgs = serde_json::from_value(args)
                .map_err(|e| anyhow::anyhow!("Invalid arguments for 'query'. Error: {e}"))?;
            query::query(db, cfg, client, args).await
        }
        "list_collections" => list_collections::list_collections(db).await,
        "delete_documents" => {
            let args: delete_documents::DeleteDocumentsArgs = serde_json::from_value(args)
                .map_err(|e| {
                    anyhow::anyhow!("Invalid arguments for 'delete_documents'. Error: {e}")
                })?;
            delete_documents::delete_documents(db, args).await
        }
        "delete_collection" => {
            let args: delete_collection::DeleteCollectionArgs = serde_json::from_value(args)
                .map_err(|e| {
                    anyhow::anyhow!("Invalid arguments for 'delete_collection'. Error: {e}")
                })?;
            delete_collection::delete_collection(db, args).await
        }
        "clear_cache" => {
            crate::cache::QUERY_CACHE.clear();
            Ok("✓ Cache cleared. All cached queries have been removed.".to_string())
        }
        "config_dump" => Ok(cfg.describe()),
        "rollback_document" => {
            let args: rollback_document::RollbackDocumentArgs = serde_json::from_value(args)
                .map_err(|e| {
                    anyhow::anyhow!("Invalid arguments for 'rollback_document'. Error: {e}")
                })?;
            rollback_document::rollback_document(db, args).await
        }
        "prune_generations" => {
            let args: prune_generations::PruneGenerationsArgs = serde_json::from_value(args)
                .map_err(|e| {
                    anyhow::anyhow!("Invalid arguments for 'prune_generations'. Error: {e}")
                })?;
            prune_generations::prune_generations(db, args).await
        }
        _ => Err(anyhow::anyhow!("Unknown tool: {name}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn top_k_usize_max_deserializes_without_overflow() {
        let q: query::QueryArgs = serde_json::from_value(json!({
            "collection": "c",
            "query": "hello",
            "top_k": usize::MAX,
        }))
        .unwrap();
        assert_eq!(q.top_k, usize::MAX);
    }

    /// Every tool's minimal schema-valid arguments object must deserialize
    /// into its Args struct (MCP clients are only told about fields marked
    /// `required` in the schema; optional fields rely on serde defaults).
    #[test]
    fn minimal_args_deserialize_per_schema() {
        let cc: create_collection::CreateCollectionArgs =
            serde_json::from_value(json!({"name": "c"})).unwrap();
        assert!(!cc.rescore);

        let er: enable_rescore::EnableRescoreArgs =
            serde_json::from_value(json!({"collection": "c"})).unwrap();
        assert_eq!(er.collection, "c");

        let inf: ingest_file::IngestFileArgs =
            serde_json::from_value(json!({"collection": "c", "file_path": "/tmp/f.txt"})).unwrap();
        assert!(inf.document_id.is_none());
        assert_eq!(inf.encoding, "utf-8");
        assert!(!inf.force);

        let ind: ingest_directory::IngestDirectoryArgs =
            serde_json::from_value(json!({"collection": "c", "directory_path": "/tmp"})).unwrap();
        assert!(ind.file_extensions.is_none());
        assert!(!ind.no_recursive);

        let ad: add_documents::AddDocumentsArgs =
            serde_json::from_value(json!({"collection": "c", "ids": ["a"], "documents": ["t"]}))
                .unwrap();
        assert!(!ad.force);

        let q: query::QueryArgs =
            serde_json::from_value(json!({"collection": "c", "query": "hello"})).unwrap();
        assert_eq!(q.top_k, 5);
        assert!(!q.hybrid);
        assert!((q.vector_weight - 0.7).abs() < f64::EPSILON);
        assert!((q.bm25_weight - 0.3).abs() < f64::EPSILON);
        assert!(!q.no_cache);
        assert!(q.rerank_url.is_none());

        let dd: delete_documents::DeleteDocumentsArgs =
            serde_json::from_value(json!({"collection": "c", "ids": []})).unwrap();
        assert_eq!(dd.ids, Vec::<String>::new());

        let dc: delete_collection::DeleteCollectionArgs =
            serde_json::from_value(json!({"name": "c"})).unwrap();
        assert_eq!(dc.name, "c");

        let rd: rollback_document::RollbackDocumentArgs =
            serde_json::from_value(json!({"collection": "c", "parent_id": "p"})).unwrap();
        assert!(rd.generation.is_none());

        let pg: prune_generations::PruneGenerationsArgs =
            serde_json::from_value(json!({"collection": "c"})).unwrap();
        assert_eq!(pg.keep_last, 2);
    }
}
