use crate::db::{CollectionInfo, Db};
use std::sync::Arc;
use tokio::sync::Mutex;

pub async fn list_collections(db: &Arc<Mutex<Db>>) -> anyhow::Result<String> {
    let db_guard = db.lock().await;
    let collections = db_guard.list_collections()?;
    if collections.is_empty() {
        return Ok("No collections yet.".to_string());
    }

    let lines: Vec<String> = collections.iter().map(format_collection).collect();
    Ok(format!("Database collections:\n{}", lines.join("\n")))
}

fn format_collection(c: &CollectionInfo) -> String {
    let doc_word = if c.doc_count == 1 {
        "document"
    } else {
        "documents"
    };
    let chunk_word = if c.chunk_count == 1 {
        "chunk"
    } else {
        "chunks"
    };
    let mode = if c.rescore_enabled {
        "rescore"
    } else {
        "brute-force"
    };

    if c.chunk_count == 0 {
        return format!("• {}: 0 {doc_word} (empty) [{mode}]", c.name);
    }

    let size = c
        .chunk_size
        .map_or_else(|| "?".to_string(), |n| format!("{n}t"));

    format!(
        "• {}: {} {} ({} {}, {}) [{}]",
        c.name, c.doc_count, doc_word, c.chunk_count, chunk_word, size, mode
    )
}
