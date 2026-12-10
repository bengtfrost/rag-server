use crate::db::Db;
use std::sync::Arc;
use tokio::sync::Mutex;

pub async fn list_collections(db: &Arc<Mutex<Db>>) -> anyhow::Result<String> {
    let db_guard = db.lock().await;
    let collections = db_guard.list_collections()?;
    if collections.is_empty() {
        return Ok("No collections yet.".to_string());
    }

    let lines: Vec<String> = collections
        .iter()
        .map(|(name, docs, chunks)| {
            let doc_word = if *docs == 1 { "document" } else { "documents" };
            let chunk_word = if *chunks == 1 { "chunk" } else { "chunks" };
            if *chunks == 0 {
                format!("• {name}: 0 {doc_word} (empty)")
            } else {
                format!("• {name}: {docs} {doc_word} ({chunks} {chunk_word})")
            }
        })
        .collect();
    Ok(format!("Database collections:\n{}", lines.join("\n")))
}
