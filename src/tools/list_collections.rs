use crate::cache::QUERY_CACHE;
use crate::db::{CollectionInfo, Db};
use std::sync::Arc;
use std::sync::Mutex;

fn cache_stats_line() -> String {
    let (hits, misses, evictions) = QUERY_CACHE.stats();
    format!(
        "Query cache: {hits} hits, {misses} misses, {evictions} evictions, {} entries.",
        QUERY_CACHE.len()
    )
}

pub async fn list_collections(db: &Arc<Mutex<Db>>) -> anyhow::Result<String> {
    crate::db::run_db(db, |db_guard| {
        let collections = db_guard.list_collections()?;
        if collections.is_empty() {
            return Ok(format!("No collections yet.\n{}", cache_stats_line()));
        }

        let lines: Vec<String> = collections.iter().map(format_collection).collect();
        Ok(format!(
            "Database collections:\n{}\n{}",
            lines.join("\n"),
            cache_stats_line()
        ))
    })
    .await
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
