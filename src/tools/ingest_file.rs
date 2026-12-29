use clap::Args;
use serde::Deserialize;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Instant;
use tracing::{debug, info};

use crate::chunker::chunk_text_exact;
use crate::config::Config;
use crate::db::Db;
use crate::embedder::get_embeddings;
use crate::extractor::extract_text_from_file;
use crate::tools::{format_duration, prepare_collection};

#[derive(Debug, Deserialize, Args)]
pub struct IngestFileArgs {
    #[arg(short, long)]
    pub collection: String,
    #[arg(short = 'p', long)]
    pub file_path: String,
    #[arg(short, long)]
    #[serde(default)]
    pub document_id: Option<String>,
    #[arg(short, long, default_value = "utf-8")]
    #[serde(default = "default_encoding")]
    pub encoding: String,
    #[arg(short, long)]
    #[serde(default)]
    pub force: bool,
}

fn default_encoding() -> String {
    "utf-8".to_string()
}

pub async fn ingest_file(
    db: &Arc<Mutex<Db>>,
    cfg: &Config,
    client: &reqwest::Client,
    args: IngestFileArgs,
) -> anyhow::Result<String> {
    let file_path = &args.file_path;
    if !std::path::Path::new(file_path).is_file() {
        return Err(anyhow::anyhow!("File not found: {file_path}"));
    }

    let doc_id = args.document_id.clone().unwrap_or_else(|| {
        let abs_path = std::path::absolute(file_path)
            .unwrap_or_else(|_| std::path::Path::new(file_path).to_path_buf());
        abs_path.to_string_lossy().to_lowercase()
    });

    let text = extract_text_from_file(file_path, Some(&args.encoding))?;
    let size_kb = std::fs::metadata(file_path)?.len() / 1024;
    debug!(
        "Starting ingestion of '{}' ({} KB, doc_id='{}')",
        std::path::Path::new(file_path)
            .file_name()
            .unwrap_or_default()
            .to_string_lossy(),
        size_kb,
        doc_id
    );

    let t0 = Instant::now();

    prepare_collection(db, args.collection.clone(), cfg.chunk_size).await?;

    let existing = {
        let collection = args.collection.clone();
        let doc_id_c = doc_id.clone();
        crate::db::run_db(db, move |locked| locked.doc_exists(&collection, &doc_id_c)).await?
    };
    if existing && !args.force {
        return Ok(format!(
            "Warning: '{}' is already indexed in '{}'. No changes made.",
            doc_id, args.collection
        ));
    }

    let chunks = chunk_text_exact(
        &text,
        cfg.chunk_size,
        cfg.chunk_overlap,
        &cfg.tokenizer_path,
    )?;
    if chunks.is_empty() {
        return Ok("No text to index.".to_string());
    }

    let embeddings = get_embeddings(client, cfg, &chunks, &doc_id).await?;

    let collection_c = args.collection.clone();
    let doc_id_c = doc_id.clone();
    let chunks = crate::db::run_db(db, move |locked| {
        locked.insert_chunks(&collection_c, &doc_id_c, &chunks, &embeddings)?;
        Ok(chunks)
    })
    .await?;

    let elapsed = t0.elapsed();
    let action = if args.force { "Re-indexed" } else { "Indexed" };

    info!(
        collection = %args.collection,
        doc_id = %doc_id,
        chunks = chunks.len(),
        elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
        "ingest_file complete"
    );

    Ok(format!(
        "✓ Done! {} {} chunks from '{}' (doc_id='{}') in '{}' in {}.",
        action,
        chunks.len(),
        std::path::Path::new(file_path)
            .file_name()
            .unwrap_or_default()
            .to_string_lossy(),
        doc_id,
        args.collection,
        format_duration(elapsed)
    ))
}
