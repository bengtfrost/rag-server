use clap::Args;
use serde::Deserialize;
use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Instant;
use tracing::{debug, info};

use crate::chunker::chunk_text_exact;
use crate::config::Config;
use crate::db::Db;
use crate::embedder::get_embeddings;
use crate::tools::{format_duration, prepare_collection};

/// Maximum number of documents processed per embedding/insert batch so
/// chunks + embeddings stay bounded for large `add_documents` calls.
const DOC_BATCH_SIZE: usize = 16;

#[derive(Debug, Deserialize, Args)]
pub struct AddDocumentsArgs {
    #[arg(short, long)]
    pub collection: String,
    #[arg(short, long)]
    pub ids: Vec<String>,
    #[arg(short, long)]
    pub documents: Vec<String>,
    #[arg(short, long)]
    #[serde(default)]
    pub force: bool,
}

pub async fn add_documents(
    db: &Arc<Mutex<Db>>,
    cfg: &Config,
    client: &reqwest::Client,
    args: AddDocumentsArgs,
) -> anyhow::Result<String> {
    if args.ids.len() != args.documents.len() {
        return Err(anyhow::anyhow!("Number of IDs and documents do not match."));
    }

    prepare_collection(db, args.collection.clone(), cfg.chunk_size).await?;

    // One query for every id — instead of a lock+query per document.
    let existing = {
        let collection = args.collection.clone();
        let ids = args.ids.clone();
        crate::db::run_db(db, move |locked| locked.existing_doc_ids(&collection, &ids)).await?
    };

    let mut pending: Vec<usize> = Vec::new();
    let mut skipped: Vec<String> = Vec::new();
    let t0 = Instant::now();

    for (i, (doc_id, _doc_text)) in args.ids.iter().zip(args.documents.iter()).enumerate() {
        debug!("Document {}/{}: '{}'", i + 1, args.ids.len(), doc_id);
        if existing.contains(doc_id) && !args.force {
            skipped.push(doc_id.clone());
            continue;
        }
        pending.push(i);
    }

    let skipped_suffix = || {
        let mut msg = String::new();
        if !skipped.is_empty() {
            let _ = write!(
                msg,
                "\nWarning: Already indexed (skipped): {}",
                skipped.join(", ")
            );
        }
        msg
    };

    if pending.is_empty() {
        return Ok(format!(
            "No new documents to index in '{}'.{}",
            args.collection,
            skipped_suffix()
        ));
    }

    let mut total_chunks = 0usize;
    let mut indexed_docs = 0usize;

    for batch_indices in pending.chunks(DOC_BATCH_SIZE) {
        let mut to_insert: Vec<(String, Vec<String>)> = Vec::new();
        for &i in batch_indices {
            let doc_id = &args.ids[i];
            let doc_text = &args.documents[i];
            let chunks = chunk_text_exact(
                doc_text,
                cfg.chunk_size,
                cfg.chunk_overlap,
                &cfg.tokenizer_path,
            )?;
            if chunks.is_empty() {
                continue;
            }
            to_insert.push((doc_id.clone(), chunks));
        }
        if to_insert.is_empty() {
            continue;
        }
        indexed_docs += to_insert.len();

        // Flatten chunks for embedding; remember which doc each came from.
        let mut all_chunks: Vec<String> = Vec::new();
        let mut doc_indices: Vec<usize> = Vec::new();
        for (doc_idx, (_doc_id, chunks)) in to_insert.iter().enumerate() {
            for chunk in chunks {
                all_chunks.push(chunk.clone());
                doc_indices.push(doc_idx);
            }
        }

        let embeddings = get_embeddings(client, cfg, &all_chunks, "batch").await?;

        // Regroup embeddings back per document.
        let mut doc_embeddings: Vec<Vec<Vec<f32>>> = vec![Vec::new(); to_insert.len()];
        for (emb, doc_idx) in embeddings.into_iter().zip(doc_indices) {
            doc_embeddings[doc_idx].push(emb);
        }

        let insert_data: Vec<(String, Vec<String>, Vec<Vec<f32>>)> = to_insert
            .into_iter()
            .zip(doc_embeddings)
            .map(|((doc_id, chunks), embs)| (doc_id, chunks, embs))
            .collect();

        let batch_chunks: usize = insert_data.iter().map(|(_, c, _)| c.len()).sum();
        total_chunks += batch_chunks;

        let collection_c = args.collection.clone();
        crate::db::run_db(db, move |locked| {
            locked.replace_chunks_batch(&collection_c, &insert_data)
        })
        .await?;
    }

    if indexed_docs == 0 {
        return Ok(format!(
            "No new documents to index in '{}'.{}",
            args.collection,
            skipped_suffix()
        ));
    }

    let elapsed = t0.elapsed();

    info!(
        collection = %args.collection,
        documents = indexed_docs,
        skipped = skipped.len(),
        chunks = total_chunks,
        elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
        "add_documents complete"
    );

    let mut msg = format!(
        "✓ Indexed {} chunks in '{}' in {}.",
        total_chunks,
        args.collection,
        format_duration(elapsed)
    );
    msg.push_str(&skipped_suffix());
    Ok(msg)
}
