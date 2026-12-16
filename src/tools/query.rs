use clap::Args;
use serde::Deserialize;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::Mutex;
use tracing::debug;

use crate::cache::QUERY_CACHE;
use crate::config::Config;
use crate::db::Db;
use crate::embedder::get_embeddings;
use crate::expander::{ExpandOutcome, expand_query};
use crate::reranker::rerank;

#[derive(Debug, Deserialize, Args)]
pub struct QueryArgs {
    #[arg(short, long)]
    pub collection: String,
    #[arg(short, long)]
    pub query: String,
    #[arg(short, long, default_value = "5")]
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[arg(long)]
    pub rerank_url: Option<String>,
    #[arg(long)]
    pub hybrid: bool,
    #[arg(long, default_value = "0.7")]
    pub vector_weight: f64,
    #[arg(long, default_value = "0.3")]
    pub bm25_weight: f64,
    #[arg(long)]
    pub no_cache: bool,
}

fn default_top_k() -> usize {
    5
}

pub async fn query(
    db: &Arc<Mutex<Db>>,
    cfg: &Config,
    client: &reqwest::Client,
    args: QueryArgs,
) -> anyhow::Result<String> {
    let (optimized_query, expand_outcome) = expand_query(client, cfg, &args.query).await;
    let query_preview = if optimized_query.len() > 80 {
        format!("{}...", &optimized_query[..80])
    } else {
        optimized_query.clone()
    };
    debug!(
        "Query: '{}' in collection '{}'",
        query_preview, args.collection
    );

    let t0 = Instant::now();
    let query_emb =
        get_embeddings(client, cfg, std::slice::from_ref(&optimized_query), "query").await?;
    let query_emb = query_emb
        .first()
        .ok_or_else(|| anyhow::anyhow!("No embedding returned"))?;

    debug!("Fetching {} ANN candidates...", cfg.rerank_candidates);

    // Cache key includes the embedding model so swapping models invalidates.
    let cache_key = format!(
        "{}:{}:{}:{}:{}:{}:{}",
        args.collection,
        optimized_query,
        args.hybrid,
        args.vector_weight,
        args.bm25_weight,
        cfg.rerank_candidates,
        cfg.embed_model
    );

    let chunk_ids: Vec<String> = if args.no_cache {
        run_search(db, cfg, &args, query_emb, &optimized_query).await?
    } else if let Some(cached) = QUERY_CACHE.get(&cache_key) {
        debug!("Cache hit for query");
        cached.as_ref().clone()
    } else {
        let results = run_search(db, cfg, &args, query_emb, &optimized_query).await?;
        QUERY_CACHE.insert(cache_key, results.clone());
        results
    };

    if chunk_ids.is_empty() {
        return Ok(prepend_expand_warning(
            "Found nothing relevant.".to_string(),
            &expand_outcome,
        ));
    }

    debug!("{} candidates fetched, fetching text...", chunk_ids.len());
    let doc_map = {
        let db_guard = db.lock().await;
        db_guard.get_chunk_texts(&chunk_ids)?
    };

    let doc_texts: Vec<String> = doc_map.iter().map(|(_, text, _)| text.clone()).collect();

    let rerank_url = args.rerank_url.as_deref().unwrap_or(&cfg.rerank_url);

    let reranked = rerank(
        client,
        rerank_url,
        cfg,
        &optimized_query,
        &doc_texts,
        args.top_k,
    )
    .await?;

    if reranked.is_empty() {
        return Ok(prepend_expand_warning(
            "No sufficiently relevant matches.".to_string(),
            &expand_outcome,
        ));
    }

    let elapsed = t0.elapsed();
    debug!(
        "Query completed in {}, returning {} matches.",
        format_duration(elapsed),
        reranked.len()
    );

    let mut results = Vec::new();
    for (i, (idx, score)) in reranked.iter().enumerate() {
        if let Some((_id, text, parent)) = doc_map.get(*idx) {
            results.push(format!(
                "[{}] (Source: {}) Score: {:.4}\n{}",
                i + 1,
                parent,
                score,
                text
            ));
        }
    }

    Ok(prepend_expand_warning(
        results.join("\n\n---\n\n"),
        &expand_outcome,
    ))
}

/// Prefix the query response with a visible warning when the expander
/// failed. Success path is byte-identical to the pre-v2.9.0 format —
/// only callers hitting an expander failure see the prefix.
///
/// The prefix is regenerated from the current `ExpandOutcome` every
/// call, not cached — so a cached `chunk_ids` lookup still renders the
/// warning correctly when the expander is broken.
fn prepend_expand_warning(body: String, outcome: &ExpandOutcome) -> String {
    match outcome {
        ExpandOutcome::Ok => body,
        ExpandOutcome::Failed { reason } => {
            format!("⚠ Expander failed ({reason}): using fallback query\n\n{body}")
        }
    }
}

async fn run_search(
    db: &Arc<Mutex<Db>>,
    cfg: &Config,
    args: &QueryArgs,
    // Was `&Vec<f32>`. `&[f32]` is the honest type — no extra indirection,
    // and `&Vec<f32>` at the call site deref-coerces automatically.
    query_emb: &[f32],
    optimized_query: &str,
) -> anyhow::Result<Vec<String>> {
    let db_guard = db.lock().await;

    let chunk_ids: Vec<String> = if args.hybrid {
        debug!(
            "Using hybrid search with weights {} / {}",
            args.vector_weight, args.bm25_weight
        );
        db_guard
            .hybrid_search(
                &args.collection,
                query_emb.to_vec(),
                optimized_query,
                cfg.rerank_candidates * 2,
                args.vector_weight,
                args.bm25_weight,
                cfg.rescore_oversample,
            )?
            .into_iter()
            .map(|(id, _, _)| id)
            .collect()
    } else {
        db_guard
            .search(
                &args.collection,
                query_emb.to_vec(),
                cfg.rerank_candidates,
                cfg.rescore_oversample,
            )?
            .into_iter()
            .map(|(id, _, _)| id)
            .collect()
    };

    Ok(chunk_ids)
}

fn format_duration(d: std::time::Duration) -> String {
    let secs = d.as_secs();
    if secs < 60 {
        format!("{secs}s")
    } else {
        format!("{}m {}s", secs / 60, secs % 60)
    }
}
