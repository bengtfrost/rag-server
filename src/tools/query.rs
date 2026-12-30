use clap::Args;
use serde::Deserialize;
use std::sync::Arc;
use std::sync::Mutex;
use tracing::debug;

use crate::cache::{CacheKey, CachedQueryResult, QUERY_CACHE};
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
    #[serde(default)]
    pub hybrid: bool,
    #[arg(long, default_value = "0.7")]
    #[serde(default = "default_vector_weight")]
    pub vector_weight: f64,
    #[arg(long, default_value = "0.3")]
    #[serde(default = "default_bm25_weight")]
    pub bm25_weight: f64,
    #[arg(long)]
    #[serde(default)]
    pub no_cache: bool,
}

fn default_top_k() -> usize {
    5
}

fn default_vector_weight() -> f64 {
    0.7
}

fn default_bm25_weight() -> f64 {
    0.3
}

/// Build a short, UTF-8-safe preview of the query for logging.
///
/// v3.0 fix: the previous implementation sliced by byte offset
/// (`&q[..80]`), which panics when a multibyte character straddles byte
/// 80 — a real crash on any non-ASCII query longer than 80 bytes. This
/// truncates by `char`, which is always safe.
fn query_preview(q: &str) -> String {
    const MAX: usize = 80;
    if q.chars().count() <= MAX {
        return q.to_string();
    }
    let mut out: String = q.chars().take(MAX).collect();
    out.push_str("...");
    out
}

pub async fn query(
    db: &Arc<Mutex<Db>>,
    cfg: &Config,
    client: &reqwest::Client,
    args: QueryArgs,
) -> anyhow::Result<String> {
    let t0 = std::time::Instant::now();
    let collection = args.collection.clone();
    let result = query_inner(db, cfg, client, args).await;
    debug!(
        collection = %collection,
        elapsed_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
        ok = result.is_ok(),
        "query complete"
    );
    result
}

async fn query_inner(
    db: &Arc<Mutex<Db>>,
    cfg: &Config,
    client: &reqwest::Client,
    args: QueryArgs,
) -> anyhow::Result<String> {
    if args.query.trim().is_empty() {
        anyhow::bail!("Query must not be empty");
    }

    // Fail fast on an unknown collection before spending an expander/embed
    // call or returning a misleading "Found nothing relevant."
    {
        let collection = args.collection.clone();
        crate::db::run_db(db, move |locked| locked.require_collection(&collection)).await?;
    }

    // Build the cache key from the *raw* query — before expansion and
    // before embedding. That ordering is what lets a cache hit skip
    // both HTTP calls (the embedding is the expensive one on a local
    // backend; expansion is a 3s-timeout LLM call).
    let cache_key = CacheKey::new(
        &args.collection,
        &args.query,
        args.hybrid,
        args.vector_weight,
        args.bm25_weight,
        cfg.rerank_candidates,
        cfg.rescore_oversample,
        &cfg.embed_model,
    );

    let (chunk_ids, optimized_query, expand_outcome): (Vec<String>, String, Option<ExpandOutcome>) =
        if args.no_cache {
            let (optimized_query, expand_outcome) = expand_query(client, cfg, &args.query).await;
            let query_emb = embed_query(client, cfg, &optimized_query).await?;
            let ids = run_search(db, cfg, &args, &query_emb, &optimized_query).await?;
            (ids, optimized_query, Some(expand_outcome))
        } else if let Some(cached) = QUERY_CACHE.get(&cache_key) {
            debug!(
                collection = %args.collection,
                query = %query_preview(&args.query),
                "Cache hit for query"
            );
            // Reuse the cached optimized_query for reranking. It is the
            // same query the expander produced when this entry was
            // created, so the reranker sees identical input — no
            // semantic drift between hit and miss.
            (
                cached.chunk_ids.clone(),
                cached.optimized_query.clone(),
                None,
            )
        } else {
            debug!(
                collection = %args.collection,
                query = %query_preview(&args.query),
                "Cache miss for query"
            );
            let (optimized_query, expand_outcome) = expand_query(client, cfg, &args.query).await;
            let query_emb = embed_query(client, cfg, &optimized_query).await?;
            let ids = run_search(db, cfg, &args, &query_emb, &optimized_query).await?;
            QUERY_CACHE.insert(
                cache_key,
                CachedQueryResult {
                    chunk_ids: ids.clone(),
                    optimized_query: optimized_query.clone(),
                },
            );
            (ids, optimized_query, Some(expand_outcome))
        };

    debug!(
        "Query: '{}' in collection '{}'",
        query_preview(&optimized_query),
        args.collection
    );

    if chunk_ids.is_empty() {
        return Ok(prepend_expand_warning(
            "Found nothing relevant.".to_string(),
            expand_outcome.as_ref(),
        ));
    }

    debug!("{} candidates fetched, fetching text...", chunk_ids.len());
    let doc_map = crate::db::run_db(db, move |locked| locked.get_chunk_texts(&chunk_ids)).await?;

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
            expand_outcome.as_ref(),
        ));
    }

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
        expand_outcome.as_ref(),
    ))
}

/// Embed a single query string. Returns the first vector, or an error
/// if the embedder returned an empty response.
async fn embed_query(
    client: &reqwest::Client,
    cfg: &Config,
    query: &str,
) -> anyhow::Result<Vec<f32>> {
    let texts = [query.to_string()];
    let emb = get_embeddings(client, cfg, &texts, "query").await?;
    emb.into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("No embedding returned"))
}

/// Prefix the query response with a visible warning when the expander
/// failed. Success path is byte-identical to the pre-v3.0.0 format.
///
/// v3.0: takes `Option<&ExpandOutcome>`. On a cache hit we did not
/// re-expand, so we don't know the current expander state; `None` means
/// "no warning". If the expander is broken now, run with `--no-cache`
/// to see the warning and get a fresh result.
fn prepend_expand_warning(body: String, outcome: Option<&ExpandOutcome>) -> String {
    match outcome {
        Some(ExpandOutcome::Failed { reason }) => {
            format!("⚠ Expander failed ({reason}): using fallback query\n\n{body}")
        }
        _ => body,
    }
}

async fn run_search(
    db: &Arc<Mutex<Db>>,
    cfg: &Config,
    args: &QueryArgs,
    query_emb: &[f32],
    optimized_query: &str,
) -> anyhow::Result<Vec<String>> {
    let hybrid = args.hybrid;
    let collection = args.collection.clone();
    let vector_weight = args.vector_weight;
    let bm25_weight = args.bm25_weight;
    let rerank_candidates = cfg.rerank_candidates;
    let oversample = cfg.rescore_oversample;
    let emb = query_emb.to_vec();
    let query = optimized_query.to_string();

    if hybrid {
        debug!(
            "Using hybrid search with weights {} / {}",
            vector_weight, bm25_weight
        );
    }

    let emb_h = emb.clone();

    crate::db::run_db(db, move |locked| {
        let ids: Vec<String> = if hybrid {
            locked
                .hybrid_search(
                    &collection,
                    emb_h,
                    &query,
                    rerank_candidates.saturating_mul(2),
                    vector_weight,
                    bm25_weight,
                    oversample,
                )?
                .into_iter()
                .map(|(id, _, _)| id)
                .collect()
        } else {
            locked
                .search(&collection, emb, rerank_candidates, oversample)?
                .into_iter()
                .map(|(id, _, _)| id)
                .collect()
        };
        Ok(ids)
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_short_ascii() {
        assert_eq!(query_preview("hello"), "hello");
    }

    #[test]
    fn preview_long_ascii_truncates() {
        let q = "a".repeat(100);
        let p = query_preview(&q);
        assert!(p.ends_with("..."));
        assert_eq!(p.chars().count(), 83);
    }

    #[test]
    fn preview_multibyte_does_not_panic() {
        // Regression: slicing `&q[..80]` panics when byte 80 lands inside
        // a multibyte char. 100 × 'å' = 200 bytes; 80 chars is 160 bytes,
        // so byte 80 is a char boundary here — but the point is we must
        // NEVER panic, and 80-chars-plus-"..." is the contract.
        let q = "å".repeat(100);
        let p = query_preview(&q);
        assert!(p.ends_with("..."));
        assert_eq!(p.chars().count(), 83);
    }

    #[test]
    fn preview_boundary_exactly_80_no_truncation() {
        let q = "a".repeat(80);
        let p = query_preview(&q);
        assert_eq!(p, q);
    }

    #[test]
    fn preview_boundary_81_truncates() {
        let q = "a".repeat(81);
        let p = query_preview(&q);
        assert!(p.ends_with("..."));
        assert_eq!(p.chars().count(), 83);
    }

    #[tokio::test]
    async fn empty_and_whitespace_queries_are_rejected() {
        let db = Arc::new(Mutex::new(Db::new(":memory:").expect("test DB open")));
        let cfg = Config::test_default();
        let client = reqwest::Client::new();
        for q in ["", "   ", "\t\n"] {
            let args = QueryArgs {
                collection: "c".to_string(),
                query: q.to_string(),
                top_k: 5,
                rerank_url: None,
                hybrid: false,
                vector_weight: 0.7,
                bm25_weight: 0.3,
                no_cache: true,
            };
            let err = query_inner(&db, &cfg, &client, args)
                .await
                .expect_err("empty query must be rejected");
            assert!(err.to_string().contains("must not be empty"));
        }
    }
}
