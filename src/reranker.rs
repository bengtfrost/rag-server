use crate::config::Config;
use crate::embedder::post_with_retry;
use reqwest::Client;
use serde_json::json;
use tracing::debug;

pub async fn rerank(
    client: &Client,
    rerank_url: &str,
    cfg: &Config,
    query: &str,
    documents: &[String],
    top_n: usize,
) -> anyhow::Result<Vec<(usize, f64)>> {
    if documents.is_empty() {
        return Ok(Vec::new());
    }

    // v3.0: `rerank_min_candidates` is now `usize` (non-optional), with
    // the default applied in `Config::from_env`. No `unwrap_or(3)` here.
    let min_candidates = cfg.rerank_min_candidates;
    if documents.len() <= min_candidates {
        debug!(
            "Skipping reranking: only {} candidates (threshold: {})",
            documents.len(),
            min_candidates
        );
        return Ok(documents
            .iter()
            .enumerate()
            .take(top_n)
            .map(|(i, _)| (i, 1.0))
            .collect());
    }

    debug!("Reranking {} candidates via {rerank_url}", documents.len());

    let payload = json!({
        "model": cfg.rerank_model,
        "query": query,
        "documents": documents,
    });

    // v3.0: retry transient failures the same way the embedder does.
    // Previously the reranker did a single `send()` — one 5xx and the
    // whole query failed.
    let resp = post_with_retry(
        client,
        rerank_url,
        &payload,
        cfg.timeout_secs,
        cfg.embed_max_retries,
    )
    .await?;

    let data: serde_json::Value = resp.json().await?;
    let results = data["results"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("Missing 'results' in rerank response"))?;

    let mut indexed = Vec::new();
    for item in results {
        let idx = item["index"]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("Missing index"))? as usize;
        let score = item["relevance_score"]
            .as_f64()
            .ok_or_else(|| anyhow::anyhow!("Missing relevance_score"))?;
        indexed.push((idx, score));
    }

    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    // `>` — a score exactly equal to `rerank_min_score` is dropped. The
    // default of 0.3 corresponds to "clear relevance" for BGE sigmoid
    // outputs; treating equality as "not enough" is intentional.
    let filtered: Vec<(usize, f64)> = indexed
        .into_iter()
        .filter(|(_, score)| *score > cfg.rerank_min_score)
        .take(top_n)
        .collect();

    debug!(
        "Reranking done: {} hits above threshold {}",
        filtered.len(),
        cfg.rerank_min_score
    );
    Ok(filtered)
}
