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

    let mut indexed = parse_ranked_results(results, documents.len())?;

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

/// Parse the `results` array from a rerank response into `(document
/// index, score)` pairs, rejecting entries that cannot safely be used to
/// index the candidate list: missing/non-integer indices, indices outside
/// `0..num_docs`, duplicate indices, and missing/non-finite scores.
///
/// Previously an out-of-range index slipped through and was silently
/// dropped later by `doc_map.get(*idx)`, and duplicates could appear
/// twice in the final results.
fn parse_ranked_results(
    results: &[serde_json::Value],
    num_docs: usize,
) -> anyhow::Result<Vec<(usize, f64)>> {
    let mut seen = vec![false; num_docs];
    let mut indexed = Vec::with_capacity(results.len());
    for item in results {
        let raw_idx = item["index"]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("Missing or invalid 'index' in rerank response"))?;
        let idx = usize::try_from(raw_idx)
            .map_err(|_| anyhow::anyhow!("Rerank index {raw_idx} out of range"))?;
        if idx >= num_docs {
            anyhow::bail!("Rerank index {idx} out of range (document count: {num_docs})");
        }
        if seen[idx] {
            anyhow::bail!("Duplicate rerank index {idx}");
        }
        seen[idx] = true;
        let score = item["relevance_score"].as_f64().ok_or_else(|| {
            anyhow::anyhow!("Missing or invalid 'relevance_score' in rerank response")
        })?;
        if !score.is_finite() {
            anyhow::bail!("Non-finite relevance_score {score} at rerank index {idx}");
        }
        indexed.push((idx, score));
    }
    Ok(indexed)
}

#[cfg(test)]
mod tests {
    use super::parse_ranked_results;
    use serde_json::json;

    #[test]
    fn parses_valid_results() {
        let results = vec![
            json!({"index": 2, "relevance_score": 0.9}),
            json!({"index": 0, "relevance_score": 0.1}),
        ];
        let parsed = parse_ranked_results(&results, 3).unwrap();
        assert_eq!(parsed, vec![(2, 0.9), (0, 0.1)]);
    }

    #[test]
    fn rejects_out_of_range_index() {
        let results = vec![json!({"index": 3, "relevance_score": 0.9})];
        assert!(parse_ranked_results(&results, 3).is_err());
    }

    #[test]
    fn rejects_duplicate_index() {
        let results = vec![
            json!({"index": 1, "relevance_score": 0.9}),
            json!({"index": 1, "relevance_score": 0.8}),
        ];
        assert!(parse_ranked_results(&results, 3).is_err());
    }

    #[test]
    fn rejects_missing_or_non_integer_index_and_score() {
        let results = vec![json!({"index": -1, "relevance_score": 0.9})];
        assert!(parse_ranked_results(&results, 3).is_err());
        let results = vec![json!({"index": 0})];
        assert!(parse_ranked_results(&results, 3).is_err());
        let results = vec![json!({"index": 0, "relevance_score": null})];
        assert!(parse_ranked_results(&results, 3).is_err());
    }
}
