use crate::config::Config;
use futures::stream::{self, StreamExt};
use reqwest::Client;
use serde_json::json;
use std::time::{Duration, Instant};
use tracing::{debug, warn};

pub async fn get_embeddings(
    client: &Client,
    cfg: &Config,
    texts: &[String],
    label: &str,
) -> anyhow::Result<Vec<Vec<f32>>> {
    let total = texts.len();
    if total == 0 {
        return Ok(Vec::new());
    }

    let batch_size = cfg.embed_batch_size;
    // 2, not 4: concurrent-files (up to 4) × concurrent-batches (4) produced
    // 16 simultaneous requests to a 15W iGPU — the source of 5xx under load.
    // Users with headroom can raise this via RAG_MAX_CONCURRENT_REQUESTS.
    let max_concurrent = cfg.max_concurrent_requests.unwrap_or(2);
    let mut all_embeddings = Vec::with_capacity(total);
    let start = Instant::now();

    let batches: Vec<Vec<String>> = texts
        .chunks(batch_size)
        .map(<[std::string::String]>::to_vec)
        .collect();

    let total_batches = batches.len();
    let client_clone = client.clone();
    let cfg_clone = cfg.clone();

    let batch_futures = batches.into_iter().enumerate().map(|(batch_num, batch)| {
        let client = client_clone.clone();
        let cfg = cfg_clone.clone();
        let label = label.to_string();

        async move {
            let payload = json!({
                "input": batch,
                "model": cfg.embed_model,
            });

            let resp = post_with_retry(
                &client,
                &cfg.embed_url,
                &payload,
                cfg.timeout_secs,
                cfg.embed_max_retries,
            )
            .await?;

            let data: serde_json::Value = resp.json().await?;
            let data_array = data["data"]
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("Missing 'data' in embedding response"))?;

            let mut sorted = data_array.iter().collect::<Vec<_>>();
            sorted.sort_by_key(|v| v["index"].as_u64().unwrap_or(0));

            let mut batch_embeddings = Vec::with_capacity(sorted.len());
            for item in sorted {
                let emb: Vec<f32> = item["embedding"]
                    .as_array()
                    .ok_or_else(|| anyhow::anyhow!("Missing embedding"))?
                    .iter()
                    .map(|v| v.as_f64().unwrap_or(0.0) as f32)
                    .collect();
                batch_embeddings.push(emb);
            }

            let pct = (batch_num + 1) as f64 / total_batches as f64;
            let bar = progress_bar(pct, 30);
            debug!(
                "{} Embeddings batch {}/{} {}",
                label,
                batch_num + 1,
                total_batches,
                bar
            );

            Ok::<_, anyhow::Error>(batch_embeddings)
        }
    });

    let batch_results: Vec<Vec<Vec<f32>>> = stream::iter(batch_futures)
        .buffered(max_concurrent)
        .collect::<Vec<Result<Vec<Vec<f32>>, anyhow::Error>>>()
        .await
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;

    for batch in batch_results {
        all_embeddings.extend(batch);
    }

    let _ = start.elapsed();
    Ok(all_embeddings)
}

/// POST to the embedding endpoint with retries on transient failures.
///
/// Retries on: 5xx, 429, and network errors. Fails immediately on
/// non-retriable 4xx (400, 404, 415, ...). Exponential backoff:
/// 200 ms → 1 s → 5 s → (capped at 10 s per attempt). Respects
/// `RAG_EMBED_MAX_RETRIES` (default 3, 0 disables).
async fn post_with_retry(
    client: &Client,
    url: &str,
    payload: &serde_json::Value,
    timeout_secs: u64,
    max_retries: u32,
) -> anyhow::Result<reqwest::Response> {
    let mut delay = Duration::from_millis(200);
    let mut last_err: Option<anyhow::Error> = None;

    for attempt in 0..=max_retries {
        let result = client
            .post(url)
            .json(payload)
            .timeout(Duration::from_secs(timeout_secs))
            .send()
            .await;

        let retriable = match &result {
            Ok(resp) => {
                let status = resp.status();
                status.is_server_error() || status.as_u16() == 429
            }
            Err(_) => true, // network errors are retriable
        };

        if !retriable {
            // Success or non-retriable 4xx → convert via error_for_status.
            // This is the fix: without it, a 4xx response body would parse
            // as JSON and produce "Missing 'data' in embedding response".
            return result?.error_for_status().map_err(Into::into);
        }

        if attempt < max_retries {
            match &result {
                Ok(resp) => warn!(
                    attempt = attempt + 1,
                    status = %resp.status(),
                    retry_in_ms = delay.as_millis(),
                    "Embedding request returned retriable status, retrying"
                ),
                Err(e) => warn!(
                    attempt = attempt + 1,
                    error = %e,
                    retry_in_ms = delay.as_millis(),
                    "Embedding request failed (network), retrying"
                ),
            }
            tokio::time::sleep(delay).await;
            delay = (delay * 5).min(Duration::from_secs(10));
            last_err = Some(match result {
                Ok(resp) => anyhow::anyhow!("HTTP status {} for url ({url})", resp.status()),
                Err(e) => e.into(),
            });
            continue;
        }

        return match result {
            Ok(resp) => resp.error_for_status().map_err(Into::into),
            Err(e) => Err(e.into()),
        };
    }

    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("embedding retries exhausted")))
}

fn progress_bar(pct: f64, width: usize) -> String {
    let filled = (pct * width as f64) as usize;
    let bar: String = "█".repeat(filled) + &"░".repeat(width - filled);
    format!("[{}] {:.0}%", bar, pct * 100.0)
}
