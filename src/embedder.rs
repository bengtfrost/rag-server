use crate::config::Config;
use futures::stream::{self, StreamExt};
use reqwest::Client;
use serde_json::json;
use std::time::Duration;
use tracing::{debug, warn};

/// Resolved embedding endpoint configuration.
///
/// Extracted from `Config` so tests can exercise
/// `get_embeddings_with_endpoint` against a mock HTTP server without
/// having to construct a full 30-field `Config`. The production entry
/// point (`get_embeddings`) is unchanged — it builds an `EmbedEndpoint`
/// from `Config` and delegates.
#[derive(Clone)]
pub struct EmbedEndpoint {
    pub url: String,
    pub model: String,
    pub batch_size: usize,
    pub max_concurrent: usize,
    pub timeout_secs: u64,
    pub max_retries: u32,
}

impl EmbedEndpoint {
    pub fn from_config(cfg: &Config) -> Self {
        Self {
            url: cfg.embed_url.clone(),
            model: cfg.embed_model.clone(),
            batch_size: cfg.embed_batch_size,
            max_concurrent: cfg.max_concurrent_requests,
            timeout_secs: cfg.timeout_secs,
            max_retries: cfg.embed_max_retries,
        }
    }
}

pub async fn get_embeddings(
    client: &Client,
    cfg: &Config,
    texts: &[String],
    label: &str,
) -> anyhow::Result<Vec<Vec<f32>>> {
    let endpoint = EmbedEndpoint::from_config(cfg);
    get_embeddings_with_endpoint(client, &endpoint, texts, label).await
}

pub async fn get_embeddings_with_endpoint(
    client: &Client,
    endpoint: &EmbedEndpoint,
    texts: &[String],
    label: &str,
) -> anyhow::Result<Vec<Vec<f32>>> {
    let total = texts.len();
    if total == 0 {
        return Ok(Vec::new());
    }

    let batch_size = endpoint.batch_size;
    // 2, not 4: concurrent-files (up to 4) × concurrent-batches (4) produced
    // 16 simultaneous requests to a 15W iGPU — the source of 5xx under load.
    // Users with headroom can raise this via RAG_MAX_CONCURRENT_REQUESTS.
    let max_concurrent = endpoint.max_concurrent;
    let mut all_embeddings = Vec::with_capacity(total);

    let batches: Vec<Vec<String>> = texts
        .chunks(batch_size)
        .map(<[std::string::String]>::to_vec)
        .collect();

    let total_batches = batches.len();
    let client_clone = client.clone();
    let endpoint_clone = endpoint.clone();

    let batch_futures = batches.into_iter().enumerate().map(|(batch_num, batch)| {
        let client = client_clone.clone();
        let endpoint = endpoint_clone.clone();
        let label = label.to_string();

        async move {
            let payload = json!({
                "input": batch,
                "model": endpoint.model,
            });

            let resp = post_with_retry(
                &client,
                &endpoint.url,
                &payload,
                endpoint.timeout_secs,
                endpoint.max_retries,
            )
            .await?;

            let data: serde_json::Value = resp.json().await?;
            let data_array = data["data"]
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("Missing 'data' in embedding response"))?;

            validate_embedding_indices(data_array)?;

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

            validate_embedding_batch_count(batch_embeddings.len(), batch.len())?;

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

    Ok(all_embeddings)
}

/// POST with retries on transient failures. Shared by the embedder and
/// reranker paths so both have consistent retry behavior.
///
/// Retries on: 5xx, 429, and network errors. Fails immediately on
/// non-retriable 4xx (400, 404, 415, ...). Exponential backoff:
/// 200 ms → 1 s → 5 s → (capped at 10 s per attempt). Respects
/// `RAG_EMBED_MAX_RETRIES` (default 3, 0 disables).
pub async fn post_with_retry(
    client: &Client,
    url: &str,
    payload: &serde_json::Value,
    timeout_secs: u64,
    max_retries: u32,
) -> anyhow::Result<reqwest::Response> {
    let mut delay = Duration::from_millis(200);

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
            Err(_) => true,
        };

        if !retriable {
            return result?.error_for_status().map_err(Into::into);
        }

        if attempt < max_retries {
            match &result {
                Ok(resp) => warn!(
                    attempt = attempt + 1,
                    status = %resp.status(),
                    retry_in_ms = delay.as_millis(),
                    "HTTP request returned retriable status, retrying"
                ),
                Err(e) => warn!(
                    attempt = attempt + 1,
                    error = %e,
                    retry_in_ms = delay.as_millis(),
                    "HTTP request failed (network), retrying"
                ),
            }
            tokio::time::sleep(delay).await;
            delay = (delay * 5).min(Duration::from_secs(10));
            continue;
        }

        // Last attempt was retriable and we're out of retries.
        return match result {
            Ok(resp) => resp.error_for_status().map_err(Into::into),
            Err(e) => Err(e.into()),
        };
    }

    unreachable!("loop above returns on every path")
}

fn progress_bar(pct: f64, width: usize) -> String {
    let filled = (pct * width as f64) as usize;
    let bar: String = "█".repeat(filled) + &"░".repeat(width - filled);
    format!("[{}] {:.0}%", bar, pct * 100.0)
}


/// Verify the embedding backend returned the expected number of vectors
/// for a batch. A truncated response would otherwise silently misalign
/// chunks and embeddings — the ith vector would pair with the wrong chunk.
fn validate_embedding_batch_count(returned: usize, requested: usize) -> anyhow::Result<()> {
    if returned != requested {
        anyhow::bail!(
            "Embedding backend returned {returned} vectors for a batch of {requested} texts"
        );
    }
    Ok(())
}

/// Verify embedding response indices are consistent.
///
/// Two valid shapes:
/// - All items have `index` and it forms a 0..n-1 permutation (the API spec)
/// - No items have `index` — fall back to response order (some backends omit it)
///
/// Rejects: mixed presence (some items have index, some don't), gaps
/// (e.g. [0, 1, 3]), or duplicates (e.g. [0, 0, 1]). Any of these would
/// leave chunk/vector pairs misaligned once sorted, silently.
fn validate_embedding_indices(data_array: &[serde_json::Value]) -> anyhow::Result<()> {
    let present = data_array.iter().filter(|v| v["index"].is_u64()).count();
    if present == 0 {
        return Ok(());
    }
    if present != data_array.len() {
        anyhow::bail!(
            "Embedding response has mixed presence of 'index' field: \
             {present} of {} items have it",
            data_array.len()
        );
    }
    let mut indices: Vec<u64> = data_array
        .iter()
        .map(|v| v["index"].as_u64().unwrap())
        .collect();
    indices.sort_unstable();
    for (pos, &idx) in indices.iter().enumerate() {
        if idx != pos as u64 {
            anyhow::bail!(
                "Embedding response has non-contiguous 'index' fields: \
                 expected {pos}, got {idx}"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{validate_embedding_batch_count, validate_embedding_indices};
    use serde_json::json;

    #[test]
    fn embedding_batch_count_mismatch_errors() {
        let err = validate_embedding_batch_count(2, 3).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains('2'), "expected '2' in: {msg}");
        assert!(msg.contains('3'), "expected '3' in: {msg}");
    }

    #[test]
    fn valid_index_permutation_passes() {
        let data = vec![
            json!({"index": 0, "embedding": [0.1, 0.2]}),
            json!({"index": 1, "embedding": [0.3, 0.4]}),
            json!({"index": 2, "embedding": [0.5, 0.6]}),
        ];
        validate_embedding_indices(&data).unwrap();
    }

    #[test]
    fn non_contiguous_indices_error() {
        let gap = vec![
            json!({"index": 0}),
            json!({"index": 1}),
            json!({"index": 3}),
        ];
        assert!(validate_embedding_indices(&gap).is_err(), "gap must fail");

        let dup = vec![
            json!({"index": 0}),
            json!({"index": 0}),
            json!({"index": 1}),
        ];
        assert!(validate_embedding_indices(&dup).is_err(), "duplicate must fail");
    }

    #[test]
    fn missing_indices_pass() {
        let data = vec![
            json!({"embedding": [0.1]}),
            json!({"embedding": [0.2]}),
        ];
        validate_embedding_indices(&data).unwrap();
    }

    #[test]
    fn mixed_index_presence_errors() {
        let data = vec![
            json!({"index": 0}),
            json!({"embedding": [0.1]}),
        ];
        assert!(validate_embedding_indices(&data).is_err(), "mixed must fail");
    }

    /// End-to-end test for audit §4 #3: a backend that returns fewer
    /// vectors than requested must be rejected with a descriptive error,
    /// not silently paired with the wrong texts.
    ///
    /// Uses a raw `TcpListener` — no new dependencies. Mirrors the
    /// real `post_with_retry` path (HTTP request, JSON parse, index
    /// check, batch-count check) so it exercises everything except the
    /// actual serialization of `Config`.
    #[tokio::test]
    async fn get_embeddings_rejects_truncated_response() {
        use super::{get_embeddings_with_endpoint, EmbedEndpoint};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            // Drain whatever the client sends — we don't parse the request,
            // only the response matters here.
            let mut buf = [0u8; 4096];
            let _ = socket.read(&mut buf).await;

            // Truncated response: 2 vectors for the 3-text batch below.
            // Without validate_embedding_batch_count, this would be
            // silently accepted and the third text would pair with the
            // wrong vector (or be dropped).
            let body = r#"{"data":[{"index":0,"embedding":[0.1]},{"index":1,"embedding":[0.2]}]}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        });

        let client = reqwest::Client::new();
        let endpoint = EmbedEndpoint {
            url: format!("http://{addr}/v1/embeddings"),
            model: "test".to_string(),
            batch_size: 3,
            max_concurrent: 1,
            timeout_secs: 10,
            max_retries: 0,  // fail on first attempt, no retry delay
        };

        let texts = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let err = get_embeddings_with_endpoint(&client, &endpoint, &texts, "test")
            .await
            .expect_err("truncated response must be rejected");

        server.await.unwrap();

        let msg = err.to_string();
        assert!(msg.contains('2'), "error should mention count '2': {msg}");
        assert!(msg.contains('3'), "error should mention count '3': {msg}");
    }
}
