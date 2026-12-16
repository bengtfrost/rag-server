use regex::Regex;
use reqwest::Client;
use serde_json::json;
use std::sync::LazyLock;
use std::time::Duration;
use tracing::{debug, warn};

use crate::config::Config;

static QUOTE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"["']"#).unwrap());

/// Outcome of a query-expansion attempt. Callers should surface
/// `Failed` to the user — an expander that is silently broken looks
/// identical to "no useful synonyms found" otherwise, and both look
/// like a search quality drop rather than a misconfiguration.
#[derive(Debug, Clone)]
pub enum ExpandOutcome {
    /// Expander returned useful content, or expansion was not needed
    /// for this query (the broad-keyword check did not fire).
    Ok,
    /// Expander failed and the caller used a fallback query.
    /// `reason` is a short diagnostic — enough to point at the cause
    /// without a full error chain. Surfaced in the response prefix.
    Failed { reason: String },
}

pub async fn expand_query(client: &Client, cfg: &Config, query: &str) -> (String, ExpandOutcome) {
    /// Broad-query keywords that trigger LLM expansion. Static so the list
    /// lives in `.rodata` and isn't rebuilt per call.
    const BROAD_KEYWORDS: &[&str] = &[
        "berätta om",
        "vad är",
        "förklara",
        "beskriv",
        "vad handlar om",
        "vad innebär",
        "vad betyder",
        "hur fungerar",
        "vad gör",
    ];
    let query_lower = query.to_lowercase();
    let needs_expansion = BROAD_KEYWORDS.iter().any(|kw| query_lower.contains(kw));
    if !needs_expansion {
        return (query.to_string(), ExpandOutcome::Ok);
    }

    debug!("Broad query detected. Expanding: '{}'", query);

    let prompt = format!(
        "Du är en sökmotorsassistent. Generera 3-5 synonymer eller relaterade juridiska/tekniska sökord på svenska \
        för att bredda en sökning på: \"{query}\". Svara ENDAST med sökorden separerade med mellanslag. \
        Ingen introduktion, inga punktlistor och inga citattecken."
    );
    let payload = json!({
        "model": cfg.expand_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": 50,
    });

    let mut req = client
        .post(&cfg.expand_url)
        .json(&payload)
        .timeout(Duration::from_secs(cfg.expand_timeout_secs));

    // Only send an Authorization header when a token is configured. The old
    // hardcoded "Bearer sk-unused" forced every backend to see a bogus token.
    if let Some(token) = &cfg.expand_auth_token {
        req = req.header("Authorization", format!("Bearer {token}"));
    }

    let outcome = match req.send().await {
        Ok(resp) => {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            if status.is_success() {
                match serde_json::from_str::<serde_json::Value>(&body) {
                    Ok(data) => {
                        if let Some(content) = data["choices"][0]["message"]["content"].as_str() {
                            let expanded = content.trim();
                            let expanded = QUOTE_RE.replace_all(expanded, "").to_string();
                            let expanded =
                                expanded.split_whitespace().collect::<Vec<_>>().join(" ");
                            if !expanded.is_empty() && expanded.to_lowercase() != "null" {
                                let optimized = format!("{query} {expanded}");
                                debug!("Query expanded to: '{}'", optimized);
                                return (optimized, ExpandOutcome::Ok);
                            }
                        }
                        // 2xx but no usable content — the expander
                        // "succeeded" from HTTP's perspective but produced
                        // nothing. Treat as failure so the caller learns
                        // the LLM is returning empty completions.
                        warn!(
                            url = %cfg.expand_url,
                            "Query expansion returned 2xx but no usable content. Using fallback."
                        );
                        ExpandOutcome::Failed {
                            reason: "no content in response".to_string(),
                        }
                    }
                    Err(e) => {
                        warn!(
                            url = %cfg.expand_url,
                            error = %e,
                            "Query expansion returned 2xx but response was not valid JSON. Using fallback."
                        );
                        ExpandOutcome::Failed {
                            reason: "malformed response".to_string(),
                        }
                    }
                }
            } else {
                // A 4xx from a running server returns immediately — the
                // 3 s timeout only applies to unreachable/slow endpoints.
                // Either way, this is a failure the caller needs to know
                // about: without it, "expander misconfigured" looks the
                // same as "no useful synonyms found".
                let reason = extract_http_error_reason(&body, status.as_u16());
                warn!(
                    status = %status,
                    url = %cfg.expand_url,
                    reason = %reason,
                    "Query expansion returned non-success HTTP status. Using fallback."
                );
                ExpandOutcome::Failed { reason }
            }
        }
        Err(e) => {
            let reason = classify_reqwest_error(&e);
            warn!(
                error = %e,
                url = %cfg.expand_url,
                "Query expansion API call failed. Using fallback."
            );
            ExpandOutcome::Failed { reason }
        }
    };

    let optimized = fallback_expansion(query, &query_lower);
    debug!("Query expanded (fallback) to: '{}'", optimized);
    (optimized, outcome)
}

/// Extract a short human-readable reason from an HTTP error response
/// body. OpenAI-compatible APIs return `{"error": {"message": "..."}}`
/// on 4xx — parse that if present, else fall back to just the status
/// code. Message is truncated at 60 chars so the response prefix stays
/// readable.
fn extract_http_error_reason(body: &str, status_code: u16) -> String {
    if let Ok(json) = serde_json::from_str::<serde_json::Value>(body)
        && let Some(msg) = json["error"]["message"].as_str()
    {
        let truncated = if msg.chars().count() > 60 {
            let mut s: String = msg.chars().take(57).collect();
            s.push_str("...");
            s
        } else {
            msg.to_string()
        };
        return format!("HTTP {status_code}: {truncated}");
    }
    format!("HTTP {status_code}")
}

/// Map a `reqwest::Error` to a short diagnostic string. The expander's
/// `reason` is shown to the user via the query response prefix — keep
/// it short and useful. The full error is logged at WARN.
fn classify_reqwest_error(e: &reqwest::Error) -> String {
    if e.is_timeout() {
        "timeout".to_string()
    } else if e.is_connect() {
        "connection refused".to_string()
    } else if e.is_request() {
        "request error".to_string()
    } else if e.is_body() || e.is_decode() {
        "malformed response".to_string()
    } else {
        "network error".to_string()
    }
}

/// Static fallback expansion — the pre-v2.9.0 behaviour, moved into a
/// helper so both the failure paths and future changes keep it in sync.
fn fallback_expansion(query: &str, query_lower: &str) -> String {
    if query_lower.contains("rf")
        || query_lower.contains("regeringsform")
        || query_lower.contains("lag")
    {
        format!("{query} grundlag författning lagstiftning rättskälla paragrafer riksdag")
    } else {
        format!("{query} definition förklaring sammanfattning bakgrund information")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn expand_query_fallback_on_unreachable_url() {
        // Port 1 is closed on any normal system → connection refused
        // immediately, not a 3 s timeout. Test runs fast.
        let mut cfg = Config::test_default();
        cfg.expand_url = "http://127.0.0.1:1/not-here".to_string();
        cfg.expand_timeout_secs = 1;
        let client = Client::builder().build().expect("build client");

        let (query, outcome) = expand_query(&client, &cfg, "vad är regeringsformen").await;

        // Fallback query keeps the original + appended keywords.
        assert!(query.starts_with("vad är regeringsformen"));
        assert!(
            matches!(outcome, ExpandOutcome::Failed { .. }),
            "expected Failed outcome, got: {outcome:?}"
        );
    }

    #[tokio::test]
    async fn expand_query_no_expansion_needed() {
        // Non-broad query → expander not called → Ok outcome.
        let cfg = Config::test_default();
        let client = Client::builder().build().expect("build client");

        let (query, outcome) = expand_query(&client, &cfg, "rust ownership").await;

        assert_eq!(query, "rust ownership");
        assert!(
            matches!(outcome, ExpandOutcome::Ok),
            "expected Ok outcome, got: {outcome:?}"
        );
    }
}
