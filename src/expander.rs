use regex::Regex;
use reqwest::Client;
use serde_json::json;
use std::sync::LazyLock;
use std::time::Duration;
use tracing::{debug, warn};

use crate::config::Config;

static QUOTE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"["']"#).unwrap());

pub async fn expand_query(client: &Client, cfg: &Config, query: &str) -> String {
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
        return query.to_string();
    }

    debug!("Broad query detected. Expanding: '{}'", query);

    let prompt = format!(
        "Du är en sökmotorsassistent. Generera 3-5 synonymer eller relaterade juridiska/tekniska sökord på svenska \
        för att bredda en sökning på: \"{query}\". Svara ENDAST med sökorden separerade med mellanslag. \
        Ingen introduktion, inga punktlistor och inga citattecken."
    );
    let payload = json!({
        "model": "local-llama-server",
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

    match req.send().await {
        Ok(resp) => {
            if let Ok(data) = resp.json::<serde_json::Value>().await
                && let Some(content) = data["choices"][0]["message"]["content"].as_str()
            {
                let expanded = content.trim();
                let expanded = QUOTE_RE.replace_all(expanded, "").to_string();
                let expanded = expanded.split_whitespace().collect::<Vec<_>>().join(" ");
                if !expanded.is_empty() && expanded.to_lowercase() != "null" {
                    let optimized = format!("{query} {expanded}");
                    debug!("Query expanded to: '{}'", optimized);
                    return optimized;
                }
            }
        }
        Err(e) => {
            warn!(
                "Query expansion API call failed ({}). Using static fallback.",
                e
            );
        }
    }

    let optimized = if query_lower.contains("rf")
        || query_lower.contains("regeringsform")
        || query_lower.contains("lag")
    {
        format!("{query} grundlag författning lagstiftning rättskälla paragrafer riksdag")
    } else {
        format!("{query} definition förklaring sammanfattning bakgrund information")
    };
    debug!("Query expanded (fallback) to: '{}'", optimized);
    optimized
}
