use rayon::prelude::*;
use regex::Regex;
use std::sync::{LazyLock, OnceLock};
use tokenizers::Tokenizer;

/// Sentences end with `.`, `!`, or `?` followed by whitespace and an
/// **uppercase** letter. The uppercase requirement is deliberate —
/// it avoids splitting "e.g. something" and "i.e. x" — but it means
/// lowercase-only text (e.g. some legal styles, code comments) will
/// not split on sentence boundaries and will fall back to token-limit
/// chunking. Known trade-off.
static SENTENCE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"([.!?])\s+([A-ZÅÄÖ])").unwrap());

static TOKENIZER: OnceLock<Result<Tokenizer, String>> = OnceLock::new();

fn load_tokenizer(path: &str) -> anyhow::Result<&'static Tokenizer> {
    TOKENIZER
        .get_or_init(|| {
            Tokenizer::from_file(path).map_err(|e| {
                format!(
                    "Failed to load tokenizer from '{path}': {e}\n\
                     The BGE-M3 tokenizer ships tracked at resources/tokenizer.json \
                     (since v2.4.2). If it's missing, re-download with:\n  \
                     curl -L https://huggingface.co/BAAI/bge-m3/resolve/main/tokenizer.json \\\n       \
                     -o resources/tokenizer.json\n\
                     Or set RAG_TOKENIZER_PATH to point elsewhere."
                )
            })
        })
        .as_ref()
        .map_err(|e| anyhow::anyhow!("{e}"))
}

pub struct BgeChunker {
    tokenizer: &'static Tokenizer,
}

/// Split `text` into sentences on `.`, `!`, `?` followed by whitespace
/// and an uppercase letter.
///
/// Free function rather than a method so tests can exercise the logic
/// without constructing a `BgeChunker` (which requires loading the
/// tokenizer from disk, and the `OnceLock` may not be initialized).
/// [`BgeChunker::split_sentences`] delegates here.
///
/// The uppercase-after-punctuation requirement is deliberate — it
/// avoids splitting "e.g. something" and "i.e. x" — but it means
/// lowercase-only text (some legal styles, code comments) will not
/// split on sentence boundaries and will fall back to token-limit
/// chunking. Known trade-off.
pub(crate) fn split_sentences_impl(text: &str) -> Vec<String> {
    let text_clean = text.replace('\n', " ");
    let mut sentences = Vec::new();
    let mut start = 0;
    for cap in SENTENCE_RE.captures_iter(&text_clean) {
        let end = cap.get(1).unwrap().end();
        let sentence = text_clean[start..end].trim();
        if !sentence.is_empty() {
            sentences.push(sentence.to_string());
        }
        start = end;
    }
    if start < text_clean.len() {
        let sentence = text_clean[start..].trim();
        if !sentence.is_empty() {
            sentences.push(sentence.to_string());
        }
    }
    sentences
}

impl BgeChunker {
    pub fn new(path: &str) -> anyhow::Result<Self> {
        Ok(Self {
            tokenizer: load_tokenizer(path)?,
        })
    }

    // Kept as a method (rather than an associated fn) for API symmetry with
    // `chunk_text`, and because external callers use `chunker.split_sentences(..)`.
    // Delegates to the free function so tests can run without the tokenizer.
    #[allow(clippy::unused_self)]
    pub fn split_sentences(&self, text: &str) -> Vec<String> {
        split_sentences_impl(text)
    }

    pub fn count_tokens(&self, text: &str) -> usize {
        self.tokenizer
            .encode(text, false)
            .map_or(0, |e| e.get_ids().len())
    }

    pub fn chunk_text(&self, text: &str, max_tokens: usize, overlap_tokens: usize) -> Vec<String> {
        let sentences = self.split_sentences(text);
        if sentences.is_empty() {
            return Vec::new();
        }

        // Tokenization dominates cost; parallelize it for large inputs while keeping
        // chunking itself sequential so overlap across chunk boundaries stays correct.
        let token_counts: Vec<usize> = if sentences.len() > 500 {
            sentences.par_iter().map(|s| self.count_tokens(s)).collect()
        } else {
            sentences.iter().map(|s| self.count_tokens(s)).collect()
        };

        self.chunk_text_with_counts(&sentences, &token_counts, max_tokens, overlap_tokens)
    }

    // Kept as a method for API symmetry; the state is threaded via the
    // explicit `sentences` / `token_counts` arguments, not `self`.
    #[allow(clippy::unused_self)]
    fn chunk_text_with_counts(
        &self,
        sentences: &[String],
        token_counts: &[usize],
        max_tokens: usize,
        overlap_tokens: usize,
    ) -> Vec<String> {
        debug_assert_eq!(sentences.len(), token_counts.len());

        let mut chunks = Vec::new();
        let mut current: Vec<(String, usize)> = Vec::new();
        let mut current_tokens = 0usize;

        for (sent, &tokens) in sentences.iter().zip(token_counts.iter()) {
            if current_tokens + tokens > max_tokens && !current.is_empty() {
                chunks.push(join_sentences(&current));

                let mut overlap: Vec<(String, usize)> = Vec::new();
                let mut overlap_count = 0usize;
                for (s, sn) in current.iter().rev() {
                    if overlap_count + sn <= overlap_tokens {
                        overlap.insert(0, (s.clone(), *sn));
                        overlap_count += sn;
                    } else {
                        break;
                    }
                }
                current = overlap;
                current_tokens = overlap_count;
            }
            current.push((sent.clone(), tokens));
            current_tokens += tokens;
        }

        if !current.is_empty() {
            chunks.push(join_sentences(&current));
        }
        chunks
    }
}

fn join_sentences(items: &[(String, usize)]) -> String {
    items
        .iter()
        .map(|(s, _)| s.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn chunk_text_exact(
    text: &str,
    max_tokens: usize,
    overlap_tokens: usize,
    tokenizer_path: &str,
) -> anyhow::Result<Vec<String>> {
    let chunker = BgeChunker::new(tokenizer_path)?;
    Ok(chunker.chunk_text(text, max_tokens, overlap_tokens))
}

#[cfg(test)]
mod tests {
    use super::split_sentences_impl;

    // These tests exercise `split_sentences_impl` directly, so they do not
    // touch the tokenizer `OnceLock` — no disk read, no CI-portability
    // problem. `BgeChunker::split_sentences` is a one-line delegate.

    #[test]
    fn split_sentences_basic() {
        let s = split_sentences_impl("Hello. World! How are you?");
        assert_eq!(s, vec!["Hello.", "World!", "How are you?"]);
    }

    #[test]
    fn split_sentences_lowercase_does_not_split() {
        // Deliberate: "e.g." has lowercase after punctuation, so the
        // uppercase-required regex does not split there.
        let s = split_sentences_impl("e.g. something. Next one.");
        assert_eq!(s, vec!["e.g. something.", "Next one."]);
    }

    #[test]
    fn split_sentences_empty() {
        let got = split_sentences_impl("");
        assert_eq!(got.len(), 0, "empty input should yield no sentences");
    }

    #[test]
    fn chunk_text_multibyte_near_boundaries_does_not_panic() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/resources/tokenizer.json");
        if !std::path::Path::new(path).is_file() {
            return;
        }
        // Mixed multibyte sentences (Nordic letters, emoji) designed to put
        // multibyte chars across any byte-offset boundary.
        let text = "Åäö är fina. Emoji 😀 test! 日本語の文章。 ".repeat(40);
        let chunks = super::chunk_text_exact(&text, 8, 2, path).unwrap();
        assert_ne!(chunks, Vec::<String>::new());
        for chunk in &chunks {
            assert_ne!(chunk.as_str(), "");
            assert!(std::str::from_utf8(chunk.as_bytes()).is_ok());
        }
    }
}
