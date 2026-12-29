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

        // Code files (and long unpunctuated prose) often produce a single
        // "sentence" far larger than max_tokens. Split those at token
        // boundaries so no chunk ever exceeds max_tokens — previously the
        // oversized sentence was emitted whole, and the embedding backend
        // rejected it (HTTP 400 "input is too large to process").
        let mut units: Vec<String> = Vec::with_capacity(sentences.len());
        let mut unit_counts: Vec<usize> = Vec::with_capacity(sentences.len());
        for (sentence, count) in sentences.into_iter().zip(token_counts) {
            if count <= max_tokens {
                units.push(sentence);
                unit_counts.push(count);
            } else {
                for (piece, piece_count) in
                    self.split_oversized_sentence(&sentence, max_tokens, overlap_tokens)
                {
                    units.push(piece);
                    unit_counts.push(piece_count);
                }
            }
        }

        self.chunk_text_with_counts(&units, &unit_counts, max_tokens, overlap_tokens)
    }

    /// Byte slice of `sentence` covering tokens `start..end` (end exclusive),
    /// clamped to UTF-8 character boundaries.
    fn token_window_slice(
        sentence: &str,
        offsets: &[(usize, usize)],
        start: usize,
        end: usize,
    ) -> String {
        let mut bstart = offsets.get(start).map_or(0, |o| o.0).min(sentence.len());
        let mut bend = offsets
            .get(end.saturating_sub(1))
            .map_or(sentence.len(), |o| o.1)
            .min(sentence.len());
        while bstart < sentence.len() && !sentence.is_char_boundary(bstart) {
            bstart += 1;
        }
        while bend > bstart && !sentence.is_char_boundary(bend) {
            bend -= 1;
        }
        if bend > bstart {
            sentence[bstart..bend].to_string()
        } else {
            String::new()
        }
    }

    /// Split a sentence/unit whose token count exceeds `max_tokens` into
    /// token-aligned windows whose **re-encoded** token count is at most
    /// `max_tokens`, advancing by `max_tokens - overlap_tokens` so adjacent
    /// windows overlap. Byte offsets come from the tokenizer so slices land
    /// on token (and, after char-boundary clamping, UTF-8) boundaries.
    ///
    /// Re-tokenizing a slice can produce one more token than the original
    /// window (e.g. a merge broken at the boundary), so shrink the window
    /// until the actual encoded length fits.
    fn split_oversized_sentence(
        &self,
        sentence: &str,
        max_tokens: usize,
        overlap_tokens: usize,
    ) -> Vec<(String, usize)> {
        let Ok(encoding) = self.tokenizer.encode(sentence, false) else {
            return vec![(sentence.to_string(), 0)];
        };
        let n = encoding.get_ids().len();
        if n <= max_tokens || max_tokens == 0 {
            return vec![(sentence.to_string(), n)];
        }

        let offsets = encoding.get_offsets();
        let mut pieces = Vec::new();
        let mut start = 0usize;
        while start < n {
            let mut end = (start + max_tokens).min(n);
            let mut piece;
            let mut count;
            loop {
                piece = Self::token_window_slice(sentence, offsets, start, end);
                count = self.count_tokens(&piece);
                if count <= max_tokens || end <= start + 1 {
                    break;
                }
                // Re-encoding added tokens across the slice boundary; trim
                // the token window by at least the excess and retry.
                let excess = count - max_tokens;
                let next_end = end.saturating_sub(excess).max(start + 1);
                if next_end >= end {
                    break;
                }
                end = next_end;
            }

            if !piece.is_empty() {
                pieces.push((piece, count));
            }
            if end >= n {
                break;
            }
            start = end.saturating_sub(overlap_tokens).max(start + 1);
        }

        if pieces.is_empty() {
            vec![(sentence.to_string(), n)]
        } else {
            pieces
        }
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

                // Never let carried overlap push the new chunk over
                // max_tokens (e.g. when the incoming sentence is itself
                // close to max_tokens).
                let overlap_budget = overlap_tokens.min(max_tokens.saturating_sub(tokens));
                let mut overlap: Vec<(String, usize)> = Vec::new();
                let mut overlap_count = 0usize;
                for (s, sn) in current.iter().rev() {
                    if overlap_count + sn <= overlap_budget {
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
    fn chunk_text_oversized_code_sentence_respects_max_tokens() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/resources/tokenizer.json");
        if !std::path::Path::new(path).is_file() {
            return;
        }
        // Regression: src/db/tests.rs has almost no ". Uppercase" sentence
        // boundaries, so it used to become one 2700+ token "sentence" and
        // the embedding server rejected it with HTTP 400.
        let text = include_str!("db/tests.rs");
        let chunks = super::chunk_text_exact(text, 512, 75, path).unwrap();
        assert!(chunks.len() > 1, "expected multiple chunks");
        let chunker = super::BgeChunker::new(path).unwrap();
        for chunk in &chunks {
            let tokens = chunker.count_tokens(chunk);
            assert!(
                tokens <= 512,
                "chunk has {tokens} tokens, exceeding max_tokens=512"
            );
        }
    }

    #[test]
    fn chunk_text_single_long_sentence_is_split_with_overlap() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/resources/tokenizer.json");
        if !std::path::Path::new(path).is_file() {
            return;
        }
        // No sentence-ending punctuation at all: one long unit.
        let text = "alpha beta gamma delta epsilon zeta eta theta ".repeat(200);
        let chunks = super::chunk_text_exact(&text, 50, 10, path).unwrap();
        assert!(chunks.len() > 1);
        let chunker = super::BgeChunker::new(path).unwrap();
        for chunk in &chunks {
            assert_ne!(chunk.as_str(), "");
            let tokens = chunker.count_tokens(chunk);
            assert!(
                tokens <= 50,
                "chunk has {tokens} tokens, exceeding max_tokens=50"
            );
        }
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
