use anyhow::Result;
use rusqlite::params;
use std::collections::HashMap;

use super::Db;
use super::SQL_PARAM_CHUNK;

impl Db {
    pub fn get_chunk_texts(&self, chunk_ids: &[String]) -> Result<Vec<(String, String, String)>> {
        if chunk_ids.is_empty() {
            return Ok(Vec::new());
        }
        // Chunk the IN list to stay below SQLite's bind-variable limit for
        // large shortlists / documents with thousands of chunks.
        let mut by_id: HashMap<String, (String, String, String)> = HashMap::new();
        for chunk in chunk_ids.chunks(SQL_PARAM_CHUNK) {
            let placeholders = chunk.iter().map(|_| "?").collect::<Vec<_>>().join(",");
            let query =
                format!("SELECT id, text, parent_id FROM docs WHERE id IN ({placeholders})");
            let mut stmt = self.conn.prepare_cached(&query)?;
            // Explicit `get::<_, String>` pins the tuple element types. Without
            // the annotation, recent rustc infers `!` for unconstrained `Row::get`
            // returns before it unifies with `by_id`'s `HashMap<String, (String,
            // String, String)>`, then rejects `!: FromSql`. (Rust #156047 is the
            // tracking issue; `method_call_on_diverging_inference_var` is the new
            // lint that surfaces this.) Pre-existing callers that collect
            // `query_map` output into a typed `Vec` never hit this — the HashMap
            // path is what exposes it.
            let rows = stmt.query_map(rusqlite::params_from_iter(chunk.iter()), |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                ))
            })?;
            for row in rows {
                let row = row?;
                by_id.insert(row.0.clone(), row);
            }
        }
        // SQLite's `WHERE id IN (...)` returns rows in index/key order, not
        // in the order the IDs appear in the argument list. Every caller
        // expects the returned Vec to preserve chunk_ids order — without
        // this reorder, `query` on a small collection (where reranking is
        // skipped) renders results in doc-id order, which looks unrelated
        // to similarity. Pre-existing bug, not new in 2.6.0.
        Ok(chunk_ids.iter().filter_map(|id| by_id.remove(id)).collect())
    }

    // ===== SEARCH METHODS =====

    /// Vector (ANN) search. Returns `(chunk_id, text, distance)` ordered
    /// best-first. `distance` is sqlite-vec's distance value — lower is
    /// better (closer). Callers that only need IDs should ignore the
    /// distance column.
    ///
    /// Dispatches on the target collection's `rescore_enabled` flag:
    /// - disabled → current brute-force KNN (byte-for-byte unchanged);
    /// - enabled  → two-stage coarse int8 shortlist + exact f32 rescore.
    ///
    /// `oversample` is the shortlist multiplier for the rescored path and
    /// is ignored when rescore is off.
    pub fn search(
        &self,
        coll: &str,
        emb: Vec<f32>,
        k: usize,
        oversample: usize,
    ) -> Result<Vec<(String, String, f32)>> {
        let emb_json = serde_json::to_string(&emb)?;
        if Self::query_rescore_enabled(&self.conn, coll)? {
            self.search_with_rescore(coll, &emb_json, k, oversample)
        } else {
            self.search_brute_force(coll, &emb_json, k)
        }
    }

    /// Pre-2.6 path — same SQL as v2.5.1. Used for every collection that
    /// has not opted into rescore, so upgrade is a no-op for them.
    ///
    /// vec0 applies its `k` limit during the scan, while the
    /// `d.active = 1` join predicate is applied afterwards. Inactive
    /// generations (kept in `vectors` for rollback) therefore compete for
    /// the `k` slots and can crowd out active rows. Start at `k` and widen
    /// only when fewer than `k` active rows come back, so queries that
    /// don't hit stale generations pay no extra scan.
    fn search_brute_force(
        &self,
        coll: &str,
        emb_json: &str,
        k: usize,
    ) -> Result<Vec<(String, String, f32)>> {
        const SQL: &str = "SELECT v.id, d.text, v.distance
             FROM vectors v
             JOIN docs d ON v.id = d.id
             WHERE v.collection = ?1
               AND d.active = 1
               AND v.embedding MATCH ?2
               AND k = ?3
             LIMIT ?4";
        if k == 0 {
            return Ok(Vec::new());
        }
        let mut fetch = k;
        let mut total_count: Option<usize> = None;
        loop {
            let mut stmt = self.conn.prepare_cached(SQL)?;
            let rows = stmt.query_map(params![coll, emb_json, fetch as i64, k as i64], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?))
            })?;
            let mut res = Vec::new();
            for r in rows {
                res.push(r?);
            }
            if res.len() >= k {
                return Ok(res);
            }
            let total = if let Some(t) = total_count {
                t
            } else {
                let t: i64 = self.conn.query_row(
                    "SELECT COUNT(*) FROM vectors WHERE collection = ?1",
                    params![coll],
                    |row| row.get(0),
                )?;
                let t = usize::try_from(t).unwrap_or(0);
                total_count = Some(t);
                t
            };
            if fetch >= total {
                return Ok(res);
            }
            fetch = fetch.saturating_mul(2).min(total);
        }
    }

    /// Two-stage: int8 coarse KNN produces a shortlist (`k * oversample`),
    /// then the exact f32 cosine re-ranks it and keeps `k`. Joins on `id`
    /// (the semantic chunk key), not `rowid`: `vectors` and `vectors_coarse`
    /// are independent vec0 tables with independent internal rowid
    /// sequences that diverge as soon as a collection is inserted into one
    /// but not the other.
    fn search_with_rescore(
        &self,
        coll: &str,
        emb_json: &str,
        k: usize,
        oversample: usize,
    ) -> Result<Vec<(String, String, f32)>> {
        const SQL: &str = "WITH coarse AS (
                SELECT vc.id FROM vectors_coarse vc
                JOIN docs cd ON vc.id = cd.id
                WHERE vc.collection = ?1
                  AND cd.active = 1
                  AND vc.embedding MATCH vec_quantize_int8(vec_normalize(?2), 'unit')
                  AND k = ?3
             )
             SELECT v.id, d.text,
                    vec_distance_cosine(v.embedding, ?2) AS distance
             FROM coarse c
             JOIN vectors v ON c.id = v.id
             JOIN docs d ON v.id = d.id
             ORDER BY distance
             LIMIT ?4";
        if k == 0 {
            return Ok(Vec::new());
        }
        let shortlist = k.saturating_mul(oversample.max(1));
        // vec_normalize on both sides of the coarse MATCH is load-bearing:
        // llama.cpp returns unnormalized BGE-M3 embeddings (L2 norm ≫ 1)
        // and 'unit' quantization clamps to [-1, 1] before scaling, so
        // without it the shortlist is garbage. It's a no-op on already-
        // normalized input. The exact f32 rescore below is scale-invariant
        // (cosine), so it does not need the same treatment.
        //
        // As in `search_brute_force`, the coarse `k` limit runs before the
        // `cd.active = 1` join filter, so widen the scan when fewer than
        // `k` active candidates come back.
        let mut fetch = shortlist.max(k);
        let mut total_count: Option<usize> = None;
        loop {
            let mut stmt = self.conn.prepare_cached(SQL)?;
            let rows = stmt.query_map(params![coll, emb_json, fetch as i64, k as i64], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?))
            })?;
            let mut res = Vec::new();
            for r in rows {
                res.push(r?);
            }
            if res.len() >= k {
                return Ok(res);
            }
            let total = if let Some(t) = total_count {
                t
            } else {
                let t: i64 = self.conn.query_row(
                    "SELECT COUNT(*) FROM vectors_coarse WHERE collection = ?1",
                    params![coll],
                    |row| row.get(0),
                )?;
                let t = usize::try_from(t).unwrap_or(0);
                total_count = Some(t);
                t
            };
            if fetch >= total {
                return Ok(res);
            }
            fetch = fetch.saturating_mul(2).min(total);
        }
    }

    /// BM25 (FTS5) search. Returns `(chunk_id, score)` ordered best-first.
    /// SQLite FTS5 `bm25()` returns negative values where **more negative**
    /// is better, and `ORDER BY bm25(...)` ascending therefore puts the
    /// best match first.
    pub fn bm25_search(&self, coll: &str, query: &str, k: usize) -> Result<Vec<(String, f64)>> {
        let safe_query = sanitise_fts_query(query);
        if safe_query.is_empty() {
            return Ok(Vec::new());
        }
        let mut stmt = self.conn.prepare_cached(
            "SELECT f.id, bm25(docs_fts) AS score
             FROM docs_fts f
             JOIN docs d ON f.id = d.id
             WHERE docs_fts MATCH ?1
               AND d.collection = ?2
               AND d.active = 1
             ORDER BY bm25(docs_fts)
             LIMIT ?3",
        )?;
        let rows = stmt.query_map(params![safe_query, coll, k as i64], |row| {
            Ok((row.get(0)?, row.get(1)?))
        })?;
        let mut res = Vec::new();
        for r in rows {
            res.push(r?);
        }
        Ok(res)
    }

    // ===== HYBRID SEARCH =====

    /// Combine ANN and BM25 result sets using weighted min-max-normalized
    /// **similarity** (1 = best, 0 = worst, missing channel = 0).
    ///
    /// Returns `(chunk_id, text, distance)` ordered best-first, using the
    /// same "lower = better" convention as [`Db::search`].
    ///
    /// `oversample` is forwarded to the internal [`Db::search`] call so a
    /// rescore-enabled collection uses two-stage retrieval here too.
    #[allow(clippy::too_many_arguments)]
    pub fn hybrid_search(
        &self,
        coll: &str,
        emb: Vec<f32>,
        query_text: &str,
        k: usize,
        vector_weight: f64,
        bm25_weight: f64,
        oversample: usize,
    ) -> Result<Vec<(String, String, f64)>> {
        let fetch_k = k.saturating_mul(2);
        let vector_results = self.search(coll, emb, fetch_k, oversample)?;
        let bm25_results = self.bm25_search(coll, query_text, fetch_k)?;

        // Both raw streams are "extremes toward min = best":
        //   - sqlite-vec: smaller distance = closer
        //   - FTS5 bm25:  more negative     = better match
        // `to_similarity` flips both into [0, 1] with 1 = best.
        let vector_raw: Vec<(String, f64)> = vector_results
            .iter()
            .map(|(id, _, distance)| (id.clone(), f64::from(*distance)))
            .collect();
        let vector_sim = to_similarity(&vector_raw);
        let bm25_sim = to_similarity(&bm25_results);

        // Combined similarity per chunk. A chunk missing from one channel
        // contributes 0 to that channel — it does *not* inherit "perfect
        // match" from the min-max normalization of the other channel.
        let mut combined: HashMap<String, (f64, f64)> = HashMap::new();
        for (id, sim) in vector_sim {
            combined.entry(id).or_insert((0.0, 0.0)).0 = sim;
        }
        for (id, sim) in bm25_sim {
            combined.entry(id).or_insert((0.0, 0.0)).1 = sim;
        }

        // Higher combined similarity = better. Sort DESCENDING by similarity.
        let mut scored: Vec<(String, f64)> = combined
            .into_iter()
            .map(|(id, (v_sim, b_sim))| (id, v_sim * vector_weight + b_sim * bm25_weight))
            .collect();

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(k);

        let ids: Vec<String> = scored.iter().map(|(id, _)| id.clone()).collect();
        let chunk_texts = self.get_chunk_texts(&ids)?;

        // Preserve `scored` order and return *distance* (0 = best) so callers
        // that mix `search` and `hybrid_search` see a consistent contract.
        let mut result = Vec::with_capacity(scored.len());
        for (id, sim) in &scored {
            if let Some((_, text, parent)) =
                chunk_texts.iter().find(|(chunk_id, _, _)| chunk_id == id)
            {
                let distance = 1.0 - sim.clamp(0.0, 1.0);
                result.push((id.clone(), text.clone(), parent.clone(), distance));
            }
        }

        Ok(result
            .into_iter()
            .map(|(id, text, _, dist)| (id, text, dist))
            .collect())
    }
}

/// Normalize a raw score stream to similarity ∈ [0, 1]: best → 1.0,
/// worst → 0.0.
///
/// Correct for both sqlite-vec distances (lower = better) and FTS5 bm25
/// scores (more negative = better) because in both cases the *best* value
/// is the minimum of the raw stream.
fn to_similarity(scores: &[(String, f64)]) -> Vec<(String, f64)> {
    if scores.is_empty() {
        return Vec::new();
    }
    let max = scores
        .iter()
        .map(|(_, s)| *s)
        .fold(f64::NEG_INFINITY, f64::max);
    let min = scores.iter().map(|(_, s)| *s).fold(f64::INFINITY, f64::min);
    let range = max - min;
    // Epsilon floor: scores differing only by IEEE-754 rounding noise
    // (e.g. 1e-12 apart) would otherwise amplify into unstable 0.0/1.0
    // splits, or a NaN on a subnormal range. Treat a near-zero range as
    // "all tied" and hand every item a perfect similarity.
    if range < 1e-8 {
        return scores.iter().map(|(id, _)| (id.clone(), 1.0)).collect();
    }
    scores
        .iter()
        .map(|(id, s)| (id.clone(), (max - s) / range))
        .collect()
}

/// Sanitise user input for an FTS5 `MATCH` clause.
///
/// FTS5 treats `"`, `-`, `*`, `(`, `)`, `:`, `^`, and the keywords
/// `AND`/`OR`/`NOT`/`NEAR` as operators. Passing user text straight
/// through either changes semantics (`rust -traits` becomes
/// `rust AND NOT traits`) or produces a syntax error (`C++`, an
/// unbalanced quote). We quote every whitespace-delimited token as a
/// literal phrase; FTS5 then treats each token as text, and adjacent
/// quoted tokens behave as an implicit AND — which is what a search
/// box should do.
/// Maximum number of whitespace-delimited tokens honoured in one FTS
/// query. Each token becomes one quoted phrase in the MATCH expression;
/// bounding the count and token length keeps a pathological query (tens
/// of thousands of tokens or a megabyte-long "word") from producing an
/// enormous MATCH expression that stalls SQLite's FTS5 parser.
const MAX_FTS_QUERY_TOKENS: usize = 256;
const MAX_FTS_TOKEN_CHARS: usize = 128;

fn sanitise_fts_query(q: &str) -> String {
    // Control characters (including NUL) inside a quoted FTS5 phrase make
    // the tokenizer/parser fail with "unterminated string". Treat them as
    // token separators rather than letting them reach FTS5.
    let cleaned: String = q
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    cleaned
        .split_whitespace()
        .filter(|t| !t.is_empty())
        .take(MAX_FTS_QUERY_TOKENS)
        .map(|t| {
            let token: String = t.chars().take(MAX_FTS_TOKEN_CHARS).collect();
            format!("\"{}\"", token.replace('"', "\"\""))
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::sanitise_fts_query;

    #[test]
    fn sanitise_quotes_each_token() {
        assert_eq!(sanitise_fts_query("rust traits"), "\"rust\" \"traits\"");
    }

    #[test]
    fn sanitise_treats_operators_as_literals() {
        assert_eq!(
            sanitise_fts_query("rust AND traits"),
            "\"rust\" \"AND\" \"traits\""
        );
    }

    #[test]
    fn sanitise_escapes_embedded_quote() {
        // Embedded `"` becomes `""` per FTS5's escape rule.
        let out = sanitise_fts_query(r#"say "hi""#);
        assert!(out.contains("\"\""));
    }

    #[test]
    fn sanitise_whitespace_only_is_empty() {
        assert_eq!(sanitise_fts_query("   "), "");
    }

    #[test]
    fn sanitise_strips_control_chars_and_nul() {
        assert_eq!(sanitise_fts_query("a\0b"), "\"a\" \"b\"");
        assert_eq!(sanitise_fts_query("\0\x01"), "");
    }

    #[test]
    fn sanitise_caps_token_count() {
        let query = "x ".repeat(300);
        let out = sanitise_fts_query(&query);
        assert_eq!(
            out.split_whitespace().count(),
            super::MAX_FTS_QUERY_TOKENS
        );
    }

    #[test]
    fn sanitise_caps_token_length() {
        let query = "y".repeat(500);
        let out = sanitise_fts_query(&query);
        let expected = format!("\"{}\"", "y".repeat(super::MAX_FTS_TOKEN_CHARS));
        assert_eq!(out, expected);
    }
}

#[cfg(test)]
mod to_similarity_tests {
    use super::to_similarity;

    #[test]
    fn empty_input_returns_empty() {
        let empty: Vec<(String, f64)> = vec![];
        assert_eq!(to_similarity(&empty).len(), 0);
    }

    #[test]
    fn range_zero_all_perfect() {
        // All-identical raw scores → every item gets similarity 1.0.
        let s = vec![
            ("a".to_string(), 0.5),
            ("b".to_string(), 0.5),
            ("c".to_string(), 0.5),
        ];
        let out = to_similarity(&s);
        assert!(out.iter().all(|(_, sim)| (*sim - 1.0).abs() < 1e-9));
    }

    #[test]
    fn negative_raw_scores_are_handled() {
        // Vector cosine distances can be negative (anti-aligned vectors).
        // The min-max normalization must still put the *best* (min) at 1.0.
        let s = vec![
            ("a".to_string(), -0.8),
            ("b".to_string(), -0.2),
            ("c".to_string(), 0.4),
        ];
        let out = to_similarity(&s);
        let by_id = |id: &str| out.iter().find(|(k, _)| k == id).unwrap().1;
        // min = -0.8 → best → 1.0
        assert!((by_id("a") - 1.0).abs() < 1e-9);
        // max = 0.4 → worst → 0.0
        assert!(by_id("c").abs() < 1e-9);
        // b is in the middle: (0.4 - (-0.2)) / 1.2 = 0.5
        assert!((by_id("b") - 0.5).abs() < 1e-9);
    }

    #[test]
    fn near_identical_scores_are_treated_as_tied() {
        // Two scores 1e-12 apart: without the epsilon floor, the
        // division would amplify floating-point noise into 0.0/1.0
        // splits (or NaN on a subnormal range). With the floor both
        // are treated as tied and map to 1.0.
        let s = vec![("a".to_string(), 1.0), ("b".to_string(), 1.0 + 1e-12)];
        let out = to_similarity(&s);
        for (_, sim) in &out {
            assert!(sim.is_finite(), "non-finite similarity: {sim}");
            assert!((sim - 1.0).abs() < 1e-9, "expected 1.0, got {sim}");
        }
    }

    #[test]
    fn single_element_is_perfect_match() {
        let s = vec![("a".to_string(), -127.35)];
        let out = to_similarity(&s);
        assert_eq!(out.len(), 1);
        assert!((out[0].1 - 1.0).abs() < 1e-9);
    }
}
