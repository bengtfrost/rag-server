use anyhow::Result;
use rusqlite::{Connection, params};
use std::collections::HashMap;

use crate::cache::QUERY_CACHE;

pub struct Db {
    conn: Connection,
}

impl Db {
    pub fn new(path: &str) -> Result<Self> {
        let conn = Connection::open_with_flags(
            path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_WRITE
                | rusqlite::OpenFlags::SQLITE_OPEN_CREATE
                | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;

        // WAL + NORMAL synchronous: readers and writers no longer block each
        // other, and we trade a small crash-safety window for a large
        // throughput win on a single-writer RAG workload.
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;

        // 32 MB page cache + 256 MB memory-mapped I/O. Hot pages stay in RAM
        // across queries — big win on repeated searches from the long-lived
        // MCP server. Both pragmas are per-connection and silently no-op on
        // platforms without mmap support.
        conn.pragma_update(None, "cache_size", -32_000_i64)?;
        conn.pragma_update(None, "mmap_size", 268_435_456_i64)?;

        let ext_path = resolve_vec_extension();

        unsafe {
            conn.load_extension_enable()?;
            conn.load_extension(&ext_path, Some("sqlite3_vec_init"))?;
            conn.load_extension_disable()?;
        }

        conn.execute(
            "CREATE TABLE IF NOT EXISTS collections (name TEXT PRIMARY KEY)",
            [],
        )?;
        conn.execute(
            "CREATE TABLE IF NOT EXISTS docs (
                id TEXT PRIMARY KEY,
                collection TEXT,
                text TEXT,
                parent_id TEXT,
                chunk_index INTEGER
            )",
            [],
        )?;
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_docs_parent ON docs(collection, parent_id)",
            [],
        )?;

        conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS vectors USING vec0(
                id TEXT PRIMARY KEY,
                collection TEXT,
                embedding FLOAT[1024]
            )",
            [],
        )?;

        conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
                id UNINDEXED,
                collection UNINDEXED,
                text,
                content=docs,
                content_rowid=rowid
            )",
            [],
        )?;

        conn.execute(
            "CREATE TRIGGER IF NOT EXISTS docs_ai AFTER INSERT ON docs BEGIN
                INSERT INTO docs_fts(rowid, id, collection, text)
                VALUES (new.rowid, new.id, new.collection, new.text);
            END",
            [],
        )?;
        conn.execute(
            "CREATE TRIGGER IF NOT EXISTS docs_ad AFTER DELETE ON docs BEGIN
                DELETE FROM docs_fts WHERE rowid = old.rowid;
            END",
            [],
        )?;
        conn.execute(
            "CREATE TRIGGER IF NOT EXISTS docs_au AFTER UPDATE ON docs BEGIN
                DELETE FROM docs_fts WHERE rowid = old.rowid;
                INSERT INTO docs_fts(rowid, id, collection, text)
                VALUES (new.rowid, new.id, new.collection, new.text);
            END",
            [],
        )?;

        Ok(Self { conn })
    }

    // ===== COLLECTION METHODS =====

    pub fn add_collection(&self, name: &str) -> Result<()> {
        self.conn.execute(
            "INSERT OR IGNORE INTO collections (name) VALUES (?)",
            [name],
        )?;
        Ok(())
    }

    pub fn insert_collection(&self, name: &str) -> Result<()> {
        self.add_collection(name)
    }

    pub fn collection_exists(&self, name: &str) -> Result<bool> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM collections WHERE name = ?",
            [name],
            |row| row.get(0),
        )?;
        Ok(count > 0)
    }

    pub fn get_collection_stats(&self, name: &str) -> Result<(i64, i64)> {
        let doc_count: i64 = self.conn.query_row(
            "SELECT COUNT(DISTINCT parent_id) FROM docs WHERE collection = ?",
            [name],
            |row| row.get(0),
        )?;
        let chunk_count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM docs WHERE collection = ?",
            [name],
            |row| row.get(0),
        )?;
        Ok((doc_count, chunk_count))
    }

    pub fn delete_collection(&self, name: &str) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        tx.execute("DELETE FROM docs WHERE collection = ?", [name])?;
        tx.execute("DELETE FROM vectors WHERE collection = ?", [name])?;
        tx.execute("DELETE FROM collections WHERE name = ?", [name])?;
        tx.commit()?;
        QUERY_CACHE.clear();
        Ok(())
    }

    pub fn clear_collection(&self, name: &str) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        tx.execute("DELETE FROM docs WHERE collection = ?", [name])?;
        tx.execute("DELETE FROM vectors WHERE collection = ?", [name])?;
        tx.commit()?;
        QUERY_CACHE.clear();
        Ok(())
    }

    pub fn list_collections(&self) -> Result<Vec<(String, i64, i64)>> {
        let mut stmt = self.conn.prepare(
            "SELECT c.name,
                    COUNT(DISTINCT d.parent_id) AS doc_count,
                    COUNT(d.id) AS chunk_count
             FROM collections c
             LEFT JOIN docs d ON c.name = d.collection
             GROUP BY c.name
             ORDER BY c.name",
        )?;
        let rows = stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?;
        let mut res = Vec::new();
        for r in rows {
            res.push(r?);
        }
        Ok(res)
    }

    // ===== DOCUMENT METHODS =====

    pub fn doc_exists(&self, collection: &str, doc_id: &str) -> Result<bool> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM docs WHERE collection = ? AND parent_id = ?",
            params![collection, doc_id],
            |row| row.get(0),
        )?;
        Ok(count > 0)
    }

    /// Batch existence check — avoids one DB round-trip per id.
    pub fn existing_doc_ids(
        &self,
        collection: &str,
        ids: &[String],
    ) -> Result<std::collections::HashSet<String>> {
        use std::collections::HashSet;
        if ids.is_empty() {
            return Ok(HashSet::new());
        }
        let ph = ids.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let sql = format!(
            "SELECT DISTINCT parent_id FROM docs WHERE collection = ? AND parent_id IN ({ph})"
        );
        let mut stmt = self.conn.prepare_cached(&sql)?;
        let mut params_vec: Vec<&dyn rusqlite::ToSql> = Vec::with_capacity(ids.len() + 1);
        params_vec.push(&collection);
        for id in ids {
            params_vec.push(id);
        }
        let rows = stmt.query_map(rusqlite::params_from_iter(params_vec), |r| {
            r.get::<_, String>(0)
        })?;
        let mut set = HashSet::new();
        for r in rows {
            set.insert(r?);
        }
        Ok(set)
    }

    pub fn delete_documents(&self, collection: &str, doc_ids: &[String]) -> Result<()> {
        for doc_id in doc_ids {
            delete_doc_chunks(&self.conn, collection, doc_id)?;
        }
        QUERY_CACHE.clear();
        Ok(())
    }

    // ===== CHUNK METHODS =====

    pub fn insert_chunks(
        &mut self,
        coll: &str,
        parent_id: &str,
        chunks: &[String],
        embs: &[Vec<f32>],
    ) -> Result<()> {
        let tx = self.conn.transaction()?;
        Self::insert_chunks_inner(&tx, coll, parent_id, chunks, embs)?;
        tx.commit()?;
        QUERY_CACHE.clear();
        Ok(())
    }

    pub fn replace_chunks_batch(
        &mut self,
        collection: &str,
        data: &[(String, Vec<String>, Vec<Vec<f32>>)],
    ) -> Result<()> {
        let tx = self.conn.transaction()?;
        for (doc_id, chunks, embs) in data {
            Self::insert_chunks_inner(&tx, collection, doc_id, chunks, embs)?;
        }
        tx.commit()?;
        QUERY_CACHE.clear();
        Ok(())
    }

    fn insert_chunks_inner(
        conn: &rusqlite::Connection,
        collection: &str,
        parent_id: &str,
        chunks: &[String],
        embs: &[Vec<f32>],
    ) -> Result<()> {
        if chunks.len() != embs.len() {
            anyhow::bail!(
                "chunks/embeddings length mismatch: {} vs {}",
                chunks.len(),
                embs.len()
            );
        }

        // Delete *all* existing chunks for this parent first so re-indexing with a
        // smaller chunk count cannot leave orphans behind.
        delete_doc_chunks(conn, collection, parent_id)?;

        for (i, (text, emb)) in chunks.iter().zip(embs.iter()).enumerate() {
            let chunk_id = format!("{collection}:{parent_id}_ch{i}");
            let emb_json = serde_json::to_string(emb)?;
            conn.execute(
                "INSERT INTO docs (id, collection, text, parent_id, chunk_index) \
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                params![chunk_id, collection, text, parent_id, i as i64],
            )?;
            conn.execute(
                "INSERT INTO vectors (id, collection, embedding) VALUES (?1, ?2, ?3)",
                params![chunk_id, collection, emb_json],
            )?;
        }
        Ok(())
    }

    pub fn get_chunk_texts(&self, chunk_ids: &[String]) -> Result<Vec<(String, String, String)>> {
        if chunk_ids.is_empty() {
            return Ok(Vec::new());
        }
        let placeholders = chunk_ids.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let query = format!("SELECT id, text, parent_id FROM docs WHERE id IN ({placeholders})");
        let mut stmt = self.conn.prepare_cached(&query)?;
        let rows = stmt.query_map(rusqlite::params_from_iter(chunk_ids.iter()), |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?))
        })?;
        let mut result = Vec::new();
        for row in rows {
            result.push(row?);
        }
        Ok(result)
    }

    // ===== SEARCH METHODS =====

    /// Vector (ANN) search. Returns `(chunk_id, text, distance)` ordered
    /// best-first. `distance` is sqlite-vec's distance value — lower is
    /// better (closer). Callers that only need IDs should ignore the
    /// distance column.
    pub fn search(
        &self,
        coll: &str,
        emb: Vec<f32>,
        k: usize,
    ) -> Result<Vec<(String, String, f32)>> {
        let emb_json = serde_json::to_string(&emb)?;

        let mut stmt = self.conn.prepare_cached(
            "SELECT v.id, d.text, v.distance
             FROM vectors v
             JOIN docs d ON v.id = d.id
             WHERE v.collection = ?1 AND v.embedding MATCH ?2 AND k = ?3",
        )?;

        let rows = stmt.query_map(params![coll, emb_json, k as i64], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?))
        })?;

        let mut res = Vec::new();
        for r in rows {
            res.push(r?);
        }
        Ok(res)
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
            "SELECT id, bm25(docs_fts) as score
         FROM docs_fts
         WHERE docs_fts MATCH ?1 AND collection = ?2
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
    pub fn hybrid_search(
        &self,
        coll: &str,
        emb: Vec<f32>,
        query_text: &str,
        k: usize,
        vector_weight: f64,
        bm25_weight: f64,
    ) -> Result<Vec<(String, String, f64)>> {
        let vector_results = self.search(coll, emb, k * 2)?;
        let bm25_results = self.bm25_search(coll, query_text, k * 2)?;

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
    if range == 0.0 {
        // All raw scores are identical — treat every item as a perfect match
        // so the channel does not distort the weighted combination.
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
fn sanitise_fts_query(q: &str) -> String {
    q.split_whitespace()
        .filter(|t| !t.is_empty())
        .map(|t| format!("\"{}\"", t.replace('"', "\"\"")))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Resolve the sqlite-vec extension path.
///
/// Delegates to [`crate::config::resolve_vec0_extension_path`], which
/// honours `RAG_VEC0_EXTENSION_PATH` / `SQLITE_VEC_PATH`, then searches
/// `<resources>/extensions/` (new layout) and `./extensions/` (legacy
/// checkout), and finally falls back to the `"vec0"` system-loader
/// sentinel. Kept as a local alias so this module's call sites do not
/// need to know about `Config`.
fn resolve_vec_extension() -> String {
    crate::config::resolve_vec0_extension_path()
}

/// Delete every chunk belonging to `doc_id` in `collection`.
///
/// Uses exact chunk IDs derived from `docs.parent_id` rather than `LIKE 'doc%'`
/// so a doc named `test` cannot accidentally delete a doc named `testing`.
fn delete_doc_chunks(conn: &rusqlite::Connection, collection: &str, doc_id: &str) -> Result<()> {
    let old_ids: Vec<String> = {
        let mut stmt =
            conn.prepare("SELECT id FROM docs WHERE collection = ? AND parent_id = ?")?;
        let rows = stmt.query_map(params![collection, doc_id], |r| r.get::<_, String>(0))?;
        rows.collect::<Result<_, _>>()?
    };
    if !old_ids.is_empty() {
        let ph = old_ids.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let sql = format!("DELETE FROM vectors WHERE id IN ({ph})");
        let param_refs: Vec<&dyn rusqlite::ToSql> =
            old_ids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
        conn.execute(&sql, rusqlite::params_from_iter(param_refs))?;
    }
    conn.execute(
        "DELETE FROM docs WHERE collection = ? AND parent_id = ?",
        params![collection, doc_id],
    )?;
    Ok(())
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
}
