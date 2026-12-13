use anyhow::Result;
use rusqlite::{Connection, params};
use std::collections::HashMap;

use crate::cache::QUERY_CACHE;

pub struct Db {
    conn: Connection,
}

/// Per-collection summary returned by [`Db::list_collections`].
#[derive(Debug, Clone)]
pub struct CollectionInfo {
    pub name: String,
    pub doc_count: i64,
    pub chunk_count: i64,
    pub rescore_enabled: bool,
    pub chunk_size: Option<usize>,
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
            "CREATE TABLE IF NOT EXISTS collections (
                name TEXT PRIMARY KEY,
                rescore_enabled INTEGER DEFAULT 0
            )",
            [],
        )?;

        // v2.6.0 migration: DBs created before 2.6 have `collections` without
        // the rescore_enabled column. `CREATE TABLE IF NOT EXISTS` above is a
        // no-op on those, so the column must be added explicitly. The PRAGMA
        // guard makes this a no-op on an already-migrated DB.
        if !column_exists(&conn, "collections", "rescore_enabled")? {
            conn.execute(
                "ALTER TABLE collections ADD COLUMN rescore_enabled INTEGER DEFAULT 0",
                [],
            )?;
        }

        // v2.7.0 migration: per-collection chunk-size tracking. Populated on
        // first ingest into an empty collection; used to warn when a
        // mid-project RAG_CHUNK_SIZE change would create a mixed-size
        // collection. Existing collections start at NULL — they predate
        // tracking and we can't retroactively know what size they were
        // ingested at.
        if !column_exists(&conn, "collections", "chunk_size")? {
            conn.execute("ALTER TABLE collections ADD COLUMN chunk_size INTEGER", [])?;
        }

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

        // v2.6.0: coarse int8 index for opt-in rescore. Created for every DB
        // regardless of whether any collection has opted in — it's schema-only
        // (no rows until a rescored collection writes them), and having it
        // always present lets delete/insert paths run without a
        // table-existence guard.
        conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS vectors_coarse USING vec0(
                id TEXT PRIMARY KEY,
                collection TEXT,
                embedding INT8[1024]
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

    /// Returns the chunk size the collection was first ingested at, or
    /// `None` if it's empty (never ingested) or predates v2.7.0's
    /// tracking. Used to warn about mixed-size collections.
    pub fn collection_chunk_size(&self, collection: &str) -> Result<Option<usize>> {
        match self.conn.query_row(
            "SELECT chunk_size FROM collections WHERE name = ?",
            [collection],
            |r| r.get::<_, Option<i64>>(0),
        ) {
            Ok(v) => Ok(v.map(|n| n as usize)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Record `chunk_size` for `collection`. Only writes when the column
    /// is currently NULL — a mid-project `RAG_CHUNK_SIZE` change never
    /// silently overwrites the historical value.
    pub fn set_collection_chunk_size(&self, collection: &str, chunk_size: usize) -> Result<()> {
        self.conn.execute(
            "UPDATE collections SET chunk_size = ? WHERE name = ? AND chunk_size IS NULL",
            params![chunk_size as i64, collection],
        )?;
        Ok(())
    }

    /// Called at the start of every ingest into `collection`. Records the
    /// chunk size on first ingest; warns loudly when a subsequent ingest
    /// uses a different size. Mixed-size chunks within one collection
    /// degrade retrieval quality (embedding distribution shifts,
    /// chunk-boundary context differs, reranker calibration is off
    /// between short and long chunks) in ways that don't fail tests but
    /// do hurt recall.
    pub fn check_ingest_chunk_size(&self, collection: &str, chunk_size: usize) -> Result<()> {
        match self.collection_chunk_size(collection)? {
            Some(stored) if stored != chunk_size => {
                tracing::warn!(
                    collection,
                    stored_chunk_size = stored,
                    current_chunk_size = chunk_size,
                    "Chunk size mismatch — collection was ingested at \
                     {stored}t, now configured for {chunk_size}t. \
                     Mixed-size chunks degrade retrieval quality. \
                     Re-ingest with --force for consistency, or ignore \
                     if intentional."
                );
            }
            Some(_) => {}
            None => {
                self.set_collection_chunk_size(collection, chunk_size)?;
            }
        }
        Ok(())
    }

    /// True if `collection` has opted into int8 rescore (v2.6.0+).
    /// Unknown collections return `false` — the flag is only ever set on
    /// rows that exist, and query paths must not error merely because a
    /// stale collection name was passed in.
    pub fn is_rescore_enabled(&self, collection: &str) -> Result<bool> {
        Self::query_rescore_enabled(&self.conn, collection)
    }

    fn query_rescore_enabled(conn: &Connection, collection: &str) -> Result<bool> {
        match conn.query_row(
            "SELECT COALESCE(rescore_enabled, 0) FROM collections WHERE name = ?",
            [collection],
            |row| row.get::<_, i64>(0),
        ) {
            Ok(v) => Ok(v != 0),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(false),
            Err(e) => Err(e.into()),
        }
    }

    /// Opt `collection` into int8 rescore and (re)build its coarse index.
    ///
    /// Idempotent: safe to re-run. Rebuilds from the f32 `vectors` table
    /// every time (DELETE + INSERT…SELECT inside one transaction), so a
    /// partially-populated `vectors_coarse` — e.g. from a crash mid-backfill
    /// — heals on the next call.
    ///
    /// Backfill shape: one `INSERT … SELECT` that quantizes each stored f32
    /// embedding via `vec_quantize_int8`. If a future vec0 build rejects
    /// `INSERT … SELECT` into a virtual table, replace the final `execute`
    /// with a Rust loop: `SELECT id, embedding FROM vectors WHERE collection = ?`
    /// then per-row `INSERT … VALUES (?1, ?2, vec_quantize_int8(?3))`.
    pub fn enable_rescore(&mut self, collection: &str) -> Result<()> {
        if !self.collection_exists(collection)? {
            anyhow::bail!("Collection '{collection}' does not exist");
        }
        let tx = self.conn.transaction()?;
        tx.execute(
            "UPDATE collections SET rescore_enabled = 1 WHERE name = ?",
            [collection],
        )?;
        tx.execute(
            "DELETE FROM vectors_coarse WHERE collection = ?",
            [collection],
        )?;
        // See search_with_rescore: 'unit' quantization clamps to [-1, 1]
        // and our embeddings are unnormalized, so normalize before
        // quantizing. Must match the MATCH-side expression in
        // search_with_rescore exactly, or the coarse shortlist and the
        // live query will live in different vector spaces.
        tx.execute(
            "INSERT INTO vectors_coarse (id, collection, embedding)
             SELECT id, collection,
                    vec_quantize_int8(vec_normalize(embedding), 'unit')
             FROM vectors WHERE collection = ?",
            [collection],
        )?;
        tx.commit()?;
        QUERY_CACHE.clear();
        Ok(())
    }

    pub fn delete_collection(&self, name: &str) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        tx.execute("DELETE FROM docs WHERE collection = ?", [name])?;
        tx.execute("DELETE FROM vectors WHERE collection = ?", [name])?;
        tx.execute("DELETE FROM vectors_coarse WHERE collection = ?", [name])?;
        tx.execute("DELETE FROM collections WHERE name = ?", [name])?;
        tx.commit()?;
        QUERY_CACHE.clear();
        Ok(())
    }

    pub fn clear_collection(&self, name: &str) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        tx.execute("DELETE FROM docs WHERE collection = ?", [name])?;
        tx.execute("DELETE FROM vectors WHERE collection = ?", [name])?;
        tx.execute("DELETE FROM vectors_coarse WHERE collection = ?", [name])?;
        tx.commit()?;
        QUERY_CACHE.clear();
        Ok(())
    }

    pub fn list_collections(&self) -> Result<Vec<CollectionInfo>> {
        let mut stmt = self.conn.prepare(
            "SELECT c.name,
                    COUNT(DISTINCT d.parent_id) AS doc_count,
                    COUNT(d.id) AS chunk_count,
                    COALESCE(c.rescore_enabled, 0) AS rescore_enabled,
                    c.chunk_size
             FROM collections c
             LEFT JOIN docs d ON c.name = d.collection
             GROUP BY c.name
             ORDER BY c.name",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(CollectionInfo {
                name: row.get(0)?,
                doc_count: row.get(1)?,
                chunk_count: row.get(2)?,
                rescore_enabled: row.get::<_, i64>(3)? != 0,
                chunk_size: row.get::<_, Option<i64>>(4)?.map(|n| n as usize),
            })
        })?;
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
        let rescore = Self::query_rescore_enabled(&tx, coll)?;
        Self::insert_chunks_inner(&tx, coll, parent_id, chunks, embs, rescore)?;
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
        let rescore = Self::query_rescore_enabled(&tx, collection)?;
        for (doc_id, chunks, embs) in data {
            Self::insert_chunks_inner(&tx, collection, doc_id, chunks, embs, rescore)?;
        }
        tx.commit()?;
        QUERY_CACHE.clear();
        Ok(())
    }

    fn insert_chunks_inner(
        conn: &Connection,
        collection: &str,
        parent_id: &str,
        chunks: &[String],
        embs: &[Vec<f32>],
        rescore_enabled: bool,
    ) -> Result<()> {
        if chunks.len() != embs.len() {
            anyhow::bail!(
                "chunks/embeddings length mismatch: {} vs {}",
                chunks.len(),
                embs.len()
            );
        }

        // Delete *all* existing chunks for this parent first so re-indexing with a
        // smaller chunk count cannot leave orphans behind. The same helper also
        // wipes matching rows from `vectors_coarse`, keeping the two tables in
        // lockstep regardless of this collection's rescore flag.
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
            if rescore_enabled {
                // Same normalize-then-quantize as enable_rescore's backfill
                // and search_with_rescore's MATCH. All three must agree.
                conn.execute(
                    "INSERT INTO vectors_coarse (id, collection, embedding) \
                     VALUES (?1, ?2, vec_quantize_int8(vec_normalize(?3), 'unit'))",
                    params![chunk_id, collection, emb_json],
                )?;
            }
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
        // Explicit `get::<_, String>` pins the tuple element types. Without
        // the annotation, recent rustc infers `!` for unconstrained `Row::get`
        // returns before it unifies with `by_id`'s `HashMap<String, (String,
        // String, String)>`, then rejects `!: FromSql`. (Rust #156047 is the
        // tracking issue; `method_call_on_diverging_inference_var` is the new
        // lint that surfaces this.) Pre-existing callers that collect
        // `query_map` output into a typed `Vec` never hit this — the HashMap
        // path is what exposes it.
        let rows = stmt.query_map(rusqlite::params_from_iter(chunk_ids.iter()), |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
            ))
        })?;
        // SQLite's `WHERE id IN (...)` returns rows in index/key order, not
        // in the order the IDs appear in the argument list. Every caller
        // expects the returned Vec to preserve chunk_ids order — without
        // this reorder, `query` on a small collection (where reranking is
        // skipped) renders results in doc-id order, which looks unrelated
        // to similarity. Pre-existing bug, not new in 2.6.0.
        let mut by_id: HashMap<String, (String, String, String)> = HashMap::new();
        for row in rows {
            let row = row?;
            by_id.insert(row.0.clone(), row);
        }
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
    fn search_brute_force(
        &self,
        coll: &str,
        emb_json: &str,
        k: usize,
    ) -> Result<Vec<(String, String, f32)>> {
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
        let shortlist = k.saturating_mul(oversample.max(1));
        // vec_normalize on both sides of the coarse MATCH is load-bearing:
        // llama.cpp returns unnormalized BGE-M3 embeddings (L2 norm ≫ 1)
        // and 'unit' quantization clamps to [-1, 1] before scaling, so
        // without it the shortlist is garbage. It's a no-op on already-
        // normalized input. The exact f32 rescore below is scale-invariant
        // (cosine), so it does not need the same treatment.
        let mut stmt = self.conn.prepare_cached(
            "WITH coarse AS (
                SELECT id FROM vectors_coarse
                WHERE collection = ?1
                  AND embedding MATCH vec_quantize_int8(vec_normalize(?2), 'unit')
                  AND k = ?3
             )
             SELECT v.id, d.text,
                    vec_distance_cosine(v.embedding, ?2) AS distance
             FROM coarse c
             JOIN vectors v ON c.id = v.id
             JOIN docs d ON v.id = d.id
             ORDER BY distance
             LIMIT ?4",
        )?;
        let rows = stmt.query_map(params![coll, emb_json, shortlist as i64, k as i64], |row| {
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
        let vector_results = self.search(coll, emb, k * 2, oversample)?;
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

#[cfg(test)]
impl Db {
    /// Test-only accessor for direct SQL verification. Production code
    /// uses the public `Db` methods; this exists so unit tests can count
    /// rows in virtual tables without duplicating query logic.
    pub(crate) fn test_conn(&self) -> &Connection {
        &self.conn
    }
}

/// True if `table` has a column named `column`. `table` and `column` are
/// always hardcoded literals at the call site, so the `format!` here is
/// injection-safe — this helper is deliberately not exposed to user input.
fn column_exists(conn: &Connection, table: &str, column: &str) -> Result<bool> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        let name: String = row.get(1)?;
        if name == column {
            return Ok(true);
        }
    }
    Ok(false)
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
/// Also wipes matching rows from `vectors_coarse` so a re-index of a
/// rescored collection does not leave stale coarse entries behind (a
/// no-op for collections that never opted in — those rows don't exist).
fn delete_doc_chunks(conn: &Connection, collection: &str, doc_id: &str) -> Result<()> {
    let old_ids: Vec<String> = {
        let mut stmt =
            conn.prepare("SELECT id FROM docs WHERE collection = ? AND parent_id = ?")?;
        let rows = stmt.query_map(params![collection, doc_id], |r| r.get::<_, String>(0))?;
        rows.collect::<Result<_, _>>()?
    };
    if !old_ids.is_empty() {
        let ph = old_ids.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let param_refs: Vec<&dyn rusqlite::ToSql> =
            old_ids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
        conn.execute(
            &format!("DELETE FROM vectors WHERE id IN ({ph})"),
            rusqlite::params_from_iter(param_refs.clone()),
        )?;
        conn.execute(
            &format!("DELETE FROM vectors_coarse WHERE id IN ({ph})"),
            rusqlite::params_from_iter(param_refs),
        )?;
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
#[cfg(test)]
mod rescore_tests {
    use super::*;

    fn test_db() -> Db {
        // ":memory:" loads the extension fine — resolve_vec_extension
        // honours RAG_VEC0_EXTENSION_PATH / SQLITE_VEC_PATH / the
        // resources/extensions path, independent of the DB location.
        Db::new(":memory:").expect("test DB open — is vec0.so installed?")
    }

    fn insert_fake_chunks(db: &mut Db, coll: &str, parent: &str, n: usize) {
        let chunks: Vec<String> = (0..n).map(|i| format!("chunk {i}")).collect();
        // 1024-dim all-0.1 vectors — identical vectors give cosine
        // distance ~0 between any pair, which is enough for structural
        // tests (order, id, dispatch) that don't check semantics.
        let embs: Vec<Vec<f32>> = (0..n).map(|_| vec![0.1f32; 1024]).collect();
        db.insert_chunks(coll, parent, &chunks, &embs)
            .expect("insert_chunks");
    }

    #[test]
    fn get_chunk_texts_preserves_input_order() {
        let mut db = test_db();
        db.insert_collection("c").unwrap();
        insert_fake_chunks(&mut db, "c", "p", 3);

        let requested = vec![
            "c:p_ch2".to_string(),
            "c:p_ch0".to_string(),
            "c:p_ch1".to_string(),
        ];
        let got = db.get_chunk_texts(&requested).unwrap();
        let got_ids: Vec<&str> = got.iter().map(|(id, _, _)| id.as_str()).collect();
        assert_eq!(got_ids, vec!["c:p_ch2", "c:p_ch0", "c:p_ch1"]);
    }

    #[test]
    fn enable_rescore_is_idempotent() {
        let mut db = test_db();
        db.insert_collection("c").unwrap();
        insert_fake_chunks(&mut db, "c", "p", 3);

        db.enable_rescore("c").unwrap();
        db.enable_rescore("c").unwrap(); // must not error or duplicate

        assert!(db.is_rescore_enabled("c").unwrap());

        let count: i64 = db
            .test_conn()
            .query_row(
                "SELECT COUNT(*) FROM vectors_coarse WHERE collection = 'c'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(count, 3, "coarse table must have 3 rows, not 6");
    }

    #[test]
    fn search_dispatches_brute_force_when_rescore_disabled() {
        let mut db = test_db();
        db.insert_collection("c").unwrap();
        insert_fake_chunks(&mut db, "c", "p", 3);

        assert!(!db.is_rescore_enabled("c").unwrap());

        let query = vec![0.1f32; 1024];
        let results = db.search("c", query, 3, 8).unwrap();

        assert_eq!(results.len(), 3);
        for (id, _, dist) in &results {
            assert!(id.starts_with("c:p_ch"), "unexpected id: {id}");
            assert!(dist.abs() < 1e-4, "expected ~0 distance, got {dist}");
        }
    }

    #[test]
    fn search_with_rescore_joins_on_id() {
        let mut db = test_db();
        db.insert_collection("c").unwrap();
        insert_fake_chunks(&mut db, "c", "p", 3);
        db.enable_rescore("c").unwrap();

        assert!(db.is_rescore_enabled("c").unwrap());

        let query = vec![0.1f32; 1024];
        let results = db.search("c", query, 3, 8).unwrap();

        // A broken id-join (e.g. rowid reintroduced) drops results here.
        assert_eq!(results.len(), 3, "id-join must return all three chunks");
        for (id, _, _) in &results {
            assert!(id.starts_with("c:p_ch"), "unexpected id: {id}");
        }
    }

    #[test]
    fn chunk_size_tracked_on_first_ingest_only() {
        let db = test_db();
        db.insert_collection("c").unwrap();

        db.check_ingest_chunk_size("c", 512).unwrap();
        assert_eq!(db.collection_chunk_size("c").unwrap(), Some(512));

        db.check_ingest_chunk_size("c", 512).unwrap();
        assert_eq!(db.collection_chunk_size("c").unwrap(), Some(512));

        // Mismatch — stored value must NOT be overwritten.
        db.check_ingest_chunk_size("c", 1024).unwrap();
        assert_eq!(
            db.collection_chunk_size("c").unwrap(),
            Some(512),
            "chunk_size must not be overwritten by later mismatched ingests"
        );
    }
}
