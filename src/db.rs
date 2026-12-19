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
                chunk_index INTEGER,
                generation INTEGER DEFAULT 1,
                active INTEGER DEFAULT 1
            )",
            [],
        )?;

        // v2.9.0 migration: versioned indexing. `generation` tracks each
        // parent_id's version history; `active` marks the currently searchable
        // version. Existing rows get generation=1, active=1 — additive, no
        // re-ingest, no data migration. Search paths filter `WHERE active=1`.
        //
        // MUST run AFTER the `CREATE TABLE IF NOT EXISTS docs` above. On a
        // fresh DB (or any `:memory:` test), the table does not exist before
        // that point, and `ALTER TABLE docs` would fail with "no such table:
        // docs". On pre-v2.9.0 DBs the CREATE is a no-op and the ALTERs add
        // the columns. On fresh DBs the columns are already present from the
        // CREATE, so the PRAGMA guard skips the ALTERs. Both paths converge
        // at the same schema.
        if !column_exists(&conn, "docs", "generation")? {
            conn.execute(
                "ALTER TABLE docs ADD COLUMN generation INTEGER DEFAULT 1",
                [],
            )?;
        }
        if !column_exists(&conn, "docs", "active")? {
            conn.execute("ALTER TABLE docs ADD COLUMN active INTEGER DEFAULT 1", [])?;
        }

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
            "SELECT COUNT(DISTINCT parent_id) FROM docs
             WHERE collection = ? AND active = 1",
            [name],
            |row| row.get(0),
        )?;
        let chunk_count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM docs
             WHERE collection = ? AND active = 1",
            [name],
            |row| row.get(0),
        )?;
        Ok((doc_count, chunk_count))
    }

    /// Total document and chunk counts for a collection, across **all**
    /// generations. Compare with [`Db::get_collection_stats`], which
    /// counts only the active generation (what the user sees and queries
    /// against). This method is for delete operations — the total is
    /// what was actually removed from disk.
    ///
    /// Doc count is identical between the two (distinct `parent_id` is
    /// unaffected by the active filter), so only chunk count differs on
    /// versioned collections.
    pub fn get_collection_total_stats(&self, name: &str) -> Result<(i64, i64)> {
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
             LEFT JOIN docs d ON c.name = d.collection AND d.active = 1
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
        let tx = self.conn.unchecked_transaction()?;
        for doc_id in doc_ids {
            // `tx` derefs to `Connection`, so `&tx` coerces to `&Connection`.
            delete_doc_chunks(&tx, collection, doc_id)?;
        }
        tx.commit()?;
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
        Self::versioned_insert_inner(&tx, coll, parent_id, chunks, embs, rescore)?;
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
            Self::versioned_insert_inner(&tx, collection, doc_id, chunks, embs, rescore)?;
        }
        tx.commit()?;
        QUERY_CACHE.clear();
        Ok(())
    }

    /// Roll `parent_id` back to a previous generation. If `to_generation` is
    /// `None`, flips to the highest generation *below* the current active
    /// one. Returns the generation number now active.
    ///
    /// Pointer flip (two UPDATEs), reversible. If you roll back and then
    /// re-ingest, the next generation number is `MAX(generation) + 1` —
    /// not the rolled-back-from number — so the historical generations
    /// stay distinct.
    pub fn rollback_document(
        &mut self,
        collection: &str,
        parent_id: &str,
        to_generation: Option<i64>,
    ) -> Result<i64> {
        let current: i64 = self
            .conn
            .query_row(
                "SELECT generation FROM docs
                 WHERE collection = ? AND parent_id = ? AND active = 1
                 LIMIT 1",
                params![collection, parent_id],
                |r| r.get(0),
            )
            .map_err(|_| {
                anyhow::anyhow!(
                    "No active generation for '{parent_id}' in collection '{collection}'"
                )
            })?;

        let target = if let Some(g) = to_generation {
            let exists: i64 = self.conn.query_row(
                "SELECT COUNT(*) FROM docs
                 WHERE collection = ? AND parent_id = ? AND generation = ?",
                params![collection, parent_id, g],
                |r| r.get(0),
            )?;
            if exists == 0 {
                anyhow::bail!("Generation {g} does not exist for '{parent_id}' in '{collection}'");
            }
            g
        } else {
            let prev: Option<i64> = self.conn.query_row(
                "SELECT MAX(generation) FROM docs
                 WHERE collection = ? AND parent_id = ? AND generation < ?",
                params![collection, parent_id, current],
                |r| r.get(0),
            )?;
            match prev {
                Some(p) => p,
                None => anyhow::bail!(
                    "No previous generation for '{parent_id}' in '{collection}' \
                     (current generation is {current})"
                ),
            }
        };

        let tx = self.conn.transaction()?;
        tx.execute(
            "UPDATE docs SET active = 0
             WHERE collection = ? AND parent_id = ? AND active = 1",
            params![collection, parent_id],
        )?;
        tx.execute(
            "UPDATE docs SET active = 1
             WHERE collection = ? AND parent_id = ? AND generation = ?",
            params![collection, parent_id, target],
        )?;
        tx.commit()?;
        QUERY_CACHE.clear();
        Ok(target)
    }

    /// Delete generations beyond the `keep_last` most-recent per `parent_id`
    /// in `collection`. The currently-active generation is always kept
    /// even if it isn't in the top `keep_last` by generation number (e.g.
    /// after a rollback). Returns total generations deleted.
    pub fn prune_generations(&mut self, collection: &str, keep_last: i64) -> Result<usize> {
        use std::collections::HashSet;
        if keep_last < 1 {
            anyhow::bail!("keep_last must be >= 1 (got {keep_last})");
        }

        let tx = self.conn.transaction()?;

        let parents: Vec<(String, i64)> = {
            let mut s = tx.prepare(
                "SELECT DISTINCT parent_id, generation FROM docs
                 WHERE collection = ? AND active = 1",
            )?;
            let result: Vec<(String, i64)> = s
                .query_map([collection], |r| Ok((r.get(0)?, r.get(1)?)))?
                .collect::<Result<_, _>>()?;
            result
        };

        let mut total_deleted = 0usize;

        for (parent_id, active_gen) in parents {
            let all_gens: Vec<i64> = {
                let mut s = tx.prepare(
                    "SELECT DISTINCT generation FROM docs
                     WHERE collection = ? AND parent_id = ?
                     ORDER BY generation DESC",
                )?;
                let result: Vec<i64> = s
                    .query_map(params![collection, parent_id], |r| r.get(0))?
                    .collect::<Result<_, _>>()?;
                result
            };

            let mut keep: HashSet<i64> =
                all_gens.iter().take(keep_last as usize).copied().collect();
            keep.insert(active_gen);

            for generation in all_gens {
                if keep.contains(&generation) {
                    continue;
                }
                let ids: Vec<String> = {
                    let mut s = tx.prepare(
                        "SELECT id FROM docs
                         WHERE collection = ? AND parent_id = ? AND generation = ?",
                    )?;
                    let result: Vec<String> = s
                        .query_map(params![collection, parent_id, generation], |r| r.get(0))?
                        .collect::<Result<_, _>>()?;
                    result
                };
                if ids.is_empty() {
                    continue;
                }
                let ph = ids.iter().map(|_| "?").collect::<Vec<_>>().join(",");
                let param_refs: Vec<&dyn rusqlite::ToSql> =
                    ids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
                tx.execute(
                    &format!("DELETE FROM vectors WHERE id IN ({ph})"),
                    rusqlite::params_from_iter(param_refs.clone()),
                )?;
                tx.execute(
                    &format!("DELETE FROM vectors_coarse WHERE id IN ({ph})"),
                    rusqlite::params_from_iter(param_refs),
                )?;
                tx.execute(
                    "DELETE FROM docs
                     WHERE collection = ? AND parent_id = ? AND generation = ?",
                    params![collection, parent_id, generation],
                )?;
                total_deleted += 1;
            }
        }

        tx.commit()?;
        if total_deleted > 0 {
            QUERY_CACHE.clear();
        }
        Ok(total_deleted)
    }

    /// Stage new chunks for a parent at `generation` with `active=0`
    /// (invisible to search). Does NOT delete the previous generation —
    /// rollback via `rollback_document` relies on that.
    fn stage_chunks_inner(
        conn: &Connection,
        collection: &str,
        parent_id: &str,
        chunks: &[String],
        embs: &[Vec<f32>],
        rescore_enabled: bool,
        generation: i64,
    ) -> Result<()> {
        for (i, (text, emb)) in chunks.iter().zip(embs.iter()).enumerate() {
            // New ID format includes the generation number so two generations
            // of the same parent never collide on `docs.id` (the TEXT primary
            // key). Old pre-v2.9.0 chunks keep their `_ch{i}` format and work
            // unchanged — the `active=1` filter doesn't care about ID shape.
            let chunk_id = format!("{collection}:{parent_id}_g{generation}_ch{i}");
            let emb_json = serde_json::to_string(emb)?;
            conn.execute(
                "INSERT INTO docs (id, collection, text, parent_id, chunk_index, generation, active) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, 0)",
                params![chunk_id, collection, text, parent_id, i as i64, generation],
            )?;
            conn.execute(
                "INSERT INTO vectors (id, collection, embedding) VALUES (?1, ?2, ?3)",
                params![chunk_id, collection, emb_json],
            )?;
            if rescore_enabled {
                conn.execute(
                    "INSERT INTO vectors_coarse (id, collection, embedding) \
                     VALUES (?1, ?2, vec_quantize_int8(vec_normalize(?3), 'unit'))",
                    params![chunk_id, collection, emb_json],
                )?;
            }
        }
        Ok(())
    }

    /// Verify the staged generation before cutover. Checks:
    /// - docs row count for the staged gen matches `expected_chunks`
    /// - vectors row count for the staged gen matches `expected_chunks`
    /// - no NULL embeddings in vectors (and `vectors_coarse` if rescore enabled)
    ///
    /// An insert that "succeeds" can still produce a broken index (wrong
    /// embedding model, dropped writes, truncated vectors). This is the
    /// gate that catches that — the reason @Taylorkdev's concern about
    /// "the previous version must remain searchable" is fully addressed
    /// only when the *new* generation is verified before cutover.
    fn verify_generation_inner(
        conn: &Connection,
        collection: &str,
        parent_id: &str,
        generation: i64,
        expected_chunks: usize,
        rescore_enabled: bool,
    ) -> Result<()> {
        let doc_count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM docs
             WHERE collection = ? AND parent_id = ? AND generation = ?",
            params![collection, parent_id, generation],
            |r| r.get(0),
        )?;
        if doc_count as usize != expected_chunks {
            anyhow::bail!(
                "staged generation docs count mismatch: got {doc_count}, expected {expected_chunks}"
            );
        }

        let vec_count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM vectors v
             JOIN docs d ON v.id = d.id
             WHERE d.collection = ? AND d.parent_id = ? AND d.generation = ?",
            params![collection, parent_id, generation],
            |r| r.get(0),
        )?;
        if vec_count as usize != expected_chunks {
            anyhow::bail!(
                "staged generation vectors count mismatch: got {vec_count}, expected {expected_chunks}"
            );
        }

        let vec_null: i64 = conn.query_row(
            "SELECT COUNT(*) FROM vectors v
             JOIN docs d ON v.id = d.id
             WHERE d.collection = ? AND d.parent_id = ? AND d.generation = ?
               AND v.embedding IS NULL",
            params![collection, parent_id, generation],
            |r| r.get(0),
        )?;
        if vec_null > 0 {
            anyhow::bail!("staged generation has {vec_null} NULL vectors embeddings");
        }

        if rescore_enabled {
            let coarse_count: i64 = conn.query_row(
                "SELECT COUNT(*) FROM vectors_coarse vc
         JOIN docs d ON vc.id = d.id
         WHERE d.collection = ? AND d.parent_id = ? AND d.generation = ?",
                params![collection, parent_id, generation],
                |r| r.get(0),
            )?;
            if coarse_count as usize != expected_chunks {
                anyhow::bail!(
                    "staged generation coarse vectors count mismatch: \
             got {coarse_count}, expected {expected_chunks}"
                );
            }

            let coarse_null: i64 = conn.query_row(
                "SELECT COUNT(*) FROM vectors_coarse vc
         JOIN docs d ON vc.id = d.id
         WHERE d.collection = ? AND d.parent_id = ? AND d.generation = ?
           AND vc.embedding IS NULL",
                params![collection, parent_id, generation],
                |r| r.get(0),
            )?;
            if coarse_null > 0 {
                anyhow::bail!("staged generation has {coarse_null} NULL vectors_coarse embeddings");
            }
        }

        Ok(())
    }

    /// Flip active flags: new generation becomes active, all older become
    /// inactive. Two UPDATEs — the "pointer flip" — cheap and reversible
    /// via `rollback_document`.
    fn cutover_generation_inner(
        conn: &Connection,
        collection: &str,
        parent_id: &str,
        generation: i64,
    ) -> Result<()> {
        conn.execute(
            "UPDATE docs SET active = 0
             WHERE collection = ? AND parent_id = ? AND generation < ?",
            params![collection, parent_id, generation],
        )?;
        conn.execute(
            "UPDATE docs SET active = 1
             WHERE collection = ? AND parent_id = ? AND generation = ?",
            params![collection, parent_id, generation],
        )?;
        Ok(())
    }

    /// Orchestrate: get next generation number, stage, verify, cutover.
    /// Runs inside the caller's transaction — a verification failure rolls
    /// the whole thing back, leaving the previous active generation intact.
    fn versioned_insert_inner(
        conn: &Connection,
        collection: &str,
        parent_id: &str,
        chunks: &[String],
        embs: &[Vec<f32>],
        rescore_enabled: bool,
    ) -> Result<i64> {
        if chunks.len() != embs.len() {
            anyhow::bail!(
                "chunks/embeddings length mismatch: {} vs {}",
                chunks.len(),
                embs.len()
            );
        }
        if chunks.is_empty() {
            return Ok(0);
        }

        let new_gen: i64 = conn.query_row(
            "SELECT COALESCE(MAX(generation), 0) + 1 FROM docs
             WHERE collection = ? AND parent_id = ?",
            params![collection, parent_id],
            |r| r.get(0),
        )?;

        Self::stage_chunks_inner(
            conn,
            collection,
            parent_id,
            chunks,
            embs,
            rescore_enabled,
            new_gen,
        )?;
        Self::verify_generation_inner(
            conn,
            collection,
            parent_id,
            new_gen,
            chunks.len(),
            rescore_enabled,
        )?;
        Self::cutover_generation_inner(conn, collection, parent_id, new_gen)?;

        Ok(new_gen)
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
             WHERE v.collection = ?1
               AND d.active = 1
               AND v.embedding MATCH ?2
               AND k = ?3",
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

        // Pull the actual IDs from the DB so the test doesn't hardcode the
        // chunk-ID format. Any format change (like v2.9.0's generation
        // infix) will still exercise the ordering contract.
        let mut ids: Vec<String> = {
            let mut s = db
                .test_conn()
                .prepare(
                    "SELECT id FROM docs
                     WHERE collection = 'c' AND parent_id = 'p'
                     ORDER BY chunk_index",
                )
                .unwrap();
            let v: Vec<String> = s
                .query_map([], |r| r.get(0))
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap();
            v
        };
        // Reverse the order — if get_chunk_texts ignores the input order and
        // falls back to SQLite's key-order result, the assertion below fails.
        ids.reverse();

        let got = db.get_chunk_texts(&ids).unwrap();
        let got_ids: Vec<&str> = got.iter().map(|(id, _, _)| id.as_str()).collect();
        assert_eq!(got_ids, ids.iter().map(String::as_str).collect::<Vec<_>>());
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
            assert!(id.starts_with("c:p_g1_ch"), "unexpected id: {id}");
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
            assert!(id.starts_with("c:p_g1_ch"), "unexpected id: {id}");
        }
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

    #[test]
    fn insert_creates_generation_1_for_new_doc() {
        let mut db = test_db();
        db.insert_collection("c").unwrap();
        insert_fake_chunks(&mut db, "c", "p", 3);

        let active_gen: i64 = db
            .test_conn()
            .query_row(
                "SELECT generation FROM docs
                 WHERE parent_id = 'p' AND active = 1 LIMIT 1",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(active_gen, 1);
    }

    #[test]
    fn force_reingest_preserves_old_generation() {
        let mut db = test_db();
        db.insert_collection("c").unwrap();
        insert_fake_chunks(&mut db, "c", "p", 3); // gen 1
        insert_fake_chunks(&mut db, "c", "p", 5); // gen 2

        let total: i64 = db
            .test_conn()
            .query_row(
                "SELECT COUNT(*) FROM docs
                 WHERE collection = 'c' AND parent_id = 'p'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(total, 8, "both generations should be preserved");

        let active_count: i64 = db
            .test_conn()
            .query_row(
                "SELECT COUNT(*) FROM docs
                 WHERE parent_id = 'p' AND active = 1",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(active_count, 5, "gen 2 (5 chunks) should be active");
    }

    #[test]
    fn rollback_flips_active_generation() {
        let mut db = test_db();
        db.insert_collection("c").unwrap();
        insert_fake_chunks(&mut db, "c", "p", 3);
        insert_fake_chunks(&mut db, "c", "p", 5);

        let target = db.rollback_document("c", "p", None).unwrap();
        assert_eq!(target, 1);

        let active_count: i64 = db
            .test_conn()
            .query_row(
                "SELECT COUNT(*) FROM docs
                 WHERE parent_id = 'p' AND active = 1",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(active_count, 3, "gen 1 (3 chunks) should now be active");
    }

    #[test]
    fn prune_removes_old_generations() {
        let mut db = test_db();
        db.insert_collection("c").unwrap();
        insert_fake_chunks(&mut db, "c", "p", 3);
        insert_fake_chunks(&mut db, "c", "p", 5);
        insert_fake_chunks(&mut db, "c", "p", 7);

        let deleted = db.prune_generations("c", 2).unwrap();
        assert_eq!(deleted, 1, "should delete gen 1");

        let gens: Vec<i64> = {
            let mut s = db
                .test_conn()
                .prepare(
                    "SELECT DISTINCT generation FROM docs
                     WHERE parent_id = 'p' ORDER BY generation",
                )
                .unwrap();
            let v: Vec<i64> = s
                .query_map([], |r| r.get(0))
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap();
            v
        };
        assert_eq!(gens, vec![2, 3], "gens 2 and 3 should remain");
    }

    #[test]
    fn search_returns_only_active_generation() {
        let mut db = test_db();
        db.insert_collection("c").unwrap();
        insert_fake_chunks(&mut db, "c", "p", 3);
        insert_fake_chunks(&mut db, "c", "p", 5);

        let query = vec![0.1f32; 1024];
        let results = db.search("c", query, 10, 8).unwrap();

        assert_eq!(results.len(), 5, "only active gen 2 should be returned");
        for (id, _, _) in &results {
            assert!(id.contains("_g2_"), "expected gen 2 chunk, got: {id}");
        }
    }

    #[test]
    fn total_stats_counts_all_generations() {
        let mut db = test_db();
        db.insert_collection("c").unwrap();
        insert_fake_chunks(&mut db, "c", "p", 3); // gen 1
        insert_fake_chunks(&mut db, "c", "p", 5); // gen 2

        let (active_docs, active_chunks) = db.get_collection_stats("c").unwrap();
        assert_eq!(active_docs, 1);
        assert_eq!(active_chunks, 5, "active = gen 2 only");

        let (total_docs, total_chunks) = db.get_collection_total_stats("c").unwrap();
        assert_eq!(total_docs, 1);
        assert_eq!(total_chunks, 8, "total = gen 1 + gen 2");
    }

    #[test]
    fn prune_keeps_active_generation_even_after_rollback() {
        let mut db = test_db();
        db.insert_collection("c").unwrap();
        insert_fake_chunks(&mut db, "c", "p", 3); // gen 1
        insert_fake_chunks(&mut db, "c", "p", 5); // gen 2
        insert_fake_chunks(&mut db, "c", "p", 7); // gen 3

        // gen 3 is active now. Roll back explicitly to gen 1.
        db.rollback_document("c", "p", Some(1)).unwrap();

        // prune keep_last=1: keeps top 1 by generation number (gen 3) +
        // the active generation (gen 1). Gen 2 is the only one that falls
        // outside both.
        let deleted = db.prune_generations("c", 1).unwrap();
        assert_eq!(deleted, 1, "should only delete gen 2");

        let remaining: Vec<i64> = {
            let mut s = db
                .test_conn()
                .prepare(
                    "SELECT DISTINCT generation FROM docs
                     WHERE parent_id = 'p' ORDER BY generation",
                )
                .unwrap();
            let v: Vec<i64> = s
                .query_map([], |r| r.get(0))
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap();
            v
        };
        assert_eq!(
            remaining,
            vec![1, 3],
            "gen 1 (active) and gen 3 (most recent) kept"
        );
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
    }
}
