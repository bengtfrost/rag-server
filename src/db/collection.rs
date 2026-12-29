use anyhow::Result;
use rusqlite::{Connection, params};

use super::CollectionInfo;
use super::Db;
use super::SQL_PARAM_CHUNK;
use crate::cache::QUERY_CACHE;

impl Db {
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

    /// Return an error if `collection` does not exist. Shared by tool
    /// handlers so a missing collection is reported consistently instead of
    /// silently returning an empty result.
    pub fn require_collection(&self, name: &str) -> Result<()> {
        if self.collection_exists(name)? {
            Ok(())
        } else {
            anyhow::bail!("Collection '{name}' does not exist")
        }
    }

    #[allow(dead_code)] // used by tests; kept alongside total_stats for API parity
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

    pub fn delete_collection(&self, name: &str) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        tx.execute("DELETE FROM docs WHERE collection = ?", [name])?;
        tx.execute("DELETE FROM vectors WHERE collection = ?", [name])?;
        tx.execute("DELETE FROM vectors_coarse WHERE collection = ?", [name])?;
        tx.execute("DELETE FROM collections WHERE name = ?", [name])?;
        tx.commit()?;
        QUERY_CACHE.invalidate_collection(name);
        Ok(())
    }

    pub fn clear_collection(&self, name: &str) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        tx.execute("DELETE FROM docs WHERE collection = ?", [name])?;
        tx.execute("DELETE FROM vectors WHERE collection = ?", [name])?;
        tx.execute("DELETE FROM vectors_coarse WHERE collection = ?", [name])?;
        tx.commit()?;
        QUERY_CACHE.invalidate_collection(name);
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
        let mut set = HashSet::new();
        for chunk in ids.chunks(SQL_PARAM_CHUNK) {
            let ph = chunk.iter().map(|_| "?").collect::<Vec<_>>().join(",");
            let sql = format!(
                "SELECT DISTINCT parent_id FROM docs WHERE collection = ? AND parent_id IN ({ph})"
            );
            let mut stmt = self.conn.prepare_cached(&sql)?;
            let mut params_vec: Vec<&dyn rusqlite::ToSql> = Vec::with_capacity(chunk.len() + 1);
            params_vec.push(&collection);
            for id in chunk {
                params_vec.push(id);
            }
            let rows = stmt.query_map(rusqlite::params_from_iter(params_vec), |r| {
                r.get::<_, String>(0)
            })?;
            for r in rows {
                set.insert(r?);
            }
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
        QUERY_CACHE.invalidate_collection(collection);
        Ok(())
    }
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
    delete_vectors_by_ids(conn, &old_ids)?;
    conn.execute(
        "DELETE FROM docs WHERE collection = ? AND parent_id = ?",
        params![collection, doc_id],
    )?;
    Ok(())
}

/// Delete `vectors` and `vectors_coarse` rows for `ids`, chunking the
/// `IN (...)` list so large documents cannot exceed SQLite's bind-variable
/// limit.
pub(super) fn delete_vectors_by_ids(conn: &Connection, ids: &[String]) -> Result<()> {
    for chunk in ids.chunks(SQL_PARAM_CHUNK) {
        let ph = chunk.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let param_refs: Vec<&dyn rusqlite::ToSql> =
            chunk.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
        conn.execute(
            &format!("DELETE FROM vectors WHERE id IN ({ph})"),
            rusqlite::params_from_iter(param_refs.clone()),
        )?;
        conn.execute(
            &format!("DELETE FROM vectors_coarse WHERE id IN ({ph})"),
            rusqlite::params_from_iter(param_refs),
        )?;
    }
    Ok(())
}
