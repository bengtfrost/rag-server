use anyhow::Result;
use rusqlite::Connection;

use super::Db;
use crate::cache::QUERY_CACHE;

impl Db {
    /// True if `collection` has opted into int8 rescore (v2.6.0+).
    /// Unknown collections return `false` — the flag is only ever set on
    /// rows that exist, and query paths must not error merely because a
    /// stale collection name was passed in.
    pub fn is_rescore_enabled(&self, collection: &str) -> Result<bool> {
        Self::query_rescore_enabled(&self.conn, collection)
    }

    pub(super) fn query_rescore_enabled(conn: &Connection, collection: &str) -> Result<bool> {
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
        QUERY_CACHE.invalidate_collection(collection);
        Ok(())
    }
}
