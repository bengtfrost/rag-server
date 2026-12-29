use anyhow::Result;
use rusqlite::{Connection, params};

use super::Db;
use super::collection::delete_vectors_by_ids;
use crate::cache::QUERY_CACHE;

/// Escape characters that are significant in the composite chunk id
/// `{collection}:{parent_id}_g{generation}_ch{i}`.
fn escape_id_part(part: &str) -> String {
    part.replace('%', "%25").replace(':', "%3A")
}

impl Db {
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
        QUERY_CACHE.invalidate_collection(coll);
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
        QUERY_CACHE.invalidate_collection(collection);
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
        QUERY_CACHE.invalidate_collection(collection);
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
        self.require_collection(collection)?;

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
                delete_vectors_by_ids(&tx, &ids)?;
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
            QUERY_CACHE.invalidate_collection(collection);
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
        let mut doc_stmt = conn.prepare_cached(
            "INSERT INTO docs (id, collection, text, parent_id, chunk_index, generation, active) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, 0)",
        )?;
        let mut vec_stmt = conn.prepare_cached(
            "INSERT INTO vectors (id, collection, embedding) VALUES (?1, ?2, ?3)",
        )?;
        let mut coarse_stmt = if rescore_enabled {
            Some(conn.prepare_cached(
                "INSERT INTO vectors_coarse (id, collection, embedding) \
                 VALUES (?1, ?2, vec_quantize_int8(vec_normalize(?3), 'unit'))",
            )?)
        } else {
            None
        };

        for (i, (text, emb)) in chunks.iter().zip(embs.iter()).enumerate() {
            // New ID format includes the generation number so two generations
            // of the same parent never collide on `docs.id` (the TEXT primary
            // key). Old pre-v2.9.0 chunks keep their `_ch{i}` format and work
            // unchanged — the `active=1` filter doesn't care about ID shape.
            //
            // Percent-escape `%` and `:` in both components so a collection
            // or parent_id containing `:` cannot make two different
            // (collection, parent_id) pairs produce the same composite id.
            let chunk_id = format!(
                "{}:{}_g{generation}_ch{i}",
                escape_id_part(collection),
                escape_id_part(parent_id)
            );
            let emb_json = serde_json::to_string(emb)?;
            doc_stmt.execute(params![
                chunk_id, collection, text, parent_id, i as i64, generation
            ])?;
            vec_stmt.execute(params![chunk_id, collection, emb_json])?;

            if let Some(ref mut c_stmt) = coarse_stmt {
                c_stmt.execute(params![chunk_id, collection, emb_json])?;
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
}
