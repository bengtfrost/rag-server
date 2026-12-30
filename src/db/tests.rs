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

/// Assert the FTS5 external-content index is internally consistent with
/// `docs`. FTS5 only reports corruption here (and on later searches), so
/// mutation tests (delete, replace, rollback, prune, clear) run this check
/// to catch trigger/index bugs at test time instead of in production.
fn assert_fts_integrity(db: &Db) {
    db.test_conn()
        .execute(
            "INSERT INTO docs_fts(docs_fts) VALUES('integrity-check')",
            [],
        )
        .expect("FTS5 integrity check failed");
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
    assert_fts_integrity(&db);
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
    assert_fts_integrity(&db);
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
    assert_fts_integrity(&db);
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
    assert_fts_integrity(&db);
}

#[test]
fn rescore_on_empty_collection_returns_empty() {
    let mut db = test_db();
    db.insert_collection("c").unwrap();
    db.enable_rescore("c").unwrap();
    assert!(db.is_rescore_enabled("c").unwrap());

    let query = vec![0.1f32; 1024];
    let results = db.search("c", query, 3, 8).unwrap();
    assert!(
        results.is_empty(),
        "empty collection should return no results"
    );
}

#[test]
fn concurrent_insert_chunks_no_duplicate_active() {
    use std::sync::{Arc, Mutex};

    let db = Arc::new(Mutex::new(test_db()));
    db.lock().unwrap().insert_collection("c").unwrap();

    let chunks = vec!["chunk 0".to_string(), "chunk 1".to_string()];
    let embs = vec![vec![0.1f32; 1024], vec![0.1f32; 1024]];

    let handles: Vec<_> = (0..2)
        .map(|_| {
            let db = Arc::clone(&db);
            let chunks = chunks.clone();
            let embs = embs.clone();
            std::thread::spawn(move || {
                db.lock()
                    .unwrap()
                    .insert_chunks("c", "p", &chunks, &embs)
                    .unwrap();
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }

    let db_guard = db.lock().unwrap();
    let conn = db_guard.test_conn();

    let gen_count: i64 = conn
        .query_row(
            "SELECT COUNT(DISTINCT generation) FROM docs WHERE parent_id = 'p'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(gen_count, 2, "two concurrent inserts → two generations");

    let active_gen_count: i64 = conn
        .query_row(
            "SELECT COUNT(DISTINCT generation) FROM docs
         WHERE parent_id = 'p' AND active = 1",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(active_gen_count, 1, "only one generation should be active");

    let active_chunks: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM docs WHERE parent_id = 'p' AND active = 1",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(active_chunks, 2, "no duplicate active chunks");
}

#[test]
fn delete_keeps_bm25_and_hybrid_working() {
    let mut db = test_db();
    db.insert_collection("c").unwrap();
    insert_fake_chunks(&mut db, "c", "p", 2);
    insert_fake_chunks(&mut db, "c", "q", 2);

    db.delete_documents("c", &["p".to_string()]).unwrap();

    let bm = db.bm25_search("c", "chunk", 10).unwrap();
    assert_eq!(bm.len(), 2, "remaining doc chunks should still match BM25");
    for (id, _) in &bm {
        assert!(id.starts_with("c:q_"), "unexpected id after delete: {id}");
    }

    let hybrid = db
        .hybrid_search("c", vec![0.1f32; 1024], "chunk", 10, 0.7, 0.3, 8)
        .unwrap();
    assert_eq!(hybrid.len(), 2);
    for (id, _, _) in &hybrid {
        assert!(id.starts_with("c:q_"), "unexpected id after delete: {id}");
    }
    assert_fts_integrity(&db);
}

#[test]
fn legacy_fts_triggers_are_migrated_and_rebuilt() {
    let mut db = test_db();
    db.insert_collection("c").unwrap();
    insert_fake_chunks(&mut db, "c", "p", 2);

    {
        let conn = db.test_conn();
        conn.execute_batch(
            "DROP TRIGGER docs_ad;
             DROP TRIGGER docs_au;
             CREATE TRIGGER docs_ad AFTER DELETE ON docs BEGIN
                 DELETE FROM docs_fts WHERE rowid = old.rowid;
             END;
             CREATE TRIGGER docs_au AFTER UPDATE ON docs BEGIN
                 DELETE FROM docs_fts WHERE rowid = old.rowid;
                 INSERT INTO docs_fts(rowid, id, collection, text)
                 VALUES (new.rowid, new.id, new.collection, new.text);
             END;",
        )
        .unwrap();
    }

    ensure_fts_triggers(db.test_conn()).unwrap();

    let sql: String = db
        .test_conn()
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type = 'trigger' AND name = 'docs_ad'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert!(sql.contains("'delete'"), "old trigger not migrated: {sql}");

    let res = db.bm25_search("c", "chunk", 10).unwrap();
    assert_eq!(res.len(), 2, "rebuilt FTS index should find existing docs");
    assert_fts_integrity(&db);
}

#[test]
fn prune_and_rescore_require_existing_collection() {
    let mut db = test_db();
    assert!(db.require_collection("missing").is_err());
    assert!(db.prune_generations("missing", 2).is_err());
    assert!(db.enable_rescore("missing").is_err());
}

#[test]
fn colon_in_collection_or_parent_does_not_collide_chunk_ids() {
    let mut db = test_db();
    db.insert_collection("a:b").unwrap();
    db.insert_collection("a").unwrap();
    insert_fake_chunks(&mut db, "a:b", "c", 1);
    insert_fake_chunks(&mut db, "a", "b:c", 1);

    let ids: Vec<String> = {
        let mut s = db
            .test_conn()
            .prepare("SELECT id FROM docs ORDER BY id")
            .unwrap();
        s.query_map([], |r| r.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    };
    assert_eq!(ids.len(), 2, "both docs should insert without PK collision");
    assert!(ids.contains(&"a%3Ab:c_g1_ch0".to_string()));
    assert!(ids.contains(&"a:b%3Ac_g1_ch0".to_string()));
}

#[test]
fn chunked_in_lists_handle_more_than_sql_param_chunk() {
    let mut db = test_db();
    db.insert_collection("c").unwrap();
    insert_fake_chunks(&mut db, "c", "d0", 1);
    insert_fake_chunks(&mut db, "c", "d505", 1);
    insert_fake_chunks(&mut db, "c", "d1104", 1);

    let ids: Vec<String> = (0..1105).map(|i| format!("d{i}")).collect();
    let found = db.existing_doc_ids("c", &ids).unwrap();
    assert_eq!(found.len(), 3);
    assert!(found.contains("d0"));
    assert!(found.contains("d505"));
    assert!(found.contains("d1104"));

    // Insert > SQL_PARAM_CHUNK docs rows and verify get_chunk_texts chunks its
    // IN list and still preserves the requested order.
    {
        let conn = db.test_conn();
        let mut stmt = conn
            .prepare(
                "INSERT INTO docs (id, collection, text, parent_id, chunk_index, generation, active)
                 VALUES (?1, 'c', ?2, 'bulk', ?3, 1, 1)",
            )
            .unwrap();
        for i in 0..1105usize {
            stmt.execute(rusqlite::params![
                format!("c:bulk_g1_ch{i}"),
                format!("txt i={i}"),
                i as i64
            ])
            .unwrap();
        }
    }
    let mut chunk_ids: Vec<String> = (0..1105).map(|i| format!("c:bulk_g1_ch{i}")).collect();
    chunk_ids.reverse();
    let got = db.get_chunk_texts(&chunk_ids).unwrap();
    assert_eq!(got.len(), 1105);
    assert_eq!(got[0].0, chunk_ids[0]);
    assert_eq!(got[1104].0, chunk_ids[1104]);
}

/// 1024-dim embedding with a single non-zero axis.
fn basis_embedding(axis: usize, value: f32) -> Vec<f32> {
    let mut v = vec![0.0f32; 1024];
    v[axis] = value;
    v
}

/// Regression: the vec0 `k` limit runs before the `d.active = 1` join, so
/// inactive generations kept for rollback used to crowd active results out
/// of a small-k search. With k smaller than the number of closer inactive
/// chunks, the old query returned an empty result.
#[test]
fn search_finds_active_chunks_when_k_is_smaller_than_inactive_count() {
    let mut db = test_db();
    db.insert_collection("c").unwrap();

    for doc in ["stale1", "stale2"] {
        // Gen 1 (becomes inactive) matches the query exactly.
        db.insert_chunks(
            "c",
            doc,
            &[format!("{doc} old chunk")],
            &[basis_embedding(0, 1.0)],
        )
        .unwrap();
        // Gen 2 (active) is orthogonal to the query.
        db.insert_chunks(
            "c",
            doc,
            &[format!("{doc} new chunk")],
            &[basis_embedding(1, 1.0)],
        )
        .unwrap();
    }
    db.insert_chunks(
        "c",
        "fresh",
        &["fresh chunk".to_string()],
        &[basis_embedding(0, 0.5)],
    )
    .unwrap();

    let query = basis_embedding(0, 1.0);
    let results = db.search("c", query.clone(), 2, 8).unwrap();
    assert_eq!(
        results.len(),
        2,
        "expected two active chunks, got {results:?}"
    );
    assert!(
        results.iter().any(|(_, text, _)| text == "fresh chunk"),
        "closest active chunk missing: {results:?}"
    );
    assert!(
        results
            .iter()
            .all(|(_, text, _)| !text.ends_with("old chunk")),
        "inactive generation leaked into results: {results:?}"
    );

    // Same invariant for the rescore path with a 1-row coarse shortlist.
    db.enable_rescore("c").unwrap();
    let results = db.search("c", query, 1, 1).unwrap();
    assert_eq!(
        results.len(),
        1,
        "expected one active chunk, got {results:?}"
    );
    assert_eq!(results[0].1, "fresh chunk");
}

#[test]
fn clear_collection_removes_docs_vectors_coarse_and_fts_but_keeps_collection() {
    let mut db = test_db();
    db.insert_collection("c").unwrap();
    db.insert_collection("other").unwrap();
    insert_fake_chunks(&mut db, "c", "p", 2);
    insert_fake_chunks(&mut db, "other", "q", 1);
    db.enable_rescore("c").unwrap();

    db.clear_collection("c").unwrap();

    assert!(
        db.collection_exists("c").unwrap(),
        "collection row must remain"
    );
    for table in ["docs", "vectors", "vectors_coarse"] {
        let count: i64 = db
            .test_conn()
            .query_row(
                &format!("SELECT COUNT(*) FROM {table} WHERE collection = 'c'"),
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(count, 0, "{table} still has rows for cleared collection");
    }
    assert_eq!(db.bm25_search("c", "chunk", 10).unwrap().len(), 0);
    assert_eq!(
        db.bm25_search("other", "chunk", 10).unwrap().len(),
        1,
        "unrelated collection must be untouched"
    );
    assert_fts_integrity(&db);
}
