use anyhow::Result;
use rusqlite::{Connection, OptionalExtension};

mod collection;
mod rescore;
mod search;
mod versioning;

#[cfg(test)]
mod tests;

/// Maximum number of bind variables per statement when building `IN (...)`
/// lists. Stays safely below SQLite's default `SQLITE_MAX_VARIABLE_NUMBER`
/// (32,766) while keeping each statement small enough that its error text
/// cannot balloon.
pub(crate) const SQL_PARAM_CHUNK: usize = 500;

/// Lock the `Db` mutex, converting poison (a prior panic while holding
/// the lock) into an error rather than panicking the caller's thread.
///
/// Used by the tool layer where the operation is fast (microseconds).
/// Slow operations should use `run_db` (P1b-b) so they land on the
/// blocking pool instead of a Tokio worker.
pub(crate) fn lock_db(
    db: &std::sync::Arc<std::sync::Mutex<Db>>,
) -> anyhow::Result<std::sync::MutexGuard<'_, Db>> {
    db.lock()
        .map_err(|e| anyhow::anyhow!("db mutex poisoned: {e}"))
}

/// Run a synchronous `Db` closure on Tokio's blocking thread pool.
/// Prevents synchronous `rusqlite` work from starving Tokio workers.
///
/// The closure must be `Send + 'static` — pass owned `String` / `Vec`
/// values rather than borrowed slices.
pub(crate) async fn run_db<F, T>(
    db: &std::sync::Arc<std::sync::Mutex<Db>>,
    f: F,
) -> anyhow::Result<T>
where
    F: FnOnce(&mut Db) -> anyhow::Result<T> + Send + 'static,
    T: Send + 'static,
{
    let db = std::sync::Arc::clone(db);
    tokio::task::spawn_blocking(move || {
        let mut guard = db
            .lock()
            .map_err(|e| anyhow::anyhow!("db mutex poisoned: {e}"))?;
        f(&mut guard)
    })
    .await
    .map_err(|e| anyhow::anyhow!("db blocking task panicked: {e}"))?
}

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
        ensure_fts_triggers(&conn)?;

        Ok(Self { conn })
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

/// Ensure the FTS5 external-content delete/update triggers use the correct
/// FTS5 `'delete'` command with the old column values.
///
/// A plain `DELETE FROM docs_fts WHERE rowid = old.rowid` on an
/// external-content FTS5 table writes a tombstone into the index without
/// removing the old terms, corrupting the index (and later queries fail
/// with "fts5: missing row ... from content table" / "database disk image
/// is malformed"). Databases created by older versions are migrated in
/// place: the outdated triggers are dropped, recreated with the correct
/// statement, and the FTS index is rebuilt from `docs`.
fn ensure_fts_triggers(conn: &Connection) -> Result<()> {
    const CREATE_AD: &str = "CREATE TRIGGER IF NOT EXISTS docs_ad AFTER DELETE ON docs BEGIN
        INSERT INTO docs_fts(docs_fts, rowid, id, collection, text)
        VALUES('delete', old.rowid, old.id, old.collection, old.text);
    END";
    const CREATE_AU: &str = "CREATE TRIGGER IF NOT EXISTS docs_au AFTER UPDATE ON docs BEGIN
        INSERT INTO docs_fts(docs_fts, rowid, id, collection, text)
        VALUES('delete', old.rowid, old.id, old.collection, old.text);
        INSERT INTO docs_fts(rowid, id, collection, text)
        VALUES (new.rowid, new.id, new.collection, new.text);
    END";

    let mut migrated = false;
    for name in ["docs_ad", "docs_au"] {
        let sql: Option<String> = conn
            .query_row(
                "SELECT sql FROM sqlite_master WHERE type = 'trigger' AND name = ?1",
                [name],
                |row| row.get(0),
            )
            .optional()?;
        if let Some(sql) = sql
            && !sql.contains("'delete'")
        {
            conn.execute(&format!("DROP TRIGGER IF EXISTS {name}"), [])?;
            migrated = true;
        }
    }

    conn.execute(CREATE_AD, [])?;
    conn.execute(CREATE_AU, [])?;

    if migrated {
        tracing::info!("Migrated FTS5 triggers and rebuilt docs_fts index");
        conn.execute("INSERT INTO docs_fts(docs_fts) VALUES('rebuild')", [])?;
    }
    Ok(())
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
