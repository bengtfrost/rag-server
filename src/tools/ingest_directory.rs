use clap::Args;
use futures::future::join_all;
use rayon::prelude::*;
use serde::Deserialize;
use std::path::Path;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Instant;
use tokio::sync::Semaphore;
use tracing::{debug, info, warn};
use walkdir::WalkDir;

use crate::chunker::chunk_text_exact;
use crate::config::Config;
use crate::db::Db;
use crate::embedder::get_embeddings;
use crate::extractor::extract_text_from_file;
use crate::tools::prepare_collection;

/// Broad default covering prose, Rust, config, shell, and SQL — matching the
/// "Legal & Code Intelligence" role. Extend with `--extensions py,go,...`
/// for other languages.
const DEFAULT_EXTENSIONS: &[&str] = &[
    // Prose / docs
    ".txt", ".pdf", ".md", ".rst", ".text", // Rust
    ".rs",   // Config / manifests
    ".toml", ".yaml", ".yml", ".json", // Shell
    ".sh", ".bash", ".zsh", // SQL
    ".sql",
];

/// Directories that almost never want ingesting. Combined with the
/// hidden-dir skip (any name starting with `.`), this covers the usual
/// noise: `.git`, `.venv`, `.next`, `target`, `node_modules`, etc.
const SKIP_DIR_NAMES: &[&str] = &[
    "target",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    "out",
    "vendor",
];

#[derive(Debug, Deserialize, Args)]
pub struct IngestDirectoryArgs {
    #[arg(short, long)]
    pub collection: String,
    #[arg(short, long)]
    pub directory_path: String,
    #[arg(short = 'x', long = "extensions", value_delimiter = ',')]
    #[serde(default)]
    pub file_extensions: Option<Vec<String>>,
    #[arg(short, long, default_value = "utf-8")]
    #[serde(default = "default_encoding")]
    pub encoding: String,
    #[arg(short, long)]
    #[serde(default)]
    pub force: bool,
    /// Only index files directly inside `--directory-path`; skip subdirectories.
    /// Recursion is the default since v2.4.7.
    #[arg(long)]
    #[serde(default)]
    pub no_recursive: bool,
}

fn default_encoding() -> String {
    "utf-8".to_string()
}

pub async fn ingest_directory(
    db: &Arc<Mutex<Db>>,
    cfg: &Config,
    client: &reqwest::Client,
    args: IngestDirectoryArgs,
) -> anyhow::Result<String> {
    let dir_path = &args.directory_path;
    if !Path::new(dir_path).is_dir() {
        return Err(anyhow::anyhow!("Directory not found: {dir_path}"));
    }

    // Reject `--extensions src/tools` early — that's a path, not an extension,
    // and the previous silent "no files found" was confusing.
    if let Some(raw) = &args.file_extensions {
        for e in raw {
            if e.contains('/') || e.contains('\\') {
                anyhow::bail!(
                    "--extensions expects file extensions like 'rs,toml,pdf', \
                     not path components. Got: '{e}'. \
                     Subdirectories are walked automatically \
                     (pass --no-recursive to disable)."
                );
            }
        }
    }

    // Normalize user extensions to dot-prefixed lowercase; keep DEFAULT as-is.
    let exts_set: std::collections::HashSet<String> = args
        .file_extensions
        .clone()
        .unwrap_or_else(|| {
            DEFAULT_EXTENSIONS
                .iter()
                .map(|s| (*s).to_string())
                .collect()
        })
        .into_iter()
        .map(|e| {
            let trimmed = e.trim().trim_start_matches('.');
            format!(".{}", trimmed.to_lowercase())
        })
        .filter(|e| e.len() > 1) // discard a bare "."
        .collect();

    if exts_set.is_empty() {
        anyhow::bail!("--extensions produced an empty list after normalization");
    }

    let recursive = !args.no_recursive;
    let files = collect_files(dir_path, &exts_set, recursive);

    if files.is_empty() {
        let exts_str = exts_set.iter().cloned().collect::<Vec<_>>().join(", ");
        let suffix = if recursive { "" } else { " (non-recursive)" };
        return Ok(format!(
            "No files with extensions [{exts_str}] found in {dir_path}{suffix}."
        ));
    }

    debug!(
        "Directory indexing starting: {} files in '{}' (recursive={}, force={})...",
        files.len(),
        dir_path,
        recursive,
        args.force
    );

    let t0 = Instant::now();
    prepare_collection(db, args.collection.clone(), cfg.chunk_size).await?;

    let root = Path::new(dir_path);
    let sem = Arc::new(Semaphore::new(cfg.max_concurrent_files.max(1)));
    // Process files in bounded batches so Phase 1's prepared vector and the
    // number of concurrently-spawned tasks stay bounded for huge directories.
    let batch_size = cfg.max_concurrent_files.saturating_mul(4).clamp(8, 64);

    let mut result_lines = Vec::new();
    let mut total_segments = 0usize;
    let mut success_count = 0usize;
    let mut failure_count = 0usize;

    for file_batch in files.chunks(batch_size) {
        // Phase 1 — extract + chunk (parallel across files; each file is
        // independent, and both extract and chunk are CPU-bound). `par_iter`
        // preserves input order in the collected `Vec`, so output ordering is
        // unchanged. Per-file errors are captured as a friendly message rather
        // than aborting the run.
        let prepared: Vec<(String, String, Vec<String>, Option<String>)> = file_batch
            .par_iter()
            .map(|fp| {
                let display_name = relative_display(root, fp);
                // v3.0: doc_id is the path **relative to the ingest root**, not the
                // absolute path. Previously:
                //   let abs = std::path::absolute(fp)...;
                //   let doc_id = abs.to_string_lossy().to_lowercase();
                // That leaked the machine-specific absolute path into the DB and broke
                // under directory moves. Re-ingest existing collections to pick up the
                // new IDs; old docs remain with absolute-path IDs (see CHANGELOG).
                //
                // `display_name` is already relative to the walk root (see
                // `relative_display`), stable across directory moves, and portable
                // across machines. Case is preserved (no `.to_lowercase()`) so
                // case-sensitive filesystems don't collide `Foo.txt` and `foo.txt`.
                let doc_id = display_name.clone();

                match extract_text_from_file(fp, Some(&args.encoding)) {
                    Ok(text) => match chunk_text_exact(
                        &text,
                        cfg.chunk_size,
                        cfg.chunk_overlap,
                        &cfg.tokenizer_path,
                    ) {
                        Ok(chunks) => {
                            debug!(
                                "  Chunked: '{}' (doc_id='{}') → {} chunks",
                                display_name,
                                doc_id,
                                chunks.len()
                            );
                            (display_name, doc_id, chunks, None)
                        }
                        Err(e) => {
                            debug!("  Error chunking '{}': {}", display_name, e);
                            (display_name, doc_id, Vec::new(), Some(e.to_string()))
                        }
                    },
                    Err(e) => {
                        debug!("  Error reading '{}': {}", display_name, e);
                        (display_name, doc_id, Vec::new(), Some(e.to_string()))
                    }
                }
            })
            .collect();

        // Batched existence pre-check — one DB round-trip per batch instead
        // of one per file. A doc that appears between this check and the
        // per-file task is simply re-indexed (`insert_chunks` stages a new
        // generation, so it's idempotent) — the only cost of that race is
        // redundant embedding work, never a duplicate. If this query itself
        // fails, the whole run aborts: DB errors on the read path are fatal,
        // and failing here is preferable to embedding N files then discovering
        // the DB is unreachable.
        let existing: Arc<std::collections::HashSet<String>> = {
            let all_ids: Vec<String> = prepared.iter().map(|(_, id, _, _)| id.clone()).collect();
            let collection = args.collection.clone();
            let set = crate::db::run_db(db, move |locked| {
                locked.existing_doc_ids(&collection, &all_ids)
            })
            .await?;
            Arc::new(set)
        };

        // Phase 2 — embed + insert, capped by max_concurrent_files.
        //
        // The task's return type is `(String, anyhow::Result<(usize, String)>)`
        // so the filename survives even when the work fails. Previously errors
        // from get_embeddings / insert_chunks were reported as
        // `✗ file: <error>`, losing which file actually failed.
        let mut tasks: Vec<tokio::task::JoinHandle<(String, anyhow::Result<(usize, String)>)>> =
            Vec::with_capacity(prepared.len());

        for (display_name, doc_id, chunks, err) in prepared {
            let db = Arc::clone(db);
            let cfg = cfg.clone();
            let client = client.clone();
            let sem = Arc::clone(&sem);
            let existing = Arc::clone(&existing);
            let collection = args.collection.clone();
            let force = args.force;
            tasks.push(tokio::spawn(async move {
                let outcome: anyhow::Result<(usize, String)> = async {
                    if let Some(e) = err {
                        return Ok((0, format!("error – {e}")));
                    }
                    if chunks.is_empty() {
                        return Ok((0, "empty file".to_string()));
                    }
                    if existing.contains(&doc_id) && !force {
                        return Ok((0, "already indexed".to_string()));
                    }

                    let embeddings = {
                        let _permit = sem.acquire().await?;
                        get_embeddings(&client, &cfg, &chunks, &doc_id).await?
                    };
                    let collection_c = collection.clone();
                    let doc_id_c = doc_id.clone();
                    let chunks = crate::db::run_db(&db, move |locked| {
                        locked.insert_chunks(&collection_c, &doc_id_c, &chunks, &embeddings)?;
                        Ok(chunks)
                    })
                    .await?;

                    let action = if force { "re-indexed" } else { "indexed" };
                    let noun = if chunks.len() == 1 {
                        "segment"
                    } else {
                        "segments"
                    };
                    Ok((
                        chunks.len(),
                        format!("{} {} {}", chunks.len(), noun, action),
                    ))
                }
                .await;

                (display_name, outcome)
            }));
        }

        let results = join_all(tasks).await;

        for res in results {
            match res {
                Ok((filename, Ok((seg, msg)))) => {
                    total_segments += seg;
                    if seg > 0 {
                        success_count += 1;
                        result_lines.push(format!("  ✓ {filename}: {msg}"));
                    } else if msg.contains("already indexed") {
                        success_count += 1;
                        result_lines.push(format!("  ⚠ {filename}: {msg}"));
                    } else {
                        // empty file / read error / chunking error — filename preserved
                        failure_count += 1;
                        result_lines.push(format!("  ✗ {filename}: {msg}"));
                    }
                }
                Ok((filename, Err(e))) => {
                    failure_count += 1;
                    result_lines.push(format!("  ✗ {filename}: {e}"));
                }
                Err(e) => {
                    failure_count += 1;
                    result_lines.push(format!("  ✗ task panic: {e}"));
                }
            }
        }
    }

    // Build a files-summary that distinguishes "all succeeded" from
    // "some failed". Skipped-because-already-indexed counts as success —
    // the file is still in the collection, which is what the user cares
    // about. failure_count only counts genuine errors.
    let files_summary = if failure_count == 0 {
        format!("{} files", files.len())
    } else {
        format!("{success_count} of {} files indexed", files.len())
    };

    let elapsed = t0.elapsed();
    info!(
        collection = %args.collection,
        files = files.len(),
        indexed = success_count,
        failed = failure_count,
        chunks = total_segments,
        elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
        "ingest_directory complete"
    );

    let summary = format!(
        "Directory indexing complete. {files_summary} · {total_segments} chunks · collection: '{}'",
        args.collection,
    );
    debug!("{}", summary);
    Ok(summary + "\n" + &result_lines.join("\n"))
}

/// Walk `dir` and return all files matching `exts_set`, honoring the
/// recursive / non-recursive flag and skipping noise directories.
fn collect_files(
    dir: &str,
    exts_set: &std::collections::HashSet<String>,
    recursive: bool,
) -> Vec<String> {
    let walker = if recursive {
        WalkDir::new(dir).follow_links(false)
    } else {
        WalkDir::new(dir).max_depth(1).follow_links(false)
    };

    walker
        .into_iter()
        .filter_entry(|e| {
            // Depth 0 is the root itself — never skip it. Otherwise, skip
            // hidden dirs (`.git`, `.venv`, ...) and known noise dirs.
            if e.depth() == 0 {
                return true;
            }
            if e.file_type().is_dir() {
                let name = e.file_name().to_string_lossy();
                if name.starts_with('.') {
                    return false;
                }
                if SKIP_DIR_NAMES.iter().any(|skip| *skip == &*name) {
                    return false;
                }
            }
            true
        })
        .filter_map(|entry| match entry {
            Ok(e) => Some(e),
            Err(err) => {
                warn!("Walk error: {err}");
                None
            }
        })
        .filter(|e| e.file_type().is_file())
        .filter(|e| {
            e.path()
                .extension()
                .and_then(|x| x.to_str())
                .map(|x| format!(".{}", x.to_lowercase()))
                .is_some_and(|x| exts_set.contains(&x))
        })
        .map(|e| e.path().to_string_lossy().into_owned())
        .collect()
}

/// Display name for output — relative to the walk root when possible so
/// `src/tools/query.rs` doesn't collapse to `query.rs` (which would collide
/// with `src/query.rs` if one existed). Falls back to the full path if
/// `strip_prefix` fails (unusual but possible on some filesystems).
fn relative_display(root: &Path, file: &str) -> String {
    let p = Path::new(file);
    p.strip_prefix(root)
        .map_or_else(|_| file.to_string(), |s| s.display().to_string())
}
