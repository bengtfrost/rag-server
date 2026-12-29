use crate::db::Db;
use clap::Args;
use serde::Deserialize;
use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::Mutex;

#[derive(Debug, Deserialize, Args)]
pub struct DeleteDocumentsArgs {
    #[arg(short, long)]
    pub collection: String,
    /// Document/parent IDs to delete. An empty list clears the entire
    /// collection.
    #[arg(short, long, value_delimiter = ',')]
    pub ids: Vec<String>,
}

pub async fn delete_documents(
    db: &Arc<Mutex<Db>>,
    args: DeleteDocumentsArgs,
) -> anyhow::Result<String> {
    crate::db::run_db(db, move |db_guard| {
        db_guard.require_collection(&args.collection)?;

        if args.ids.is_empty() {
            let (doc_count, _) = db_guard.get_collection_total_stats(&args.collection)?;
            db_guard.clear_collection(&args.collection)?;
            return Ok(format!(
                "✓ Collection '{}' is now empty. {} documents removed.",
                args.collection, doc_count
            ));
        }

        let existing_set = db_guard.existing_doc_ids(&args.collection, &args.ids)?;
        let mut existing = Vec::new();
        let mut missing = Vec::new();
        for pid in &args.ids {
            if existing_set.contains(pid) {
                existing.push(pid.clone());
            } else {
                missing.push(pid.clone());
            }
        }

        if !existing.is_empty() {
            db_guard.delete_documents(&args.collection, &existing)?;
        }

        let mut msg = format!(
            "✓ Removed {} documents from collection '{}'.",
            existing.len(),
            args.collection
        );
        if !missing.is_empty() {
            let _ = write!(
                msg,
                "\nWarning: Not found and skipped: {}",
                missing.join(", ")
            );
        }
        Ok(msg)
    })
    .await
}
