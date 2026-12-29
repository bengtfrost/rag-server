use crate::db::Db;
use clap::Args;
use serde::Deserialize;
use std::sync::Arc;
use std::sync::Mutex;

#[derive(Debug, Deserialize, Args)]
pub struct RollbackDocumentArgs {
    #[arg(short, long)]
    pub collection: String,
    #[arg(short, long)]
    pub parent_id: String,
    /// Roll back to a specific generation. Omit to roll back to the
    /// immediately-previous generation (active - 1).
    #[arg(short, long)]
    pub generation: Option<i64>,
}

pub async fn rollback_document(
    db: &Arc<Mutex<Db>>,
    args: RollbackDocumentArgs,
) -> anyhow::Result<String> {
    crate::db::run_db(db, move |db_guard| {
        db_guard.require_collection(&args.collection)?;
        let target =
            db_guard.rollback_document(&args.collection, &args.parent_id, args.generation)?;
        Ok(format!(
            "✓ Rolled back '{}' in '{}' to generation {}.",
            args.parent_id, args.collection, target
        ))
    })
    .await
}
