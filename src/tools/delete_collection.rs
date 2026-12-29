use crate::db::Db;
use clap::Args;
use serde::Deserialize;
use std::sync::Arc;
use std::sync::Mutex;

#[derive(Debug, Deserialize, Args)]
pub struct DeleteCollectionArgs {
    #[arg(short, long)]
    pub name: String,
}

pub async fn delete_collection(
    db: &Arc<Mutex<Db>>,
    args: DeleteCollectionArgs,
) -> anyhow::Result<String> {
    crate::db::run_db(db, move |db_guard| {
        db_guard.require_collection(&args.name)?;
        let (doc_count, chunk_count) = db_guard.get_collection_total_stats(&args.name)?;
        db_guard.delete_collection(&args.name)?;

        Ok(format!(
            "✓ Collection '{}' deleted. {} documents and {} chunks removed.",
            args.name, doc_count, chunk_count
        ))
    })
    .await
}
