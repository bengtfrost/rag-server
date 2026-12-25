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

pub fn delete_collection(
    db: &Arc<Mutex<Db>>,
    args: DeleteCollectionArgs,
) -> anyhow::Result<String> {
    let db_guard = crate::db::lock_db(db)?;

    if !db_guard.collection_exists(&args.name)? {
        return Err(anyhow::anyhow!(
            "Error: Collection '{}' does not exist.",
            args.name
        ));
    }

    let (doc_count, chunk_count) = db_guard.get_collection_total_stats(&args.name)?;
    db_guard.delete_collection(&args.name)?;

    Ok(format!(
        "✓ Collection '{}' deleted. {} documents and {} chunks removed.",
        args.name, doc_count, chunk_count
    ))
}
