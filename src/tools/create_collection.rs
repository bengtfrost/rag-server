use crate::db::Db;
use clap::Args;
use serde::Deserialize;
use std::sync::Arc;
use std::sync::Mutex;

#[derive(Debug, Deserialize, Args)]
pub struct CreateCollectionArgs {
    #[arg(short, long)]
    pub name: String,
    /// Opt this collection into int8 rescore from the start (v2.6.0+).
    /// Builds the coarse int8 index immediately. Without this flag the
    /// collection uses brute-force retrieval, unchanged from v2.5.1.
    #[arg(long)]
    #[serde(default)]
    pub rescore: bool,
}

pub async fn create_collection(
    db: &Arc<Mutex<Db>>,
    args: CreateCollectionArgs,
) -> anyhow::Result<String> {
    crate::db::run_db(db, move |db_guard| {
        let existed = db_guard.collection_exists(&args.name)?;
        db_guard.insert_collection(&args.name)?;

        let state = if existed {
            "already existed"
        } else {
            "is now ready"
        };

        if args.rescore {
            db_guard.enable_rescore(&args.name)?;
            Ok(format!(
                "Collection '{}' {state} (rescore enabled).",
                args.name
            ))
        } else {
            Ok(format!("Collection '{}' {state}.", args.name))
        }
    })
    .await
}
