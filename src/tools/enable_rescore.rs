use crate::db::Db;
use clap::Args;
use serde::Deserialize;
use std::sync::Arc;
use tokio::sync::Mutex;

#[derive(Debug, Deserialize, Args)]
pub struct EnableRescoreArgs {
    #[arg(short, long)]
    pub collection: String,
}

pub async fn enable_rescore(
    db: &Arc<Mutex<Db>>,
    args: EnableRescoreArgs,
) -> anyhow::Result<String> {
    let mut db_guard = db.lock().await;
    let was_enabled = db_guard.is_rescore_enabled(&args.collection)?;
    db_guard.enable_rescore(&args.collection)?;
    let verb = if was_enabled {
        "re-backfilled"
    } else {
        "enabled"
    };
    Ok(format!(
        "✓ Rescore {verb} for '{}'. Coarse int8 index built.",
        args.collection
    ))
}
