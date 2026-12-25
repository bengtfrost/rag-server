use crate::db::Db;
use clap::Args;
use serde::Deserialize;
use std::sync::Arc;
use std::sync::Mutex;

#[derive(Debug, Deserialize, Args)]
pub struct PruneGenerationsArgs {
    #[arg(short, long)]
    pub collection: String,
    /// Number of most-recent generations to keep per parent. The active
    /// generation is always kept even if it's not in the top N.
    #[arg(short, long, default_value = "2")]
    pub keep_last: i64,
}

pub fn prune_generations(
    db: &Arc<Mutex<Db>>,
    args: PruneGenerationsArgs,
) -> anyhow::Result<String> {
    let mut db_guard = crate::db::lock_db(db)?;
    let deleted = db_guard.prune_generations(&args.collection, args.keep_last)?;
    Ok(format!(
        "✓ Pruned {deleted} old generation(s) from '{}' (kept last {} + active per document).",
        args.collection, args.keep_last
    ))
}
