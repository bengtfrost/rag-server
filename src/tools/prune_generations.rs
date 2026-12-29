use crate::db::Db;
use clap::Args;
use serde::Deserialize;
use std::sync::Arc;
use std::sync::Mutex;

fn default_keep_last() -> i64 {
    2
}

#[derive(Debug, Deserialize, Args)]
pub struct PruneGenerationsArgs {
    #[arg(short, long)]
    pub collection: String,
    /// Number of most-recent generations to keep per parent. The active
    /// generation is always kept even if it's not in the top N.
    #[arg(short, long, default_value = "2")]
    #[serde(default = "default_keep_last")]
    pub keep_last: i64,
}

pub async fn prune_generations(
    db: &Arc<Mutex<Db>>,
    args: PruneGenerationsArgs,
) -> anyhow::Result<String> {
    let collection = args.collection.clone();
    let keep_last = args.keep_last;
    let deleted = crate::db::run_db(db, move |db_guard| {
        db_guard.prune_generations(&collection, keep_last)
    })
    .await?;
    Ok(format!(
        "✓ Pruned {deleted} old generation(s) from '{}' (kept last {} + active per document).",
        args.collection, args.keep_last
    ))
}
