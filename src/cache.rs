//! In-memory query result cache.
//!
//! The process-wide instance is [`QUERY_CACHE`]; call sites should not
//! construct their own `QueryCache` unless they specifically want an
//! isolated cache (tests, benches).
//!
//! Concurrency notes:
//!  - `DashMap` shards internally; `get`/`insert` are lock-free for the
//!    read path and short-critical-section for the write path.
//!  - Expiry and LRU eviction both use `remove_if` so a concurrent
//!    re-insert of the same key cannot be silently dropped.
//!
//! v3.0: the key is a structured [`CacheKey`] rather than a
//! colon-delimited string. The old `format!("{coll}:{q}:...")` scheme
//! could collide when `collection` or `query` contained `:` (e.g.
//! collection `"a:b"` + query `"c"` vs. collection `"a"` + query
//! `"b:c"` produced identical keys). `rescore_oversample` is also
//! included — it affects retrieval, and was previously missing from the
//! key (safe while config was parsed once, but a latent trap).

use dashmap::DashMap;
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

const MAX_CACHE_SIZE: usize = 1000;
const DEFAULT_TTL_SECS: u64 = 300;

pub static QUERY_CACHE: LazyLock<QueryCache> = LazyLock::new(QueryCache::default);

/// Structured cache key. `f64` weights are stored as `to_bits()` so
/// `Hash + Eq` work; identical f64s have identical bit patterns, and the
/// weights are never NaN.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct CacheKey {
    pub collection: String,
    pub query: String,
    pub hybrid: bool,
    pub vector_weight_bits: u64,
    pub bm25_weight_bits: u64,
    pub rerank_candidates: usize,
    pub rescore_oversample: usize,
    pub embed_model: String,
}

impl CacheKey {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        collection: &str,
        query: &str,
        hybrid: bool,
        vector_weight: f64,
        bm25_weight: f64,
        rerank_candidates: usize,
        rescore_oversample: usize,
        embed_model: &str,
    ) -> Self {
        Self {
            collection: collection.to_string(),
            query: query.to_string(),
            hybrid,
            vector_weight_bits: vector_weight.to_bits(),
            bm25_weight_bits: bm25_weight.to_bits(),
            rerank_candidates,
            rescore_oversample,
            embed_model: embed_model.to_string(),
        }
    }
}

/// Value stored in the cache. `chunk_ids` are the pre-rerank candidate
/// IDs (the reranker still runs on every query — only the embedding +
/// DB search are skipped on a hit). `optimized_query` is the query the
/// expander produced when the entry was created; it is reused for
/// reranking on a hit so the reranker sees the same query text as it
/// did on the miss (no semantic drift between hit and miss).
pub struct CachedQueryResult {
    pub chunk_ids: Vec<String>,
    pub optimized_query: String,
}

pub struct QueryCache {
    inner: DashMap<CacheKey, CachedEntry>,
    ttl: Duration,
    start: Instant,
    max_size: usize,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
}

struct CachedEntry {
    results: Arc<CachedQueryResult>,
    created_at: Instant,
    last_accessed_ms: AtomicU64,
}

impl CachedEntry {
    fn new(results: CachedQueryResult, now_ms: u64) -> Self {
        Self {
            results: Arc::new(results),
            created_at: Instant::now(),
            last_accessed_ms: AtomicU64::new(now_ms),
        }
    }

    #[inline]
    fn is_expired(&self, ttl: Duration) -> bool {
        self.created_at.elapsed() > ttl
    }
}

impl Default for QueryCache {
    fn default() -> Self {
        Self::new(DEFAULT_TTL_SECS)
    }
}

impl QueryCache {
    pub fn new(ttl_secs: u64) -> Self {
        Self::with_capacity(ttl_secs, MAX_CACHE_SIZE)
    }

    pub fn with_capacity(ttl_secs: u64, max_size: usize) -> Self {
        Self {
            inner: DashMap::with_capacity(max_size.min(64)),
            ttl: Duration::from_secs(ttl_secs),
            start: Instant::now(),
            max_size,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        }
    }

    #[inline]
    fn now_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }

    /// Look up `key`. Returns `None` on miss or expired entry.
    #[inline]
    pub fn get(&self, key: &CacheKey) -> Option<Arc<CachedQueryResult>> {
        let Some(entry) = self.inner.get(key) else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };

        if entry.is_expired(self.ttl) {
            drop(entry);
            self.inner.remove_if(key, |_, e| e.is_expired(self.ttl));
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }

        entry
            .last_accessed_ms
            .store(self.now_ms(), Ordering::Relaxed);
        let out = entry.results.clone();
        drop(entry);
        self.hits.fetch_add(1, Ordering::Relaxed);
        Some(out)
    }

    #[inline]
    pub fn insert(&self, key: CacheKey, results: CachedQueryResult) {
        if self.max_size == 0 {
            return;
        }
        let now = self.now_ms();
        self.inner.insert(key, CachedEntry::new(results, now));
        // Loop: concurrent inserts can briefly exceed max_size by more
        // than one, so a single eviction may not be enough to bring us
        // back under the cap.
        while self.inner.len() > self.max_size {
            if !self.evict_one() {
                break;
            }
        }
    }

    /// Drop expired entries in bulk; if none were expired, evict the
    /// single least-recently-used entry. Returns `true` if anything was
    /// removed (so the caller's `while len > max` loop terminates).
    #[cold]
    fn evict_one(&self) -> bool {
        let before = self.inner.len();
        self.inner.retain(|_, e| !e.is_expired(self.ttl));
        if self.inner.len() < before {
            return true;
        }

        let mut oldest: Option<(CacheKey, u64)> = None;
        for entry in &self.inner {
            let ts = entry.last_accessed_ms.load(Ordering::Relaxed);
            if oldest.as_ref().is_none_or(|(_, t)| ts < *t) {
                oldest = Some((entry.key().clone(), ts));
            }
        }

        let Some((key, ts)) = oldest else {
            return false;
        };
        let removed = self.inner.remove_if(&key, |_, e| {
            e.last_accessed_ms.load(Ordering::Relaxed) == ts
        });
        if removed.is_some() {
            self.evictions.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            false
        }
    }

    pub fn clear(&self) {
        self.inner.clear();
    }

    /// Remove cached entries only for `collection`, leaving other
    /// collections' cached entries intact. Used by db.rs mutation
    /// methods instead of `clear()` so a write to collection B does
    /// not wipe cached queries for an unaffected collection A.
    ///
    /// `clear()` remains reserved for the explicit `clear_cache` MCP
    /// tool, which is the one intentional global wipe.
    pub fn invalidate_collection(&self, collection: &str) {
        self.inner
            .retain(|key, _| key.collection.as_str() != collection);
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Returns `(hits, misses, evictions)`.
    pub fn stats(&self) -> (u64, u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
            self.evictions.load(Ordering::Relaxed),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    fn key(q: &str) -> CacheKey {
        CacheKey::new("c", q, false, 0.7, 0.3, 15, 8, "test")
    }

    fn result(text: &str) -> CachedQueryResult {
        CachedQueryResult {
            chunk_ids: vec![text.to_string()],
            optimized_query: text.to_string(),
        }
    }

    #[test]
    fn insert_then_get() {
        let cache = QueryCache::new(60);
        cache.insert(key("q1"), result("r1"));
        let got = cache.get(&key("q1")).expect("should be a hit");
        assert_eq!(got.chunk_ids, vec!["r1".to_string()]);
        assert_eq!(got.optimized_query, "r1");
    }

    #[test]
    fn miss_on_unknown_key() {
        let cache = QueryCache::new(60);
        assert!(cache.get(&key("never")).is_none());
        assert_eq!(cache.stats(), (0, 1, 0));
    }

    #[test]
    fn distinct_queries_do_not_collide() {
        // Regression for the old `format!("{coll}:{q}:...")` key:
        // collection "a:b" + query "c" vs. collection "a" + query "b:c"
        // used to produce identical keys. They must not collide now.
        let cache = QueryCache::new(60);
        let k1 = CacheKey::new("a:b", "c", false, 0.7, 0.3, 15, 8, "m");
        let k2 = CacheKey::new("a", "b:c", false, 0.7, 0.3, 15, 8, "m");
        cache.insert(k1, result("r1"));
        cache.insert(k2, result("r2"));
        assert_eq!(
            cache
                .get(&CacheKey::new("a:b", "c", false, 0.7, 0.3, 15, 8, "m"))
                .unwrap()
                .chunk_ids,
            vec!["r1"]
        );
        assert_eq!(
            cache
                .get(&CacheKey::new("a", "b:c", false, 0.7, 0.3, 15, 8, "m"))
                .unwrap()
                .chunk_ids,
            vec!["r2"]
        );
    }

    #[test]
    fn rescore_oversample_isolates_entries() {
        let cache = QueryCache::new(60);
        cache.insert(
            CacheKey::new("c", "q", false, 0.7, 0.3, 15, 8, "m"),
            result("r8"),
        );
        cache.insert(
            CacheKey::new("c", "q", false, 0.7, 0.3, 15, 4, "m"),
            result("r4"),
        );
        assert_eq!(
            cache
                .get(&CacheKey::new("c", "q", false, 0.7, 0.3, 15, 8, "m"))
                .unwrap()
                .chunk_ids,
            vec!["r8"]
        );
        assert_eq!(
            cache
                .get(&CacheKey::new("c", "q", false, 0.7, 0.3, 15, 4, "m"))
                .unwrap()
                .chunk_ids,
            vec!["r4"]
        );
    }

    #[test]
    fn embed_model_isolates_entries() {
        let cache = QueryCache::new(60);
        cache.insert(
            CacheKey::new("c", "q", false, 0.7, 0.3, 15, 8, "bge"),
            result("bge"),
        );
        cache.insert(
            CacheKey::new("c", "q", false, 0.7, 0.3, 15, 8, "e5"),
            result("e5"),
        );
        assert_eq!(
            cache
                .get(&CacheKey::new("c", "q", false, 0.7, 0.3, 15, 8, "bge"))
                .unwrap()
                .chunk_ids,
            vec!["bge"]
        );
        assert_eq!(
            cache
                .get(&CacheKey::new("c", "q", false, 0.7, 0.3, 15, 8, "e5"))
                .unwrap()
                .chunk_ids,
            vec!["e5"]
        );
    }

    #[test]
    fn ttl_expiry() {
        let cache = QueryCache::new(0);
        cache.insert(key("q"), result("r"));
        assert!(cache.get(&key("q")).is_none(), "0s TTL expires immediately");
    }

    #[test]
    fn clear_removes_everything() {
        let cache = QueryCache::new(60);
        cache.insert(key("a"), result("1"));
        cache.insert(key("b"), result("2"));
        assert_eq!(cache.len(), 2);
        cache.clear();
        assert!(cache.is_empty());
        cache.insert(key("c"), result("3"));
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn invalidate_collection_preserves_other_collections() {
        let cache = QueryCache::new(60);
        let a1 = CacheKey::new("coll_a", "q1", false, 0.7, 0.3, 15, 8, "m");
        let a2 = CacheKey::new("coll_a", "q2", false, 0.7, 0.3, 15, 8, "m");
        let b1 = CacheKey::new("coll_b", "q1", false, 0.7, 0.3, 15, 8, "m");
        cache.insert(a1.clone(), result("a1"));
        cache.insert(a2.clone(), result("a2"));
        cache.insert(b1.clone(), result("b1"));

        cache.invalidate_collection("coll_a");

        // coll_a entries are gone...
        assert!(cache.get(&a1).is_none());
        assert!(cache.get(&a2).is_none());
        // ...but coll_b survives
        let got = cache
            .get(&b1)
            .expect("coll_b entry must survive invalidation");
        assert_eq!(got.chunk_ids, vec!["b1".to_string()]);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn eviction_keeps_size_bounded() {
        let cache = QueryCache::with_capacity(60, 3);
        for i in 0..10 {
            cache.insert(key(&format!("q{i}")), result(&format!("r{i}")));
        }
        assert!(cache.len() <= 3, "len={} should be <= 3", cache.len());
    }

    #[test]
    fn stats_accumulate() {
        let cache = QueryCache::new(60);
        cache.insert(key("q"), result("r"));
        let _ = cache.get(&key("q"));
        let _ = cache.get(&key("missing"));
        let (hits, misses, _) = cache.stats();
        assert_eq!(hits, 1);
        assert_eq!(misses, 1);
    }

    #[test]
    fn concurrent_access_does_not_corrupt() {
        let cache = Arc::new(QueryCache::new(60));
        let handles: Vec<_> = (0..10)
            .map(|i| {
                let cache = Arc::clone(&cache);
                thread::spawn(move || {
                    for j in 0..20 {
                        let k = key(&format!("q{i}-{j}"));
                        cache.insert(k.clone(), result(&format!("r{i}-{j}")));
                        let _ = cache.get(&k);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        // 200 unique keys inserted, capacity 1000.
        assert!(cache.len() <= 200);
    }
}
