//! Section 5: Context-Free Open Syncmer CSR Index (`SectionKind::SyncmerIndex`).
//!
//! Partitions `0..num_clusters` into `65,536`-cluster (`u16`) logical shards and indexes each
//! centroid's context-free Open Syncmers across `262,144` buckets (`SyncmerBucketId::SPACE`).
//!
//! - **Ingest (`SyncmerIndexSink`):** Accumulates one `65,536`-cluster shard in memory (`< 24 MiB`)
//!   and spills completed shards across `64` bucket-range `BufTempFile` partition spools (`4,096` buckets
//!   per partition). During `finalize_section`, each partition spool is read via a single sequential
//!   `read_to_end`, transposed in memory in one linear CSR pass, and written sequentially to the
//!   section output (`1x` sequential read + `1x` sequential write, zero random seeks, `< 128 MiB` RAM).
//! - **Query Stage 0 (`query_syncmer_shortlist`):** Pre-slices the $M$ query syncmer buckets by
//!   `shard_id` in $O(M \times \text{num\_shards})$ (`< 30 µs`), then accumulates per-cluster hit counts
//!   in parallel across Rayon workers using a thread-local `64 KB` (`[u8; 65_536]`) L1/L2-cache-resident
//!   buffer to select the top `SYNCMER_SHORTLIST_GATE = 8,192` candidate clusters for Stage 1 (`QueryKmerScorer`).

mod builder;
mod format;
mod reader;

pub use builder::SyncmerIndexSink;
pub use format::{
    PackedSyncmerScore, SYNCMER_3DI_SHORTLIST_GATE, SYNCMER_SHORTLIST_GATE, SyncmerHitWeight,
    SyncmerIndexView, decode_syncmer_run_header, encode_syncmer_run_header,
    syncmer_run_header_words,
};
pub use reader::{
    PROSITE_SYNCMER_BAILOUT_MIN_CLUSTERS, PROSITE_SYNCMER_MULTI_ANCHOR_MIN_BUCKET_DIVISOR,
    PROSITE_SYNCMER_POST_INTERSECT_MAX_DIVISOR, PROSITE_SYNCMER_SINGLE_ANCHOR_MAX_DIVISOR,
    PreslicedShardRuns, ScoredSyncmerQuerySpec, ShardRunSlice, State3DiSyncmerQuerySpec,
    SyncmerBatchQuerySpec, SyncmerClusterIndex, SyncmerNeighborFrequencyGuard,
    prosite_disjunctive_anchors_within_selectivity_gate,
    prosite_strict_anchors_within_selectivity_gate, query_prosite_disjunctive_anchor_clusters,
    query_prosite_strict_anchor_clusters, query_syncmer_3di_expanded_shortlist,
    query_syncmer_shortlist, query_syncmer_shortlist_batch, query_syncmer_shortlist_for_spec,
    query_syncmer_shortlist_from_buckets, query_syncmer_shortlist_from_scored_buckets,
    query_syncmer_shortlist_score_ranked_from_buckets, query_syncmer_shortlist_with_bounds,
    query_syncmer_shortlist_with_gate,
};
#[cfg(test)]
use reader::{
    ShardCandidateGate, StampedSyncmerScore, SyncmerShardQueryCtx, SyncmerThreadScratch,
    collect_shard_hits_by_candidates, evaluate_shard_candidate_gate,
};

#[cfg(test)]
mod tests;
