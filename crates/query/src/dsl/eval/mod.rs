//! 4-Tier Cost-Ordered Filter Evaluator & `RoaringBitmap::select(rank)` Paginator (`pvault_query::dsl::eval`).
//!
//! Enforces:
//! - `INV-TIER-ORDER`: Conjunctions (`AND`) sort and evaluate children in strict ascending cost tier
//!   (`Tier 0 -> Tier 1 -> Tier 2 -> Tier 3B -> Tier 3A`), short-circuiting immediately when the
//!   running candidate `RoaringBitmap` becomes empty.
//! - `INV-BIOPHYS-GUARD`: Tier-3A exact-member evaluation checks `candidate.len() <= MAX_EXACT_BIOPHYSICS_CANDIDATES`
//!   (`262,144`) before touching `DeltaArena`, and groups candidates by cluster so each cluster's
//!   centroid and delta block are read at most once.
//! - `INV-FILTER-PAGINATION`: Materializes `[offset .. offset + limit)` via `RoaringBitmap::select(rank)`.

mod fused;
mod p3d_bridge;
mod predicates;

use bytes::Bytes;
use pvault_core::biophysics::{BiophysicsSummaryDto, member_mw_deca_da};
use pvault_core::types::{
    ClusterId, LengthBucket, RawClusterBiophysZone, RawClusterMeta, RawSeqBiophys, RawSeqEntry,
    Residue, SeqId, TaxId,
};
use rayon::prelude::*;
use roaring::RoaringBitmap;

use super::ast::{
    FieldPredicate, FilterExpr, FilterPageRequest, FilterSortOrder, FilteredSeqRecordDto,
    MAX_SORT_WINDOW,
};
use super::optimizer::optimize_filter_expr;
use crate::backend::VaultStorage;
use crate::reader::CentroidProfile;
use crate::service::{MetadataFilterReport, MetadataFilterSummaryDto, TaxonCountDto, VaultService};

impl FilterExpr {
    /// Returns `true` if this expression contains vault-local ordinal or handle predicates
    /// (`family_id`, `cluster_id`, `seq_id`, `@handle`, or raw `Bitmap`) that cannot be fan-out
    /// broadcast across heterogeneous multi-vault targets.
    #[must_use]
    pub fn has_vault_local_ordinals(&self) -> bool {
        match self {
            Self::All | Self::Empty => false,
            Self::Handle(_) | Self::Bitmap(_) => true,
            Self::Pred(p) => matches!(
                p,
                FieldPredicate::FamilyId(_)
                    | FieldPredicate::ClusterId(_)
                    | FieldPredicate::SeqId(_)
            ),
            Self::ClustersOf(inner) | Self::Not(inner) => inner.has_vault_local_ordinals(),
            Self::And(children) | Self::Or(children) => {
                children.iter().any(Self::has_vault_local_ordinals)
            }
        }
    }

    /// Returns `true` if this expression contains a `FieldPredicate::PrositeMotif` node,
    /// used to order `Biophysics1d` Pod scans ahead of `DeltaArena` motif decompression within `FilterExpr::Or`.
    #[must_use]
    pub fn contains_prosite_motif(&self) -> bool {
        match self {
            Self::All | Self::Empty | Self::Handle(_) | Self::Bitmap(_) => false,
            Self::Pred(p) => matches!(p, FieldPredicate::PrositeMotif { .. }),
            Self::ClustersOf(inner) | Self::Not(inner) => inner.contains_prosite_motif(),
            Self::And(children) | Self::Or(children) => {
                children.iter().any(Self::contains_prosite_motif)
            }
        }
    }
}

fn expr_needs_ast_optimizer(expr: &FilterExpr) -> bool {
    match expr {
        FilterExpr::Pred(_) | FilterExpr::Empty | FilterExpr::All => true,
        FilterExpr::Bitmap(_) | FilterExpr::Handle(_) => false,
        FilterExpr::ClustersOf(inner) | FilterExpr::Not(inner) => expr_needs_ast_optimizer(inner),
        FilterExpr::And(children) | FilterExpr::Or(children) => {
            children.iter().any(expr_needs_ast_optimizer)
        }
    }
}

#[inline]
const fn i8_biased_u32(v: i8) -> u32 {
    (v.cast_unsigned() ^ 0x80) as u32
}

#[inline]
fn pod_sort_key_for_seq(
    sort: FilterSortOrder,
    raw_id: u32,
    entry: RawSeqEntry,
    biophys: Option<&RawSeqBiophys>,
    cluster: Option<&RawClusterMeta>,
    zone: Option<&RawClusterBiophysZone>,
) -> u64 {
    let primary: u32 = match sort {
        FilterSortOrder::SeqIdAsc => raw_id,
        FilterSortOrder::SeqIdDesc => !raw_id,
        FilterSortOrder::SeqLenAsc => u32::from(entry.seq_len),
        FilterSortOrder::SeqLenDesc => u32::from(!entry.seq_len),
        FilterSortOrder::PctIdDesc => u32::from(!entry.pct_id_to_centroid),
        FilterSortOrder::PctIdAsc => u32::from(entry.pct_id_to_centroid),
        FilterSortOrder::CovDesc => u32::from(!entry.cov_to_centroid),
        FilterSortOrder::ClusterSizeDesc => !cluster.map_or(1, |c| c.member_count),
        FilterSortOrder::ClusterSizeAsc => cluster.map_or(1, |c| c.member_count),
        FilterSortOrder::GravyAsc => biophys.map_or(u32::MAX, |b| i8_biased_u32(b.gravy_q)),
        FilterSortOrder::GravyDesc => biophys.map_or(u32::MAX, |b| !i8_biased_u32(b.gravy_q)),
        FilterSortOrder::PiAsc => biophys.map_or(u32::MAX, |b| u32::from(b.pi_q)),
        FilterSortOrder::PiDesc => biophys.map_or(u32::MAX, |b| u32::from(!b.pi_q)),
        FilterSortOrder::ChargeAsc => biophys.map_or(u32::MAX, |b| i8_biased_u32(b.charge_q)),
        FilterSortOrder::ChargeDesc => biophys.map_or(u32::MAX, |b| !i8_biased_u32(b.charge_q)),
        FilterSortOrder::AliphaticIndexDesc => biophys.map_or(u32::MAX, |b| u32::from(!b.ai_q)),
        FilterSortOrder::AliphaticIndexAsc => biophys.map_or(u32::MAX, |b| u32::from(b.ai_q)),
        FilterSortOrder::SeqEntropyDesc => biophys.map_or(u32::MAX, |b| u32::from(!b.entropy_q)),
        FilterSortOrder::SeqEntropyAsc => biophys.map_or(u32::MAX, |b| u32::from(b.entropy_q)),
        FilterSortOrder::CysCountAsc => biophys.map_or(u32::MAX, |b| u32::from(b.cys)),
        FilterSortOrder::CysCountDesc => biophys.map_or(u32::MAX, |b| u32::from(!b.cys)),
        FilterSortOrder::MwAsc => {
            let mean_res_q = zone.map_or(110, |z| z.mean_res_mass_q);
            u32::from(member_mw_deca_da(entry.seq_len, mean_res_q))
        }
        FilterSortOrder::MwDesc => {
            let mean_res_q = zone.map_or(110, |z| z.mean_res_mass_q);
            u32::from(!member_mw_deca_da(entry.seq_len, mean_res_q))
        }
        FilterSortOrder::A280Desc => biophys.map_or(u32::MAX, |b| u32::from(!b.a280_q)),
    };
    (u64::from(primary) << 32) | u64::from(raw_id)
}

#[inline]
fn resolve_cluster_idx_monotonic(
    clusters: &[RawClusterMeta],
    cursor: &mut usize,
    raw_id: u32,
) -> usize {
    if clusters.is_empty() {
        return 0;
    }
    let idx = (*cursor).min(clusters.len() - 1);
    let c = &clusters[idx];
    if raw_id >= c.first_seq_id && raw_id < c.first_seq_id.saturating_add(c.member_count) {
        return idx;
    }
    if idx + 1 < clusters.len() {
        let next = &clusters[idx + 1];
        if raw_id >= next.first_seq_id
            && raw_id < next.first_seq_id.saturating_add(next.member_count)
        {
            *cursor = idx + 1;
            return idx + 1;
        }
    }
    let found = clusters
        .partition_point(|cl| cl.first_seq_id <= raw_id)
        .saturating_sub(1);
    *cursor = found;
    found
}

fn select_top_k_u64<I: IntoIterator<Item = u64>>(iter: I, k: usize) -> Vec<u64> {
    if k == 0 {
        return Vec::new();
    }
    let cap = k.saturating_mul(2).max(256);
    let mut buf = Vec::with_capacity(cap);
    let mut threshold = u64::MAX;
    for key in iter {
        if key >= threshold {
            continue;
        }
        buf.push(key);
        if buf.len() == cap {
            buf.select_nth_unstable(k - 1);
            threshold = buf[k - 1];
            buf.truncate(k);
        }
    }
    if buf.len() > k {
        buf.select_nth_unstable(k - 1);
        buf.truncate(k);
    }
    buf.sort_unstable();
    buf
}

impl<S: VaultStorage> VaultService<S> {
    #[inline]
    pub(super) fn full_universe_bitmap(&self) -> RoaringBitmap {
        let num_seqs = self.reader().metadata().num_seqs();
        let mut all = RoaringBitmap::new();
        all.insert_range(0..num_seqs);
        all
    }

    /// Evaluates a [`FilterExpr`] with exact member semantics, returning the matching
    /// `RoaringBitmap` of sequence IDs.
    pub fn evaluate_filter_expr(&self, expr: &FilterExpr) -> anyhow::Result<RoaringBitmap> {
        if !expr_needs_ast_optimizer(expr) {
            return self.eval_expr_with_candidates(expr, None);
        }
        let plan = optimize_filter_expr(expr);
        if plan.short_circuited_empty {
            return Ok(RoaringBitmap::new());
        }
        self.eval_expr_with_candidates(&plan.expr, None)
    }

    pub(crate) fn eval_expr_with_candidates(
        &self,
        expr: &FilterExpr,
        candidates: Option<&RoaringBitmap>,
    ) -> anyhow::Result<RoaringBitmap> {
        if let Some(c) = candidates
            && c.is_empty()
        {
            return Ok(RoaringBitmap::new());
        }

        let num_seqs = self.reader().metadata().num_seqs();
        match expr {
            FilterExpr::All => Ok(candidates
                .cloned()
                .unwrap_or_else(|| self.full_universe_bitmap())),
            FilterExpr::Empty => Ok(RoaringBitmap::new()),
            FilterExpr::Handle(h) => anyhow::bail!(
                "Unresolved MCP handle '@{h}': handle references require a stateful MCP session"
            ),
            FilterExpr::Bitmap(bm) => {
                let mut out = match candidates {
                    Some(c) => c & bm,
                    None => bm.clone(),
                };
                Self::clamp_bitmap_to_vault(&mut out, num_seqs);
                Ok(out)
            }
            FilterExpr::ClustersOf(inner) => {
                // `clusters_of(inner)` evaluates `inner` across the full vault so any matching member
                // expands its parent cluster, then intersects with `candidates` if present.
                let seed = self.eval_expr_with_candidates(inner, None)?;
                let expanded = self.expand_bitmap_to_clusters(&seed);
                Ok(match candidates {
                    Some(c) => c & &expanded,
                    None => expanded,
                })
            }
            FilterExpr::Not(inner) => {
                if let FilterExpr::Bitmap(ex_bm) = inner.as_ref() {
                    let mut out = match candidates {
                        Some(c) => c - ex_bm,
                        None => self.full_universe_bitmap() - ex_bm,
                    };
                    Self::clamp_bitmap_to_vault(&mut out, num_seqs);
                    return Ok(out);
                }
                let base = candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap());
                if let FilterExpr::ClustersOf(seed_expr) = inner.as_ref() {
                    let seed = self.eval_expr_with_candidates(seed_expr, None)?;
                    let mut out = base;
                    self.remove_clusters_containing(&mut out, &seed);
                    return Ok(out);
                }
                let matched_in_base = self.eval_expr_with_candidates(inner, Some(&base))?;
                Ok(base - matched_in_base)
            }
            FilterExpr::And(children) => self.eval_fused_and(children, candidates),
            FilterExpr::Or(children) => {
                if children.is_empty() {
                    return Ok(RoaringBitmap::new());
                }
                if children.len() == 1 {
                    return self.eval_expr_with_candidates(&children[0], candidates);
                }
                let mut sorted: Vec<&FilterExpr> = children.iter().collect();
                sorted.sort_by_key(|c| (c.max_cost_tier(), c.contains_prosite_motif()));
                let mut union_bm = RoaringBitmap::new();
                let mut remaining: Option<RoaringBitmap> = None;

                for (idx, child) in sorted.iter().enumerate() {
                    let tier = child.max_cost_tier();
                    if tier > super::ast::EvalCostTier::Tier0IndexBitmap
                        && remaining.is_none()
                        && !union_bm.is_empty()
                    {
                        let base = candidates
                            .cloned()
                            .unwrap_or_else(|| self.full_universe_bitmap());
                        remaining = Some(base - &union_bm);
                    }
                    let branch_cands = remaining.as_ref().or(candidates);
                    if branch_cands.is_some_and(RoaringBitmap::is_empty) {
                        break;
                    }
                    let branch = self.eval_expr_with_candidates(child, branch_cands)?;
                    if !branch.is_empty() {
                        union_bm |= &branch;
                        if idx + 1 < sorted.len()
                            && let Some(rem) = &mut remaining
                        {
                            *rem -= &branch;
                        }
                    }
                }
                Self::clamp_bitmap_to_vault(&mut union_bm, num_seqs);
                Ok(union_bm)
            }
            FilterExpr::Pred(pred) => self.eval_field_predicate(pred, candidates),
        }
    }

    /// Selects a sorted slice `[offset .. offset + limit)` of raw `u32` sequence IDs from `bitmap`.
    ///
    /// - For [`FilterSortOrder::SeqIdAsc`] and [`FilterSortOrder::SeqIdDesc`], uses $O(\text{limit})$
    ///   `RoaringBitmap::select(rank)`.
    /// - For Pod metadata/biophysical sort orders, enforces `offset + limit <= MAX_SORT_WINDOW` (`50,000`)
    ///   and performs a zero-decompression bounded Top-$K$ selection (`K = offset + limit`) over
    ///   `SeqDir`, `SeqBiophysDir`, `ClusterDir`, and `ClusterBiophysZoneDir`.
    pub fn select_sorted_page_raw_ids(
        &self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<u32>> {
        let total = bitmap.len();
        if page.limit == 0 || page.offset >= total {
            return Ok(Vec::new());
        }
        let available = total.saturating_sub(page.offset);
        let take_count = usize::try_from(available.min(u64::from(page.limit))).unwrap_or(0);
        if take_count == 0 {
            return Ok(Vec::new());
        }

        match page.sort {
            FilterSortOrder::SeqIdAsc => {
                let start_rank = u32::try_from(page.offset).unwrap_or(u32::MAX);
                let mut selected = Vec::with_capacity(take_count);
                for i in 0..take_count {
                    let rank = start_rank.saturating_add(u32::try_from(i).unwrap_or(0));
                    let Some(raw_id) = bitmap.select(rank) else {
                        break;
                    };
                    selected.push(raw_id);
                }
                Ok(selected)
            }
            FilterSortOrder::SeqIdDesc => {
                let start_offset = page.offset;
                let mut selected = Vec::with_capacity(take_count);
                for i in 0..take_count {
                    let rev_idx = total
                        .saturating_sub(1)
                        .saturating_sub(start_offset.saturating_add(i as u64));
                    let Ok(rank) = u32::try_from(rev_idx) else {
                        break;
                    };
                    let Some(raw_id) = bitmap.select(rank) else {
                        break;
                    };
                    selected.push(raw_id);
                }
                Ok(selected)
            }
            sort => {
                let window = page.offset.saturating_add(u64::from(page.limit));
                if window > MAX_SORT_WINDOW {
                    anyhow::bail!(
                        "Sorted pagination window (offset {} + limit {} = {}) exceeds MAX_SORT_WINDOW ({}) for sort='{}'; refine your WHERE filter or use seq_id_asc / seq_id_desc for deep pagination",
                        page.offset,
                        page.limit,
                        window,
                        MAX_SORT_WINDOW,
                        sort.as_str()
                    );
                }
                let k = usize::try_from(window.min(total)).unwrap_or(take_count);
                let offset_usize = usize::try_from(page.offset).unwrap_or(0);
                let reader = self.reader();
                let view = reader.index_view();
                let seq_entries = view.seq_entries();
                let seq_biophys = view.seq_biophys();
                let clusters = view.clusters();
                let zones = view.cluster_biophys_zones();

                let mut cluster_cursor = 0usize;
                let key_iter = bitmap.iter().filter_map(|raw_id| {
                    let idx = raw_id as usize;
                    let entry = *seq_entries.get(idx)?;
                    let biophys = seq_biophys.get(idx);
                    let cluster_idx =
                        resolve_cluster_idx_monotonic(clusters, &mut cluster_cursor, raw_id);
                    let cluster = clusters.get(cluster_idx);
                    let zone = zones.get(cluster_idx);
                    Some(pod_sort_key_for_seq(
                        sort, raw_id, entry, biophys, cluster, zone,
                    ))
                });

                let top_k = select_top_k_u64(key_iter, k);
                Ok(top_k
                    .into_iter()
                    .skip(offset_usize)
                    .take(take_count)
                    .map(|key| u32::try_from(key & 0xFFFF_FFFF).unwrap_or(0))
                    .collect())
            }
        }
    }

    /// Materializes a slice `[offset .. offset + limit)` of sequence records from `bitmap`
    /// ordered according to `page.sort`, enriching each record with 1D biophysical metrics.
    pub fn materialize_filter_page(
        &self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<FilteredSeqRecordDto>> {
        let selected_raw_ids = self.select_sorted_page_raw_ids(bitmap, page)?;
        if selected_raw_ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut records = if selected_raw_ids.len() >= 8 {
            let chunk_len = selected_raw_ids
                .len()
                .div_ceil(rayon::current_num_threads().max(1))
                .max(4);
            selected_raw_ids
                .par_chunks(chunk_len)
                .flat_map_iter(|chunk| self.materialize_filter_page_chunk(chunk))
                .collect()
        } else {
            self.materialize_filter_page_chunk(&selected_raw_ids)
        };
        if page.sort.requires_materialized_refinement() && records.len() > 1 {
            records.sort_by(|a, b| page.sort.compare_records(a, b));
        }
        Ok(records)
    }

    fn materialize_filter_page_chunk(&self, raw_ids: &[u32]) -> Vec<FilteredSeqRecordDto> {
        let reader = self.reader();
        let view = reader.index_view();
        let meta = reader.metadata();
        let p3d_bridge = self.structure_vault().and_then(|p3d| {
            if p3d.has_packed_residues() {
                Some((p3d.as_ref(), self.p3d_join_bitmaps()?))
            } else {
                None
            }
        });
        let is_monotonic = raw_ids.windows(2).all(|w| w[0] <= w[1]);
        let mut cursor_join_idx = 0usize;
        let mut records = Vec::with_capacity(raw_ids.len());
        let mut seq_cluster_cache: Option<(ClusterId, CentroidProfile, Bytes)> = None;
        let mut seq_scratch: Vec<Residue> = Vec::with_capacity(512);

        for &raw_id in raw_ids {
            let Some(seq_id) = SeqId::new(raw_id) else {
                continue;
            };
            let Some(entry) = view.seq_entry(seq_id) else {
                continue;
            };
            let Some(cluster_id) = view.cluster_id_for_seq(seq_id) else {
                continue;
            };
            let (accession, description) = meta
                .get_header(seq_id)
                .unwrap_or_else(|_| (format!("seq_{raw_id}"), String::new()));
            let tax_id = meta.seq_tax_id(seq_id).map(TaxId::get);
            let (family_id, family_name) = match reader.family_for_cluster(cluster_id) {
                Some((fid, fname)) => (Some(fid.get()), Some(fname.into_owned())),
                None => (None, None),
            };
            let unpacked_via_p3d = p3d_bridge.is_some_and(|(p3d, join_idx)| {
                if !join_idx.acc_matches.contains(raw_id) {
                    return false;
                }
                let mut local_cursor = if is_monotonic { cursor_join_idx } else { 0 };
                let res = join_idx
                    .lookup_anchored_seq_entry_from(seq_id, &mut local_cursor)
                    .and_then(|je| {
                        p3d.resolve_residue_slice(je.chain_id, je.chain_start_0based, je.slice_len)
                    })
                    .is_some_and(|slice| slice.unpack_into(&mut seq_scratch));
                cursor_join_idx = local_cursor;
                res
            });
            let biophysics = if unpacked_via_p3d
                || reader
                    .decode_sequence_with_cluster_cache(
                        seq_id,
                        &mut seq_cluster_cache,
                        &mut seq_scratch,
                    )
                    .is_ok()
            {
                BiophysicsSummaryDto::from_residues(&seq_scratch)
            } else {
                BiophysicsSummaryDto::default()
            };
            let has_3d = self.has_3d_for_seq(seq_id);

            records.push(FilteredSeqRecordDto {
                seq_id: raw_id,
                cluster_id: cluster_id.get(),
                is_centroid: entry.local_delta_len == 0,
                accession,
                description,
                tax_id,
                family_id,
                family_name,
                seq_len: entry.seq_len,
                pct_id_to_centroid: entry.pct_id_to_centroid,
                cov_to_centroid: entry.cov_to_centroid,
                has_3d,
                biophysics,
            });
        }
        records
    }

    /// Computes a [`MetadataFilterReport`] (including `matched_seq_count`, `matched_cluster_count`,
    /// `length_bucket_histogram`, `top_tax_ids`, and paginated `records`) from a pre-evaluated `RoaringBitmap`.
    pub fn build_filter_report_from_bitmap(
        &self,
        bitmap: RoaringBitmap,
        page: FilterPageRequest,
    ) -> anyhow::Result<MetadataFilterReport> {
        let reader = self.reader();
        let meta_index = reader.metadata();
        let matched_seq_count = bitmap.len();

        let (matched_cluster_count, len_buckets, top_tax_pairs, records) =
            if matched_seq_count >= 16_384 {
                let ((cluster_cnt, records_res), (buckets, tax_pairs)) = rayon::join(
                    || {
                        rayon::join(
                            || reader.count_clusters_for_bitmap(&bitmap),
                            || self.materialize_filter_page(&bitmap, page),
                        )
                    },
                    || {
                        rayon::join(
                            || {
                                let mut counts = [0u32; LengthBucket::COUNT];
                                counts.par_iter_mut().enumerate().for_each(|(b_idx, slot)| {
                                    let bucket_bm = meta_index
                                        .bitmap_for_length_bucket(LengthBucket::ALL[b_idx]);
                                    *slot = u32::try_from(bitmap.intersection_len(bucket_bm))
                                        .unwrap_or(u32::MAX);
                                });
                                counts
                            },
                            || meta_index.list_tax_counts_for_bitmap(&bitmap, 5),
                        )
                    },
                );
                (cluster_cnt, buckets, tax_pairs, records_res?)
            } else {
                let cluster_cnt = reader.count_clusters_for_bitmap(&bitmap);
                let mut buckets = [0u32; LengthBucket::COUNT];
                for (b_idx, bucket) in LengthBucket::ALL.iter().enumerate() {
                    let bucket_bm = meta_index.bitmap_for_length_bucket(*bucket);
                    buckets[b_idx] =
                        u32::try_from(bitmap.intersection_len(bucket_bm)).unwrap_or(u32::MAX);
                }
                let tax_pairs = meta_index.list_tax_counts_for_bitmap(&bitmap, 5);
                let records = self.materialize_filter_page(&bitmap, page)?;
                (cluster_cnt, buckets, tax_pairs, records)
            };

        let mut top_tax = Vec::with_capacity(top_tax_pairs.len());
        for (tid, taxon_label, count) in top_tax_pairs {
            top_tax.push(TaxonCountDto {
                tax_id: tid.get(),
                taxon_label,
                count: u64::from(count),
            });
        }

        let next_end = page.offset.saturating_add(u64::from(page.limit));
        let has_more = page.limit > 0 && next_end < matched_seq_count;

        let summary = MetadataFilterSummaryDto {
            matched_seq_count,
            matched_cluster_count,
            offset: page.offset,
            limit: page.limit,
            sort: page.sort,
            has_more,
            length_bucket_histogram: len_buckets,
            top_tax_ids: top_tax,
            records,
        };

        Ok(MetadataFilterReport { bitmap, summary })
    }
}
