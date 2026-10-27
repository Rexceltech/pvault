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
use pvault_core::biophysics::BiophysicsSummaryDto;
use pvault_core::types::{ClusterId, LengthBucket, Residue, SeqId, TaxId};
use rayon::prelude::*;
use roaring::RoaringBitmap;

use super::ast::{
    BiophysicsEvalMode, FieldPredicate, FilterExpr, FilterPageRequest, FilteredSeqRecordDto,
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

impl<S: VaultStorage> VaultService<S> {
    #[inline]
    pub(super) fn full_universe_bitmap(&self) -> RoaringBitmap {
        let num_seqs = self.reader().metadata().num_seqs();
        let mut all = RoaringBitmap::new();
        all.insert_range(0..num_seqs);
        all
    }

    /// Evaluates a [`FilterExpr`] under the specified [`BiophysicsEvalMode`], returning the matching
    /// `RoaringBitmap` of sequence IDs.
    pub fn evaluate_filter_expr(
        &self,
        expr: &FilterExpr,
        biophysics_mode: BiophysicsEvalMode,
    ) -> anyhow::Result<RoaringBitmap> {
        if !expr_needs_ast_optimizer(expr) {
            return self.eval_expr_with_candidates(expr, None, biophysics_mode);
        }
        let plan = optimize_filter_expr(expr, biophysics_mode);
        if plan.short_circuited_empty {
            return Ok(RoaringBitmap::new());
        }
        self.eval_expr_with_candidates(&plan.expr, None, biophysics_mode)
    }

    pub(crate) fn eval_expr_with_candidates(
        &self,
        expr: &FilterExpr,
        candidates: Option<&RoaringBitmap>,
        biophysics_mode: BiophysicsEvalMode,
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
                let seed = self.eval_expr_with_candidates(inner, None, biophysics_mode)?;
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
                    let seed = self.eval_expr_with_candidates(seed_expr, None, biophysics_mode)?;
                    let mut out = base;
                    self.remove_clusters_containing(&mut out, &seed);
                    return Ok(out);
                }
                let matched_in_base =
                    self.eval_expr_with_candidates(inner, Some(&base), biophysics_mode)?;
                Ok(base - matched_in_base)
            }
            FilterExpr::And(children) => self.eval_fused_and(children, candidates, biophysics_mode),
            FilterExpr::Or(children) => {
                if children.is_empty() {
                    return Ok(RoaringBitmap::new());
                }
                if children.len() == 1 {
                    return self.eval_expr_with_candidates(
                        &children[0],
                        candidates,
                        biophysics_mode,
                    );
                }
                let mut sorted: Vec<&FilterExpr> = children.iter().collect();
                sorted.sort_by_key(|c| c.max_cost_tier());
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
                    let branch =
                        self.eval_expr_with_candidates(child, branch_cands, biophysics_mode)?;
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
            FilterExpr::Pred(pred) => self.eval_field_predicate(pred, candidates, biophysics_mode),
        }
    }

    /// Materializes a slice `[offset .. offset + limit)` of sequence records from `bitmap`
    /// in $O(\text{limit})$ time via `RoaringBitmap::select(rank)`, enriching each record with
    /// 1D biophysical metrics (`pI`, `net_charge`, `gravy`, `cys_count`, `aromatic_pct`, `seq_entropy`).
    pub fn materialize_filter_page(
        &self,
        bitmap: &RoaringBitmap,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<FilteredSeqRecordDto>> {
        if page.limit == 0 || page.offset >= bitmap.len() {
            return Ok(Vec::new());
        }
        let available = bitmap.len().saturating_sub(page.offset);
        let take_count = usize::try_from(available.min(u64::from(page.limit))).unwrap_or(0);
        let start_rank = u32::try_from(page.offset).unwrap_or(u32::MAX);
        let mut selected_raw_ids = Vec::with_capacity(take_count);
        for i in 0..take_count {
            let rank = start_rank.saturating_add(u32::try_from(i).unwrap_or(0));
            let Some(raw_id) = bitmap.select(rank) else {
                break;
            };
            selected_raw_ids.push(raw_id);
        }
        if selected_raw_ids.is_empty() {
            return Ok(Vec::new());
        }
        if selected_raw_ids.len() >= 8 {
            let chunk_len = selected_raw_ids
                .len()
                .div_ceil(rayon::current_num_threads().max(1))
                .max(4);
            return Ok(selected_raw_ids
                .par_chunks(chunk_len)
                .flat_map_iter(|chunk| self.materialize_filter_page_chunk(chunk))
                .collect());
        }
        Ok(self.materialize_filter_page_chunk(&selected_raw_ids))
    }

    fn materialize_filter_page_chunk(&self, raw_ids: &[u32]) -> Vec<FilteredSeqRecordDto> {
        let reader = self.reader();
        let view = reader.index_view();
        let meta = reader.metadata();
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
            let biophysics = if reader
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
            has_more,
            length_bucket_histogram: len_buckets,
            top_tax_ids: top_tax,
            records,
        };

        Ok(MetadataFilterReport { bitmap, summary })
    }
}
