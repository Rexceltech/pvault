//! Unified Canonical Query Service (`pvault_query::service`).
//!
//! Consolidates read/query orchestration across REST (`/api/v1/*`, `/ticket/*`), MCP, and CLI
//! behind strongly-typed, niche-optimized domain structs and closed sum types.

pub mod colabfold;
pub mod discovery;
pub mod dto;
pub mod p3d_join_cache;
pub mod structure3d;

pub use crate::dsl::{
    ClusterCountSource, CompOp, DEFAULT_FILTER_PAGE_LIMIT, EvalCostTier, FieldPredicate,
    FilterClusterSortOrder, FilterExpr, FilterPageRequest, FilterSortOrder,
    FilteredClusterRecordDto, FilteredSeqRecordDto, MAX_EXACT_BIOPHYSICS_CANDIDATES,
    MAX_EXACT_MOTIF_CANDIDATES, MAX_EXACT_MOTIF_DELTA_CANDIDATES, MAX_EXPORT_ROWS, MAX_EXPR_DEPTH,
    MAX_EXPR_NODES, MAX_FILTER_PAGE_LIMIT, MAX_SORT_WINDOW, MAX_WHERE_LEN, NumericPredicate,
    PredicatePolarity, StringMatchPredicate, Structure3dMetric,
};
pub use crate::p3d::{P3dStructuralQueryInput, P3dStructuralSearchHitDto};
pub use crate::reader::PrositeScanMode;
pub use colabfold::{ColabFoldArchiveBundle, ColabFoldSynthesisOptions};
pub use discovery::{
    FederatedClusterFilterPageRequest, federated_export_filtered_fasta,
    federated_filter_clusters_with_summary, federated_filter_metadata_with_summary,
    federated_lookup, federated_materialize_filtered_seq_page,
    federated_resolve_domain_architecture, federated_search_3di_by_query_str,
    federated_search_homologs, federated_search_prosite,
};
pub use dto::{
    ClusterInspectionDto, ConformationComparisonDto, ConformationFilter, ConservedColumnDto,
    DEFAULT_HINGE_AMPLITUDE_RAD, FederatedDedupMode, Geometry3dQuery, Geometry3dReportDto,
    HomologClusterHitDto, HomologSearchDto, HomologSortOrder, InspectSelector, LengthWindow,
    MAX_CONTACT_PAIRS, Measure3dTarget, MetadataFilterReport, MetadataFilterSpec,
    MetadataFilterSummaryDto, MotifSpanDto, PrositeSampleHitDto, PrositeSearchDto,
    ResidueContactMeasurementDto, ResidueContactQuery, SearchResultWithBitmap,
    SequenceLookupRecordDto, StoredEnsemble3D, TaxonCountDto, VaultOverviewDto, VaultSectionDto,
};

pub use p3d_join_cache::{
    P3D_JOIN_MAGIC, P3D_JOIN_VERSION, P3dJoinEntries, P3dJoinEntriesView, P3dJoinEntry,
    P3dJoinParentStamp, p3djoin_companion_path, try_load_p3djoin_sidecar, try_save_p3djoin_sidecar,
};

use crate::backend::VaultStorage;
use crate::p3d::{CrossTableJoinKey, LocalP3dMmapStorage, StructureVaultReader};
use crate::reader::{CladeConservationProfile, ClusterSelector, VaultConservationExt, VaultReader};
use core::num::{NonZeroU16, NonZeroU32};
use pvault_core::sort::TopKU64Selector;
use pvault_core::types::{
    ClusterId, DatasetProvenance, LengthBucket, P3dChainId, PfamTier, SectionKind, SeqHash64,
    SeqId, TaxId,
};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

/// Resolved single-vault or federated multi-vault service target list.
pub struct ResolvedVaultTargets<S: VaultStorage> {
    pub target_label: String,
    pub targets: Vec<(String, VaultService<S>)>,
}

/// Maximum `.p3d` chain count for which `P3dJoinIndex::chain_lengths` and the small-vault
/// sequence-hash fallback are active (`INV-P3D-JOIN-CHAIN-LENGTHS-SMALL-ONLY`).
pub(crate) const SMALL_P3D_VAULT_CHAIN_CAP: usize = 256;

/// Precomputed cross-vault join index between a `.pvault` sequence vault and its companion `.p3d` structure vault.
pub struct P3dJoinIndex {
    /// Bitmap of `.pvault` `SeqId`s that have a matching `.p3d` structure chain.
    pub acc_matches: RoaringBitmap,
    /// Bitmap of `.p3d` chain lengths (`span_len`) present in the companion `.p3d` vault.
    pub chain_lengths: RoaringBitmap,
    /// Sorted `P3dJoinEntry` records (`(pvault_seq_id, chain_id)`) enabling $O(1)$ / L1-gallop `.p3d`
    /// chain and 1D coordinate window resolution without decompressing Cold Header Pages or `.pvpack` deltas.
    pub seq_to_chain: P3dJoinEntries,
    /// True if any `pvault_seq_id` in `seq_to_chain` maps to two or more `.p3d` chains (`run_len > 1`).
    pub has_multi_chain_seqs: bool,
}

impl P3dJoinIndex {
    /// Advances `cursor` monotonically (`$O(1)$` amortized exponential gallop + binary search)
    /// to the contiguous run for `seq_id` and returns the first anchored [`P3dJoinEntry`] (`slice_len > 0`),
    /// or `None` if `seq_id` is absent or only has unanchored subfragment matches (`INV-P1-ORDER`, `INV-P1-EQUIV`).
    #[inline]
    pub fn lookup_anchored_seq_entry_from(
        &self,
        seq_id: SeqId,
        cursor: &mut usize,
    ) -> Option<P3dJoinEntry> {
        let raw_id = seq_id.get();
        match self.seq_to_chain.view() {
            P3dJoinEntriesView::Decoded(entries) => {
                if *cursor >= entries.len() {
                    return None;
                }
                *cursor = self.seq_to_chain.gallop_find_seq_id_from(*cursor, raw_id);
                let mut scan = *cursor;
                while scan < entries.len() && entries[scan].pvault_seq_id == raw_id {
                    let entry = entries[scan];
                    if entry.is_anchored() {
                        return Some(entry);
                    }
                    scan += 1;
                }
                None
            }
            P3dJoinEntriesView::RawChunks(chunks) => {
                if *cursor >= chunks.len() {
                    return None;
                }
                *cursor = self.seq_to_chain.gallop_find_seq_id_from(*cursor, raw_id);
                let mut scan = *cursor;
                while scan < chunks.len()
                    && P3dJoinEntry::seq_id_from_le_chunk(chunks[scan]) == raw_id
                {
                    if let Some(entry) = P3dJoinEntry::from_le_bytes(chunks[scan])
                        && entry.is_anchored()
                    {
                        return Some(entry);
                    }
                    scan += 1;
                }
                None
            }
        }
    }
}

/// Canonical query service wrapping `Arc<VaultReader<S>>` and an optional orthogonal `.p3d`
/// `StructureVaultReader`.
pub struct VaultService<S: VaultStorage> {
    reader: Arc<VaultReader<S>>,
    structure_vault: Option<Arc<StructureVaultReader<LocalP3dMmapStorage>>>,
    /// Optional auxiliary environmental `.pvault` readers (`colabfold_envdb_202108.pvault`) for parallel `ColabFold` synthesis.
    env_vaults: Vec<Arc<VaultReader<S>>>,
    /// Lazily populated [`P3dJoinIndex`] for `.p3d <-> .pvault` cross-vault joins.
    p3d_join_cache: Arc<OnceLock<P3dJoinIndex>>,
    /// Lazily populated intersection of `universe_mask & p3d_join_cache.acc_matches` when `universe_mask` is active.
    p3d_universe_acc_cache: Arc<OnceLock<RoaringBitmap>>,
    /// Optional sequence universe restriction bitmap (used by virtual tier aliases such as `pfam_a_seed`).
    pub(crate) universe_mask: Option<Arc<RoaringBitmap>>,
}

impl<S: VaultStorage> Clone for VaultService<S> {
    fn clone(&self) -> Self {
        Self {
            reader: Arc::clone(&self.reader),
            structure_vault: self.structure_vault.as_ref().map(Arc::clone),
            env_vaults: self.env_vaults.clone(),
            p3d_join_cache: Arc::clone(&self.p3d_join_cache),
            p3d_universe_acc_cache: Arc::clone(&self.p3d_universe_acc_cache),
            universe_mask: self.universe_mask.as_ref().map(Arc::clone),
        }
    }
}

impl<S: VaultStorage> VaultService<S> {
    /// Wraps an `Arc<VaultReader<S>>` in a canonical [`VaultService`].
    #[must_use]
    pub fn new(reader: Arc<VaultReader<S>>) -> Self {
        Self {
            reader,
            structure_vault: None,
            env_vaults: Vec::new(),
            p3d_join_cache: Arc::new(OnceLock::new()),
            p3d_universe_acc_cache: Arc::new(OnceLock::new()),
            universe_mask: None,
        }
    }

    /// Restricts all queries on this [`VaultService`] to the sequence IDs in `mask`.
    #[must_use]
    pub fn with_universe_mask(mut self, mask: Arc<RoaringBitmap>) -> Self {
        self.universe_mask = Some(mask);
        self.p3d_universe_acc_cache = Arc::new(OnceLock::new());
        self
    }

    /// Restricts all queries on this [`VaultService`] to a specific [`PfamTier`] (`seed`, `rp15`, or `rp35`)
    /// using the companion `.pdom` domain sidecar.
    pub fn with_pfam_tier(mut self, tier: PfamTier) -> anyhow::Result<Self> {
        let bm = self.reader.pfam_tier_bitmap(tier).ok_or_else(|| {
            anyhow::anyhow!(
                "Vault does not have a companion .pdom domain sidecar required for tier '{}'",
                tier.as_str()
            )
        })?;
        self.universe_mask = Some(bm);
        self.p3d_universe_acc_cache = Arc::new(OnceLock::new());
        Ok(self)
    }

    /// Parses a virtual Pfam tier vault alias (`pfam_a_seed`, `pfam_a_rp15`, `pfam_a_rp35`, with or without `.pvault`)
    /// into its canonical parent vault name (`"pfam_a.pvault"`) and [`PfamTier`].
    #[must_use]
    pub fn parse_pfam_tier_vault_alias(raw_name: &str) -> Option<(&'static str, PfamTier)> {
        let stem = raw_name
            .trim()
            .strip_suffix(".pvault")
            .unwrap_or(raw_name.trim());
        if stem.eq_ignore_ascii_case("pfam_a_seed") || stem.eq_ignore_ascii_case("pfam-a-seed") {
            Some(("pfam_a.pvault", PfamTier::Seed))
        } else if stem.eq_ignore_ascii_case("pfam_a_rp15")
            || stem.eq_ignore_ascii_case("pfam-a-rp15")
        {
            Some(("pfam_a.pvault", PfamTier::Rp15))
        } else if stem.eq_ignore_ascii_case("pfam_a_rp35")
            || stem.eq_ignore_ascii_case("pfam-a-rp35")
        {
            Some(("pfam_a.pvault", PfamTier::Rp35))
        } else {
            None
        }
    }

    /// Returns the embedded [`DatasetProvenance`] for the primary `.pvault`.
    #[must_use]
    pub fn provenance(&self) -> DatasetProvenance {
        self.reader.provenance()
    }

    /// Attaches an orthogonal `.p3d` [`StructureVaultReader`] for zero-reingestion cross-table
    /// 3D conformational resolution.
    #[must_use]
    pub fn with_structure_vault(
        mut self,
        structure_vault: Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    ) -> Self {
        self.structure_vault = Some(structure_vault);
        self.p3d_universe_acc_cache = Arc::new(OnceLock::new());
        self
    }

    /// Attaches an auxiliary environmental `.pvault` reader for parallel `ColabFold` synthesis (`bfd.mgnify30.metaeuk30.smag30.a3m`).
    #[must_use]
    pub fn with_env_vault(mut self, env_reader: Arc<VaultReader<S>>) -> Self {
        if !self
            .env_vaults
            .iter()
            .any(|existing| Arc::ptr_eq(existing, &env_reader))
        {
            self.env_vaults.push(env_reader);
        }
        self
    }

    /// Attaches zero or more auxiliary environmental `.pvault` readers for parallel `ColabFold` synthesis.
    #[must_use]
    pub fn with_env_vaults(mut self, env_readers: Vec<Arc<VaultReader<S>>>) -> Self {
        for r in env_readers {
            if !self
                .env_vaults
                .iter()
                .any(|existing| Arc::ptr_eq(existing, &r))
            {
                self.env_vaults.push(r);
            }
        }
        self
    }

    /// Returns the attached auxiliary environmental `.pvault` readers.
    #[must_use]
    pub fn env_vaults(&self) -> &[Arc<VaultReader<S>>] {
        &self.env_vaults
    }

    /// Attaches a shared [`P3dJoinIndex`] cache (`OnceLock`) across requests.
    #[must_use]
    pub fn with_shared_join_cache(mut self, cache: Arc<OnceLock<P3dJoinIndex>>) -> Self {
        self.p3d_join_cache = cache;
        self.p3d_universe_acc_cache = Arc::new(OnceLock::new());
        self
    }

    #[must_use]
    pub const fn reader(&self) -> &Arc<VaultReader<S>> {
        &self.reader
    }

    #[must_use]
    pub const fn structure_vault(&self) -> Option<&Arc<StructureVaultReader<LocalP3dMmapStorage>>> {
        self.structure_vault.as_ref()
    }

    #[inline]
    pub(crate) fn clamp_bitmap_to_vault(bm: &mut RoaringBitmap, num_seqs: u32) {
        if bm.max().is_some_and(|max_id| max_id >= num_seqs) {
            bm.remove_range(num_seqs..=u32::MAX);
        }
    }

    /// Expands `seed_members` to the union of all complete cluster member ranges
    /// `[first_seq_id .. first_seq_id + member_count)` for every cluster represented in `seed_members`
    /// in $O(K_{\text{unique\_clusters}} \log N_{\text{clusters}})$ time.
    #[must_use]
    pub fn expand_bitmap_to_clusters(&self, seed_members: &RoaringBitmap) -> RoaringBitmap {
        self.reader.expand_bitmap_to_clusters(seed_members)
    }

    /// Subtracts the complete member range `[first_seq_id .. first_seq_id + member_count)` of every
    /// cluster represented in `seed_members` from `target` in place (`RM-42` cluster-level `NOT`).
    pub fn remove_clusters_containing(
        &self,
        target: &mut RoaringBitmap,
        seed_members: &RoaringBitmap,
    ) {
        self.reader.remove_clusters_containing(target, seed_members);
    }

    /// Resolves a [`MetadataFilterSpec`] into an optional candidate `RoaringBitmap` for pre-search pruning.
    ///
    /// Returns `Ok(None)` when `spec.expr` is [`FilterExpr::All`] and no `universe_mask` is active.
    pub fn resolve_candidate_bitmap(
        &self,
        spec: &MetadataFilterSpec,
    ) -> anyhow::Result<Option<RoaringBitmap>> {
        if spec.expr.is_all() {
            return Ok(self.universe_mask.as_deref().cloned());
        }
        let bm = self.evaluate_filter_expr(&spec.expr)?;
        Ok(Some(bm))
    }

    /// Executes 4-tier metadata & biophysical filtering (`spec.expr`) and returns the matched
    /// `RoaringBitmap` without computing summary histograms or materializing a page.
    pub fn filter_metadata(&self, spec: &MetadataFilterSpec) -> anyhow::Result<RoaringBitmap> {
        self.evaluate_filter_expr(&spec.expr)
    }

    /// Executes 4-tier metadata & biophysical filtering (`spec.expr`) and
    /// computes length-bucket and $O(\min(|C|, K_{\text{taxa}}))$ top-taxon histograms plus paginated
    /// `RoaringBitmap::select(rank)` records (`spec.page`).
    pub fn filter_metadata_with_summary(
        &self,
        spec: &MetadataFilterSpec,
    ) -> anyhow::Result<MetadataFilterReport> {
        let (bitmap, cluster_count_source) =
            self.evaluate_filter_expr_with_cluster_count(&spec.expr)?;
        self.build_filter_report_from_bitmap_with_cluster_count(
            bitmap,
            cluster_count_source,
            spec.page,
        )
    }

    /// Projects a pre-evaluated `RoaringBitmap` of matched `SeqId`s into a paginated slice of
    /// [`FilteredClusterRecordDto`] entries (`INV-WHERE-CLUSTER-PROJECTION-2`).
    ///
    /// Executes in two zero-string-allocation phases across both Range A (`0..num_multi_clusters`)
    /// and Range B singletons (`num_multi_clusters..num_clusters`), materializing headers and
    /// `cluster_has_3d` strictly for the $\le \text{limit}$ page winners.
    #[must_use]
    pub fn materialize_filtered_cluster_page(
        &self,
        bitmap: &RoaringBitmap,
        offset: u64,
        limit: u16,
        sort: FilterClusterSortOrder,
    ) -> Vec<FilteredClusterRecordDto> {
        let winner_pairs = self.select_filtered_cluster_page_winners(bitmap, offset, limit, sort);
        if winner_pairs.is_empty() {
            return Vec::new();
        }
        let meta_idx = self.reader.metadata();
        let mut out = Vec::with_capacity(winner_pairs.len());
        for (raw_cid, matched_member_count) in winner_pairs {
            let Some(cid) = ClusterId::new(raw_cid) else {
                continue;
            };
            let Some(meta) = self.reader.cluster_meta(cid) else {
                continue;
            };
            let (family_id, family_name) = match self.reader.family_for_cluster(cid) {
                Some((fid, fname)) => (Some(fid.get()), Some(fname.into_owned())),
                None => (None, None),
            };
            let centroid_seq_id = meta.first_seq_id;
            let (centroid_accession, centroid_description) = SeqId::new(centroid_seq_id)
                .and_then(|sid| meta_idx.get_header(sid).ok())
                .unwrap_or_else(|| (format!("seq_{centroid_seq_id}"), String::new()));
            let has_3d = self.cluster_has_3d(cid);
            out.push(FilteredClusterRecordDto {
                vault: None,
                cluster_id: raw_cid,
                family_id,
                family_name,
                centroid_seq_id,
                centroid_accession,
                centroid_description,
                centroid_len: meta.centroid_len,
                member_count: meta.member_count,
                matched_member_count,
                has_3d,
            });
        }
        out
    }

    fn select_filtered_cluster_page_winners(
        &self,
        bitmap: &RoaringBitmap,
        offset: u64,
        limit: u16,
        sort: FilterClusterSortOrder,
    ) -> Vec<(u32, u32)> {
        let clamped_limit = usize::from(limit.min(MAX_FILTER_PAGE_LIMIT));
        if clamped_limit == 0 || bitmap.is_empty() {
            return Vec::new();
        }
        let Ok(offset_usize) = usize::try_from(offset) else {
            return Vec::new();
        };

        if sort == FilterClusterSortOrder::ClusterIdAsc {
            return self.select_cluster_id_asc_winners(bitmap, offset_usize, clamped_limit);
        }
        self.select_ranked_cluster_page_winners(bitmap, offset_usize, clamped_limit, sort)
    }

    fn select_cluster_id_asc_winners(
        &self,
        bitmap: &RoaringBitmap,
        offset_usize: usize,
        clamped_limit: usize,
    ) -> Vec<(u32, u32)> {
        let mut seen = 0usize;
        let mut pairs = Vec::with_capacity(clamped_limit);
        self.reader
            .try_for_each_matched_multi_cluster(bitmap, |raw_cid, meta| {
                if seen >= offset_usize {
                    let end = meta.first_seq_id.saturating_add(meta.member_count);
                    let matched_cnt =
                        u32::try_from(bitmap.range_cardinality(meta.first_seq_id..end))
                            .unwrap_or(meta.member_count);
                    pairs.push((raw_cid, matched_cnt));
                }
                seen += 1;
                if pairs.len() >= clamped_limit {
                    core::ops::ControlFlow::Break(())
                } else {
                    core::ops::ControlFlow::Continue(())
                }
            });
        if pairs.len() >= clamped_limit {
            return pairs;
        }
        let view = self.reader.index_view();
        let multi_end = view.header().multi_member_seq_end;
        let num_multi = view.header().num_multi_clusters;
        let num_seqs = view.header().num_seqs;
        if multi_end < num_seqs
            && let Ok(start_u32) = u32::try_from(multi_end)
        {
            let mut s_iter = bitmap.iter();
            s_iter.advance_to(start_u32);
            let skip_singletons = offset_usize.saturating_sub(seen);
            let remaining = clamped_limit.saturating_sub(pairs.len());
            for raw_seq_id in s_iter.skip(skip_singletons).take(remaining) {
                if u64::from(raw_seq_id) >= num_seqs {
                    break;
                }
                let Ok(raw_cid) = u32::try_from(num_multi + (u64::from(raw_seq_id) - multi_end))
                else {
                    break;
                };
                pairs.push((raw_cid, 1));
            }
        }
        pairs
    }

    fn select_ranked_cluster_page_winners(
        &self,
        bitmap: &RoaringBitmap,
        offset_usize: usize,
        clamped_limit: usize,
        sort: FilterClusterSortOrder,
    ) -> Vec<(u32, u32)> {
        let max_sort_window = usize::try_from(MAX_SORT_WINDOW).unwrap_or(usize::MAX);
        if offset_usize >= max_sort_window {
            return Vec::new();
        }
        let window_k = offset_usize
            .saturating_add(clamped_limit)
            .min(max_sort_window);
        if window_k == 0 {
            return Vec::new();
        }

        let mut sel = TopKU64Selector::with_capacity(window_k);
        let mut range_a_count = 0usize;

        self.reader
            .try_for_each_matched_multi_cluster(bitmap, |raw_cid, meta| {
                range_a_count += 1;
                let primary_rank = match sort {
                    FilterClusterSortOrder::ClusterIdAsc => raw_cid,
                    FilterClusterSortOrder::MembersDesc => !meta.member_count,
                    FilterClusterSortOrder::CentroidLenDesc => u32::from(!meta.centroid_len),
                    FilterClusterSortOrder::CentroidLenAsc => u32::from(meta.centroid_len),
                    FilterClusterSortOrder::MatchedMembersDesc => {
                        if !meta.member_count > sel.threshold_primary_u32() {
                            return core::ops::ControlFlow::Continue(());
                        }
                        let end = meta.first_seq_id.saturating_add(meta.member_count);
                        let matched_cnt =
                            u32::try_from(bitmap.range_cardinality(meta.first_seq_id..end))
                                .unwrap_or(meta.member_count);
                        !matched_cnt
                    }
                    FilterClusterSortOrder::MatchedMembersAsc => {
                        let end = meta.first_seq_id.saturating_add(meta.member_count);
                        u32::try_from(bitmap.range_cardinality(meta.first_seq_id..end))
                            .unwrap_or(meta.member_count)
                    }
                };
                sel.push(primary_rank, raw_cid);
                if matches!(sort, FilterClusterSortOrder::ClusterIdAsc) && range_a_count >= window_k
                {
                    return core::ops::ControlFlow::Break(());
                }
                core::ops::ControlFlow::Continue(())
            });

        self.append_ranked_singleton_candidates(bitmap, sort, window_k, range_a_count, &mut sel);

        let winning_cids = sel.into_page(offset_usize, clamped_limit);
        if winning_cids.is_empty() {
            return Vec::new();
        }

        let view = self.reader.index_view();
        let num_multi = view.header().num_multi_clusters;
        let clusters = view.clusters();

        winning_cids
            .into_iter()
            .map(|raw_cid| {
                let matched_cnt = if u64::from(raw_cid) < num_multi
                    && let Some(meta) = clusters.get(raw_cid as usize)
                {
                    let end = meta.first_seq_id.saturating_add(meta.member_count);
                    u32::try_from(bitmap.range_cardinality(meta.first_seq_id..end))
                        .unwrap_or(meta.member_count)
                } else {
                    1
                };
                (raw_cid, matched_cnt)
            })
            .collect()
    }

    fn append_ranked_singleton_candidates(
        &self,
        bitmap: &RoaringBitmap,
        sort: FilterClusterSortOrder,
        window_k: usize,
        range_a_len: usize,
        sel: &mut TopKU64Selector,
    ) {
        let view = self.reader.index_view();
        let multi_end = view.header().multi_member_seq_end;
        let num_multi = view.header().num_multi_clusters;
        let num_seqs = view.header().num_seqs;
        if multi_end >= num_seqs {
            return;
        }
        let max_singletons = match sort {
            FilterClusterSortOrder::ClusterIdAsc
            | FilterClusterSortOrder::MatchedMembersDesc
            | FilterClusterSortOrder::MembersDesc => window_k.saturating_sub(range_a_len),
            FilterClusterSortOrder::MatchedMembersAsc => window_k,
            FilterClusterSortOrder::CentroidLenDesc | FilterClusterSortOrder::CentroidLenAsc => {
                usize::MAX
            }
        };
        if max_singletons == 0 {
            return;
        }
        let Ok(start_u32) = u32::try_from(multi_end) else {
            return;
        };

        let seq_lens = view.seq_lens();
        let resolve_singleton_len = |raw_seq_id: u32| -> Option<u16> {
            if let Some(&len) = seq_lens.get(raw_seq_id as usize) {
                Some(len)
            } else {
                SeqId::new(raw_seq_id)
                    .and_then(|sid| view.seq_entry(sid))
                    .map(|e| e.seq_len)
            }
        };

        if matches!(
            sort,
            FilterClusterSortOrder::CentroidLenDesc | FilterClusterSortOrder::CentroidLenAsc
        ) && self.try_append_stratum_narrowed_singletons(
            bitmap,
            sort == FilterClusterSortOrder::CentroidLenDesc,
            start_u32,
            window_k,
            &resolve_singleton_len,
            sel,
        ) {
            return;
        }

        let mut s_iter = bitmap.iter();
        s_iter.advance_to(start_u32);
        for raw_seq_id in s_iter.take(max_singletons) {
            if u64::from(raw_seq_id) >= num_seqs {
                break;
            }
            let Ok(raw_cid) = u32::try_from(num_multi + (u64::from(raw_seq_id) - multi_end)) else {
                break;
            };
            let primary_rank = match sort {
                FilterClusterSortOrder::CentroidLenDesc => {
                    let Some(len) = resolve_singleton_len(raw_seq_id) else {
                        continue;
                    };
                    u32::from(!len)
                }
                FilterClusterSortOrder::CentroidLenAsc => {
                    let Some(len) = resolve_singleton_len(raw_seq_id) else {
                        continue;
                    };
                    u32::from(len)
                }
                FilterClusterSortOrder::ClusterIdAsc => raw_cid,
                FilterClusterSortOrder::MatchedMembersDesc
                | FilterClusterSortOrder::MembersDesc => !1u32,
                FilterClusterSortOrder::MatchedMembersAsc => 1u32,
            };
            sel.push(primary_rank, raw_cid);
        }
    }

    fn try_append_stratum_narrowed_singletons<F>(
        &self,
        bitmap: &RoaringBitmap,
        desc: bool,
        start_u32: u32,
        window_k: usize,
        resolve_singleton_len: &F,
        sel: &mut TopKU64Selector,
    ) -> bool
    where
        F: Fn(u32) -> Option<u16>,
    {
        if bitmap.range_cardinality(start_u32..u32::MAX) <= 32_768 {
            return false;
        }
        let view = self.reader.index_view();
        let multi_end = view.header().multi_member_seq_end;
        let num_multi = view.header().num_multi_clusters;
        let num_seqs = view.header().num_seqs;
        let meta_idx = self.reader.metadata();
        if LengthBucket::ALL
            .iter()
            .all(|&b| meta_idx.bitmap_for_length_bucket(b).is_empty())
        {
            return false;
        }
        let buckets_iter: [LengthBucket; LengthBucket::COUNT] = if desc {
            let mut rev = LengthBucket::ALL;
            rev.reverse();
            rev
        } else {
            LengthBucket::ALL
        };
        let mut accumulated_singletons = 0usize;
        for bucket in buckets_iter {
            let best_possible_primary = if desc {
                u32::from(!bucket.max_len())
            } else {
                u32::from(bucket.min_len())
            };
            if best_possible_primary > sel.threshold_primary_u32() {
                break;
            }
            let stratum = bitmap & meta_idx.bitmap_for_length_bucket(bucket);
            if stratum.is_empty() {
                continue;
            }
            let mut s_iter = stratum.iter();
            s_iter.advance_to(start_u32);
            for raw_seq_id in s_iter {
                if u64::from(raw_seq_id) >= num_seqs {
                    break;
                }
                let Ok(raw_cid) = u32::try_from(num_multi + (u64::from(raw_seq_id) - multi_end))
                else {
                    break;
                };
                let Some(len) = resolve_singleton_len(raw_seq_id) else {
                    continue;
                };
                let primary_rank = if desc {
                    u32::from(!len)
                } else {
                    u32::from(len)
                };
                sel.push(primary_rank, raw_cid);
                accumulated_singletons += 1;
            }
            if accumulated_singletons >= window_k {
                break;
            }
        }
        true
    }

    fn collect_pvault_matches_for_stem(
        &self,
        cursor: &mut crate::metadata::SortedStemJoinCursor<'_>,
        stem: &str,
        span_len: u16,
        chain_id: P3dChainId,
        limit: NonZeroU32,
        out: &mut Vec<P3dJoinEntry>,
    ) {
        self.collect_pvault_matches_for_stem_with_target(
            cursor,
            stem,
            P3dChainJoinProbe {
                target_acc: stem,
                span_len,
                chain_id,
                limit,
            },
            out,
        );
    }

    fn collect_pvault_matches_for_stem_with_target(
        &self,
        cursor: &mut crate::metadata::SortedStemJoinCursor<'_>,
        probe_prefix: &str,
        probe: P3dChainJoinProbe<'_>,
        out: &mut Vec<P3dJoinEntry>,
    ) {
        cursor.scan_stem_matches(probe_prefix, probe.limit, |stem_entry| {
            let pvault_seq_id = stem_entry.seq_id;
            let Some(entry) = self.reader.seq_entry(pvault_seq_id) else {
                return;
            };
            if entry.seq_len > probe.span_len {
                return;
            }
            let pa = stem_entry.to_domain_query();
            if pa.stem_without_range != probe.target_acc && pa.bare_accession != probe.target_acc {
                return;
            }
            if let Some((s1, e1)) = pa.domain_range_1based {
                let dom_len = e1.get().saturating_sub(s1.get()).saturating_add(1);
                if e1.get() > probe.span_len || dom_len != entry.seq_len {
                    return;
                }
                let start_0based = s1.get().saturating_sub(1);
                out.push(P3dJoinEntry::anchored(
                    pvault_seq_id.get(),
                    probe.chain_id,
                    start_0based,
                    entry.seq_len,
                ));
            } else if entry.seq_len == probe.span_len {
                out.push(P3dJoinEntry::anchored(
                    pvault_seq_id.get(),
                    probe.chain_id,
                    0,
                    entry.seq_len,
                ));
            } else {
                out.push(P3dJoinEntry::unanchored(
                    pvault_seq_id.get(),
                    probe.chain_id,
                ));
            }
        });
    }

    fn sweep_target_bucket_sorted_p3d_probes(
        &self,
        cfg: P3dSortedProbeSweepConfig<'_>,
    ) -> Vec<P3dJoinEntry> {
        const PROBES_PER_SWEEP_TASK: usize = 16_384;

        let p3d_buckets = cfg.p3d_meta.bucket_count();
        let mut primary_records = PrimaryP3dAccArena {
            spans: Vec::with_capacity(cfg.chains.len()),
            arena: String::with_capacity(cfg.chains.len().saturating_mul(10)),
        };
        for b_idx in 0..p3d_buckets {
            cfg.p3d_meta
                .for_each_accession_in_bucket(b_idx, |p3d_seq_id, acc| {
                    let idx = p3d_seq_id.get() as usize;
                    if idx < cfg.chains.len()
                        && let Some(chain_id) = P3dChainId::new(p3d_seq_id.get())
                        && let Some(span_len) = NonZeroU16::new(cfg.chains[idx].span_len)
                        && let Ok(acc_u16) = u16::try_from(acc.len())
                        && let Some(acc_len) = NonZeroU16::new(acc_u16)
                        && let Ok(acc_start) = u32::try_from(primary_records.arena.len())
                    {
                        primary_records.arena.push_str(acc);
                        primary_records.spans.push(PrimaryP3dChainAccSpan {
                            chain_id,
                            span_len,
                            acc_start,
                            acc_len,
                        });
                    }
                });
        }

        let mut probes = Self::collect_sorted_p3d_bucket_probes(cfg, &primary_records);
        probes.par_sort_unstable_by_key(|p| (p.target_bucket_idx, p.role, p.p3d_item_idx));

        probes
            .par_chunks(PROBES_PER_SWEEP_TASK)
            .flat_map_iter(|chunk| {
                let mut cursors = PrimaryJoinBucketCursors::new(cfg);
                let mut local = Vec::new();
                for probe in chunk {
                    self.execute_sorted_p3d_bucket_probe(
                        *probe,
                        cfg,
                        &primary_records,
                        &mut cursors,
                        &mut local,
                    );
                }
                local
            })
            .collect()
    }

    fn collect_sorted_p3d_bucket_probes(
        cfg: P3dSortedProbeSweepConfig<'_>,
        primary_records: &PrimaryP3dAccArena,
    ) -> Vec<P3dBucketProbe> {
        const PRIMARY_BUCKETS_PER_TASK: usize = 64;

        let mut probes: Vec<P3dBucketProbe> = primary_records
            .spans
            .par_chunks(PRIMARY_BUCKETS_PER_TASK * 128)
            .enumerate()
            .flat_map_iter(|(chunk_idx, chunk)| {
                let base_idx = chunk_idx * (PRIMARY_BUCKETS_PER_TASK * 128);
                let mut local = Vec::with_capacity(chunk.len() * 2);
                let mut uniref_buf = String::with_capacity(32);
                let mut pipe_buf = String::with_capacity(32);
                for (offset, span) in chunk.iter().enumerate() {
                    let Ok(p3d_item_idx) = u32::try_from(base_idx + offset) else {
                        continue;
                    };
                    let acc = primary_records.acc_str(*span);
                    if cfg.probe_uniref {
                        uniref_buf.clear();
                        uniref_buf.push_str("UniRef100_");
                        uniref_buf.push_str(acc);
                        let b = u32::try_from(cfg.pvault_meta.find_candidate_bucket(&uniref_buf))
                            .unwrap_or(0);
                        local.push(P3dBucketProbe {
                            target_bucket_idx: b,
                            p3d_item_idx,
                            role: P3dProbeRole::UniRef100Exact,
                        });
                    }
                    if cfg.pipe_presence.has_sp_pipe {
                        pipe_buf.clear();
                        pipe_buf.push_str("sp|");
                        pipe_buf.push_str(acc);
                        let b =
                            u32::try_from(cfg.pvault_meta.find_candidate_bucket_by_stem(&pipe_buf))
                                .unwrap_or(0);
                        local.push(P3dBucketProbe {
                            target_bucket_idx: b,
                            p3d_item_idx,
                            role: P3dProbeRole::SpPipeStem,
                        });
                    }
                    if cfg.pipe_presence.has_tr_pipe {
                        pipe_buf.clear();
                        pipe_buf.push_str("tr|");
                        pipe_buf.push_str(acc);
                        let b =
                            u32::try_from(cfg.pvault_meta.find_candidate_bucket_by_stem(&pipe_buf))
                                .unwrap_or(0);
                        local.push(P3dBucketProbe {
                            target_bucket_idx: b,
                            p3d_item_idx,
                            role: P3dProbeRole::TrPipeStem,
                        });
                    }
                    if cfg.probe_bare_stems {
                        let b = u32::try_from(cfg.pvault_meta.find_candidate_bucket_by_stem(acc))
                            .unwrap_or(0);
                        local.push(P3dBucketProbe {
                            target_bucket_idx: b,
                            p3d_item_idx,
                            role: P3dProbeRole::BareStem,
                        });
                    }
                }
                local
            })
            .collect();

        if !cfg.exclusively_uniref100 {
            Self::append_secondary_p3d_bucket_probes(cfg, &mut probes);
        }
        probes
    }

    fn append_secondary_p3d_bucket_probes(
        cfg: P3dSortedProbeSweepConfig<'_>,
        probes: &mut Vec<P3dBucketProbe>,
    ) {
        const SECONDARY_ORDER_PER_TASK: usize = 8192;
        let species_presence = cfg.pvault_meta.species_namespace_presence();
        let order_len = cfg.p3d_meta.family_name_order_len();
        if order_len == 0
            || (matches!(
                species_presence,
                crate::metadata::SpeciesNamespacePresence::Absent
            ) && cfg.chains.len() > 256)
        {
            return;
        }
        let sec_tasks = order_len.div_ceil(SECONDARY_ORDER_PER_TASK);
        let mut sec_probes: Vec<P3dBucketProbe> = (0..sec_tasks)
            .into_par_iter()
            .flat_map_iter(|task_idx| {
                let o_start = task_idx * SECONDARY_ORDER_PER_TASK;
                let o_end = (o_start + SECONDARY_ORDER_PER_TASK).min(order_len);
                let mut local = Vec::new();
                for order_pos in o_start..o_end {
                    let Some((chain_idx_u32, sec)) = cfg.p3d_meta.sorted_family_name_at(order_pos)
                    else {
                        continue;
                    };
                    let idx = chain_idx_u32 as usize;
                    if idx >= cfg.chains.len()
                        || sec.is_empty()
                        || (matches!(
                            species_presence,
                            crate::metadata::SpeciesNamespacePresence::Absent
                        ) && sec.contains('_'))
                    {
                        continue;
                    }
                    let Ok(p3d_item_idx) = u32::try_from(order_pos) else {
                        continue;
                    };
                    let b = u32::try_from(cfg.pvault_meta.find_candidate_bucket_by_stem(sec))
                        .unwrap_or(0);
                    local.push(P3dBucketProbe {
                        target_bucket_idx: b,
                        p3d_item_idx,
                        role: P3dProbeRole::SecondaryStem,
                    });
                }
                local
            })
            .collect();
        probes.append(&mut sec_probes);
    }

    fn execute_sorted_p3d_bucket_probe(
        &self,
        probe: P3dBucketProbe,
        cfg: P3dSortedProbeSweepConfig<'_>,
        primary_records: &PrimaryP3dAccArena,
        cursors: &mut PrimaryJoinBucketCursors<'_>,
        out: &mut Vec<P3dJoinEntry>,
    ) {
        if matches!(probe.role, P3dProbeRole::SecondaryStem) {
            let Some((chain_idx_u32, sec)) = cfg
                .p3d_meta
                .sorted_family_name_at(probe.p3d_item_idx as usize)
            else {
                return;
            };
            let idx = chain_idx_u32 as usize;
            let Some(chain_id) = P3dChainId::new(chain_idx_u32) else {
                return;
            };
            if idx < cfg.chains.len()
                && let Some(secc) = cursors.sec_cursor.as_mut()
            {
                self.collect_pvault_matches_for_stem(
                    secc,
                    sec,
                    cfg.chains[idx].span_len,
                    chain_id,
                    cfg.limit,
                    out,
                );
            }
            return;
        }

        let Some(&span) = primary_records.spans.get(probe.p3d_item_idx as usize) else {
            return;
        };
        let acc = primary_records.acc_str(span);
        let join_probe = P3dChainJoinProbe {
            target_acc: acc,
            span_len: span.span_len.get(),
            chain_id: span.chain_id,
            limit: cfg.limit,
        };
        match probe.role {
            P3dProbeRole::UniRef100Exact => {
                if let Some(uc) = cursors.uniref_cursor.as_mut() {
                    cursors.uniref_probe.clear();
                    cursors.uniref_probe.push_str("UniRef100_");
                    cursors.uniref_probe.push_str(acc);
                    if let Some(sid) = uc.lookup_exact_monotonic(&cursors.uniref_probe) {
                        self.push_uniref_join_match(
                            sid,
                            span.chain_id,
                            span.span_len.get(),
                            matches!(cursors.anchoring, UniRefAnchoringPolicy::Deferred),
                            out,
                        );
                    }
                }
            }
            P3dProbeRole::SpPipeStem => {
                if let Some(spc) = cursors.sp_cursor.as_mut() {
                    cursors.pipe_probe.clear();
                    cursors.pipe_probe.push_str("sp|");
                    cursors.pipe_probe.push_str(acc);
                    self.collect_pvault_matches_for_stem_with_target(
                        spc,
                        &cursors.pipe_probe,
                        join_probe,
                        out,
                    );
                }
            }
            P3dProbeRole::TrPipeStem => {
                if let Some(trc) = cursors.tr_cursor.as_mut() {
                    cursors.pipe_probe.clear();
                    cursors.pipe_probe.push_str("tr|");
                    cursors.pipe_probe.push_str(acc);
                    self.collect_pvault_matches_for_stem_with_target(
                        trc,
                        &cursors.pipe_probe,
                        join_probe,
                        out,
                    );
                }
            }
            P3dProbeRole::BareStem => {
                if let Some(sc) = cursors.stem_cursor.as_mut() {
                    self.collect_pvault_matches_for_stem_with_target(sc, acc, join_probe, out);
                }
            }
            P3dProbeRole::SecondaryStem => {}
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct PrimaryP3dChainAccSpan {
    chain_id: P3dChainId,
    span_len: NonZeroU16,
    acc_start: u32,
    acc_len: NonZeroU16,
}

const _: () = assert!(core::mem::size_of::<Option<PrimaryP3dChainAccSpan>>() == 12);

struct PrimaryP3dAccArena {
    spans: Vec<PrimaryP3dChainAccSpan>,
    arena: String,
}

impl PrimaryP3dAccArena {
    #[inline]
    fn acc_str(&self, span: PrimaryP3dChainAccSpan) -> &str {
        let s = span.acc_start as usize;
        let e = s + usize::from(span.acc_len.get());
        &self.arena[s..e]
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum UniRefAnchoringPolicy {
    Immediate,
    Deferred,
}

#[derive(Copy, Clone)]
struct P3dSortedProbeSweepConfig<'a> {
    p3d_meta: &'a crate::metadata::MetadataIndex,
    pvault_meta: &'a crate::metadata::MetadataIndex,
    chains: &'a [pvault_core::types::RawP3dChainEntry],
    probe_uniref: bool,
    pipe_presence: crate::metadata::UniProtPipePrefixPresence,
    probe_bare_stems: bool,
    exclusively_uniref100: bool,
    anchoring: UniRefAnchoringPolicy,
    limit: NonZeroU32,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum P3dProbeRole {
    UniRef100Exact = 1,
    SpPipeStem = 2,
    TrPipeStem = 3,
    BareStem = 4,
    SecondaryStem = 5,
}

const _: () = assert!(core::mem::size_of::<Option<P3dProbeRole>>() == 1);

#[derive(Copy, Clone, Debug)]
struct P3dBucketProbe {
    target_bucket_idx: u32,
    p3d_item_idx: u32,
    role: P3dProbeRole,
}

#[derive(Copy, Clone)]
struct P3dChainJoinProbe<'a> {
    target_acc: &'a str,
    span_len: u16,
    chain_id: P3dChainId,
    limit: NonZeroU32,
}

struct PrimaryJoinBucketCursors<'a> {
    uniref_cursor: Option<crate::metadata::SortedStemJoinCursor<'a>>,
    sp_cursor: Option<crate::metadata::SortedStemJoinCursor<'a>>,
    tr_cursor: Option<crate::metadata::SortedStemJoinCursor<'a>>,
    stem_cursor: Option<crate::metadata::SortedStemJoinCursor<'a>>,
    sec_cursor: Option<crate::metadata::SortedStemJoinCursor<'a>>,
    uniref_probe: String,
    pipe_probe: String,
    anchoring: UniRefAnchoringPolicy,
}

impl<'a> PrimaryJoinBucketCursors<'a> {
    fn new(cfg: P3dSortedProbeSweepConfig<'a>) -> Self {
        Self {
            uniref_cursor: cfg
                .probe_uniref
                .then(|| crate::metadata::SortedStemJoinCursor::new(cfg.pvault_meta)),
            sp_cursor: cfg
                .pipe_presence
                .has_sp_pipe
                .then(|| crate::metadata::SortedStemJoinCursor::new(cfg.pvault_meta)),
            tr_cursor: cfg
                .pipe_presence
                .has_tr_pipe
                .then(|| crate::metadata::SortedStemJoinCursor::new(cfg.pvault_meta)),
            stem_cursor: cfg
                .probe_bare_stems
                .then(|| crate::metadata::SortedStemJoinCursor::new(cfg.pvault_meta)),
            sec_cursor: (!cfg.exclusively_uniref100)
                .then(|| crate::metadata::SortedStemJoinCursor::new(cfg.pvault_meta)),
            uniref_probe: String::new(),
            pipe_probe: String::new(),
            anchoring: cfg.anchoring,
        }
    }
}

impl<S: VaultStorage> VaultService<S> {
    fn build_p3d_join_index(
        &self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        chain_lengths: RoaringBitmap,
    ) -> P3dJoinIndex {
        const DOMAIN_SCAN_LIMIT: NonZeroU32 = NonZeroU32::new(512).unwrap();

        let p3d_meta = p3d.metadata();
        let pvault_meta = self.reader.metadata();
        let chains = p3d.index_view().chains();
        let exclusively_uniref100 = pvault_meta.is_exclusively_uniref100();
        let probe_uniref = matches!(
            pvault_meta.uniref100_prefix_presence(),
            crate::metadata::UniRef100PrefixPresence::Present
        );
        let pipe_presence = pvault_meta.uniprot_pipe_prefix_presence();
        let probe_bare_stems = !exclusively_uniref100
            && (!probe_uniref
                || matches!(
                    pvault_meta.species_namespace_presence(),
                    crate::metadata::SpeciesNamespacePresence::Present
                ));
        let anchoring = if probe_uniref
            && !probe_bare_stems
            && !pipe_presence.has_sp_pipe
            && !pipe_presence.has_tr_pipe
        {
            UniRefAnchoringPolicy::Deferred
        } else {
            UniRefAnchoringPolicy::Immediate
        };

        let _acc_seq_guard = pvault_storage::ScopedSequentialGuard::acc_bucket_arena(
            self.reader.storage(),
            pvault_meta.acc_bucket_arena_relative_span(),
        );

        let mut matched_pairs =
            self.sweep_target_bucket_sorted_p3d_probes(P3dSortedProbeSweepConfig {
                p3d_meta,
                pvault_meta,
                chains,
                probe_uniref,
                pipe_presence,
                probe_bare_stems,
                exclusively_uniref100,
                anchoring,
                limit: DOMAIN_SCAN_LIMIT,
            });

        matched_pairs.sort_unstable_by_key(|e| {
            (
                e.pvault_seq_id,
                e.chain_id.get(),
                std::cmp::Reverse(e.slice_len),
            )
        });
        matched_pairs
            .dedup_by(|a, b| a.pvault_seq_id == b.pvault_seq_id && a.chain_id == b.chain_id);
        if matches!(anchoring, UniRefAnchoringPolicy::Deferred) {
            self.anchor_uniref_join_entries(chains, &mut matched_pairs);
        }
        let acc_matches = Self::build_sorted_acc_matches_bitmap(&matched_pairs);
        let has_multi_chain_seqs = (matched_pairs.len() as u64) > acc_matches.len();
        P3dJoinIndex {
            acc_matches,
            chain_lengths,
            seq_to_chain: P3dJoinEntries::from_boxed(matched_pairs.into_boxed_slice()),
            has_multi_chain_seqs,
        }
    }

    fn build_sorted_acc_matches_bitmap(matched_pairs: &[P3dJoinEntry]) -> RoaringBitmap {
        let mut acc_matches = pvault_storage::metadata::MonotonicRunBitmap::new();
        for e in matched_pairs {
            acc_matches.push_monotonic(e.pvault_seq_id);
        }
        acc_matches.into_bitmap()
    }

    fn push_uniref_join_match(
        &self,
        sid: SeqId,
        chain_id: P3dChainId,
        span_len: u16,
        defer_anchoring: bool,
        out: &mut Vec<P3dJoinEntry>,
    ) {
        if defer_anchoring {
            out.push(P3dJoinEntry::unanchored(sid.get(), chain_id));
        } else if let Some(e) = self.reader.seq_entry(sid).filter(|e| e.seq_len <= span_len) {
            let slen = if e.seq_len == span_len { e.seq_len } else { 0 };
            out.push(P3dJoinEntry::anchored(sid.get(), chain_id, 0, slen));
        }
    }

    fn anchor_uniref_join_entries(
        &self,
        chains: &[pvault_core::types::RawP3dChainEntry],
        matched_pairs: &mut Vec<P3dJoinEntry>,
    ) {
        let _seq_guard = (matched_pairs.len() > 16_384)
            .then(|| pvault_storage::ScopedSequentialGuard::member_deltas(self.reader.storage()));
        let resolve_entry = |mut e: P3dJoinEntry| -> Option<P3dJoinEntry> {
            let (Some(seq_id), Some(chain)) = (
                SeqId::new(e.pvault_seq_id),
                chains.get(e.chain_id.get() as usize),
            ) else {
                return None;
            };
            let pv_entry = self.reader.seq_entry(seq_id)?;
            if pv_entry.seq_len > chain.span_len {
                return None;
            }
            if e.slice_len == 0 && pv_entry.seq_len == chain.span_len {
                e.chain_start_0based = 0;
                e.slice_len = pv_entry.seq_len;
            }
            Some(e)
        };
        if matched_pairs.len() > 16_384 {
            *matched_pairs = matched_pairs
                .par_iter()
                .copied()
                .filter_map(resolve_entry)
                .collect();
        } else {
            let filtered: Vec<P3dJoinEntry> = matched_pairs
                .iter()
                .copied()
                .filter_map(resolve_entry)
                .collect();
            *matched_pairs = filtered;
        }
    }

    /// Returns `true` when the attached `.p3d` structure sidecar is co-indexed (`1:1 SeqId == P3dChainId`)
    /// with this service's primary `VaultReader` (`INV-P3-UNIFIED-PK`).
    #[inline]
    #[must_use]
    pub fn is_coindexed_p3d(&self) -> bool {
        let Some(ref p3d) = self.structure_vault else {
            return false;
        };
        let p1d_hdr = self.reader.index_view().header();
        let p3d_sidecar = p3d.index_view().sidecar_header();
        p3d_sidecar.parent_dataset_uuid == p1d_hdr.dataset_uuid
            && p3d_sidecar.parent_p1d_crc32c
                == p1d_hdr
                    .descriptor(pvault_core::types::SectionKind::Header)
                    .crc32c
            && u64::from(p3d_sidecar.expected_num_seqs) == p1d_hdr.num_seqs
    }

    #[inline]
    pub(crate) fn warm_p3d_join_bitmaps(&self) -> Option<&P3dJoinIndex> {
        self.p3d_join_cache.get()
    }

    pub(crate) fn p3d_join_bitmaps(&self) -> Option<&P3dJoinIndex> {
        if self.is_coindexed_p3d() {
            return None;
        }
        let p3d = self.structure_vault.as_ref()?;
        Some(self.p3d_join_cache.get_or_init(|| {
            let chains = p3d.index_view().chains();
            let mut chain_lengths = RoaringBitmap::new();
            if chains.len() <= SMALL_P3D_VAULT_CHAIN_CAP {
                chain_lengths.extend(chains.iter().map(|c| u32::from(c.span_len)));
            }

            let stamp = P3dJoinParentStamp::from_readers(&self.reader, p3d);
            let sidecar_path = self
                .reader
                .storage()
                .local_index_path()
                .map(p3djoin_companion_path);
            if let Some(ref sp) = sidecar_path
                && let Some(cached) = try_load_p3djoin_sidecar(sp, &stamp, &chain_lengths)
            {
                return cached;
            }

            let built = self.build_p3d_join_index(p3d, chain_lengths);
            if let Some(ref sp) = sidecar_path {
                try_save_p3djoin_sidecar(sp, &stamp, &built);
            }
            built
        }))
    }

    /// Returns `join_idx.acc_matches` restricted to `self.universe_mask` (if any), caching the
    /// intersected bitmap in `self.p3d_universe_acc_cache` so repeated cross-vault `.p3d` queries
    /// on virtual tier vaults (`pfam_a_seed`, `pfam_a_rp15`, `pfam_a_rp35`) avoid re-intersecting
    /// the full-vault `acc_matches` on every query.
    #[inline]
    pub(crate) fn p3d_acc_matches_for_universe<'a>(
        &'a self,
        join_idx: &'a P3dJoinIndex,
    ) -> &'a RoaringBitmap {
        let Some(ref umask) = self.universe_mask else {
            return &join_idx.acc_matches;
        };
        self.p3d_universe_acc_cache
            .get_or_init(|| umask.as_ref() & &join_idx.acc_matches)
    }

    /// Pre-warms the [`P3dJoinIndex`] cache for this service if a `.p3d` structure vault is attached.
    pub fn prewarm_p3d_join_index(&self) {
        if !self.is_coindexed_p3d()
            && let Some(join_idx) = self.p3d_join_bitmaps()
        {
            let _ = self.p3d_acc_matches_for_universe(join_idx);
        }
    }

    /// Fast boolean check testing whether `seq_id` has a `.p3d`-linked 3D conformation.
    /// Uses `O(1)` identity check when co-indexed (`SeqId == P3dChainId`), `O(1)` bitmap lookup when
    /// `p3d_join_cache` is already initialized, or `O(log N)` binary search otherwise.
    #[must_use]
    pub fn has_3d_for_seq(&self, seq_id: SeqId) -> bool {
        let Some(entry) = self.reader.seq_entry(seq_id) else {
            return false;
        };
        let Some(ref p3d) = self.structure_vault else {
            return false;
        };
        if self.is_coindexed_p3d() {
            return u64::from(seq_id.get()) < p3d.index_view().header().num_chains;
        }
        if let Some(join_idx) = self.p3d_join_cache.get()
            && join_idx.acc_matches.contains(seq_id.get())
        {
            return true;
        }
        if let Ok(acc) = self.reader.metadata().get_accession(seq_id)
            && !p3d
                .resolve_matching_chain_ids_for_accession(&acc, entry.seq_len)
                .is_empty()
        {
            return true;
        }
        if p3d.index_view().chains().len() <= 256
            && let Ok(residues) = self.reader.decode_sequence(seq_id)
            && p3d.contains_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(&residues)))
        {
            return true;
        }
        false
    }

    /// Returns the first `SeqId` inside `cluster_id` (preferring the centroid `first_seq_id`) that has
    /// a linked `.p3d` 3D conformation.
    #[must_use]
    pub fn first_3d_seq_in_cluster(&self, cluster_id: ClusterId) -> Option<SeqId> {
        let meta = self.reader.cluster_meta(cluster_id)?;
        let centroid_sid = SeqId::new(meta.first_seq_id)?;
        if self.has_3d_for_seq(centroid_sid) {
            return Some(centroid_sid);
        }
        if let Some(join_idx) = self.p3d_join_cache.get() {
            let range = meta.seq_id_range();
            if join_idx.acc_matches.range_cardinality(range.clone()) > 0 {
                for raw_id in range {
                    if join_idx.acc_matches.contains(raw_id)
                        && let Some(sid) = SeqId::new(raw_id)
                    {
                        return Some(sid);
                    }
                }
            }
        }
        for raw_id in meta.seq_id_range().skip(1).take(32) {
            if let Some(sid) = SeqId::new(raw_id)
                && self.has_3d_for_seq(sid)
            {
                return Some(sid);
            }
        }
        None
    }

    /// Fast boolean check testing whether `cluster_id` contains $\ge 1$ member with a linked 3D conformation.
    #[inline]
    #[must_use]
    pub fn cluster_has_3d(&self, cluster_id: ClusterId) -> bool {
        self.first_3d_seq_in_cluster(cluster_id).is_some()
    }

    /// Computes a vault-wide layout and compression summary in $O(1)$.
    #[must_use]
    pub fn vault_overview(&self) -> VaultOverviewDto {
        let view = self.reader.index_view();
        let header = view.header();
        let total_residues = header.total_residues;
        let mut total_bytes = 0u64;
        let mut sections = Vec::with_capacity(SectionKind::ALL.len());

        for kind in SectionKind::ALL {
            let desc = header.descriptor(kind);
            total_bytes = total_bytes.max(desc.offset.saturating_add(desc.byte_len));
            let megabytes =
                (((desc.byte_len as f64) / (1024.0 * 1024.0)) * 10_000.0).round() / 10_000.0;
            let bits_per_residue = if total_residues > 0 {
                ((((desc.byte_len as f64) * 8.0) / (total_residues as f64)) * 10_000.0).round()
                    / 10_000.0
            } else {
                0.0
            };
            sections.push(VaultSectionDto {
                index: kind.as_usize(),
                name: kind.name().to_owned(),
                offset: desc.offset,
                byte_len: desc.byte_len,
                crc32c: desc.crc32c,
                megabytes,
                bits_per_residue,
            });
        }

        let overall_bpr = if total_residues > 0 {
            ((((total_bytes as f64) * 8.0) / (total_residues as f64)) * 10_000.0).round() / 10_000.0
        } else {
            0.0
        };

        let total_conformations = self
            .structure_vault
            .as_ref()
            .map_or(0, |p3d| p3d.index_view().header().num_conformations);
        let provenance = self.provenance();
        let structure_provenance = self.structure_vault.as_ref().map(|p3d| p3d.provenance());
        let companion_taxonomy_provenance = self
            .reader
            .metadata()
            .taxonomy()
            .and_then(|pvtax| pvtax.provenance().ok().flatten());
        let structure_sources = self
            .structure_vault
            .as_ref()
            .map_or_else(Vec::new, |p3d| p3d.source_breakdown().to_vec());

        VaultOverviewDto {
            topology_mode: header.topology_mode,
            flags: header.flags,
            total_clusters: header.num_clusters,
            total_sequences: header.num_seqs,
            total_conformations,
            total_residues,
            total_bytes,
            bits_per_residue: overall_bpr,
            sections,
            provenance,
            structure_provenance,
            companion_taxonomy_provenance,
            structure_sources,
        }
    }

    /// Inspects a single cluster using $O(1)$ per-`DeltaOp::Match` difference-array column profiles,
    /// completely eliminating full `.a3m` string allocation.
    pub fn inspect_cluster(
        &self,
        selector: ClusterSelector<'_>,
        top_k_cols: usize,
    ) -> anyhow::Result<ClusterInspectionDto> {
        self.inspect_cluster_filtered(selector, top_k_cols, None)
    }

    /// Inspects a single cluster (optionally scoped to `candidate_seqs` via a `WHERE` filter or subclade handle)
    /// using $O(1)$ per-`DeltaOp::Match` difference-array column profiles.
    pub fn inspect_cluster_filtered(
        &self,
        selector: ClusterSelector<'_>,
        top_k_cols: usize,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<ClusterInspectionDto> {
        let cluster_id = self.reader.resolve_cluster(selector)?;
        let meta = self
            .reader
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} not found", cluster_id.get()))?;

        let profile = self
            .reader
            .compute_filtered_column_profile(cluster_id, candidate_seqs)?;

        let consensus_preview: String = profile
            .columns
            .iter()
            .take(64)
            .map(|c| char::from(c.dominant_residue.to_ascii_upper()))
            .collect();

        let col_dtos = Self::build_most_conserved_columns(&profile, top_k_cols);
        let taxon_summary = self.collect_cluster_taxon_summary(meta.seq_id_range(), candidate_seqs);
        let meta_index = self.reader.metadata();

        let (family_id, family_name) = match self.reader.family_for_cluster(cluster_id) {
            Some((fid, fname)) => (Some(fid.get()), Some(fname.into_owned())),
            None => (None, None),
        };
        let centroid_seq_id = meta.first_seq_id;
        let (centroid_accession, centroid_description) = SeqId::new(centroid_seq_id)
            .and_then(|sid| meta_index.get_header(sid).ok())
            .unwrap_or_else(|| (format!("seq_{centroid_seq_id}"), String::new()));

        let spatial_conservation = self.compute_cluster_spatial_conservation(cluster_id, &profile);

        Ok(ClusterInspectionDto {
            cluster_id: cluster_id.get(),
            family_id,
            family_name,
            centroid_seq_id,
            centroid_accession,
            centroid_description,
            member_count: taxon_summary.evaluated_member_count,
            centroid_len: meta.centroid_len,
            mean_pct_id: taxon_summary.mean_pct_id,
            distinct_tax_count: taxon_summary.distinct_tax_count,
            neff: profile.neff,
            neff_per_sqrt_len: profile.neff_per_sqrt_len,
            foldability_tier: profile.foldability_tier.as_str().to_owned(),
            most_conserved_columns: col_dtos,
            top_tax_ids: taxon_summary.top_tax_ids,
            consensus_preview,
            spatial_conservation,
        })
    }

    fn build_most_conserved_columns(
        profile: &CladeConservationProfile,
        top_k_cols: usize,
    ) -> Vec<ConservedColumnDto> {
        let denom = profile.matched_seq_count.max(1) as f32;
        let mut col_dtos: Vec<ConservedColumnDto> = profile
            .columns
            .iter()
            .map(|c| {
                let col_idx = c.col_idx.0 as usize;
                let non_gap: u32 = c.top_residues.iter().map(|r| r.count).sum();
                let conservation = if non_gap > 0 {
                    (c.top_residues[0].count as f32) / denom
                } else {
                    0.0
                };
                ConservedColumnDto {
                    col: col_idx,
                    col_1based: c.col_idx.0.saturating_add(1),
                    dominant_residue: char::from(c.dominant_residue.to_ascii_upper()).to_string(),
                    conservation: (conservation * 1000.0).round() / 1000.0,
                    occupancy: (c.occupancy * 1000.0).round() / 1000.0,
                    shannon_entropy_bits: (c.shannon_entropy_bits * 1000.0).round() / 1000.0,
                }
            })
            .collect();

        col_dtos.sort_by(|a, b| {
            b.conservation
                .total_cmp(&a.conservation)
                .then_with(|| b.occupancy.total_cmp(&a.occupancy))
                .then_with(|| a.shannon_entropy_bits.total_cmp(&b.shannon_entropy_bits))
                .then_with(|| a.col.cmp(&b.col))
        });
        col_dtos.truncate(top_k_cols.clamp(1, 64));
        col_dtos
    }

    fn collect_cluster_taxon_summary(
        &self,
        seq_range: core::ops::Range<u32>,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> ClusterTaxonSummary {
        let mut tax_counts: HashMap<TaxId, u64> = HashMap::new();
        let mut sum_pct_id = 0u64;
        let mut evaluated_members = 0u32;
        let meta_index = self.reader.metadata();
        for s_raw in seq_range {
            if candidate_seqs.is_some_and(|bm| !bm.contains(s_raw)) {
                continue;
            }
            if let Some(seq_id) = SeqId::new(s_raw) {
                evaluated_members = evaluated_members.saturating_add(1);
                if let Some(entry) = self.reader.seq_entry(seq_id) {
                    sum_pct_id += u64::from(entry.pct_id_to_centroid);
                }
                if let Some(tax_id) = meta_index.seq_tax_id(seq_id) {
                    *tax_counts.entry(tax_id).or_insert(0) += 1;
                }
            }
        }
        let distinct_tax_count = tax_counts.len();
        let mut top_tax_ids: Vec<TaxonCountDto> = tax_counts
            .into_iter()
            .map(|(t, count)| TaxonCountDto {
                tax_id: t.get(),
                taxon_label: String::new(),
                count,
            })
            .collect();
        top_tax_ids.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.tax_id.cmp(&b.tax_id)));
        top_tax_ids.truncate(10);
        for entry in &mut top_tax_ids {
            if let Some(tid) = TaxId::new(entry.tax_id) {
                entry.taxon_label = meta_index.taxon_display_label(tid);
            }
        }
        let mean_pct_id = if evaluated_members > 0 {
            sum_pct_id / u64::from(evaluated_members)
        } else {
            100
        };
        ClusterTaxonSummary {
            evaluated_member_count: evaluated_members,
            mean_pct_id,
            distinct_tax_count,
            top_tax_ids,
        }
    }

    fn compute_cluster_spatial_conservation(
        &self,
        cluster_id: ClusterId,
        profile: &CladeConservationProfile,
    ) -> Option<pvault_3d::SpatialConservationSummaryDto> {
        let sid = self.first_3d_seq_in_cluster(cluster_id)?;
        let residues = self.reader.decode_sequence(sid).ok()?;
        let resolved_3d = self
            .resolve_sequence_ensemble_3d(sid, &residues, DEFAULT_HINGE_AMPLITUDE_RAD)
            .ok()?;
        let atoms0 = resolved_3d
            .ensemble
            .state0
            .reconstruct_full(&residues)
            .ok()?;
        let col_entropies: Vec<f32> = profile
            .columns
            .iter()
            .map(|c| c.shannon_entropy_bits)
            .collect();
        let (_, summary) =
            pvault_3d::compute_spatial_conservation_and_hse(&atoms0, Some(&col_entropies));
        Some(summary)
    }
}

struct ClusterTaxonSummary {
    evaluated_member_count: u32,
    mean_pct_id: u64,
    distinct_tax_count: usize,
    top_tax_ids: Vec<TaxonCountDto>,
}

#[cfg(test)]
mod tests;
