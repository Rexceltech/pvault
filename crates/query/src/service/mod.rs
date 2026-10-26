//! Unified Canonical Query Service (`pvault_query::service`).
//!
//! Consolidates read/query orchestration across REST (`/api/v1/*`, `/ticket/*`), MCP, and CLI
//! behind strongly-typed, niche-optimized domain structs and closed sum types.

pub mod colabfold;
pub mod discovery;
pub mod dto;
pub mod structure3d;

pub use crate::p3d::{P3dStructuralQueryInput, P3dStructuralSearchHitDto};
pub use crate::reader::PrositeScanMode;
pub use colabfold::ColabFoldArchiveBundle;
pub use discovery::{
    federated_lookup, federated_resolve_domain_architecture, federated_search_3di_by_query_str,
    federated_search_homologs, federated_search_prosite,
};
pub use dto::{
    ClusterInspectionDto, ConformationComparisonDto, ConformationFilter, ConservedColumnDto,
    DEFAULT_HINGE_AMPLITUDE_RAD, FederatedDedupMode, Geometry3dQuery, Geometry3dReportDto,
    HomologClusterHitDto, HomologSearchDto, InspectSelector, LengthWindow, MAX_CONTACT_PAIRS,
    Measure3dTarget, MetadataFilterReport, MetadataFilterSpec, MetadataFilterSummaryDto,
    MotifSpanDto, PrositeSampleHitDto, PrositeSearchDto, ResidueContactMeasurementDto,
    ResidueContactQuery, SearchResultWithBitmap, SequenceLookupRecordDto, StoredEnsemble3D,
    TaxonCountDto, VaultOverviewDto, VaultSectionDto,
};

use crate::backend::VaultStorage;
use crate::p3d::{CrossTableJoinKey, LocalP3dMmapStorage, StructureVaultReader};
use crate::reader::{CentroidProfile, ClusterSelector, VaultConservationExt, VaultReader};
use bytes::Bytes;
use core::num::NonZeroU32;
use pvault_core::types::{
    ClusterId, DatasetProvenance, LengthBucket, Residue, SectionKind, SeqHash64, SeqId, TaxId,
};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

/// Canonical query service wrapping `Arc<VaultReader<S>>` and an optional orthogonal `.p3d`
/// `StructureVaultReader`.
pub struct VaultService<S: VaultStorage> {
    reader: Arc<VaultReader<S>>,
    structure_vault: Option<Arc<StructureVaultReader<LocalP3dMmapStorage>>>,
    /// Optional auxiliary environmental `.pvault` readers (`colabfold_envdb_202108.pvault`) for parallel `ColabFold` synthesis.
    env_vaults: Vec<Arc<VaultReader<S>>>,
    /// Lazily populated `(p3d_acc_matches, p3d_chain_lengths)` bitmaps for `.p3d <-> .pvault` joins.
    p3d_join_cache: Arc<OnceLock<(RoaringBitmap, RoaringBitmap)>>,
}

impl<S: VaultStorage> Clone for VaultService<S> {
    fn clone(&self) -> Self {
        Self {
            reader: Arc::clone(&self.reader),
            structure_vault: self.structure_vault.as_ref().map(Arc::clone),
            env_vaults: self.env_vaults.clone(),
            p3d_join_cache: Arc::clone(&self.p3d_join_cache),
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

    /// Attaches a shared `(p3d_acc_matches, p3d_chain_lengths)` join bitmap cache (`OnceLock`) across requests.
    #[must_use]
    pub fn with_shared_join_cache(
        mut self,
        cache: Arc<OnceLock<(RoaringBitmap, RoaringBitmap)>>,
    ) -> Self {
        self.p3d_join_cache = cache;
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

    fn evaluate_phase1_bitmap(
        &self,
        spec: &MetadataFilterSpec<'_>,
        resolved_family_id: Option<pvault_core::types::FamilyId>,
    ) -> RoaringBitmap {
        let num_seqs = self.reader.metadata().num_seqs();
        let has_3d_quality_pred = spec.min_plddt.is_some()
            || spec.max_resolution.is_some()
            || spec.structure_source.is_some()
            || spec.min_conformations.is_some();
        let has_entry_pred =
            spec.length_window.is_some() || spec.conformation.is_some() || has_3d_quality_pred;

        let mut bm = match (
            spec.tax_id.is_some() || resolved_family_id.is_some() || spec.length_bucket.is_some(),
            spec.base_bitmap,
        ) {
            (false, Some(base)) => {
                let mut b = base.clone();
                Self::clamp_bitmap_to_vault(&mut b, num_seqs);
                b
            }
            (_, maybe_base) => {
                let mut b = self.reader.filter_metadata(
                    spec.tax_id,
                    resolved_family_id,
                    spec.length_bucket,
                );
                if let Some(base) = maybe_base {
                    b &= base;
                }
                b
            }
        };

        if let Some(species) = spec
            .species_mnemonic
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            bm &= self.reader.metadata().filter_by_species(species);
        }

        for &ex_tid in spec.exclude_tax_ids {
            if let Some(ex_bm) = self.reader.metadata().bitmap_for_tax(ex_tid) {
                bm -= ex_bm;
            }
        }

        if let Some(ex_bm) = spec.exclude_bitmap {
            bm -= ex_bm;
        }

        if let Some(ex_clusters_seed) = spec.exclude_clusters_of_bitmap {
            self.remove_clusters_containing(&mut bm, ex_clusters_seed);
        }

        if has_entry_pred {
            bm = self.refine_bitmap_by_seq_entries(&bm, spec);
        }

        bm
    }

    /// Resolves a [`MetadataFilterSpec`] into an optional candidate `RoaringBitmap` for pre-search pruning.
    ///
    /// Evaluates all positive predicates (`base_bitmap`, `tax_id`, `family_id`/`family_name`, `length_bucket`,
    /// `species_mnemonic`, `length_window`, and `.p3d` structure filters) and all negative exclusions
    /// (`exclude_tax_ids`, `exclude_bitmap`, and `exclude_clusters_of_bitmap`).
    /// Returns `Ok(None)` when no positive or negative restriction is active.
    pub fn resolve_candidate_bitmap(
        &self,
        spec: &MetadataFilterSpec<'_>,
    ) -> anyhow::Result<Option<RoaringBitmap>> {
        let resolved_family_id = match (spec.family_id, spec.family_name) {
            (Some(fid), _) => Some(fid),
            (None, Some(fname)) => {
                let fid = self
                    .reader
                    .resolve_family_name(fname)
                    .ok_or_else(|| anyhow::anyhow!("Unknown family accession '{fname}'"))?;
                Some(fid)
            }
            (None, None) => None,
        };

        let has_index_pred = spec.tax_id.is_some()
            || !spec.exclude_tax_ids.is_empty()
            || spec.species_mnemonic.is_some_and(|s| !s.trim().is_empty())
            || resolved_family_id.is_some()
            || spec.length_bucket.is_some();
        let has_entry_pred = spec.length_window.is_some()
            || spec.conformation.is_some()
            || spec.min_plddt.is_some()
            || spec.max_resolution.is_some()
            || spec.structure_source.is_some()
            || spec.min_conformations.is_some();
        let has_excl_bitmap =
            spec.exclude_bitmap.is_some() || spec.exclude_clusters_of_bitmap.is_some();

        if !has_index_pred && !has_entry_pred && spec.base_bitmap.is_none() && !has_excl_bitmap {
            return Ok(None);
        }

        Ok(Some(self.evaluate_phase1_bitmap(spec, resolved_family_id)))
    }

    /// Executes metadata filtering (including `RM-42` boolean set algebra: `base_bitmap` [`AND`],
    /// `exclude_bitmap` [`NOT`], `exclude_clusters_of_bitmap` [cluster-level `NOT`], and `union_bitmap` [`OR`],
    /// plus `LengthWindow`, `ConformationFilter`, `.p3d` structural predicates, `species_mnemonic`, and
    /// `exclude_tax_ids`) and computes length-bucket and $O(K_{\text{taxa}})$ top-taxon histograms in a single pass.
    pub fn filter_metadata_with_summary(
        &self,
        spec: &MetadataFilterSpec<'_>,
    ) -> anyhow::Result<MetadataFilterReport> {
        let resolved_family_id = match (spec.family_id, spec.family_name) {
            (Some(fid), _) => Some(fid),
            (None, Some(fname)) => {
                let fid = self
                    .reader
                    .resolve_family_name(fname)
                    .ok_or_else(|| anyhow::anyhow!("Unknown family_name: {fname}"))?;
                Some(fid)
            }
            (None, None) => None,
        };

        let num_seqs = self.reader.metadata().num_seqs();
        let has_3d_quality_pred = spec.min_plddt.is_some()
            || spec.max_resolution.is_some()
            || spec.structure_source.is_some()
            || spec.min_conformations.is_some();
        let is_large_proteome_p3d = self
            .structure_vault
            .as_ref()
            .is_some_and(|p3d| p3d.index_view().chains().len() > 256);
        let has_base_facets = spec.tax_id.is_some()
            || resolved_family_id.is_some()
            || spec.length_bucket.is_some()
            || spec.base_bitmap.is_some()
            || spec.species_mnemonic.is_some_and(|s| !s.trim().is_empty())
            || !spec.exclude_tax_ids.is_empty()
            || spec.exclude_bitmap.is_some()
            || spec.exclude_clusters_of_bitmap.is_some()
            || spec.length_window.is_some()
            || has_3d_quality_pred;

        let mut bitmap = match (
            has_base_facets || spec.conformation.is_some(),
            spec.union_bitmap,
        ) {
            (false, Some(union_only)) => {
                let mut u = union_only.clone();
                Self::clamp_bitmap_to_vault(&mut u, num_seqs);
                u
            }
            _ => {
                if !has_base_facets
                    && is_large_proteome_p3d
                    && spec.conformation == Some(ConformationFilter::With3dEnsemble)
                    && let Some((acc_bm, _)) = self.p3d_join_bitmaps()
                {
                    acc_bm.clone()
                } else {
                    self.evaluate_phase1_bitmap(spec, resolved_family_id)
                }
            }
        };

        if (has_base_facets || spec.conformation.is_some())
            && let Some(union_bm) = spec.union_bitmap
        {
            bitmap |= union_bm;
            Self::clamp_bitmap_to_vault(&mut bitmap, num_seqs);
        }

        let mut len_buckets = [0u32; LengthBucket::COUNT];
        let meta_index = self.reader.metadata();

        for (b_idx, bucket) in LengthBucket::ALL.iter().enumerate() {
            let bucket_bm = meta_index.bitmap_for_length_bucket(*bucket);
            len_buckets[b_idx] =
                u32::try_from(bitmap.intersection_len(bucket_bm)).unwrap_or(u32::MAX);
        }

        let top_tax_pairs = meta_index.list_tax_counts_for_bitmap(&bitmap, 5);
        let mut top_tax = Vec::with_capacity(top_tax_pairs.len());
        for (tid, taxon_label, count) in top_tax_pairs {
            top_tax.push(TaxonCountDto {
                tax_id: tid.get(),
                taxon_label,
                count: u64::from(count),
            });
        }

        let summary = MetadataFilterSummaryDto {
            matched_seq_count: bitmap.len(),
            length_bucket_histogram: len_buckets,
            top_tax_ids: top_tax,
        };

        Ok(MetadataFilterReport { bitmap, summary })
    }

    fn collect_pvault_matches_for_stem(
        &self,
        cursor: &mut crate::metadata::SortedStemJoinCursor<'_>,
        stem: &str,
        span_len: u16,
        limit: NonZeroU32,
        out: &mut Vec<u32>,
    ) {
        cursor.scan_stem_matches(stem, limit, |stem_entry| {
            let pvault_seq_id = stem_entry.seq_id;
            let Some(entry) = self.reader.seq_entry(pvault_seq_id) else {
                return;
            };
            if entry.seq_len > span_len {
                return;
            }
            let pa = stem_entry.to_domain_query();
            if pa.stem_without_range != stem && pa.bare_accession != stem {
                return;
            }
            if let Some((s1, e1)) = pa.domain_range_1based {
                let dom_len = e1.get().saturating_sub(s1.get()).saturating_add(1);
                if e1.get() > span_len || dom_len != entry.seq_len {
                    return;
                }
            }
            out.push(pvault_seq_id.get());
        });
    }

    fn scan_p3d_secondary_accession_pass(
        &self,
        p3d_meta: &crate::metadata::MetadataIndex,
        chains: &[pvault_core::types::RawP3dChainEntry],
        limit: NonZeroU32,
        out_bm: &mut RoaringBitmap,
    ) {
        const SECONDARY_ORDER_PER_TASK: usize = 8192;
        let pvault_meta = self.reader.metadata();
        let species_presence = pvault_meta.species_namespace_presence();
        let order_len = p3d_meta.family_name_order_len();
        if order_len == 0
            || (matches!(
                species_presence,
                crate::metadata::SpeciesNamespacePresence::Absent
            ) && chains.len() > 256)
        {
            return;
        }
        let sec_tasks = order_len.div_ceil(SECONDARY_ORDER_PER_TASK);
        let sec_matched: Vec<u32> = (0..sec_tasks)
            .into_par_iter()
            .flat_map_iter(|task_idx| {
                let o_start = task_idx * SECONDARY_ORDER_PER_TASK;
                let o_end = (o_start + SECONDARY_ORDER_PER_TASK).min(order_len);
                let mut cursor = crate::metadata::SortedStemJoinCursor::new(pvault_meta);
                let mut local = Vec::new();

                for order_pos in o_start..o_end {
                    let Some((chain_idx_u32, sec)) = p3d_meta.sorted_family_name_at(order_pos)
                    else {
                        continue;
                    };
                    let idx = chain_idx_u32 as usize;
                    if idx >= chains.len()
                        || sec.is_empty()
                        || (matches!(
                            species_presence,
                            crate::metadata::SpeciesNamespacePresence::Absent
                        ) && sec.contains('_'))
                    {
                        continue;
                    }
                    self.collect_pvault_matches_for_stem(
                        &mut cursor,
                        sec,
                        chains[idx].span_len,
                        limit,
                        &mut local,
                    );
                }
                local
            })
            .collect();

        for raw_id in sec_matched {
            out_bm.insert(raw_id);
        }
    }

    fn p3d_join_bitmaps(&self) -> Option<&(RoaringBitmap, RoaringBitmap)> {
        let p3d = self.structure_vault.as_ref()?;
        Some(self.p3d_join_cache.get_or_init(|| {
            const DOMAIN_SCAN_LIMIT: NonZeroU32 = match NonZeroU32::new(512) {
                Some(n) => n,
                None => unreachable!(),
            };
            const PRIMARY_BUCKETS_PER_TASK: usize = 64;

            let p3d_view = p3d.index_view();
            let p3d_meta = p3d.metadata();
            let pvault_meta = self.reader.metadata();
            let chains = p3d_view.chains();
            let uniref100_presence = pvault_meta.uniref100_prefix_presence();

            let mut p3d_chain_lengths = RoaringBitmap::new();
            for chain in chains {
                p3d_chain_lengths.insert(u32::from(chain.span_len));
            }

            // Pass 1: Sorted primary accessions from .p3d acc_bucket_arena
            let p3d_buckets = p3d_meta.bucket_count();
            let primary_tasks = p3d_buckets.div_ceil(PRIMARY_BUCKETS_PER_TASK);
            let mut p3d_acc_matches = RoaringBitmap::new();

            let primary_matched: Vec<u32> = (0..primary_tasks)
                .into_par_iter()
                .flat_map_iter(|task_idx| {
                    let b_start = task_idx * PRIMARY_BUCKETS_PER_TASK;
                    let b_end = (b_start + PRIMARY_BUCKETS_PER_TASK).min(p3d_buckets);
                    let mut cursor = crate::metadata::SortedStemJoinCursor::new(pvault_meta);
                    let mut local = Vec::new();
                    let mut uniref_probe = String::new();

                    for b_idx in b_start..b_end {
                        p3d_meta.for_each_accession_in_bucket(b_idx, |p3d_seq_id, acc| {
                            let idx = p3d_seq_id.get() as usize;
                            if idx >= chains.len() || acc.is_empty() {
                                return;
                            }
                            let span_len = chains[idx].span_len;
                            if matches!(
                                uniref100_presence,
                                crate::metadata::UniRef100PrefixPresence::Present
                            ) {
                                uniref_probe.clear();
                                uniref_probe.push_str("UniRef100_");
                                uniref_probe.push_str(acc);
                                if let Some(sid) = pvault_meta.lookup_accession(&uniref_probe)
                                    && self
                                        .reader
                                        .seq_entry(sid)
                                        .is_some_and(|e| e.seq_len <= span_len)
                                {
                                    local.push(sid.get());
                                }
                            }
                            self.collect_pvault_matches_for_stem(
                                &mut cursor,
                                acc,
                                span_len,
                                DOMAIN_SCAN_LIMIT,
                                &mut local,
                            );
                        });
                    }
                    local
                })
                .collect();

            for raw_id in primary_matched {
                p3d_acc_matches.insert(raw_id);
            }

            // Pass 2: Sorted secondary UniProt entry names from .p3d family_name_order
            self.scan_p3d_secondary_accession_pass(
                p3d_meta,
                chains,
                DOMAIN_SCAN_LIMIT,
                &mut p3d_acc_matches,
            );

            (p3d_acc_matches, p3d_chain_lengths)
        }))
    }

    /// Fast boolean check testing whether `seq_id` has a `.p3d`-linked 3D conformation.
    /// Uses `O(1)` bitmap lookup when `p3d_join_cache` is already initialized, or `O(log N)` binary search otherwise.
    #[must_use]
    pub fn has_3d_for_seq(&self, seq_id: SeqId) -> bool {
        let Some(entry) = self.reader.seq_entry(seq_id) else {
            return false;
        };
        let Some(ref p3d) = self.structure_vault else {
            return false;
        };
        if let Some((acc_bm, _)) = self.p3d_join_cache.get()
            && acc_bm.contains(seq_id.get())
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
        if let Some((acc_bm, _)) = self.p3d_join_cache.get() {
            let range = meta.seq_id_range();
            if acc_bm.range_cardinality(range.clone()) > 0 {
                for raw_id in range {
                    if acc_bm.contains(raw_id)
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

    fn refine_bitmap_by_seq_entries(
        &self,
        bitmap: &RoaringBitmap,
        spec: &MetadataFilterSpec<'_>,
    ) -> RoaringBitmap {
        let has_3d_quality_pred = spec.min_plddt.is_some()
            || spec.max_resolution.is_some()
            || spec.structure_source.is_some()
            || spec.min_conformations.is_some();
        let cached_p3d = if spec.conformation.is_some() || has_3d_quality_pred {
            self.p3d_join_bitmaps()
        } else {
            None
        };
        let is_large_proteome_p3d = self
            .structure_vault
            .as_ref()
            .is_some_and(|p3d| p3d.index_view().chains().len() > 256);

        // Fast O(1) RoaringBitmap algebra when filtering solely by ConformationFilter on a proteome .p3d vault
        if is_large_proteome_p3d
            && !has_3d_quality_pred
            && spec.length_window.is_none()
            && let (Some(conf_filter), Some((acc_bm, _))) = (spec.conformation, cached_p3d)
        {
            return match conf_filter {
                ConformationFilter::With3dEnsemble => bitmap & acc_bm,
                ConformationFilter::Without3dEnsemble => bitmap - acc_bm,
            };
        }

        let mut cluster_cache: Option<(ClusterId, CentroidProfile, Bytes)> = None;
        let mut seq_scratch: Vec<Residue> = Vec::new();
        let mut refined = RoaringBitmap::new();
        for raw_id in bitmap {
            if let Some(seq_id) = SeqId::new(raw_id)
                && let Some(entry) = self.reader.seq_entry(seq_id)
            {
                if let Some(win) = spec.length_window
                    && !win.contains(entry.seq_len)
                {
                    continue;
                }
                if spec.conformation.is_some() || has_3d_quality_pred {
                    let direct_3d = cached_p3d.is_some_and(|(acc_bm, _)| acc_bm.contains(raw_id))
                        || (!is_large_proteome_p3d
                            && self.structure_vault.as_ref().is_some_and(|p3d| {
                                self.reader
                                    .metadata()
                                    .get_accession(seq_id)
                                    .is_ok_and(|acc| {
                                        !p3d.resolve_matching_chain_ids_for_accession(
                                            &acc,
                                            entry.seq_len,
                                        )
                                        .is_empty()
                                    })
                            }));
                    let actual_3d = direct_3d
                        || (!is_large_proteome_p3d
                            && cached_p3d.is_some_and(|(_, len_bm)| {
                                len_bm.contains(u32::from(entry.seq_len))
                            })
                            && self.structure_vault.as_ref().is_some_and(|p3d| {
                                self.reader
                                    .decode_sequence_with_cluster_cache(
                                        seq_id,
                                        &mut cluster_cache,
                                        &mut seq_scratch,
                                    )
                                    .is_ok()
                                    && p3d.contains_join(CrossTableJoinKey::BySeqHash(
                                        SeqHash64::compute(&seq_scratch),
                                    ))
                            }));
                    if let Some(conf_filter) = spec.conformation
                        && !conf_filter.matches(actual_3d)
                    {
                        continue;
                    }
                    if has_3d_quality_pred {
                        if !actual_3d {
                            continue;
                        }
                        if !self.matches_p3d_quality_predicates(
                            seq_id,
                            spec,
                            &mut cluster_cache,
                            &mut seq_scratch,
                        ) {
                            continue;
                        }
                    }
                }
                refined.insert(raw_id);
            }
        }
        refined
    }

    fn matches_p3d_quality_predicates(
        &self,
        seq_id: SeqId,
        spec: &MetadataFilterSpec<'_>,
        cluster_cache: &mut Option<(ClusterId, CentroidProfile, Bytes)>,
        seq_scratch: &mut Vec<Residue>,
    ) -> bool {
        let Some(ref p3d) = self.structure_vault else {
            return false;
        };

        let mut chain_ids = Vec::new();
        let seq_len = self.reader.seq_entry(seq_id).map_or(0, |e| e.seq_len);
        if let Ok(acc) = self.reader.metadata().get_accession(seq_id) {
            chain_ids = p3d.resolve_matching_chain_ids_for_accession(&acc, seq_len);
        }
        if chain_ids.is_empty()
            && self
                .reader
                .decode_sequence_with_cluster_cache(seq_id, cluster_cache, seq_scratch)
                .is_ok()
        {
            chain_ids = p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(
                seq_scratch,
            )));
        }

        let p3d_view = p3d.index_view();
        for cid in chain_ids {
            let Some(chain) = p3d_view.chain_entry(cid) else {
                continue;
            };
            if let Some(min_c) = spec.min_conformations
                && chain.conf_count < min_c.get()
            {
                continue;
            }
            if let Some(max_res) = spec.max_resolution
                && (chain.resolution_hundredths == 0
                    || chain.resolution_hundredths > max_res.hundredths())
            {
                continue;
            }
            let conf_range = chain.conf_id_range();
            let confs = p3d_view.confs();
            let mut conf_ok = true;
            if let Some(state0) = confs.get(conf_range.start as usize) {
                if let Some(min_p) = spec.min_plddt
                    && state0.mean_plddt < min_p.get()
                {
                    conf_ok = false;
                }
                if let Some(src) = spec.structure_source
                    && state0.source() != Some(src)
                {
                    conf_ok = false;
                }
            } else {
                conf_ok = false;
            }
            if conf_ok {
                return true;
            }
        }
        false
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
            let megabytes = (desc.byte_len as f64) / (1024.0 * 1024.0);
            let bits_per_residue = if total_residues > 0 {
                (desc.byte_len as f64 * 8.0) / (total_residues as f64)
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
            (total_bytes as f64 * 8.0) / (total_residues as f64)
        } else {
            0.0
        };

        let total_conformations = self
            .structure_vault
            .as_ref()
            .map_or(0, |p3d| p3d.index_view().header().num_conformations);
        let provenance = self.provenance();
        let structure_provenance = self.structure_vault.as_ref().map(|p3d| p3d.provenance());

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
        }
    }

    /// Inspects a single cluster using $O(1)$ per-`DeltaOp::Match` difference-array column profiles,
    /// completely eliminating full `.a3m` string allocation.
    #[expect(
        clippy::too_many_lines,
        reason = "Cohesive cluster inspection DTO assembly across conservation profile and taxonomy facets"
    )]
    pub fn inspect_cluster(
        &self,
        selector: ClusterSelector<'_>,
        top_k_cols: usize,
    ) -> anyhow::Result<ClusterInspectionDto> {
        let cluster_id = self.reader.resolve_cluster(selector)?;
        let meta = self
            .reader
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} not found", cluster_id.get()))?;

        let profile = self
            .reader
            .compute_filtered_column_profile(cluster_id, None)?;

        let consensus_preview: String = profile
            .columns
            .iter()
            .take(64)
            .map(|c| char::from(c.dominant_residue.to_ascii_upper()))
            .collect();

        let mut col_dtos: Vec<ConservedColumnDto> = profile
            .columns
            .iter()
            .map(|c| {
                let col_idx = c.col_idx.0 as usize;
                let non_gap: u32 = c.top_residues.iter().map(|r| r.count).sum();
                let conservation = if non_gap > 0 {
                    (c.top_residues[0].count as f32) / (profile.matched_seq_count.max(1) as f32)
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
            a.shannon_entropy_bits
                .partial_cmp(&b.shannon_entropy_bits)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.col.cmp(&b.col))
        });
        col_dtos.truncate(top_k_cols.clamp(1, 64));

        let mut tax_counts: HashMap<TaxId, u64> = HashMap::new();
        let mut sum_pct_id = 0u64;
        let meta_index = self.reader.metadata();
        for s_raw in meta.seq_id_range() {
            if let Some(seq_id) = SeqId::new(s_raw) {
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

        let mean_pct_id = if meta.member_count > 0 {
            sum_pct_id / u64::from(meta.member_count)
        } else {
            100
        };

        let (family_id, family_name) = match self.reader.family_for_cluster(cluster_id) {
            Some((fid, fname)) => (Some(fid.get()), Some(fname.into_owned())),
            None => (None, None),
        };
        let centroid_seq_id = meta.first_seq_id;
        let (centroid_accession, centroid_description) = SeqId::new(centroid_seq_id)
            .and_then(|sid| meta_index.get_header(sid).ok())
            .unwrap_or_else(|| (format!("seq_{centroid_seq_id}"), String::new()));

        Ok(ClusterInspectionDto {
            cluster_id: cluster_id.get(),
            family_id,
            family_name,
            centroid_seq_id,
            centroid_accession,
            centroid_description,
            member_count: meta.member_count,
            centroid_len: meta.centroid_len,
            mean_pct_id,
            distinct_tax_count,
            neff: profile.neff,
            neff_per_sqrt_len: profile.neff_per_sqrt_len,
            foldability_tier: profile.foldability_tier.as_str().to_owned(),
            most_conserved_columns: col_dtos,
            top_tax_ids,
            consensus_preview,
        })
    }
}

#[cfg(test)]
mod tests;
