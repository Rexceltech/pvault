//! PROSITE Bit-Parallel Motif Scanning & Interactive Cluster Facet Filtering (`pvault_query::reader::motif_and_facet_search`).
//!
//! Provides zero-I/O Section 2B (`SoaBiophysics`) prefiltered centroid motif scanning,
//! lazy Section 5 delta-block member motif verification, and `< 1 ms` `RoaringBitmap`
//! + `RawSeqEntry` cluster facet filtering.

use crate::prosite::{
    MotifSpan, MotifTopologyImplication, PrositePattern, query_prosite_candidate_clusters,
};
use pvault_codec::delta_codec::{DeltaDecodeContext, decode_record_to_sequence_with_lut_into};
use pvault_core::biophysics::{SoaBiophysView, TopologyComponentMask};
use pvault_core::packed::packed_5bit_byte_len;
use pvault_core::types::{
    BiophysicsColumnId, ClusterId, ClusterMemberRole, LengthBucket, PercentageRange, SeqId,
    SequenceTermini, TaxId,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::metadata::MonotonicRunBitmap;
use pvault_storage::reader::{TerminiScanFilter, VaultReader};
use rayon::prelude::*;
use roaring::RoaringBitmap;

/// PROSITE motif scanning scope (`1 byte`, non-zero niche: `size_of::<Option<PrositeScanMode>>() == 1`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum PrositeScanMode {
    /// Fast zero-I/O scan over 5-bit packed cluster centroids in Section 3 (`CentroidArena`),
    /// returning strictly matching centroid `SeqId`s without expanding cluster members.
    CentroidFast = 1,
    /// Deep member-level scan across decoded sequences in a cluster (default).
    #[default]
    DeepClusterMembers = 2,
}

const _: () = assert!(core::mem::size_of::<Option<PrositeScanMode>>() == 1);

/// Member-level PROSITE motif match with 1-based inclusive [`MotifSpan`] coordinates.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PrositeMemberHit {
    pub seq_id: SeqId,
    pub cluster_id: ClusterId,
    pub spans: Vec<MotifSpan>,
}

/// Interactive facet predicate for The Construct & Homolog Workbench.
/// Evaluates in `< 1 ms` using `RoaringBitmap` intersections + zero-I/O `RawSeqEntry` scans.
#[derive(Clone, Debug)]
pub struct ClusterFacetFilter<'a> {
    pub tax_ids: &'a [TaxId],
    pub exclude_tax_ids: &'a [TaxId],
    pub length_buckets: &'a [LengthBucket],
    pub pct_id: PercentageRange,
    pub coverage: PercentageRange,
    pub seq_len_range: Option<core::ops::RangeInclusive<u16>>,
    pub candidate_seqs: Option<&'a RoaringBitmap>,
}

impl Default for ClusterFacetFilter<'_> {
    fn default() -> Self {
        Self {
            tax_ids: &[],
            exclude_tax_ids: &[],
            length_buckets: &[],
            pct_id: PercentageRange::ALL,
            coverage: PercentageRange::ALL,
            seq_len_range: None,
            candidate_seqs: None,
        }
    }
}

impl ClusterFacetFilter<'_> {
    /// Returns `true` when no facet, percentage range, length range, or candidate bitmap constraint is active.
    #[inline]
    #[must_use]
    pub fn is_unconstrained(&self) -> bool {
        self.tax_ids.is_empty()
            && self.exclude_tax_ids.is_empty()
            && self.length_buckets.is_empty()
            && self.pct_id.is_unconstrained()
            && self.coverage.is_unconstrained()
            && self.seq_len_range.is_none()
            && self.candidate_seqs.is_none()
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum CentroidScanOutputMode {
    ExpandClusterMembers,
    CentroidSeqIdOnly,
}

impl CentroidScanOutputMode {
    #[inline]
    const fn expands_cluster_members(self) -> bool {
        matches!(self, Self::ExpandClusterMembers)
    }
}

#[derive(Copy, Clone)]
pub(super) struct CentroidSoaPrefilter<'a> {
    min_len_u16: u16,
    max_len_u16: u16,
    min_cys_u8: u8,
    max_cys_u8: u8,
    min_pro_u8: u8,
    max_pro_u8: u8,
    min_trp_tyr_u8: u8,
    max_trp_tyr_u8: u8,
    cys_col: Option<&'a [u8]>,
    pro_col: Option<&'a [u8]>,
    trp_tyr_col: Option<&'a [u8]>,
    hydro_col: Option<(&'a [u8], &'a [u8], [u8; 32])>,
    topology_col: Option<(&'a [u8], [u64; 4])>,
}

impl<'a> CentroidSoaPrefilter<'a> {
    pub(super) fn new(
        view: &'a pvault_storage::format::PinnedIndexView<'a>,
        pattern: &'a PrositePattern,
    ) -> Self {
        let comp = pattern.composition_bounds();
        let min_len_u16 = comp.min_len;
        let max_len_u16 = comp.max_len.unwrap_or(u16::MAX);
        let min_cys_u8 = u8::try_from(comp.min_cys.min(255)).unwrap_or(u8::MAX);
        let max_cys_u8 = comp
            .max_cys
            .and_then(|v| u8::try_from(v).ok())
            .unwrap_or(u8::MAX);
        let min_pro_u8 = u8::try_from(comp.min_pro.min(255)).unwrap_or(u8::MAX);
        let max_pro_u8 = comp
            .max_pro
            .and_then(|v| u8::try_from(v).ok())
            .unwrap_or(u8::MAX);
        let min_trp_tyr_u8 = u8::try_from(comp.min_trp_tyr.min(255)).unwrap_or(u8::MAX);
        let max_trp_tyr_u8 = comp
            .max_trp_tyr
            .and_then(|v| u8::try_from(v).ok())
            .unwrap_or(u8::MAX);
        let soa = view.soa_biophys();
        let cys_col = (min_cys_u8 > 0 || max_cys_u8 < u8::MAX)
            .then(|| soa.map(|s| s.column(BiophysicsColumnId::CysCount)))
            .flatten();
        let pro_col = (min_pro_u8 > 0 || max_pro_u8 < u8::MAX)
            .then(|| soa.map(|s| s.column(BiophysicsColumnId::ProCount)))
            .flatten();
        let trp_tyr_col = (min_trp_tyr_u8 > 0 || max_trp_tyr_u8 < u8::MAX)
            .then(|| soa.map(|s| s.column(BiophysicsColumnId::TrpTyrCount)))
            .flatten();
        let hydro_col = (comp.min_max_hydro_19_no_wy_tenths > 0
            || comp.min_max_hydro_19_tenths > 0)
            .then(|| {
                let s = soa?;
                let mut req_biased_by_wy = [1u8; 32];
                for (w, slot) in req_biased_by_wy.iter_mut().enumerate() {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "w is bounded by 0..32, which fits in u8"
                    )]
                    if let Some(q) = comp.required_min_hydro_19_q(w as u8) {
                        *slot = q.cast_unsigned() ^ 0x80;
                    }
                }
                (req_biased_by_wy[0] > 1).then(|| {
                    (
                        s.column(BiophysicsColumnId::MaxHydropathyWindow19),
                        s.column(BiophysicsColumnId::TrpTyrCount),
                        req_biased_by_wy,
                    )
                })
            })
            .flatten();
        let curated_sp =
            (view.header().flags & pvault_storage::format::VAULT_FLAG_CURATED_SIGNAL_PEPTIDE) != 0;
        let effective_topo_imp = if curated_sp
            && matches!(
                comp.topology_implication,
                MotifTopologyImplication::MatureTm
            ) {
            MotifTopologyImplication::SignalPeptideOrTm
        } else {
            comp.topology_implication
        };
        let topology_col = match effective_topo_imp {
            MotifTopologyImplication::None => None,
            MotifTopologyImplication::SignalPeptideOrTm => soa.map(|s| {
                let mut mask = TopologyComponentMask::REQUIRE_SP_OR_TM;
                if comp.max_len.is_some_and(|l| l < 35) {
                    mask = mask.intersect(TopologyComponentMask {
                        sp_mask2: 0b01,
                        ..TopologyComponentMask::ALL
                    });
                }
                let (lut, _) = mask.to_lut256();
                (s.column(BiophysicsColumnId::Topology), lut)
            }),
            MotifTopologyImplication::MatureTm => soa.map(|s| {
                let mask = TopologyComponentMask {
                    tm_mask16: !1,
                    ..TopologyComponentMask::ALL
                };
                let (lut, _) = mask.to_lut256();
                (s.column(BiophysicsColumnId::Topology), lut)
            }),
        };
        Self {
            min_len_u16,
            max_len_u16,
            min_cys_u8,
            max_cys_u8,
            min_pro_u8,
            max_pro_u8,
            min_trp_tyr_u8,
            max_trp_tyr_u8,
            cys_col,
            pro_col,
            trp_tyr_col,
            hydro_col,
            topology_col,
        }
    }

    #[inline]
    pub(super) const fn matches_len(&self, len: u16) -> bool {
        len >= self.min_len_u16 && len <= self.max_len_u16
    }

    #[inline]
    pub(super) fn passes(&self, first_seq_id: u32, len: u16) -> bool {
        if !self.matches_len(len) {
            return false;
        }
        let idx = first_seq_id as usize;
        if let Some(col) = self.cys_col
            && col
                .get(idx)
                .is_some_and(|&v| v < self.min_cys_u8 || v > self.max_cys_u8)
        {
            return false;
        }
        if let Some(col) = self.pro_col
            && col
                .get(idx)
                .is_some_and(|&v| v < self.min_pro_u8 || v > self.max_pro_u8)
        {
            return false;
        }
        if let Some(col) = self.trp_tyr_col
            && col
                .get(idx)
                .is_some_and(|&v| v < self.min_trp_tyr_u8 || v > self.max_trp_tyr_u8)
        {
            return false;
        }
        if let Some((h_col, wy_col, ref req_lut)) = self.hydro_col
            && let (Some(&h_biased), Some(&wy)) = (h_col.get(idx), wy_col.get(idx))
            && h_biased < req_lut[(wy as usize).min(31)]
        {
            return false;
        }
        if let Some((topo_col, ref lut)) = self.topology_col
            && let Some(&b) = topo_col.get(idx)
            && ((lut[usize::from(b >> 6)] >> (b & 63)) & 1) == 0
        {
            return false;
        }
        true
    }
}

#[derive(Copy, Clone)]
pub(super) struct CentroidMotifScanner<'a> {
    view: &'a pvault_storage::format::PinnedIndexView<'a>,
    soa: Option<SoaBiophysView<'a>>,
    bypass_termini_check: bool,
    arena: &'a [u8],
    pattern: &'a PrositePattern,
    candidate_seqs: Option<&'a RoaringBitmap>,
    mode: CentroidScanOutputMode,
    prefilter: CentroidSoaPrefilter<'a>,
}

impl<'a> CentroidMotifScanner<'a> {
    pub(super) fn new(
        view: &'a pvault_storage::format::PinnedIndexView<'a>,
        pattern: &'a PrositePattern,
        candidate_seqs: Option<&'a RoaringBitmap>,
        mode: CentroidScanOutputMode,
        bypass_termini_check: bool,
    ) -> Self {
        Self {
            view,
            soa: (!bypass_termini_check)
                .then(|| view.soa_biophys())
                .flatten(),
            bypass_termini_check,
            arena: view.centroid_aa_arena(),
            pattern,
            candidate_seqs,
            mode,
            prefilter: CentroidSoaPrefilter::new(view, pattern),
        }
    }

    #[inline]
    fn test_centroid_at(&self, off: usize, len: u16, first_seq_id: u32) -> bool {
        if !self.prefilter.passes(first_seq_id, len) {
            return false;
        }
        let aa_bytes = packed_5bit_byte_len(len as usize);
        let Some(slice) = self.arena.get(off..off + aa_bytes) else {
            return false;
        };
        if self.bypass_termini_check {
            self.pattern.is_match_packed(slice, len)
        } else {
            let termini = self.soa.as_ref().map_or(SequenceTermini::NONE, |s| {
                s.seq_termini(first_seq_id as usize)
            });
            self.pattern
                .is_match_packed_with_termini(slice, len, termini)
        }
    }

    pub(super) fn scan_syncmer_shortlist(&self, shortlist: &[usize]) -> RoaringBitmap {
        if shortlist.is_empty() {
            return RoaringBitmap::new();
        }
        let expand = self.mode.expands_cluster_members();
        let mut out = shortlist
            .par_chunks(1024)
            .map(|cid_chunk| {
                let mut local_bm = MonotonicRunBitmap::new();
                for &c_idx in cid_chunk {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "c_idx fits in u32 ClusterId"
                    )]
                    let Some(cid) = ClusterId::new(c_idx as u32) else {
                        continue;
                    };
                    let Some(meta) = self.view.cluster_meta(cid) else {
                        continue;
                    };
                    if !expand
                        && let Some(filter_bm) = self.candidate_seqs
                        && !filter_bm.contains(meta.first_seq_id)
                    {
                        continue;
                    }
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "64-bit centroid_data_offset maps directly into 64-bit CentroidArena slice"
                    )]
                    let off = meta.centroid_data_offset as usize;
                    if self.test_centroid_at(off, meta.centroid_len, meta.first_seq_id) {
                        if expand {
                            local_bm.push_monotonic_range(meta.seq_id_range());
                        } else {
                            local_bm.push_monotonic(meta.first_seq_id);
                        }
                    }
                }
                local_bm.into_bitmap()
            })
            .reduce(
                RoaringBitmap::new,
                pvault_storage::reader::merge_disjoint_roaring_pair,
            );
        if expand && let Some(filter_bm) = self.candidate_seqs {
            out &= filter_bm;
        }
        out
    }

    pub(super) fn scan_chunk(&self, start_c: usize, end_c: usize) -> RoaringBitmap {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "start_c and end_c fit in u32 ClusterId"
        )]
        if let Some(filter_bm) = self.candidate_seqs
            && let (Some(first_cid), Some(last_cid)) = (
                ClusterId::new(start_c as u32),
                ClusterId::new((end_c - 1) as u32),
            )
        {
            let chunk_seq_start = self.view.cluster_seq_id_range(first_cid).start;
            let chunk_seq_end = self.view.cluster_seq_id_range(last_cid).end;
            if filter_bm.range_cardinality(chunk_seq_start..chunk_seq_end) == 0 {
                return RoaringBitmap::new();
            }
        }

        let mut local_bm = MonotonicRunBitmap::new();
        let num_multi_clusters = self.view.num_multi_clusters();
        let multi_end_c = end_c.min(num_multi_clusters);
        if start_c < multi_end_c {
            self.scan_range_a_slice(
                start_c,
                self.view.clusters().subslice(start_c..multi_end_c),
                &mut local_bm,
            );
        }
        let single_start_c = start_c.max(num_multi_clusters);
        if single_start_c < end_c {
            self.scan_range_b_slice(single_start_c, end_c, &mut local_bm);
        }
        local_bm.into_bitmap()
    }

    fn scan_range_a_slice(
        &self,
        start_c: usize,
        cluster_slice: pvault_storage::format::ClusterDirView<'_>,
        local_bm: &mut MonotonicRunBitmap,
    ) {
        if cluster_slice.is_empty() {
            return;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "start_c fits in u32 ClusterId and 64-bit offset maps into CentroidArena slice"
        )]
        let mut running_off = ClusterId::new(start_c as u32)
            .and_then(|cid| self.view.canonical_seq_offset(cid))
            .unwrap_or(0) as usize;
        let expand = self.mode.expands_cluster_members();
        for rel_c in 0..cluster_slice.len() {
            let hot_meta = cluster_slice.hot_meta_at(rel_c);
            let len = hot_meta.centroid_len;
            let off = running_off;
            running_off += packed_5bit_byte_len(len as usize);
            if !self.prefilter.matches_len(len) {
                continue;
            }
            let first_seq_id = hot_meta.first_seq_id;
            let seq_range = hot_meta.seq_id_range();
            if let Some(filter_bm) = self.candidate_seqs {
                let has_cand = if expand {
                    filter_bm.range_cardinality(seq_range.clone()) > 0
                } else {
                    filter_bm.contains(first_seq_id)
                };
                if !has_cand {
                    continue;
                }
            }
            if self.test_centroid_at(off, len, first_seq_id) {
                if expand {
                    local_bm.push_monotonic_range(seq_range);
                } else {
                    local_bm.push_monotonic(first_seq_id);
                }
            }
        }
    }

    fn scan_range_b_slice(
        &self,
        single_start_c: usize,
        end_c: usize,
        local_bm: &mut MonotonicRunBitmap,
    ) {
        let num_multi_clusters = self.view.num_multi_clusters();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "multi_member_seq_end fits in usize on 64-bit host"
        )]
        let multi_member_seq_end = self.view.header().multi_member_seq_end as usize;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "single_start_c fits in u32 ClusterId and 64-bit offset maps into slice"
        )]
        let mut running_off = ClusterId::new(single_start_c as u32)
            .and_then(|cid| self.view.canonical_seq_offset(cid))
            .unwrap_or(0) as usize;
        let start_seq_idx = multi_member_seq_end + (single_start_c - num_multi_clusters);
        let end_seq_idx = multi_member_seq_end + (end_c - num_multi_clusters);
        let Some(singleton_lens) = self.view.seq_lens().get(start_seq_idx..end_seq_idx) else {
            return;
        };
        for (rel, &len) in singleton_lens.iter().enumerate() {
            let off = running_off;
            running_off += packed_5bit_byte_len(len as usize);
            if !self.prefilter.matches_len(len) {
                continue;
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "SeqDir count is bounded by u32::MAX"
            )]
            let first_seq_id = (start_seq_idx + rel) as u32;
            if let Some(filter_bm) = self.candidate_seqs
                && !filter_bm.contains(first_seq_id)
            {
                continue;
            }
            if self.test_centroid_at(off, len, first_seq_id) {
                local_bm.push_monotonic(first_seq_id);
            }
        }
    }
}

pub(super) fn scan_centroids_prosite_with_mode<S: VaultStorage>(
    reader: &VaultReader<S>,
    pattern: &PrositePattern,
    candidate_seqs: Option<&RoaringBitmap>,
    mode: CentroidScanOutputMode,
) -> RoaringBitmap {
    let view = reader.index_view();
    let total_clusters = view.num_clusters();
    let total_seqs = view.header().num_seqs;
    if total_clusters == 0 || total_seqs == 0 {
        return RoaringBitmap::new();
    }
    let col_stats = reader.column_stats();
    let (req_n, req_c) = pattern.required_termini_for_any_branch();
    if (req_n && col_stats.is_zero_n_term_intact()) || (req_c && col_stats.is_zero_c_term_intact())
    {
        return RoaringBitmap::new();
    }
    let any_branch_n = pattern
        .branches()
        .iter()
        .any(|b| b.anchors().is_n_anchored());
    let any_branch_c = pattern
        .branches()
        .iter()
        .any(|b| b.anchors().is_c_anchored());
    let bypass_termini_check = (!any_branch_n || col_stats.is_all_n_term_intact(total_seqs))
        && (!any_branch_c || col_stats.is_all_c_term_intact(total_seqs));
    let scanner =
        CentroidMotifScanner::new(&view, pattern, candidate_seqs, mode, bypass_termini_check);

    let mut out = if let Some(syncmer_view) = view.syncmer_index()
        && let Some(shortlist) =
            query_prosite_candidate_clusters(syncmer_view, pattern, &view, candidate_seqs)
    {
        scanner.scan_syncmer_shortlist(&shortlist)
    } else {
        let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
        let chunk_len = total_clusters.div_ceil(target_chunks).max(256);
        let mut scanned = {
            let _seq_guard = reader.scoped_sequential_centroids();
            let num_chunks = total_clusters.div_ceil(chunk_len);
            (0..num_chunks)
                .into_par_iter()
                .map(|chunk_idx| {
                    let start_c = chunk_idx * chunk_len;
                    let end_c = (start_c + chunk_len).min(total_clusters);
                    scanner.scan_chunk(start_c, end_c)
                })
                .reduce(
                    RoaringBitmap::new,
                    pvault_storage::reader::merge_disjoint_roaring_pair,
                )
        };
        if mode.expands_cluster_members()
            && let Some(filter_bm) = candidate_seqs
        {
            scanned &= filter_bm;
        }
        scanned
    };

    if mode.expands_cluster_members() && !out.is_empty() && (req_n || req_c) {
        let mut tf = TerminiScanFilter::FULL;
        if req_n {
            tf = tf.require_n_intact(true);
        }
        if req_c {
            tf = tf.require_c_intact(true);
        }
        let simplified = tf.simplify_with_vault_stats(col_stats, total_seqs);
        if simplified.is_active() {
            out = reader.scan_termini_bitmap(Some(&out), simplified);
        }
    }
    out
}

pub(super) fn scan_centroids_prosite<S: VaultStorage>(
    reader: &VaultReader<S>,
    pattern: &PrositePattern,
    candidate_seqs: Option<&RoaringBitmap>,
) -> RoaringBitmap {
    scan_centroids_prosite_with_mode(
        reader,
        pattern,
        candidate_seqs,
        CentroidScanOutputMode::ExpandClusterMembers,
    )
}

pub(super) fn scan_centroid_seq_ids_prosite<S: VaultStorage>(
    reader: &VaultReader<S>,
    pattern: &PrositePattern,
    candidate_seqs: Option<&RoaringBitmap>,
) -> RoaringBitmap {
    scan_centroids_prosite_with_mode(
        reader,
        pattern,
        candidate_seqs,
        CentroidScanOutputMode::CentroidSeqIdOnly,
    )
}

pub(super) fn scan_cluster_members_prosite<S: VaultStorage>(
    reader: &VaultReader<S>,
    cluster_id: ClusterId,
    pattern: &PrositePattern,
    candidate_seqs: Option<&RoaringBitmap>,
) -> anyhow::Result<Vec<PrositeMemberHit>> {
    let view = reader.index_view();
    let meta = view
        .cluster_meta(cluster_id)
        .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))?;
    let profile = reader.unpack_centroid_profile(cluster_id)?;
    let centroid_termini = SeqId::new(meta.first_seq_id)
        .map_or(SequenceTermini::NONE, |sid| reader.seq_termini_at(sid));
    let centroid_spans = pattern.find_all_spans(
        pvault_core::types::PolypeptideSlice::with_termini(&profile.residues, centroid_termini),
    );

    let mut block_bytes: Option<bytes::Bytes> = None;
    let mut hits = Vec::new();
    let mut seq_buf = Vec::with_capacity(usize::from(meta.centroid_len) + 64);

    for raw_id in meta.seq_id_range() {
        if let Some(bm) = candidate_seqs
            && !bm.contains(raw_id)
        {
            continue;
        }
        let Some(seq_id) = SeqId::new(raw_id) else {
            continue;
        };
        let Some((entry, role)) = view.resolve_cluster_member(cluster_id, &meta, seq_id) else {
            continue;
        };
        match role {
            ClusterMemberRole::Centroid => {
                if !centroid_spans.is_empty() {
                    hits.push(PrositeMemberHit {
                        seq_id,
                        cluster_id,
                        spans: centroid_spans.clone(),
                    });
                }
            }
            ClusterMemberRole::DeltaRecord { .. } => {
                let block = if let Some(b) = &block_bytes {
                    b
                } else {
                    let extent = meta
                        .delta_extent()
                        .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
                    let fetched = reader.storage().fetch_extent(extent)?;
                    block_bytes.insert(fetched)
                };
                let Some(rec) = role.slice_from_block(block) else {
                    continue;
                };
                let ctx = DeltaDecodeContext {
                    tables: &view.header().global_rans_cdfs,
                    luts: reader.decode_luts(),
                    centroid: &profile.residues,
                    col_entropy_bins: &profile.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                seq_buf.clear();
                if decode_record_to_sequence_with_lut_into(&ctx, rec, &mut seq_buf).is_err() {
                    continue;
                }
                let spans =
                    pattern.find_all_spans(pvault_core::types::PolypeptideSlice::with_termini(
                        &seq_buf,
                        reader.seq_termini_at(seq_id),
                    ));
                if !spans.is_empty() {
                    hits.push(PrositeMemberHit {
                        seq_id,
                        cluster_id,
                        spans,
                    });
                }
            }
        }
    }
    Ok(hits)
}

pub(super) fn filter_cluster_members<S: VaultStorage>(
    reader: &VaultReader<S>,
    cluster_id: ClusterId,
    filter: &ClusterFacetFilter<'_>,
) -> anyhow::Result<RoaringBitmap> {
    let view = reader.index_view();
    let meta = view
        .cluster_meta(cluster_id)
        .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))?;
    let seq_range = meta.seq_id_range();

    let mut candidates = RoaringBitmap::new();
    pvault_storage::metadata::insert_range_non_run(&mut candidates, seq_range.start, seq_range.end);

    if let Some(cand_bm) = filter.candidate_seqs {
        candidates &= cand_bm;
        if candidates.is_empty() {
            return Ok(candidates);
        }
    }

    if !filter.tax_ids.is_empty() {
        let mut tax_union = RoaringBitmap::new();
        for &tax_id in filter.tax_ids {
            if let Some(bm) = reader.metadata().bitmap_for_tax(tax_id) {
                tax_union |= bm;
            }
        }
        candidates &= tax_union;
        if candidates.is_empty() {
            return Ok(candidates);
        }
    }

    if !filter.exclude_tax_ids.is_empty() {
        for &excl_tax in filter.exclude_tax_ids {
            if let Some(bm) = reader.metadata().bitmap_for_tax(excl_tax) {
                candidates -= bm;
            }
        }
        if candidates.is_empty() {
            return Ok(candidates);
        }
    }

    if !filter.length_buckets.is_empty() {
        let mut len_union = RoaringBitmap::new();
        for &lb in filter.length_buckets {
            len_union |= reader.metadata().bitmap_for_length_bucket(lb);
        }
        candidates &= len_union;
        if candidates.is_empty() {
            return Ok(candidates);
        }
    }

    let needs_entry_scan = !filter.pct_id.is_unconstrained()
        || !filter.coverage.is_unconstrained()
        || filter.seq_len_range.is_some();

    if !needs_entry_scan {
        return Ok(candidates);
    }

    let mut refined = MonotonicRunBitmap::new();
    for raw_id in candidates {
        let Some(seq_id) = SeqId::new(raw_id) else {
            continue;
        };
        let Some(entry) = view.seq_entry_in_cluster(cluster_id, meta.first_seq_id, seq_id) else {
            continue;
        };
        if !filter.pct_id.contains_raw(entry.pct_id_to_centroid)
            || !filter.coverage.contains_raw(entry.cov_to_centroid)
        {
            continue;
        }
        if let Some(ref len_rng) = filter.seq_len_range
            && !len_rng.contains(&entry.seq_len)
        {
            continue;
        }
        refined.push_monotonic(raw_id);
    }

    Ok(refined.into_bitmap())
}

#[cfg(test)]
mod tests {
    use super::{ClusterFacetFilter, PrositeScanMode};

    #[test]
    fn cluster_facet_filter_default_is_unconstrained() {
        let default_filter = ClusterFacetFilter::default();
        assert!(default_filter.is_unconstrained());

        let constrained = ClusterFacetFilter {
            seq_len_range: Some(10..=200),
            ..ClusterFacetFilter::default()
        };
        assert!(!constrained.is_unconstrained());
        assert_eq!(
            PrositeScanMode::default(),
            PrositeScanMode::DeepClusterMembers
        );
    }
}
