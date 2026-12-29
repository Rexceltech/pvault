//! Multi-Cluster Transitive Member Projection, Overhang Clipping & Diversity Stratification (`pvault_query::colabfold::projection`).

use super::{
    ClonePruneCeiling, ColabFoldFilterMode, compute_stratified_cluster_quotas,
    select_coverage_aware_range_ids, select_strided_slice_ids,
};
#[cfg(test)]
use crate::reader::ExportedA3mRow;
use crate::reader::export::ExportedA3mSlab;
use crate::reader::search::{
    LocalSeedClusterMeta, PssmEnrichmentScope, PssmMemberEnrichConfig, SeedCentroidEntry,
    VaultSearchExt, build_member_enriched_query_pssm, select_strided_indices_pub,
    span_has_column_deficit, spans1_overlap,
};
use crate::reader::{
    ClusterFacetFilter, MsaHeaderFormat, TransitiveClusterHit, TransitiveQueryContext, VaultReader,
};
use bytes::Bytes;
use pvault_core::delta::transcode_to_a3m;
use pvault_core::packed::{packed_5bit_byte_len, unpack_residues_5bit_into};
#[cfg(test)]
use pvault_core::search::compute_projected_a3m_metrics_ascii;
use pvault_core::search::{
    CompositionBiasMode, PssmAlignmentOptions, PssmLocalCentroidSpec, PssmSeedCentroid,
    QscHalfBitsPerColX10, QueryPssmProfile, ScoringMode, SeqAlignmentOptions, SeqLocalCentroidSpec,
    TargetCompBiasMode, align_pssm_local_sw_scratch_target_centroid,
    align_query_local_sw_scratch_target, clip_a3m_terminal_target_overhangs_in_place,
    compute_projected_a3m_metrics, compute_projected_indel_profile, with_tls_aligner_scratch,
};
use pvault_core::types::{
    ByteExtent, ClusterId, ConstructSpan1, EmittedRowSpan, RawClusterMeta, Residue, SeqId,
    SequenceDelta,
};
use pvault_storage::backend::VaultStorage;
use rayon::prelude::*;
use roaring::RoaringBitmap;

#[derive(Copy, Clone)]
pub(super) struct ClusterDecodeContext<'a> {
    pub(super) q_res: &'a [Residue],
    pub(super) query_pssm: Option<&'a QueryPssmProfile>,
    pub(super) filter_mode: ColabFoldFilterMode,
    pub(super) clone_prune_ceiling: ClonePruneCeiling,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "64-bit centroid_data_offset maps into 64-bit slice"
)]
fn unpack_local_expansion_seeds<S: VaultStorage>(
    reader: &VaultReader<S>,
    matched_clusters: &[TransitiveClusterHit],
    max_seeds: usize,
) -> Vec<(SeedCentroidEntry, ClusterId)> {
    if matched_clusters.is_empty() || max_seeds == 0 {
        return Vec::new();
    }
    let view = reader.index_view();
    let arena = view.centroid_arena();
    let pool_len = matched_clusters.len().min(512);
    let seed_indices = select_strided_indices_pub(pool_len, max_seeds);
    let mut out = Vec::with_capacity(seed_indices.len());
    for idx in seed_indices {
        let hit = &matched_clusters[idx];
        let Some(meta) = view.cluster_meta(hit.cluster_id) else {
            continue;
        };
        let len = meta.centroid_len as usize;
        let off = meta.centroid_data_offset as usize;
        let aa_bytes = packed_5bit_byte_len(len);
        let Some(slice) = arena.get(off..off + aa_bytes) else {
            continue;
        };
        let mut centroid_aa = Vec::with_capacity(len);
        if !unpack_residues_5bit_into(slice, len, &mut centroid_aa) {
            continue;
        }
        out.push((
            SeedCentroidEntry {
                residues: centroid_aa,
                query_to_centroid: hit.query_to_centroid.clone(),
                pct_id_aligned: hit.pct_id_aligned,
                member_count: hit.member_count,
            },
            hit.cluster_id,
        ));
    }
    out
}

pub(crate) fn build_cluster_expansion_pssm<S: VaultStorage>(
    reader: &VaultReader<S>,
    q_res: &[Residue],
    matched_clusters: &[TransitiveClusterHit],
    external_seed_centroids: &[SeedCentroidEntry],
    filter: &ClusterFacetFilter<'_>,
) -> Option<QueryPssmProfile> {
    if q_res.len() < 5 {
        return None;
    }
    let local_seeds = unpack_local_expansion_seeds(reader, matched_clusters, 64);
    let ext_slice = &external_seed_centroids[..external_seed_centroids.len().min(64)];
    if local_seeds.is_empty() && ext_slice.is_empty() {
        return None;
    }
    let mut seed_refs: Vec<PssmSeedCentroid<'_>> =
        Vec::with_capacity(local_seeds.len() + ext_slice.len());
    let mut local_clusters: Vec<LocalSeedClusterMeta<'_>> = Vec::with_capacity(local_seeds.len());
    let mut local_iter = local_seeds.iter();
    let mut ext_iter = ext_slice.iter();
    loop {
        let mut progressed = false;
        if let Some((loc, cid)) = local_iter.next() {
            let seed_idx = seed_refs.len();
            seed_refs.push(PssmSeedCentroid {
                residues: loc.residues.as_slice(),
                query_to_centroid: &loc.query_to_centroid,
                pct_id_aligned: loc.pct_id_aligned,
                member_count: loc.member_count,
            });
            local_clusters.push(LocalSeedClusterMeta {
                seed_idx,
                cluster_id: *cid,
                member_count: loc.member_count,
                centroid_len: u16::try_from(loc.residues.len()).unwrap_or(u16::MAX),
                query_to_centroid: &loc.query_to_centroid,
            });
            progressed = true;
        }
        if let Some(ext) = ext_iter.next() {
            seed_refs.push(PssmSeedCentroid {
                residues: ext.residues.as_slice(),
                query_to_centroid: &ext.query_to_centroid,
                pct_id_aligned: ext.pct_id_aligned,
                member_count: ext.member_count,
            });
            progressed = true;
        }
        if !progressed {
            break;
        }
    }
    Some(build_member_enriched_query_pssm(
        reader,
        q_res,
        &seed_refs,
        &local_clusters,
        PssmEnrichmentScope::FacetFilter(filter),
        PssmMemberEnrichConfig::DEFAULT,
    ))
}

/// Per-member post-expansion BLOSUM62 `qsc` quality-gate policy (`INV-CF-MEMBER-QSC-GATE-1`).
///
/// Matches canonical `soedinglab/MMseqs2` `filterresult --qid 0 --qsc 0.8 --filter-min-enable 100`
/// (`Steinegger & Söding 2017`; `Mirdita et al. 2022` `colabfold/mmseqs/search.py`):
/// - Unpaired `uniref.a3m` (`UNPAIRED_DEFAULT`): enforces canonical `MMseqs2` `MsaFilter.cpp`
///   `qsc_mmseqs >= 0.8` half-bits/col (`MMSEQS_BLOSUM62_BIAS_M02`, `PLTY_GAPOPEN = 6`,
///   `PLTY_GAPEXTD = 1`) paired with the companion Gotoh (`-11/-1`) insertion-aware quality floor
///   `qsc_gapped >= 0.4` half-bits/col (`0.20` nominal bits/col), bypassed below `100`
///   coverage-passing rows (`--filter-min-enable 100`).
/// - Paired `pair.a3m` (`PAIRED_DEFAULT`): applies the gentle non-negative local Gotoh guard
///   (`qsc_gapped >= 0.0`), preserving sparse eukaryotic pairing depth faithful to upstream `pair.sh`.
///
/// See [`pvault_core::search::QscHalfBitsPerColX10`] for the canonical unit definition.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct MemberQscFilterPolicy {
    pub(crate) min_primary_qsc: QscHalfBitsPerColX10,
    pub(crate) min_gapped_qsc: QscHalfBitsPerColX10,
    pub(crate) filter_min_enable: usize,
}

impl MemberQscFilterPolicy {
    /// Canonical `MMseqs2` unpaired `uniref.a3m` quality gate (`qsc_mmseqs >= 0.8` half-bits/col
    /// AND `qsc_gapped >= 0.4` half-bits/col = `0.20` nominal bits/col, disabled below `100`
    /// coverage-passing rows).
    pub(crate) const UNPAIRED_DEFAULT: Self = Self {
        min_primary_qsc: QscHalfBitsPerColX10::MMSEQS_QSC_DEFAULT,
        min_gapped_qsc: QscHalfBitsPerColX10::MMSEQS_GAPPED_FLOOR,
        filter_min_enable: 100,
    };

    /// Gentle paired `pair.a3m` drifted/negative-`qsc` guard (`>= 0.0` half-bits/col gapped)
    /// preserving sparse eukaryotic pairing depth.
    pub(crate) const PAIRED_DEFAULT: Self = Self {
        min_primary_qsc: QscHalfBitsPerColX10::MIN,
        min_gapped_qsc: QscHalfBitsPerColX10::ZERO,
        filter_min_enable: 0,
    };

    #[inline]
    #[must_use]
    pub(crate) const fn passes(
        self,
        qsc_primary: QscHalfBitsPerColX10,
        qsc_gapped: QscHalfBitsPerColX10,
    ) -> bool {
        qsc_primary.raw_half_bits_x10() >= self.min_primary_qsc.raw_half_bits_x10()
            && qsc_gapped.raw_half_bits_x10() >= self.min_gapped_qsc.raw_half_bits_x10()
    }
}

/// Optional atomic pre-commit acceptance guard evaluated on `direct_scratch` before overwriting
/// `seq_buf[seq_start..]` during direct PSSM realignment.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum RealignPostGuard {
    None,
    /// Always enforces [`passes_paired_overlap_guard`] before committing `direct_scratch`; when
    /// `min_gapped_qsc` is `Some(floor)` (`ColabFoldFilterMode::Filtered`), also requires
    /// `qsc_gapped >= floor` (`ColabFoldFilterMode::NoFilter` passes `None`).
    PairedQualityGuard {
        min_gapped_qsc: Option<QscHalfBitsPerColX10>,
    },
}

impl RealignPostGuard {
    /// Returns `true` iff `direct_a3m` satisfies this pre-commit realignment guard.
    #[inline]
    #[must_use]
    pub(crate) fn allows_direct_candidate(self, query: &[Residue], direct_a3m: &[u8]) -> bool {
        let Self::PairedQualityGuard { min_gapped_qsc } = self else {
            return true;
        };
        if !passes_paired_overlap_guard(query.len(), direct_a3m) {
            return false;
        }
        if let Some(min_qsc) = min_gapped_qsc {
            let direct_metrics = compute_projected_a3m_metrics(query, direct_a3m, None);
            if direct_metrics.qsc_gapped < min_qsc {
                return false;
            }
        }
        true
    }
}

/// Counts observed (non-gap, non-`X`) uppercase A3M match columns in `a3m_slice` per IUPAC-IUBMB
/// (1984) (`INV-MSA-IUPAC-X-UNOBSERVED-1`).
#[inline]
#[must_use]
pub(crate) fn count_observed_a3m_match_cols(a3m_slice: &[u8]) -> usize {
    a3m_slice
        .iter()
        .filter(|&&b| b.is_ascii_uppercase() && b != b'X')
        .count()
}

/// Shared post-decode overlap guard for paired multimer chains: requires canonical (`X`-excluded)
/// `qcov >= 25%` (`observed_cols * 100 >= q_len * 25`), permanently retiring any absolute residue
/// count bypass (`INV-MSA-DIFF-COLUMN-DEFICIT-2`).
#[inline]
#[must_use]
pub(crate) fn passes_paired_overlap_guard(q_len: usize, a3m_slice: &[u8]) -> bool {
    if q_len == 0 {
        return true;
    }
    count_observed_a3m_match_cols(a3m_slice).saturating_mul(100) >= q_len.saturating_mul(25)
}

struct PreparedClusterCandidate<'a> {
    cluster_id: ClusterId,
    meta: RawClusterMeta,
    hit_cov_query: u8,
    hit_pct_id: u8,
    hit_q_to_c: &'a SequenceDelta,
    domain_span: Option<ConstructSpan1>,
    domain_group: u16,
    filtered_bitmap: Option<RoaringBitmap>,
    capacity: usize,
}

struct PreparedClusterPlan<'a> {
    cluster_id: ClusterId,
    meta: RawClusterMeta,
    hit_cov_query: u8,
    hit_pct_id: u8,
    hit_q_to_c: &'a SequenceDelta,
    domain_span: Option<ConstructSpan1>,
    domain_group: u16,
    selected_raw_ids: Vec<u32>,
}

#[derive(Copy, Clone, Debug)]
pub(super) struct ScoredProjectedRowSpan {
    pub(super) cluster_idx: u32,
    pub(super) span: crate::reader::ExportedA3mRowSpan,
    pub(super) seq_len: u16,
    pub(super) row_span: EmittedRowSpan,
    pub(super) qcov: u8,
    pub(super) qid: u8,
    pub(super) domain_cov: u8,
    pub(super) domain_group: Option<u16>,
    pub(super) non_gap_cols: u16,
    pub(super) x_cols: u16,
    pub(super) aligned_query_span: Option<ConstructSpan1>,
    pub(super) qsc_gapped: QscHalfBitsPerColX10,
    pub(super) qsc_mmseqs: QscHalfBitsPerColX10,
}

impl ScoredProjectedRowSpan {
    #[cfg(test)]
    #[inline]
    fn header<'a>(&self, bufs: &'a [Vec<u8>]) -> &'a str {
        let buf = &bufs[self.cluster_idx as usize];
        let start = self.span.header_start as usize;
        let end = start + usize::from(self.span.header_len);
        std::str::from_utf8(&buf[start..end]).unwrap_or("")
    }

    #[inline]
    pub(super) fn seq<'a>(&self, bufs: &'a [Vec<u8>]) -> &'a [u8] {
        let buf = &bufs[self.cluster_idx as usize];
        let start = self.span.seq_start as usize;
        let end = start + (self.span.seq_len as usize);
        &buf[start..end]
    }
}

#[derive(Default)]
struct ProjectedClusterSlab {
    rows: Vec<ScoredProjectedRowSpan>,
    buf: Vec<u8>,
}

fn hit_domain_span(hit: &TransitiveClusterHit, query_len: usize) -> Option<ConstructSpan1> {
    if query_len == 0 {
        return None;
    }
    let q_max = u16::try_from(query_len).unwrap_or(u16::MAX);
    hit.query_span.clamp_to_len(q_max)
}

fn full_query_span1(query_len: usize) -> Option<ConstructSpan1> {
    let q_max = u16::try_from(query_len).unwrap_or(u16::MAX);
    ConstructSpan1::from_raw_1based(1, q_max)
}

fn assign_domain_group(
    group_spans: &mut Vec<ConstructSpan1>,
    span_opt: Option<ConstructSpan1>,
    query_len: usize,
) -> u16 {
    let Some(span) = span_opt.or_else(|| full_query_span1(query_len)) else {
        return 0;
    };
    for (idx, existing) in group_spans.iter_mut().enumerate() {
        if spans1_overlap(span, *existing, 10) {
            if let Some(merged) = ConstructSpan1::union_opt(Some(*existing), Some(span)) {
                *existing = merged;
            }
            return u16::try_from(idx).unwrap_or(0);
        }
    }
    let idx = group_spans.len();
    group_spans.push(span);
    u16::try_from(idx).unwrap_or(0)
}

fn prepare_cluster_candidates<'a, S: VaultStorage>(
    reader: &VaultReader<S>,
    query_len: usize,
    matched_clusters: &'a [TransitiveClusterHit],
    filter: &ClusterFacetFilter<'_>,
    max_per_cluster: usize,
) -> anyhow::Result<(Vec<PreparedClusterCandidate<'a>>, usize, u32)> {
    let view = reader.index_view();
    let is_unconstrained = filter.is_unconstrained();
    let mut prepared = Vec::with_capacity(matched_clusters.len());
    let mut unique_clusters = RoaringBitmap::new();
    let mut total_candidate_seqs = 0u32;
    let mut group_spans: Vec<ConstructSpan1> = Vec::with_capacity(4);

    for hit in matched_clusters {
        let Some(meta) = view.cluster_meta(hit.cluster_id) else {
            continue;
        };
        if unique_clusters.insert(hit.cluster_id.get()) {
            total_candidate_seqs = total_candidate_seqs.saturating_add(meta.member_count);
        }
        let (avail, filtered_bitmap) = if is_unconstrained {
            (meta.member_count as usize, None)
        } else {
            let bm = reader.filter_cluster_members(hit.cluster_id, filter)?;
            let len = usize::try_from(bm.len()).unwrap_or(usize::MAX);
            (len, Some(bm))
        };
        let domain_span = hit_domain_span(hit, query_len);
        let domain_group = assign_domain_group(&mut group_spans, domain_span, query_len);
        prepared.push(PreparedClusterCandidate {
            cluster_id: hit.cluster_id,
            meta,
            hit_cov_query: hit.cov_query,
            hit_pct_id: hit.pct_id_aligned,
            hit_q_to_c: &hit.query_to_centroid,
            domain_span,
            domain_group,
            filtered_bitmap,
            capacity: avail.min(max_per_cluster),
        });
    }
    Ok((prepared, group_spans.len().max(1), total_candidate_seqs))
}

/// Pre-within-cluster-prune full-length (`qcov >= floor`) row counts folded across decoded
/// clusters so downstream coverage-floor, `MMseqs2` `--filter-min-enable 100` `qsc` gating,
/// all-bucket `>= 95%` pruning, and `< 64` `fallback_raw` decisions reflect true pre-collapse
/// family depth without ever folding rejected sub-floor domain/barcode counts into global gates
/// (`INV-CF-MEMBER-QSC-GATE-1`, `INV-PRUNESTATS-NO-BARCODE-LEAK-5`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct WithinClusterPruneStats {
    pub(super) total: usize,
    pub(super) qcov_ge_50: usize,
    pub(super) qcov_ge_35: usize,
    pub(super) qcov_ge_20: usize,
    pub(super) qsc_qcov_ge_50: usize,
    pub(super) qsc_qcov_ge_35: usize,
    pub(super) qsc_qcov_ge_20: usize,
}

impl WithinClusterPruneStats {
    #[inline]
    fn record_dropped(&mut self, row: &ScoredProjectedRowSpan) {
        self.total = self.total.saturating_add(1);
        let passes_qsc =
            MemberQscFilterPolicy::UNPAIRED_DEFAULT.passes(row.qsc_mmseqs, row.qsc_gapped);
        if row.qcov >= 50 {
            self.qcov_ge_50 = self.qcov_ge_50.saturating_add(1);
            if passes_qsc {
                self.qsc_qcov_ge_50 = self.qsc_qcov_ge_50.saturating_add(1);
            }
        }
        if row.qcov >= 35 {
            self.qcov_ge_35 = self.qcov_ge_35.saturating_add(1);
            if passes_qsc {
                self.qsc_qcov_ge_35 = self.qsc_qcov_ge_35.saturating_add(1);
            }
        }
        if row.qcov >= 20 {
            self.qcov_ge_20 = self.qcov_ge_20.saturating_add(1);
            if passes_qsc {
                self.qsc_qcov_ge_20 = self.qsc_qcov_ge_20.saturating_add(1);
            }
        }
    }

    #[inline]
    fn merge(&mut self, other: Self) {
        self.total = self.total.saturating_add(other.total);
        self.qcov_ge_50 = self.qcov_ge_50.saturating_add(other.qcov_ge_50);
        self.qcov_ge_35 = self.qcov_ge_35.saturating_add(other.qcov_ge_35);
        self.qcov_ge_20 = self.qcov_ge_20.saturating_add(other.qcov_ge_20);
        self.qsc_qcov_ge_50 = self.qsc_qcov_ge_50.saturating_add(other.qsc_qcov_ge_50);
        self.qsc_qcov_ge_35 = self.qsc_qcov_ge_35.saturating_add(other.qsc_qcov_ge_35);
        self.qsc_qcov_ge_20 = self.qsc_qcov_ge_20.saturating_add(other.qsc_qcov_ge_20);
    }

    #[inline]
    const fn full_passing_counts_for_floor(self, min_cov_floor: u8) -> (usize, usize) {
        match min_cov_floor {
            50 => (self.qcov_ge_50, self.qsc_qcov_ge_50),
            35 => (self.qcov_ge_35, self.qsc_qcov_ge_35),
            _ => (self.qcov_ge_20, self.qsc_qcov_ge_20),
        }
    }
}

pub(super) struct DecodedStratifiedMembers {
    pub(super) scored_spans: Vec<ScoredProjectedRowSpan>,
    pub(super) cluster_bufs: Vec<Vec<u8>>,
    pub(super) total_candidate_seqs: u32,
    pub(super) within_cluster_prune: WithinClusterPruneStats,
    pub(super) touched_extents: Vec<ByteExtent>,
}

/// Canonical `MMseqs2` / `ColabFold` final-MSA per-column `--diff` target depth per identity band
/// (Remmert et al. 2012; Steinegger & Söding 2017; Mirdita et al. 2022 Methods §2.2.2,
/// `colabfold/msa.sh`: `result2msa --diff 3000 --qid 0.0,0.2,0.4,0.6,0.8,1.0 --max-seq-id 0.95`).
const MMSEQS_MSA_DIFF: u32 = 3_000;

/// Number of canonical `ColabFold` sequence-identity bands (`[0,20], (20,40], (40,60], (60,80],
/// (80,100]`, `Mirdita et al. 2022` Methods §2.2.2) (`INV-5BAND-DIFF-ADMISSION-2`).
const COLABFOLD_QID_BANDS: usize = 5;

/// Maps an integer query sequence identity (`0..=100`) to its canonical `Mirdita et al. 2022`
/// Methods §2.2.2 band index in `0..5`: `[0,20]`, `(20,40]`, `(40,60]`, `(60,80]`, `(80,100]`.
#[inline]
const fn colabfold_qid_band(pct_id: u8) -> usize {
    match pct_id {
        0..=20 => 0,
        21..=40 => 1,
        41..=60 => 2,
        61..=80 => 3,
        _ => 4,
    }
}

/// Outward band-distance probe order starting at `cand_band` (`0..5`) so same-band shadows hit
/// immediately while heterogeneous-conservation cross-band shadows remain 100% sound
/// (`INV-BANDED-SUBSUMPTION-REPS-6`).
#[inline]
const fn outward_band_probe_order(cand_band: usize) -> [usize; COLABFOLD_QID_BANDS] {
    match cand_band {
        0 => [0, 1, 2, 3, 4],
        1 => [1, 0, 2, 3, 4],
        2 => [2, 1, 3, 0, 4],
        3 => [3, 2, 4, 1, 0],
        _ => [4, 3, 2, 1, 0],
    }
}

struct WaterfillQuotaState<'a> {
    spans: &'a [(usize, usize)],
    bands: &'a [u8],
    query_len: usize,
    quotas: Vec<usize>,
    rem_cap: Vec<usize>,
    col_depth_by_band: Vec<u32>,
    rem_budget: usize,
}

impl<'a> WaterfillQuotaState<'a> {
    fn new(
        spans: &'a [(usize, usize)],
        bands: &'a [u8],
        effective_caps: Vec<usize>,
        query_len: usize,
        max_total: usize,
    ) -> Self {
        Self {
            spans,
            bands,
            query_len,
            quotas: vec![0usize; effective_caps.len()],
            rem_cap: effective_caps,
            col_depth_by_band: vec![0u32; COLABFOLD_QID_BANDS.saturating_mul(query_len)],
            rem_budget: max_total,
        }
    }

    #[inline]
    fn band_col_depth(&self, band: u8) -> &[u32] {
        let start = usize::from(band) * self.query_len;
        &self.col_depth_by_band[start..start + self.query_len]
    }

    #[inline]
    fn band_col_depth_mut(&mut self, band: u8) -> &mut [u32] {
        let start = usize::from(band) * self.query_len;
        &mut self.col_depth_by_band[start..start + self.query_len]
    }

    fn advance_level(
        &self,
        eligible_mask: &[bool],
        level: u32,
        step: u32,
        diff_cap: u32,
    ) -> Option<u32> {
        if level >= diff_cap {
            return None;
        }
        let mut next_min = u32::MAX;
        for (i, &rc) in self.rem_cap.iter().enumerate() {
            if rc == 0 || !eligible_mask[i] {
                continue;
            }
            let depth = self.band_col_depth(self.bands[i]);
            for &d in &depth[self.spans[i].0..self.spans[i].1] {
                next_min = next_min.min(d);
            }
        }
        if next_min >= diff_cap {
            return None;
        }
        let bumped = next_min.saturating_add(step).min(diff_cap);
        Some(if bumped <= level {
            level.saturating_add(step).min(diff_cap)
        } else {
            bumped
        })
    }

    fn waterfill_pass(&mut self, eligible_mask: &[bool], diff_cap: u32) {
        if self.rem_budget == 0 || diff_cap == 0 {
            return;
        }
        let step = (diff_cap / 24).max(1);
        let mut level = step;
        let mut qual_idx = Vec::with_capacity(self.rem_cap.len());
        let mut qual_caps = Vec::with_capacity(self.rem_cap.len());

        while self.rem_budget > 0 {
            qual_idx.clear();
            qual_caps.clear();
            let mut active_band_mask = 0u8;
            for (i, &rc) in self.rem_cap.iter().enumerate() {
                if rc > 0
                    && eligible_mask[i]
                    && span_has_column_deficit(
                        self.band_col_depth(self.bands[i]),
                        self.spans[i].0,
                        self.spans[i].1,
                        level,
                    )
                {
                    qual_idx.push(i);
                    qual_caps.push(rc);
                    active_band_mask |= 1u8 << self.bands[i];
                }
            }
            if qual_idx.is_empty() {
                let Some(next_level) = self.advance_level(eligible_mask, level, step, diff_cap)
                else {
                    break;
                };
                level = next_level;
                continue;
            }
            let active_bands = usize::try_from(active_band_mask.count_ones())
                .unwrap_or(1)
                .max(1);
            let pass_budget = (step as usize)
                .saturating_mul(active_bands)
                .min(self.rem_budget);
            let pass_quotas = compute_stratified_cluster_quotas(&qual_caps, pass_budget);
            let mut allocated = 0usize;
            for (&ci, q) in qual_idx.iter().zip(pass_quotas) {
                if q == 0 {
                    continue;
                }
                self.quotas[ci] += q;
                self.rem_cap[ci] -= q;
                allocated += q;
                let q_u32 = u32::try_from(q).unwrap_or(u32::MAX);
                let (s0, e0) = self.spans[ci];
                for slot in &mut self.band_col_depth_mut(self.bands[ci])[s0..e0] {
                    *slot = slot.saturating_add(q_u32);
                }
            }
            if allocated == 0 {
                break;
            }
            self.rem_budget = self.rem_budget.saturating_sub(allocated);
        }
    }

    fn allocate_surplus(&mut self, eligible_mask: &[bool]) {
        if self.rem_budget == 0 {
            return;
        }
        let masked_caps: Vec<usize> = self
            .rem_cap
            .iter()
            .enumerate()
            .map(|(i, &rc)| if eligible_mask[i] { rc } else { 0 })
            .collect();
        let tail_quotas = compute_stratified_cluster_quotas(&masked_caps, self.rem_budget);
        for (i, q) in tail_quotas.into_iter().enumerate() {
            if q == 0 {
                continue;
            }
            self.quotas[i] += q;
            self.rem_cap[i] -= q;
            self.rem_budget = self.rem_budget.saturating_sub(q);
        }
    }
}

/// Computes per-cluster decode quotas using 5-band identity-aware per-column water-filling up to
/// `diff_cap_band = (2 * MMSEQS_MSA_DIFF).min((decode_budget / 5).max(1))` (`6,000` per band at
/// `ColabFold` `65,536` decode budget; `409` per band at MCP `2,048`). Under
/// `ColabFoldFilterMode::Filtered`, Pass 1 (`hit_cov_query >= 50`) and Pass 2
/// (`hit_cov_query < 50`) water-fill independently per `colabfold_qid_band(hit_pct_id)` before
/// Pass 3a full-length surplus and Pass 3b balanced short-domain surplus so Band 3–4 full-length
/// clones can never starve divergent Band 0–2 standalone domains while same-band barcodes still
/// receive `0` decode quota (`INV-CF-PERCOL-DIFF-BALANCER-1`, `INV-5BAND-WATERFILL-QUOTA-4`).
fn compute_column_balanced_cluster_quotas(
    query_len: usize,
    prepared: &[PreparedClusterCandidate<'_>],
    max_total: usize,
    filter_mode: ColabFoldFilterMode,
) -> Vec<usize> {
    let effective_caps: Vec<usize> = prepared.iter().map(|c| c.capacity).collect();
    if max_total == 0 || prepared.is_empty() {
        return compute_stratified_cluster_quotas(&effective_caps, max_total);
    }
    let is_single_domain = query_len == 0
        || prepared.iter().enumerate().all(|(i, c)| {
            effective_caps[i] == 0
                || (c.hit_cov_query >= 50 && c.domain_span.is_none_or(|s| s.len() * 2 >= query_len))
        });
    if is_single_domain {
        return compute_stratified_cluster_quotas(&effective_caps, max_total);
    }

    let spans: Vec<(usize, usize)> = prepared
        .iter()
        .map(|c| match c.domain_span {
            Some(s) => (
                usize::from(s.start_1based() - 1).min(query_len),
                usize::from(s.end_1based()).min(query_len),
            ),
            None => (0, query_len),
        })
        .collect();
    let bands: Vec<u8> = prepared
        .iter()
        .map(|c| u8::try_from(colabfold_qid_band(c.hit_pct_id)).unwrap_or(4))
        .collect();
    let per_band_budget =
        u32::try_from((max_total / COLABFOLD_QID_BANDS).max(1)).unwrap_or(u32::MAX);
    let diff_cap_band = MMSEQS_MSA_DIFF.saturating_mul(2).min(per_band_budget);
    let mut state = WaterfillQuotaState::new(&spans, &bands, effective_caps, query_len, max_total);

    if filter_mode == ColabFoldFilterMode::Filtered {
        let full_mask: Vec<bool> = prepared.iter().map(|c| c.hit_cov_query >= 50).collect();
        let short_mask: Vec<bool> = full_mask.iter().map(|&is_full| !is_full).collect();
        state.waterfill_pass(&full_mask, diff_cap_band);
        state.waterfill_pass(&short_mask, diff_cap_band);
        state.allocate_surplus(&full_mask);
        if state.rem_budget > 0 {
            // Balance any residual decode budget across secondary domains (`RBD`, `CRD`, `Kinase`)
            // over a fresh short-domain band-column depth before distributing leftover tail quota.
            state.col_depth_by_band.fill(0);
            state.waterfill_pass(&short_mask, diff_cap_band);
            state.allocate_surplus(&short_mask);
        }
    } else {
        let all_mask = vec![true; prepared.len()];
        state.waterfill_pass(&all_mask, diff_cap_band);
        state.allocate_surplus(&all_mask);
    }
    state.quotas
}

/// Test-only helper exposing [`compute_column_balanced_cluster_quotas`] directly over synthetic
/// `(hit_cov_query, hit_pct_id, domain_span, capacity)` cluster descriptors without vault I/O.
#[cfg(test)]
pub(super) fn compute_column_balanced_quotas_with_id_for_test(
    query_len: usize,
    specs: &[(u8, u8, Option<ConstructSpan1>, usize)],
    decode_budget: usize,
    filter_mode: ColabFoldFilterMode,
) -> Vec<usize> {
    let empty_delta = SequenceDelta {
        start_pos: 0,
        ops: Vec::new(),
    };
    let prepared: Vec<PreparedClusterCandidate<'_>> = specs
        .iter()
        .enumerate()
        .map(
            |(i, &(hit_cov_query, hit_pct_id, domain_span, capacity))| PreparedClusterCandidate {
                cluster_id: ClusterId::new(u32::try_from(i).unwrap_or(0))
                    .unwrap_or(ClusterId::ZERO),
                meta: bytemuck::Zeroable::zeroed(),
                hit_cov_query,
                hit_pct_id,
                hit_q_to_c: &empty_delta,
                domain_span,
                domain_group: u16::try_from(i).unwrap_or(0),
                filtered_bitmap: None,
                capacity,
            },
        )
        .collect();
    compute_column_balanced_cluster_quotas(query_len, &prepared, decode_budget, filter_mode)
}

/// Convenience test helper defaulting synthetic cluster identity to `60%` (Band 2).
#[cfg(test)]
pub(super) fn compute_column_balanced_quotas_for_test(
    query_len: usize,
    specs: &[(u8, Option<ConstructSpan1>, usize)],
    decode_budget: usize,
    filter_mode: ColabFoldFilterMode,
) -> Vec<usize> {
    let with_id: Vec<(u8, u8, Option<ConstructSpan1>, usize)> = specs
        .iter()
        .map(|&(cov, span, cap)| (cov, 60, span, cap))
        .collect();
    compute_column_balanced_quotas_with_id_for_test(query_len, &with_id, decode_budget, filter_mode)
}

fn collect_and_prefetch_plan_member_extents<S: VaultStorage>(
    reader: &VaultReader<S>,
    plans: &[PreparedClusterPlan<'_>],
    total_selected: usize,
) -> Vec<pvault_core::types::ByteExtent> {
    let mut selected_sids: Vec<SeqId> = Vec::with_capacity(total_selected);
    for plan in plans {
        if plan.meta.member_count > 1 {
            for &raw_id in &plan.selected_raw_ids {
                if raw_id != plan.meta.first_seq_id
                    && let Some(sid) = SeqId::new(raw_id)
                {
                    selected_sids.push(sid);
                }
            }
        }
    }
    let mut touched_extents = Vec::with_capacity(selected_sids.len());
    reader.collect_member_delta_extents(&selected_sids, &mut touched_extents);
    if !touched_extents.is_empty() {
        reader.storage().advise_willneed_extents(&touched_extents);
    }
    touched_extents
}

pub(super) fn select_and_decode_stratified_members<S: VaultStorage>(
    reader: &VaultReader<S>,
    dctx: &ClusterDecodeContext<'_>,
    matched_clusters: &[TransitiveClusterHit],
    filter: &ClusterFacetFilter<'_>,
    max_total: usize,
    max_per_cluster: usize,
) -> anyhow::Result<DecodedStratifiedMembers> {
    let (prepared, num_groups, total_candidate_seqs) = prepare_cluster_candidates(
        reader,
        dctx.q_res.len(),
        matched_clusters,
        filter,
        max_per_cluster,
    )?;
    let quotas = compute_column_balanced_cluster_quotas(
        dctx.q_res.len(),
        &prepared,
        max_total,
        dctx.filter_mode,
    );

    let mut emitted_by_group: Vec<RoaringBitmap> =
        (0..num_groups).map(|_| RoaringBitmap::new()).collect();
    let mut plans = Vec::with_capacity(prepared.len());
    let mut total_selected = 0usize;

    for (cand, quota) in prepared.into_iter().zip(quotas) {
        if quota == 0 || total_selected >= max_total {
            continue;
        }
        let effective_quota = quota.min(max_total.saturating_sub(total_selected));
        let g_idx = usize::from(cand.domain_group).min(emitted_by_group.len() - 1);
        let emitted_seq_ids = &mut emitted_by_group[g_idx];
        let selected_raw_ids = if let Some(ref bm) = cand.filtered_bitmap {
            let candidates: Vec<u32> = bm
                .iter()
                .filter(|&raw_id| !emitted_seq_ids.contains(raw_id))
                .collect();
            select_strided_slice_ids(&candidates, effective_quota)
        } else {
            select_coverage_aware_range_ids(
                reader,
                cand.cluster_id,
                &cand.meta,
                cand.hit_cov_query,
                effective_quota,
                emitted_seq_ids,
            )
        };
        if selected_raw_ids.is_empty() {
            continue;
        }
        for &raw_id in &selected_raw_ids {
            emitted_seq_ids.insert(raw_id);
        }
        total_selected += selected_raw_ids.len();
        plans.push(PreparedClusterPlan {
            cluster_id: cand.cluster_id,
            meta: cand.meta,
            hit_cov_query: cand.hit_cov_query,
            hit_pct_id: cand.hit_pct_id,
            hit_q_to_c: cand.hit_q_to_c,
            domain_span: cand.domain_span,
            domain_group: cand.domain_group,
            selected_raw_ids,
        });
    }

    // Exact per-member Zone-1 `.pvpack` prefetch across all selected plans before parallel decode
    // (`INV-EXACT-MEMBER-PREFETCH-5`), reusing the collected extents for post-synthesis demotion.
    let touched_extents = collect_and_prefetch_plan_member_extents(reader, &plans, total_selected);

    let within_cluster_cfg = if total_selected >= ALL_BUCKET_CLONE_PRUNE_MIN_ROWS {
        within_cluster_prune_threshold(dctx.clone_prune_ceiling)
    } else {
        None
    };
    let decoded_with_stats: Vec<(Vec<ProjectedClusterSlab>, WithinClusterPruneStats)> = plans
        .par_iter()
        .map(|plan| {
            let mut slabs = decode_projected_cluster_members(reader, dctx, plan)?;
            let stats = match within_cluster_cfg {
                Some(thresh) => {
                    prune_within_cluster_near_duplicates(dctx.q_res.len(), &mut slabs, thresh)
                }
                None => WithinClusterPruneStats::default(),
            };
            Ok((slabs, stats))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let mut within_cluster_prune = WithinClusterPruneStats::default();
    let mut decoded_per_cluster = Vec::with_capacity(decoded_with_stats.len());
    for (slabs, stats) in decoded_with_stats {
        within_cluster_prune.merge(stats);
        decoded_per_cluster.push(slabs);
    }

    let (mut member_spans, bufs) =
        merge_decoded_cluster_slabs_round_robin(decoded_per_cluster, total_selected)?;

    if plans.len() > 1 {
        dedup_identical_seq_projections(&mut member_spans, &bufs);
    }

    Ok(DecodedStratifiedMembers {
        scored_spans: member_spans,
        cluster_bufs: bufs,
        total_candidate_seqs,
        within_cluster_prune,
        touched_extents,
    })
}

fn merge_decoded_cluster_slabs_round_robin(
    decoded_per_cluster: Vec<Vec<ProjectedClusterSlab>>,
    capacity_hint: usize,
) -> anyhow::Result<(Vec<ScoredProjectedRowSpan>, Vec<Vec<u8>>)> {
    let mut bufs: Vec<Vec<u8>> = Vec::new();
    let mut cluster_iters: Vec<_> = decoded_per_cluster
        .into_iter()
        .map(|cluster_chunks| {
            let mut cluster_spans = Vec::new();
            for mut chunk in cluster_chunks {
                if chunk.rows.is_empty() {
                    continue;
                }
                let buf_idx = u32::try_from(bufs.len()).map_err(|_| {
                    anyhow::anyhow!("Projected cluster slab buffer count exceeds u32::MAX")
                })?;
                bufs.push(std::mem::take(&mut chunk.buf));
                for mut row in chunk.rows {
                    row.cluster_idx = buf_idx;
                    cluster_spans.push(row);
                }
            }
            Ok(cluster_spans.into_iter())
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let mut member_spans = Vec::with_capacity(capacity_hint);
    loop {
        let mut progressed = false;
        for iter in &mut cluster_iters {
            if let Some(row) = iter.next() {
                member_spans.push(row);
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
    Ok((member_spans, bufs))
}

pub(super) fn dedup_identical_seq_projections(
    rows: &mut Vec<ScoredProjectedRowSpan>,
    bufs: &[Vec<u8>],
) {
    let mut seen_once = RoaringBitmap::new();
    let mut multi_seq = RoaringBitmap::new();
    for r in rows.iter() {
        if let Some(sid) = r.span.seq_id
            && !seen_once.insert(sid.get())
        {
            multi_seq.insert(sid.get());
        }
    }
    if multi_seq.is_empty() {
        return;
    }

    let mut groups: std::collections::HashMap<u32, Vec<usize>> =
        std::collections::HashMap::with_capacity(
            usize::try_from(multi_seq.len()).unwrap_or(rows.len()),
        );
    for (idx, r) in rows.iter().enumerate() {
        if let Some(sid) = r.span.seq_id
            && multi_seq.contains(sid.get())
        {
            groups.entry(sid.get()).or_default().push(idx);
        }
    }

    let mut drop_mask = vec![false; rows.len()];
    for indices in groups.values() {
        for a in 0..indices.len() {
            let idx_a = indices[a];
            if drop_mask[idx_a] {
                continue;
            }
            for &idx_b in &indices[(a + 1)..] {
                if drop_mask[idx_b] {
                    continue;
                }
                if rows[idx_a].seq(bufs) == rows[idx_b].seq(bufs) {
                    let key_a = (rows[idx_a].domain_cov, rows[idx_a].qcov);
                    let key_b = (rows[idx_b].domain_cov, rows[idx_b].qcov);
                    if key_b > key_a {
                        rows.swap(idx_a, idx_b);
                    }
                    drop_mask[idx_b] = true;
                }
            }
        }
    }

    let mut pos = 0usize;
    rows.retain(|_| {
        let keep = !drop_mask[pos];
        pos += 1;
        keep
    });
}

/// Filters projected `.a3m` rows by member-level query coverage (`>= 50%` global or `>= 50%`
/// secondary-domain coverage on multi-domain queries, with graceful fallback on fragment-only
/// families) and stratifies them across the 10 sequence-identity buckets
/// (`[0.0-0.1] .. (0.9-1.0]`, `Mirdita et al. 2022` Methods §2.2.2) (`INV-CF-DIVERSITY-BUCKET-1`).
#[must_use]
#[cfg(test)]
pub(crate) fn filter_and_stratify_projected_rows(
    query_ascii: &[u8],
    rows: Vec<ExportedA3mRow>,
    max_total: usize,
) -> Vec<ExportedA3mRow> {
    if rows.is_empty() || max_total == 0 || query_ascii.is_empty() {
        return Vec::new();
    }
    let mut chunk = crate::reader::A3mChunkSlab {
        rows: Vec::with_capacity(rows.len()),
        buf: Vec::new(),
    };
    let mut scored_spans = Vec::with_capacity(rows.len());
    for row in &rows {
        let m = compute_projected_a3m_metrics_ascii(query_ascii, &row.a3m_ascii, None);
        if chunk
            .push_row_slices(row.seq_id, row.header.as_bytes(), &row.a3m_ascii)
            .is_err()
        {
            continue;
        }
        if let Some(&span) = chunk.rows.last() {
            let row_len = u16::try_from(row.a3m_ascii.len()).unwrap_or(u16::MAX);
            scored_spans.push(ScoredProjectedRowSpan {
                cluster_idx: 0,
                span,
                seq_len: row_len,
                row_span: EmittedRowSpan::full_length(row_len),
                qcov: m.qcov,
                qid: m.qid,
                domain_cov: 0,
                domain_group: None,
                non_gap_cols: m.non_gap_cols,
                x_cols: m.x_cols,
                aligned_query_span: m.aligned_query_span,
                qsc_gapped: m.qsc_gapped,
                qsc_mmseqs: m.qsc_mmseqs,
            });
        }
    }
    let bufs = [chunk.buf];
    let ordered_indices = select_stratified_and_front_loaded_indices(
        query_ascii.len(),
        &mut scored_spans,
        &bufs,
        max_total,
        WithinClusterPruneStats::default(),
        ClonePruneCeiling::Default90Within95Bucket,
    );
    let mut opt_rows: Vec<Option<ExportedA3mRow>> = rows.into_iter().map(Some).collect();
    let mut out = Vec::with_capacity(ordered_indices.len());
    for idx in ordered_indices {
        if let Some(row) = opt_rows.get_mut(idx).and_then(Option::take) {
            out.push(row);
        }
    }
    out
}

/// Test helper executing the full two-stage filtered pipeline (`prune_within_cluster_near_duplicates`
/// followed by `select_stratified_and_front_loaded_indices` with propagated `WithinClusterPruneStats`).
#[must_use]
#[cfg(test)]
pub(crate) fn filter_and_stratify_projected_rows_with_cluster_prune(
    query_ascii: &[u8],
    rows: &[ExportedA3mRow],
    max_total: usize,
) -> Vec<ExportedA3mRow> {
    filter_and_stratify_projected_rows_with_ceiling(
        query_ascii,
        rows,
        max_total,
        ClonePruneCeiling::Default90Within95Bucket,
    )
}

#[must_use]
#[cfg(test)]
pub(crate) fn filter_and_stratify_projected_rows_with_ceiling(
    query_ascii: &[u8],
    rows: &[ExportedA3mRow],
    max_total: usize,
    clone_prune_ceiling: ClonePruneCeiling,
) -> Vec<ExportedA3mRow> {
    if rows.is_empty() || max_total == 0 || query_ascii.is_empty() {
        return Vec::new();
    }
    let mut slab = ProjectedClusterSlab::default();
    for row in rows {
        let m = compute_projected_a3m_metrics_ascii(query_ascii, &row.a3m_ascii, None);
        let seq_start = slab.buf.len();
        slab.buf.extend_from_slice(&row.a3m_ascii);
        let header_start = slab.buf.len();
        slab.buf.extend_from_slice(row.header.as_bytes());
        let span = crate::reader::ExportedA3mRowSpan {
            seq_id: row.seq_id,
            header_start: u32::try_from(header_start).unwrap_or(0),
            header_len: u16::try_from(row.header.len()).unwrap_or(0),
            seq_start: u32::try_from(seq_start).unwrap_or(0),
            seq_len: u32::try_from(row.a3m_ascii.len()).unwrap_or(0),
        };
        slab.rows.push(ScoredProjectedRowSpan {
            cluster_idx: 0,
            span,
            seq_len: u16::try_from(row.a3m_ascii.len()).unwrap_or(u16::MAX),
            row_span: EmittedRowSpan::full_length(
                u16::try_from(row.a3m_ascii.len()).unwrap_or(u16::MAX),
            ),
            qcov: m.qcov,
            qid: m.qid,
            domain_cov: 0,
            domain_group: None,
            non_gap_cols: m.non_gap_cols,
            x_cols: m.x_cols,
            aligned_query_span: m.aligned_query_span,
            qsc_gapped: m.qsc_gapped,
            qsc_mmseqs: m.qsc_mmseqs,
        });
    }
    let mut slabs = [slab];
    let prune_stats = if let Some(threshold) = within_cluster_prune_threshold(clone_prune_ceiling) {
        prune_within_cluster_near_duplicates(query_ascii.len(), &mut slabs, threshold)
    } else {
        WithinClusterPruneStats::default()
    };
    let [mut pruned_slab] = slabs;
    let bufs = [pruned_slab.buf];
    let ordered_indices = select_stratified_and_front_loaded_indices(
        query_ascii.len(),
        &mut pruned_slab.rows,
        &bufs,
        max_total,
        prune_stats,
        clone_prune_ceiling,
    );
    ordered_indices
        .into_iter()
        .map(|idx| {
            let r = pruned_slab.rows[idx];
            ExportedA3mRow {
                seq_id: r.span.seq_id,
                header: r.header(&bufs).to_string(),
                a3m_ascii: r.seq(&bufs).to_vec(),
            }
        })
        .collect()
}

fn assign_plan_free_domain_group(
    group_spans: &mut Vec<ConstructSpan1>,
    row_span: ConstructSpan1,
    query_len: usize,
) -> Option<u16> {
    let clamped_span = row_span.clamp_to_len(u16::try_from(query_len).unwrap_or(u16::MAX))?;
    for (g_idx, ex) in group_spans.iter_mut().enumerate().skip(1) {
        if spans1_overlap(clamped_span, *ex, 10) {
            if let Some(merged) = ConstructSpan1::union_opt(Some(*ex), Some(clamped_span)) {
                *ex = merged;
            }
            return u16::try_from(g_idx).ok();
        }
    }
    let idx = group_spans.len();
    group_spans.push(clamped_span);
    Some(u16::try_from(idx).unwrap_or(1))
}

/// Maximum coverage-descending `< 90%`-ID full-length subsumption representatives collected
/// independently per `ColabFold` identity band (`5 * 512 = 2,560` total ceiling across all 5
/// bands, matching [`MAX_BUCKET_PRUNE_REPS`]) so high-abundance distant bands can never evict
/// plant/vertebrate reps and deep bacterial bands retain full `< 90%`-ID coverage
/// (`INV-BANDED-SUBSUMPTION-REPS-6`).
const PER_BAND_SUBSUMPTION_REPS: usize = 512;

/// Collects up to `max_reps` coverage-descending `< 90%`-ID diverse full-length representatives
/// from `ordered_full`, terminating immediately once `max_reps` diverse representatives are found
/// (never scanning trailing rows only to truncate).
fn collect_bounded_diverse_full_reps(
    ordered_full: &[(usize, usize, usize)],
    slab: &NormalizedMatchSlab,
    max_reps: usize,
) -> Vec<(usize, usize, usize)> {
    if ordered_full.len() <= max_reps {
        return ordered_full.to_vec();
    }
    let min_shared_cols = 16.min(slab.query_len).max(1);
    let mut reps: Vec<(usize, usize, usize)> = Vec::with_capacity(max_reps);
    for &(cand_idx, cs0, ce0) in ordered_full {
        if reps.len() >= max_reps {
            break;
        }
        let cand_non_gap = slab.row_non_gap(cand_idx);
        let cand_cols = slab.row_cols(cand_idx);
        let mut is_near_dup = false;
        for &(rep_idx, rs0, re0) in &reps {
            let denom = cand_non_gap.min(slab.row_non_gap(rep_idx));
            if denom < min_shared_cols {
                continue;
            }
            let ov_s = cs0.max(rs0);
            let ov_e = ce0.min(re0);
            let min_matches = NearDupThreshold::DEFAULT_90_AT_OR_ABOVE.min_required_matches(denom);
            if ov_e.saturating_sub(ov_s) < min_matches {
                continue;
            }
            let (_, matches) = pvault_core::simd::count_shared_non_gap_and_matches(
                &cand_cols[ov_s..ov_e],
                &slab.row_cols(rep_idx)[ov_s..ov_e],
            );
            if NearDupThreshold::DEFAULT_90_AT_OR_ABOVE.is_near_dup(matches, denom) {
                is_near_dup = true;
                break;
            }
        }
        if !is_near_dup {
            reps.push((cand_idx, cs0, ce0));
        }
    }
    reps
}

/// Builds a 1D prefix sum over the column union `U = union([cs0, ce0))` of `sub_indices` plus
/// the minimum required overlap `min_c max(16, ceil(0.8 * non_gap(c)))`. Returns `None` if no
/// candidate in `sub_indices` has at least `16` non-gap match columns.
fn build_sub_span_union_prefix(
    slab: &NormalizedMatchSlab,
    sub_indices: &[usize],
) -> Option<(Vec<usize>, usize)> {
    let q_len = slab.query_len;
    let mut union_diff = vec![0i32; q_len + 1];
    let mut min_req_ov = usize::MAX;
    for &cand_idx in sub_indices {
        let cand_non_gap = slab.row_non_gap(cand_idx);
        if cand_non_gap < 16 {
            continue;
        }
        let req = cand_non_gap.saturating_mul(4).div_ceil(5).max(16);
        min_req_ov = min_req_ov.min(req);
        let (cs0, ce0) = slab.row_span0(cand_idx);
        if cs0 < ce0 {
            union_diff[cs0] += 1;
            union_diff[ce0] -= 1;
        }
    }
    if min_req_ov == usize::MAX {
        return None;
    }
    let mut union_prefix = vec![0usize; q_len + 1];
    let mut active = 0i32;
    for col in 0..q_len {
        active += union_diff[col];
        union_prefix[col + 1] = union_prefix[col] + usize::from(active > 0);
    }
    Some((union_prefix, min_req_ov))
}

/// Prunes `sub_indices` subsumed by any full-length homolog in `full_indices` under canonical
/// `MMseqs2 --cov-mode 1 -c 0.8 --min-seq-id 0.8` (`Steinegger & Söding 2017`; `Suzek et al.
/// 2015`; `Morcos et al. 2011` `Meff_80`):
/// `shared >= 16 && 5 * shared >= 4 * cand_non_gap && 5 * matches >= 4 * shared`.
///
/// Uses a lossless $O(|sub| + |full| + L)$ sub-floor span-union prefix-sum pre-filter before
/// partitioning overlapping `full_indices` into the 5 canonical `ColabFold` identity bands and
/// collecting up to [`PER_BAND_SUBSUMPTION_REPS`] (`256`) diverse `< 90%`-ID reps independently per
/// band (guaranteeing cross-band non-starvation). Each sub-floor candidate probes all 5 bands in
/// outward band-distance order (`cand_band`, `cand_band ± 1`, `cand_band ± 2`, ...) with immediate
/// early-return on shadow hit, $O(1)$ per-pair span-overlap rejection, and `[ov_s..ov_e)` SIMD
/// slicing (`INV-BANDED-SUBSUMPTION-REPS-6`).
fn prune_sub_floor_rows_shadowed_by_full_length_banded(
    scored_rows: &mut [ScoredProjectedRowSpan],
    slab: &NormalizedMatchSlab,
    full_indices: &[usize],
    sub_indices: &[usize],
) -> Vec<usize> {
    if full_indices.is_empty() || sub_indices.is_empty() || slab.query_len == 0 {
        return sub_indices.to_vec();
    }
    let Some((union_prefix, min_req_ov)) = build_sub_span_union_prefix(slab, sub_indices) else {
        return sub_indices.to_vec();
    };

    // Lossless O(1) pre-filter partitioned across the 5 canonical identity bands.
    let mut overlapping_by_band: [Vec<(usize, usize, usize)>; COLABFOLD_QID_BANDS] =
        core::array::from_fn(|_| Vec::new());
    let mut any_overlap = false;
    for &idx in full_indices {
        let (fs0, fe0) = slab.row_span0(idx);
        if union_prefix[fe0].saturating_sub(union_prefix[fs0]) >= min_req_ov {
            let band = colabfold_qid_band(scored_rows[idx].qid);
            overlapping_by_band[band].push((idx, fs0, fe0));
            any_overlap = true;
        }
    }
    if !any_overlap {
        return sub_indices.to_vec();
    }

    let scored_ref: &[ScoredProjectedRowSpan] = scored_rows;
    let band_reps: Vec<Vec<(usize, usize, usize)>> = overlapping_by_band
        .into_par_iter()
        .map(|mut band_rows| {
            if band_rows.is_empty() {
                return band_rows;
            }
            band_rows.sort_unstable_by_key(|&(idx, _, _)| {
                let r = scored_ref[idx];
                (
                    core::cmp::Reverse(r.non_gap_cols),
                    core::cmp::Reverse(r.qsc_gapped),
                    r.x_cols,
                    idx,
                )
            });
            collect_bounded_diverse_full_reps(&band_rows, slab, PER_BAND_SUBSUMPTION_REPS)
        })
        .collect();

    let shadowed: Vec<bool> = sub_indices
        .par_iter()
        .map(|&cand_idx| {
            let cand_non_gap = slab.row_non_gap(cand_idx);
            if cand_non_gap < 16 {
                return false;
            }
            let min_shared = cand_non_gap.saturating_mul(4).div_ceil(5).max(16);
            let (cs0, ce0) = slab.row_span0(cand_idx);
            let cand_cols = slab.row_cols(cand_idx);
            let cand_band = colabfold_qid_band(scored_ref[cand_idx].qid);
            for probe_band in outward_band_probe_order(cand_band) {
                for &(full_idx, fs0, fe0) in &band_reps[probe_band] {
                    let ov_s = cs0.max(fs0);
                    let ov_e = ce0.min(fe0);
                    if ov_e.saturating_sub(ov_s) < min_shared {
                        continue;
                    }
                    let full_cols = slab.row_cols(full_idx);
                    let (shared, matches) = pvault_core::simd::count_shared_non_gap_and_matches(
                        &cand_cols[ov_s..ov_e],
                        &full_cols[ov_s..ov_e],
                    );
                    if shared >= min_shared && matches.saturating_mul(5) >= shared.saturating_mul(4)
                    {
                        return true;
                    }
                }
            }
            false
        })
        .collect();

    let mut unshadowed = Vec::with_capacity(sub_indices.len());
    for (&cand_idx, is_shadowed) in sub_indices.iter().zip(shadowed) {
        if is_shadowed {
            scored_rows[cand_idx].domain_cov = 0;
        } else {
            unshadowed.push(cand_idx);
        }
    }
    unshadowed
}

struct DecodedRowPartitions {
    full: Vec<usize>,
    sub: Vec<usize>,
    fallback: Vec<usize>,
}

/// Partitions `scored_rows` into `full` (`qcov >= min_cov_floor`), structurally eligible
/// `sub` (`qcov < min_cov_floor`, `non_gap_cols >= 20`, `span_len >= 20`, plan-backed
/// `domain_cov >= 50` or plan-free `effective_dom_cov >= 50`), and `fallback` (`qcov >= 20`).
fn partition_decoded_rows_for_floor(
    scored_rows: &mut [ScoredProjectedRowSpan],
    query_len: usize,
    min_cov_floor: u8,
) -> DecodedRowPartitions {
    let mut full = Vec::with_capacity(scored_rows.len());
    let mut sub = Vec::new();
    let mut fallback = Vec::new();

    for (idx, r) in scored_rows.iter_mut().enumerate() {
        if r.qcov >= min_cov_floor {
            if r.domain_group.is_none() {
                r.domain_group = Some(0);
            }
            full.push(idx);
            continue;
        }
        let eligible_sub = if let Some(row_span) = r.aligned_query_span {
            let s0 = usize::from(row_span.start_1based() - 1).min(query_len);
            let e0 = usize::from(row_span.end_1based()).min(query_len);
            let span_len = e0.saturating_sub(s0);
            if r.non_gap_cols >= 20 && span_len >= 20 {
                if r.domain_group.is_some() {
                    r.domain_cov >= 50
                } else {
                    usize::from(r.non_gap_cols) * 2 >= span_len
                }
            } else {
                false
            }
        } else {
            false
        };
        if eligible_sub {
            sub.push(idx);
        } else {
            r.domain_cov = 0;
            if r.qcov >= 20 {
                fallback.push(idx);
            }
        }
    }
    DecodedRowPartitions {
        full,
        sub,
        fallback,
    }
}

fn bucket_indices_by_qid_10(
    scored_rows: &[ScoredProjectedRowSpan],
    indices: &[usize],
) -> [Vec<usize>; 10] {
    let mut buckets: [Vec<usize>; 10] = core::array::from_fn(|_| Vec::new());
    for &idx in indices {
        let b = (usize::from(scored_rows[idx].qid) / 10).min(9);
        buckets[b].push(idx);
    }
    buckets
}

struct ResolvedStratifiedPools {
    pruned_full_buckets: [Vec<usize>; 10],
    pruned_sub_buckets: [Vec<usize>; 10],
    qsc_gate_active: bool,
    pre_clone_full_passing: usize,
}

#[derive(Copy, Clone, Debug)]
struct PoolResolutionSpec {
    min_cov_floor: u8,
    max_total: usize,
    pruned_full_cov: usize,
    pruned_full_qsc: usize,
    min_shared_cols: usize,
    clone_prune_ceiling: ClonePruneCeiling,
}

fn finalize_joint_qsc_and_clone_pools(
    scored_rows: &mut [ScoredProjectedRowSpan],
    slab: &NormalizedMatchSlab,
    unique_full_cov: &[usize],
    unshadowed_sub: &[usize],
    spec: PoolResolutionSpec,
) -> ResolvedStratifiedPools {
    let policy = MemberQscFilterPolicy::UNPAIRED_DEFAULT;
    let mut joint = Vec::with_capacity(unique_full_cov.len().saturating_add(unshadowed_sub.len()));
    joint.extend_from_slice(unique_full_cov);
    joint.extend_from_slice(unshadowed_sub);
    joint.sort_unstable();
    let (joint_passing, _) = apply_unpaired_qsc_gate(
        scored_rows,
        joint,
        policy,
        spec.max_total,
        spec.pruned_full_cov,
        spec.pruned_full_qsc,
    );
    let combined_pre_clone = joint_passing.len().saturating_add(spec.pruned_full_qsc);
    let (full_passing, mut sub_passing): (Vec<usize>, Vec<usize>) = joint_passing
        .into_iter()
        .partition(|&idx| scored_rows[idx].qcov >= spec.min_cov_floor);
    let backfilled_full: Vec<usize> = full_passing
        .iter()
        .copied()
        .filter(|&idx| {
            let r = scored_rows[idx];
            !policy.passes(r.qsc_mmseqs, r.qsc_gapped)
        })
        .collect();
    if !backfilled_full.is_empty() && !sub_passing.is_empty() {
        sub_passing = prune_sub_floor_rows_shadowed_by_full_length_banded(
            scored_rows,
            slab,
            &backfilled_full,
            &sub_passing,
        );
    }
    let pre_clone_full_passing = full_passing.len().saturating_add(spec.pruned_full_qsc);
    let mut pruned_full_buckets = bucket_indices_by_qid_10(scored_rows, &full_passing);
    let mut pruned_sub_buckets = bucket_indices_by_qid_10(scored_rows, &sub_passing);
    prune_bucket_clones_coverage_descending(
        scored_rows,
        slab,
        &mut pruned_full_buckets,
        combined_pre_clone,
        spec.min_shared_cols,
        spec.clone_prune_ceiling,
    );
    prune_bucket_clones_coverage_descending(
        scored_rows,
        slab,
        &mut pruned_sub_buckets,
        combined_pre_clone,
        spec.min_shared_cols,
        spec.clone_prune_ceiling,
    );
    ResolvedStratifiedPools {
        pruned_full_buckets,
        pruned_sub_buckets,
        qsc_gate_active: true,
        pre_clone_full_passing,
    }
}

/// Handles the sparse full-length regime (`unique_full_cov + pruned_full_cov < 100`), guarding
/// against phantom-shadowing by `qsc`-failing full-length decoys and running a single joint
/// `apply_unpaired_qsc_gate` when unshadowed sub-floor rows push combined count `>= 100`
/// (`INV-PRUNESTATS-NO-BARCODE-LEAK-5`).
fn resolve_sparse_full_and_sub_pools<'a>(
    scored_rows: &mut [ScoredProjectedRowSpan],
    slab: &'a NormalizedMatchSlab,
    unique_full_cov: &[usize],
    sub_raw: &[usize],
    seen_exact_hashes: &mut MatchRowDedupMap<'a>,
    spec: PoolResolutionSpec,
) -> ResolvedStratifiedPools {
    let policy = MemberQscFilterPolicy::UNPAIRED_DEFAULT;
    let unique_full_cov_len = unique_full_cov.len();
    let pre_clone_full_sparse = unique_full_cov_len.saturating_add(spec.pruned_full_qsc);
    if sub_raw.is_empty() {
        return ResolvedStratifiedPools {
            pruned_full_buckets: bucket_indices_by_qid_10(scored_rows, unique_full_cov),
            pruned_sub_buckets: core::array::from_fn(|_| Vec::new()),
            qsc_gate_active: false,
            pre_clone_full_passing: pre_clone_full_sparse,
        };
    }
    let unique_sub_cov = dedup_sub_against_seen(scored_rows, slab, sub_raw, seen_exact_hashes);
    let max_possible_cov = unique_full_cov_len
        .saturating_add(spec.pruned_full_cov)
        .saturating_add(unique_sub_cov.len());
    if max_possible_cov < policy.filter_min_enable {
        let unshadowed_sub = prune_sub_floor_rows_shadowed_by_full_length_banded(
            scored_rows,
            slab,
            unique_full_cov,
            &unique_sub_cov,
        );
        return ResolvedStratifiedPools {
            pruned_full_buckets: bucket_indices_by_qid_10(scored_rows, unique_full_cov),
            pruned_sub_buckets: bucket_indices_by_qid_10(scored_rows, &unshadowed_sub),
            qsc_gate_active: false,
            pre_clone_full_passing: pre_clone_full_sparse,
        };
    }

    let (qsc_ok_full, qsc_bad_full): (Vec<usize>, Vec<usize>) =
        unique_full_cov.iter().copied().partition(|&idx| {
            let r = scored_rows[idx];
            policy.passes(r.qsc_mmseqs, r.qsc_gapped)
        });
    let unshadowed_sub = prune_sub_floor_rows_shadowed_by_full_length_banded(
        scored_rows,
        slab,
        &qsc_ok_full,
        &unique_sub_cov,
    );
    let effective_cov = unique_full_cov_len
        .saturating_add(spec.pruned_full_cov)
        .saturating_add(unshadowed_sub.len());
    if effective_cov < policy.filter_min_enable {
        let final_sub = prune_sub_floor_rows_shadowed_by_full_length_banded(
            scored_rows,
            slab,
            &qsc_bad_full,
            &unshadowed_sub,
        );
        return ResolvedStratifiedPools {
            pruned_full_buckets: bucket_indices_by_qid_10(scored_rows, unique_full_cov),
            pruned_sub_buckets: bucket_indices_by_qid_10(scored_rows, &final_sub),
            qsc_gate_active: false,
            pre_clone_full_passing: pre_clone_full_sparse,
        };
    }

    finalize_joint_qsc_and_clone_pools(scored_rows, slab, unique_full_cov, &unshadowed_sub, spec)
}

/// Executes the two exhaustive, non-divergent `(full, sub)` `qsc` and clone-pruning regimes
/// (`INV-5BAND-POSTPRUNE-ORDER-1`, `INV-PRUNESTATS-NO-BARCODE-LEAK-5`).
fn resolve_full_and_sub_qsc_and_clone_pools<'a>(
    scored_rows: &mut [ScoredProjectedRowSpan],
    slab: &'a NormalizedMatchSlab,
    unique_full_cov: Vec<usize>,
    sub_raw: &[usize],
    seen_exact_hashes: &mut MatchRowDedupMap<'a>,
    spec: PoolResolutionSpec,
) -> ResolvedStratifiedPools {
    let policy = MemberQscFilterPolicy::UNPAIRED_DEFAULT;
    let unique_full_cov_len = unique_full_cov.len();
    if unique_full_cov_len.saturating_add(spec.pruned_full_cov) < policy.filter_min_enable {
        return resolve_sparse_full_and_sub_pools(
            scored_rows,
            slab,
            &unique_full_cov,
            sub_raw,
            seen_exact_hashes,
            spec,
        );
    }

    let (full_passing, _) = apply_unpaired_qsc_gate(
        scored_rows,
        unique_full_cov,
        policy,
        spec.max_total,
        spec.pruned_full_cov,
        spec.pruned_full_qsc,
    );
    let pre_clone_full_passing = full_passing.len().saturating_add(spec.pruned_full_qsc);
    let mut pruned_full_buckets = bucket_indices_by_qid_10(scored_rows, &full_passing);
    prune_bucket_clones_coverage_descending(
        scored_rows,
        slab,
        &mut pruned_full_buckets,
        pre_clone_full_passing,
        spec.min_shared_cols,
        spec.clone_prune_ceiling,
    );
    let pruned_sub_buckets = if sub_raw.is_empty() {
        core::array::from_fn(|_| Vec::new())
    } else {
        let unique_sub_cov = dedup_sub_against_seen(scored_rows, slab, sub_raw, seen_exact_hashes);
        let pruned_full_flat: Vec<usize> = pruned_full_buckets.iter().flatten().copied().collect();
        let unshadowed_sub = prune_sub_floor_rows_shadowed_by_full_length_banded(
            scored_rows,
            slab,
            &pruned_full_flat,
            &unique_sub_cov,
        );
        let (sub_passing, _) = apply_unpaired_qsc_gate(
            scored_rows,
            unshadowed_sub,
            policy,
            spec.max_total,
            unique_full_cov_len.saturating_add(spec.pruned_full_cov),
            pre_clone_full_passing,
        );
        let combined_pre_clone = pre_clone_full_passing.saturating_add(sub_passing.len());
        let mut sub_buckets = bucket_indices_by_qid_10(scored_rows, &sub_passing);
        prune_bucket_clones_coverage_descending(
            scored_rows,
            slab,
            &mut sub_buckets,
            combined_pre_clone,
            spec.min_shared_cols,
            spec.clone_prune_ceiling,
        );
        sub_buckets
    };
    ResolvedStratifiedPools {
        pruned_full_buckets,
        pruned_sub_buckets,
        qsc_gate_active: true,
        pre_clone_full_passing,
    }
}

fn build_five_band_col_depths(
    scored_rows: &[ScoredProjectedRowSpan],
    slab: &NormalizedMatchSlab,
    full_buckets: &[Vec<usize>; 10],
    need_global: bool,
) -> (Vec<u32>, Vec<u32>, usize) {
    let query_len = slab.query_len;
    let mut col_depth_by_band = vec![0u32; COLABFOLD_QID_BANDS.saturating_mul(query_len)];
    let mut count_full_pass = 0usize;
    for bucket in full_buckets {
        for &idx in bucket {
            count_full_pass = count_full_pass.saturating_add(1);
            let band = colabfold_qid_band(scored_rows[idx].qid);
            let start = band * query_len;
            add_row_match_cols_to_depth(
                slab,
                idx,
                &mut col_depth_by_band[start..start + query_len],
            );
        }
    }
    let full_global_col_depth = if need_global {
        let mut global = vec![0u32; query_len];
        for band in 0..COLABFOLD_QID_BANDS {
            let start = band * query_len;
            for (g, &d) in global
                .iter_mut()
                .zip(&col_depth_by_band[start..start + query_len])
            {
                *g = g.saturating_add(d);
            }
        }
        global
    } else {
        Vec::new()
    };
    (col_depth_by_band, full_global_col_depth, count_full_pass)
}

/// Smoothly admits post-prune, unshadowed, `qsc`-passing sub-floor domain rows into
/// `pruned_full_buckets` independently per `Mirdita et al. 2022` Methods §2.2.2 sequence-identity
/// band (`[0,20], (20,40], (40,60], (60,80], (80,100]`) up to `diff_band =
/// MMSEQS_MSA_DIFF.min(max_total)` (`3,000` per band verbatim; `1,024` at MCP cap)
/// (`INV-5BAND-DIFF-ADMISSION-2`).
fn admit_sub_floor_rows_five_band_diff(
    scored_rows: &mut [ScoredProjectedRowSpan],
    slab: &NormalizedMatchSlab,
    mut merged_buckets: [Vec<usize>; 10],
    pruned_sub_buckets: &[Vec<usize>; 10],
    max_total: usize,
) -> ([Vec<usize>; 10], usize) {
    let total_sub: usize = pruned_sub_buckets.iter().map(Vec::len).sum();
    if total_sub == 0 || slab.query_len == 0 || max_total == 0 {
        return (merged_buckets, 0);
    }
    let query_len = slab.query_len;
    let has_plan_free = pruned_sub_buckets
        .iter()
        .flatten()
        .any(|&idx| scored_rows[idx].domain_group.is_none());
    let (mut col_depth_by_band, full_global_col_depth, count_full_pass) =
        build_five_band_col_depths(scored_rows, slab, &merged_buckets, has_plan_free);

    let mut sub_by_band: [Vec<usize>; COLABFOLD_QID_BANDS] = core::array::from_fn(|_| Vec::new());
    for &idx in pruned_sub_buckets.iter().flatten() {
        sub_by_band[colabfold_qid_band(scored_rows[idx].qid)].push(idx);
    }

    let diff_band = MMSEQS_MSA_DIFF.min(u32::try_from(max_total).unwrap_or(u32::MAX));
    let mut group_spans: Vec<ConstructSpan1> = if has_plan_free {
        full_query_span1(query_len).map_or_else(Vec::new, |full| vec![full])
    } else {
        Vec::new()
    };
    let mut admitted_sub_count = 0usize;

    for (band, mut band_rows) in sub_by_band.into_iter().enumerate() {
        if band_rows.is_empty() {
            continue;
        }
        band_rows.sort_unstable_by_key(|&idx| {
            let r = scored_rows[idx];
            (
                core::cmp::Reverse(r.non_gap_cols),
                core::cmp::Reverse(r.qsc_gapped),
                r.x_cols,
                idx,
            )
        });
        let start = band * query_len;
        let band_depth = &mut col_depth_by_band[start..start + query_len];
        for idx in band_rows {
            let cand_non_gap = slab.row_non_gap(idx);
            if cand_non_gap == 0 {
                scored_rows[idx].domain_cov = 0;
                continue;
            }
            let is_plan_free = scored_rows[idx].domain_group.is_none();
            let (s0, e0) = slab.row_span0(idx);
            let cols = slab.row_cols(idx);
            let mut deficit_observed = 0usize;
            for col in s0..e0 {
                if cols[col] == b'-' {
                    continue;
                }
                let below_band = band_depth[col] < diff_band;
                let passes_plan_free = !is_plan_free
                    || count_full_pass == 0
                    || usize::try_from(full_global_col_depth[col])
                        .unwrap_or(usize::MAX)
                        .saturating_mul(2)
                        < count_full_pass;
                if below_band && passes_plan_free {
                    deficit_observed += 1;
                }
            }
            if deficit_observed.saturating_mul(2) < cand_non_gap {
                scored_rows[idx].domain_cov = 0;
                continue;
            }
            add_row_match_cols_to_depth(slab, idx, band_depth);
            if is_plan_free && let Some(row_span) = scored_rows[idx].aligned_query_span {
                let rs0 = usize::from(row_span.start_1based() - 1).min(query_len);
                let re0 = usize::from(row_span.end_1based()).min(query_len);
                let span_len = re0.saturating_sub(rs0).max(1);
                let eff_dom = u8::try_from(
                    ((usize::from(scored_rows[idx].non_gap_cols) * 100) / span_len).min(100),
                )
                .unwrap_or(100);
                scored_rows[idx].domain_cov = eff_dom;
                if let Some(g) =
                    assign_plan_free_domain_group(&mut group_spans, row_span, query_len)
                {
                    scored_rows[idx].domain_group = Some(g);
                }
            }
            let b10 = (usize::from(scored_rows[idx].qid) / 10).min(9);
            merged_buckets[b10].push(idx);
            admitted_sub_count = admitted_sub_count.saturating_add(1);
        }
    }

    (merged_buckets, admitted_sub_count)
}

fn row_aligned_span0(row: &ScoredProjectedRowSpan, query_len: usize) -> (usize, usize) {
    match row.aligned_query_span {
        Some(span) => (
            usize::from(span.start_1based() - 1).min(query_len),
            usize::from(span.end_1based()).min(query_len),
        ),
        None => (0, query_len),
    }
}

fn add_row_match_cols_to_depth(slab: &NormalizedMatchSlab, row_idx: usize, col_depth: &mut [u32]) {
    for (slot, &b) in col_depth.iter_mut().zip(slab.row_cols(row_idx)) {
        if b != b'-' {
            *slot = slot.saturating_add(1);
        }
    }
}

/// Builds a deterministic 10-bucket interleaved candidate queue ordering higher-coverage
/// multi-domain bridging homologs ahead of single-domain fragments (`qcov DESC, idx ASC`) within
/// each identity bucket.
fn interleave_buckets_full_cov_first(
    scored_rows: &[ScoredProjectedRowSpan],
    buckets: &[Vec<usize>; 10],
) -> Vec<usize> {
    let ordered: [Vec<usize>; 10] = core::array::from_fn(|b| {
        let mut sorted = buckets[b].clone();
        sorted.sort_unstable_by(|&a, &b_idx| {
            scored_rows[b_idx]
                .qcov
                .cmp(&scored_rows[a].qcov)
                .then_with(|| a.cmp(&b_idx))
        });
        sorted
    });
    let total: usize = ordered.iter().map(Vec::len).sum();
    let max_len = ordered.iter().map(Vec::len).max().unwrap_or(0);
    let mut out = Vec::with_capacity(total);
    for pos in 0..max_len {
        for bucket in &ordered {
            if let Some(&idx) = bucket.get(pos) {
                out.push(idx);
            }
        }
    }
    out
}

/// Computes total observed per-column coverage depth across `indices` over `slab`.
fn compute_total_col_depth(slab: &NormalizedMatchSlab, indices: &[usize]) -> Vec<u32> {
    let mut total_col_depth = vec![0u32; slab.query_len];
    for &idx in indices {
        add_row_match_cols_to_depth(slab, idx, &mut total_col_depth);
    }
    total_col_depth
}

/// Returns `true` iff `indices` exhibits genuine multi-domain column depth imbalance: either any
/// row has `qcov < 50`, or a contiguous run of `>= (query_len / 10).clamp(30, 50).min(query_len)`
/// observed columns has depth `< max_col_depth / 2`. Excludes `20–29 aa` single-domain signal
/// peptides and terminal fraying while catching `SH3`/`SH2` (`SRC_2SRC`), `RBD`/`CRD` (`BRAF_766`),
/// and `D2`/`D3` (`1YGY_A`).
fn has_column_depth_imbalance(
    scored_rows: &[ScoredProjectedRowSpan],
    query_len: usize,
    indices: &[usize],
    total_col_depth: &[u32],
) -> bool {
    if query_len == 0 || indices.len() <= 1 {
        return false;
    }
    if indices.iter().any(|&idx| scored_rows[idx].qcov < 50) {
        return true;
    }
    let max_depth = total_col_depth.iter().copied().max().unwrap_or(0);
    if max_depth < 2 {
        return false;
    }
    let min_imbalance_span = (query_len / 10).clamp(30, 50).min(query_len);
    let mut run = 0usize;
    for &d in total_col_depth {
        if d > 0 && d.saturating_mul(2) < max_depth {
            run += 1;
            if run >= min_imbalance_span {
                return true;
            }
        } else {
            run = 0;
        }
    }
    false
}

/// Canonical `MMseqs2` / `HHblits` per-column `-diff` row selection (Remmert et al. 2012;
/// Steinegger & Söding 2017, `MMSEQS_MSA_DIFF = 3_000`) retiring the ad-hoc 16-row domain floor.
/// Reduces bit-identically to 10-bucket `compute_stratified_cluster_quotas` on column-balanced
/// single-domain queries (`INV-CF-PERCOL-DIFF-BALANCER-1`).
fn select_stratified_column_balanced(
    scored_rows: &[ScoredProjectedRowSpan],
    slab: &NormalizedMatchSlab,
    buckets: &[Vec<usize>; 10],
    bucket_caps: &[usize; 10],
    max_total: usize,
) -> Vec<usize> {
    let all_indices: Vec<usize> = buckets.iter().flatten().copied().collect();
    let total_col_depth = compute_total_col_depth(slab, &all_indices);
    if !has_column_depth_imbalance(scored_rows, slab.query_len, &all_indices, &total_col_depth) {
        let mut selected_indices = Vec::with_capacity(max_total);
        let bucket_quotas = compute_stratified_cluster_quotas(bucket_caps, max_total);
        for (bucket, quota) in buckets.iter().zip(bucket_quotas) {
            if quota == 0 {
                continue;
            }
            for pos in crate::reader::search::select_strided_indices_pub(bucket.len(), quota) {
                selected_indices.push(bucket[pos]);
            }
        }
        return selected_indices;
    }

    let query_len = slab.query_len;
    let interleaved = interleave_buckets_full_cov_first(scored_rows, buckets);
    let mut selected_indices = Vec::with_capacity(max_total);
    let mut is_selected = vec![false; scored_rows.len()];
    let mut col_depth = vec![0u32; query_len];
    let diff_cap = MMSEQS_MSA_DIFF.min(u32::try_from(max_total).unwrap_or(u32::MAX));
    let step = (diff_cap / 24).max(1);
    let mut level = step;

    while selected_indices.len() < max_total {
        let mut added_in_level = 0usize;
        for &idx in &interleaved {
            if selected_indices.len() >= max_total {
                break;
            }
            if is_selected[idx] {
                continue;
            }
            let (s0, e0) = row_aligned_span0(&scored_rows[idx], query_len);
            if span_has_column_deficit(&col_depth, s0, e0, level) {
                is_selected[idx] = true;
                selected_indices.push(idx);
                add_row_match_cols_to_depth(slab, idx, &mut col_depth);
                added_in_level += 1;
            }
        }
        if level >= diff_cap {
            break;
        }
        if added_in_level == 0 || level < diff_cap {
            level = level.saturating_add(step).min(diff_cap);
        }
    }

    let rem_budget = max_total.saturating_sub(selected_indices.len());
    if rem_budget == 0 {
        return selected_indices;
    }
    let rem_buckets: [Vec<usize>; 10] = core::array::from_fn(|b| {
        buckets[b]
            .iter()
            .copied()
            .filter(|&idx| !is_selected[idx])
            .collect()
    });
    let rem_caps: [usize; 10] = core::array::from_fn(|b| rem_buckets[b].len());
    let bucket_quotas = compute_stratified_cluster_quotas(&rem_caps, rem_budget);
    for (bucket, quota) in rem_buckets.iter().zip(bucket_quotas) {
        if quota == 0 {
            continue;
        }
        for pos in crate::reader::search::select_strided_indices_pub(bucket.len(), quota) {
            selected_indices.push(bucket[pos]);
        }
    }
    selected_indices
}

/// Minimum high-identity (`80–100%`) bucket row count required before high-ID `>= 95%` clone
/// pruning activates on `100..999`-row MSAs (`INV-CF-HIGH-ID-CLONE-PRUNE-1`).
const HIGH_ID_CLONE_PRUNE_MIN_ROWS: usize = 64;

/// Minimum coverage+`qsc`-passing row count for all-bucket (`0..=9`) `>= 95%` near-duplicate
/// pruning and within-cluster `>= 90%` clone collapse, matching `MMseqs2` `result2msa
/// --max-seq-id 0.95 --filter-min-enable 1000` (`INV-CF-HIGH-ID-CLONE-PRUNE-1`).
const ALL_BUCKET_CLONE_PRUNE_MIN_ROWS: usize = 1_000;

#[derive(Copy, Clone)]
struct WithinClusterRowRef {
    slab_idx: usize,
    row_idx: usize,
    passes_qsc: bool,
    non_gap_cols: u16,
    qsc_gapped: QscHalfBitsPerColX10,
    x_cols: u16,
}

/// Per-cluster L1-cache-resident coverage-descending `>= 90%`-ID (`9/10`) SIMD near-duplicate
/// pruning executed right after decoding a cluster's members when `total_selected >= 1,000`
/// (`INV-CF-HIGH-ID-CLONE-PRUNE-1`). Collapses within-clade `UniRef100` strain isolates across all
/// identity buckets (`0..=9`) before cross-cluster merge without hitting global rep caps.
fn prune_within_cluster_near_duplicates(
    query_len: usize,
    slabs: &mut [ProjectedClusterSlab],
    threshold: NearDupThreshold,
) -> WithinClusterPruneStats {
    let total_rows: usize = slabs.iter().map(|s| s.rows.len()).sum();
    if query_len == 0 || total_rows < 4 {
        return WithinClusterPruneStats::default();
    }
    let mut flat_refs: Vec<WithinClusterRowRef> = Vec::with_capacity(total_rows);
    for (s_idx, slab) in slabs.iter().enumerate() {
        for (r_idx, row) in slab.rows.iter().enumerate() {
            let passes_qsc =
                MemberQscFilterPolicy::UNPAIRED_DEFAULT.passes(row.qsc_mmseqs, row.qsc_gapped);
            flat_refs.push(WithinClusterRowRef {
                slab_idx: s_idx,
                row_idx: r_idx,
                passes_qsc,
                non_gap_cols: row.non_gap_cols,
                qsc_gapped: row.qsc_gapped,
                x_cols: row.x_cols,
            });
        }
    }
    // Order `qsc`-passing, higher observed non-X coverage, higher `qsc_gapped`, fewer `X` columns
    // strictly ahead so clean full-length homologs always represent `X`-masked copies.
    flat_refs.sort_unstable_by_key(|r| {
        (
            core::cmp::Reverse(r.passes_qsc),
            core::cmp::Reverse(r.non_gap_cols),
            core::cmp::Reverse(r.qsc_gapped),
            r.x_cols,
            r.slab_idx,
            r.row_idx,
        )
    });

    let mut norm_slab = NormalizedMatchSlab::with_capacity(query_len, total_rows);
    for r in &flat_refs {
        let slab = &slabs[r.slab_idx];
        let span = slab.rows[r.row_idx].span;
        let start = span.seq_start as usize;
        let end = start + (span.seq_len as usize);
        norm_slab.push_normalized_seq(&slab.buf[start..end]);
    }
    let all_slots: Vec<usize> = (0..total_rows).collect();
    let cfg = BucketNearDupConfig {
        min_shared_cols: 16.min(query_len).max(1),
        threshold,
        max_reps: MAX_BUCKET_PRUNE_REPS,
    };
    let kept_slots = prune_bucket_near_duplicates(&all_slots, &norm_slab, cfg).diverse;
    if kept_slots.len() == total_rows {
        return WithinClusterPruneStats::default();
    }
    let mut keep_flags: Vec<Vec<bool>> = slabs.iter().map(|s| vec![false; s.rows.len()]).collect();
    for slot in kept_slots {
        let r = flat_refs[slot];
        keep_flags[r.slab_idx][r.row_idx] = true;
    }
    let mut stats = WithinClusterPruneStats::default();
    for (slab, flags) in slabs.iter_mut().zip(keep_flags) {
        let mut pos = 0usize;
        slab.rows.retain(|row| {
            let keep = flags[pos];
            pos += 1;
            if !keep {
                stats.record_dropped(row);
            }
            keep
        });
    }
    stats
}

/// Applies `MemberQscFilterPolicy::UNPAIRED_DEFAULT` to coverage-passing deduplicated indices,
/// honoring `MMseqs2` `--filter-min-enable 100` with deterministic non-negative backfill when
/// `>= 100` coverage-passing rows exist (`INV-CF-MEMBER-QSC-GATE-1`).
fn apply_unpaired_qsc_gate(
    scored_rows: &[ScoredProjectedRowSpan],
    unique_cov_passing: Vec<usize>,
    policy: MemberQscFilterPolicy,
    max_total: usize,
    pruned_cov_passing: usize,
    pruned_qsc_passing: usize,
) -> (Vec<usize>, bool) {
    if unique_cov_passing.len().saturating_add(pruned_cov_passing) < policy.filter_min_enable {
        return (unique_cov_passing, false);
    }
    let mut passing = Vec::with_capacity(unique_cov_passing.len());
    let mut rejected = Vec::new();
    for idx in unique_cov_passing {
        let r = scored_rows[idx];
        if policy.passes(r.qsc_mmseqs, r.qsc_gapped) {
            passing.push(idx);
        } else {
            rejected.push(idx);
        }
    }
    let min_target = policy.filter_min_enable.min(max_total);
    let effective_passing = passing.len().saturating_add(pruned_qsc_passing);
    if effective_passing < min_target && !rejected.is_empty() {
        let mut non_neg: Vec<usize> = rejected
            .into_iter()
            .filter(|&idx| scored_rows[idx].qsc_gapped >= QscHalfBitsPerColX10::ZERO)
            .collect();
        non_neg.sort_unstable_by_key(|&idx| {
            let r = scored_rows[idx];
            (
                core::cmp::Reverse(r.qsc_mmseqs),
                core::cmp::Reverse(r.qsc_gapped),
                core::cmp::Reverse(r.qcov),
                core::cmp::Reverse(r.qid),
                idx,
            )
        });
        let need = min_target.saturating_sub(effective_passing);
        passing.extend(non_neg.into_iter().take(need));
        passing.sort_unstable();
    }
    (passing, true)
}

/// Coverage-descending, permutation-invariant `>= 95%`-ID clone pruning (`MMseqs2` `result2msa
/// --max-seq-id 0.95 --filter-min-enable 1000`), executed before the `<= max_total` branch:
/// - When `pre_clone_prune_passing_count >= 1,000`: prunes across ALL 10 identity buckets (`0..=9`).
/// - When `100 <= pre_clone_prune_passing_count < 1,000` and `buckets[8..=9] > 64`: prunes high-ID
///   buckets `8..=9` (`80–100%` ID to query) while keeping `< 80%`-ID buckets untouched.
///
/// (`INV-CF-HIGH-ID-CLONE-PRUNE-1`).
fn prune_bucket_clones_coverage_descending(
    scored_rows: &[ScoredProjectedRowSpan],
    slab: &NormalizedMatchSlab,
    buckets: &mut [Vec<usize>; 10],
    pre_clone_prune_passing_count: usize,
    min_shared_cols: usize,
    clone_prune_ceiling: ClonePruneCeiling,
) {
    let Some(threshold) = bucket_clone_prune_threshold(clone_prune_ceiling) else {
        return;
    };
    let cfg = BucketNearDupConfig {
        min_shared_cols,
        threshold,
        max_reps: MAX_BUCKET_PRUNE_REPS * 2,
    };
    let prune_one = |bucket: &mut Vec<usize>| {
        if bucket.len() <= 1 {
            return;
        }
        bucket.sort_unstable_by_key(|&idx| {
            let r = scored_rows[idx];
            (
                core::cmp::Reverse(r.non_gap_cols),
                core::cmp::Reverse(r.qsc_gapped),
                r.x_cols,
                idx,
            )
        });
        *bucket = prune_bucket_near_duplicates(bucket, slab, cfg).diverse;
    };
    if pre_clone_prune_passing_count >= ALL_BUCKET_CLONE_PRUNE_MIN_ROWS {
        buckets.par_iter_mut().for_each(prune_one);
    } else if buckets[8].len().saturating_add(buckets[9].len()) > HIGH_ID_CLONE_PRUNE_MIN_ROWS {
        let (tail_b8, tail_b9) = buckets.split_at_mut(9);
        rayon::join(|| prune_one(&mut tail_b8[8]), || prune_one(&mut tail_b9[0]));
    }
}

#[inline]
fn compute_adaptive_min_cov_floor(
    scored_rows: &[ScoredProjectedRowSpan],
    within_cluster_prune: WithinClusterPruneStats,
) -> u8 {
    let eff_n_rows = scored_rows.len().saturating_add(within_cluster_prune.total);
    let eff_count_ge_50 = scored_rows
        .iter()
        .filter(|r| r.qcov >= 50)
        .count()
        .saturating_add(within_cluster_prune.qcov_ge_50);
    let eff_count_ge_35 = scored_rows
        .iter()
        .filter(|r| r.qcov >= 35)
        .count()
        .saturating_add(within_cluster_prune.qcov_ge_35);
    if eff_count_ge_50 >= 64 || eff_count_ge_50 * 2 >= eff_n_rows {
        50
    } else if eff_count_ge_35 >= 32 || eff_count_ge_35 * 2 >= eff_n_rows {
        35
    } else {
        20
    }
}

pub(super) fn select_stratified_and_front_loaded_indices(
    query_len: usize,
    scored_rows: &mut [ScoredProjectedRowSpan],
    bufs: &[Vec<u8>],
    max_total: usize,
    within_cluster_prune: WithinClusterPruneStats,
    clone_prune_ceiling: ClonePruneCeiling,
) -> Vec<usize> {
    if scored_rows.is_empty() || max_total == 0 || query_len == 0 {
        return Vec::new();
    }
    let n_rows = scored_rows.len();
    let min_cov_floor = compute_adaptive_min_cov_floor(scored_rows, within_cluster_prune);
    let slab = NormalizedMatchSlab::from_rows(query_len, scored_rows, bufs);

    let DecodedRowPartitions {
        full: full_raw,
        sub: sub_raw,
        fallback: fallback_raw,
    } = partition_decoded_rows_for_floor(scored_rows, query_len, min_cov_floor);

    let ExactDedupPartition {
        winners: unique_full_cov,
        by_cols: mut seen_exact_hashes,
    } = dedup_exact_normalized_match_rows(scored_rows, &slab, &full_raw);

    let (pruned_full_cov, pruned_full_qsc) =
        within_cluster_prune.full_passing_counts_for_floor(min_cov_floor);
    let min_shared_cols = 16.min(slab.query_len).max(1);
    let ResolvedStratifiedPools {
        pruned_full_buckets,
        pruned_sub_buckets,
        qsc_gate_active,
        pre_clone_full_passing,
    } = resolve_full_and_sub_qsc_and_clone_pools(
        scored_rows,
        &slab,
        unique_full_cov,
        &sub_raw,
        &mut seen_exact_hashes,
        PoolResolutionSpec {
            min_cov_floor,
            max_total,
            pruned_full_cov,
            pruned_full_qsc,
            min_shared_cols,
            clone_prune_ceiling,
        },
    );

    let (buckets, admitted_sub_count) = admit_sub_floor_rows_five_band_diff(
        scored_rows,
        &slab,
        pruned_full_buckets,
        &pruned_sub_buckets,
        max_total,
    );
    let pre_clone_passing_count = pre_clone_full_passing.saturating_add(admitted_sub_count);
    let total_unique_passing: usize = buckets.iter().map(Vec::len).sum();

    let mut selected_indices: Vec<usize> = Vec::with_capacity(max_total.min(n_rows));
    if total_unique_passing <= max_total {
        for bucket in &buckets {
            selected_indices.extend_from_slice(bucket);
        }
        // Only backfill lower-coverage fragments if genuinely passing rows are sparse (< 64),
        // filtering out negative-qsc fragments when qsc gating is active.
        if pre_clone_passing_count < 64 && !fallback_raw.is_empty() {
            let eligible_fallback: Vec<usize> = if qsc_gate_active {
                fallback_raw
                    .into_iter()
                    .filter(|&idx| scored_rows[idx].qsc_gapped >= QscHalfBitsPerColX10::ZERO)
                    .collect()
            } else {
                fallback_raw
            };
            let need = (64usize.min(max_total)).saturating_sub(selected_indices.len());
            if need > 0 && !eligible_fallback.is_empty() {
                let unique_fallback = dedup_fallback_against_seen(
                    scored_rows,
                    &slab,
                    &eligible_fallback,
                    &seen_exact_hashes,
                );
                selected_indices.extend(unique_fallback.into_iter().take(need));
            }
        }
    } else {
        selected_indices = select_overcap_pruned_stratified_indices(
            scored_rows,
            &slab,
            &buckets,
            max_total,
            clone_prune_ceiling,
        );
    }

    selected_indices.sort_unstable();
    front_load_diverse_projected_indices_with_slab(scored_rows, &slab, selected_indices)
}

/// Maximum `< 90%`-pruning representatives tracked per sequence-identity bucket during
/// within-cluster and over-cap redundancy reduction (`512` within-cluster / over-cap; `1,024`
/// cross-cluster bucket pruning) (`INV-CF-PRECAP-DEDUP-1`, `INV-SLAB-SPAN-SIMD-REPCAP-3`).
const MAX_BUCKET_PRUNE_REPS: usize = 512;

/// Flat contiguous normalized match-column slab (`n_rows * query_len` uppercase/gap bytes) plus
/// exact normalized `[span_s0, span_e0)` half-open bounds (`4 B/row`) built once and shared across
/// exact deduplication, subsumption pruning, over-cap pruning, and Tier-1 front-loading
/// (`INV-CF-PRECAP-DEDUP-1`, `INV-SLAB-SPAN-SIMD-REPCAP-3`).
struct NormalizedMatchSlab {
    query_len: usize,
    data: Vec<u8>,
    non_gap_counts: Vec<u16>,
    span_s0: Vec<u16>,
    span_e0: Vec<u16>,
}

impl NormalizedMatchSlab {
    fn with_capacity(query_len: usize, n_rows: usize) -> Self {
        Self {
            query_len,
            data: Vec::with_capacity(n_rows.saturating_mul(query_len)),
            non_gap_counts: Vec::with_capacity(n_rows),
            span_s0: Vec::with_capacity(n_rows),
            span_e0: Vec::with_capacity(n_rows),
        }
    }

    fn from_rows(query_len: usize, rows: &[ScoredProjectedRowSpan], bufs: &[Vec<u8>]) -> Self {
        let mut slab = Self::with_capacity(query_len, rows.len());
        for row in rows {
            slab.push_normalized_seq(row.seq(bufs));
        }
        slab
    }

    fn from_indexed_seqs<'a, F>(query_len: usize, indices: &[usize], seq_at: F) -> Self
    where
        F: Fn(usize) -> &'a [u8],
    {
        let mut slab = Self::with_capacity(query_len, indices.len());
        for &row_idx in indices {
            slab.push_normalized_seq(seq_at(row_idx));
        }
        slab
    }

    fn push_normalized_seq(&mut self, seq: &[u8]) {
        let query_len = self.query_len;
        let mut written = 0usize;
        let mut non_gap = 0u16;
        let mut first_non_gap: Option<u16> = None;
        let mut last_non_gap = 0u16;
        for &b in seq {
            if !b.is_ascii_lowercase() {
                let up = b.to_ascii_uppercase();
                // Map IUPAC-IUBMB `X` to `b'-'` inside the comparison-only slab so clean
                // full-length homologs outrank and prune `X`-masked copies (`INV-MSA-IUPAC-X-UNOBSERVED-1`).
                let norm = if up == b'.' || up == b'X' { b'-' } else { up };
                if norm != b'-' {
                    non_gap = non_gap.saturating_add(1);
                    let col_u16 = u16::try_from(written).unwrap_or(u16::MAX);
                    if first_non_gap.is_none() {
                        first_non_gap = Some(col_u16);
                    }
                    last_non_gap = col_u16;
                }
                self.data.push(norm);
                written += 1;
                if written == query_len {
                    break;
                }
            }
        }
        while written < query_len {
            self.data.push(b'-');
            written += 1;
        }
        self.non_gap_counts.push(non_gap);
        let (s0, e0) = match first_non_gap {
            Some(first) => (first, last_non_gap.saturating_add(1)),
            None => (0, 0),
        };
        self.span_s0.push(s0);
        self.span_e0.push(e0);
    }

    #[inline]
    fn row_cols(&self, slot: usize) -> &[u8] {
        let start = slot * self.query_len;
        &self.data[start..start + self.query_len]
    }

    #[inline]
    fn row_non_gap(&self, slot: usize) -> usize {
        usize::from(self.non_gap_counts[slot])
    }

    #[inline]
    fn row_span0(&self, slot: usize) -> (usize, usize) {
        (
            usize::from(self.span_s0[slot]),
            usize::from(self.span_e0[slot]),
        )
    }
}

#[derive(Copy, Clone, Default)]
struct Fnv1aBuildHasher;

impl core::hash::BuildHasher for Fnv1aBuildHasher {
    type Hasher = pvault_core::hash::Fnv1a64;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        pvault_core::hash::Fnv1a64::new()
    }
}

type MatchRowDedupMap<'a> = std::collections::HashMap<&'a [u8], usize, Fnv1aBuildHasher>;

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ExactDedupWinnerKey {
    domain_cov: u8,
    qcov: u8,
    qsc_gapped: QscHalfBitsPerColX10,
    rev_x_cols: core::cmp::Reverse<u16>,
    qid: u8,
    rev_row_idx: core::cmp::Reverse<usize>,
}

#[inline]
fn exact_dedup_winner_key(
    scored_rows: &[ScoredProjectedRowSpan],
    idx: usize,
) -> ExactDedupWinnerKey {
    let r = scored_rows[idx];
    ExactDedupWinnerKey {
        domain_cov: r.domain_cov,
        qcov: r.qcov,
        qsc_gapped: r.qsc_gapped,
        rev_x_cols: core::cmp::Reverse(r.x_cols),
        qid: r.qid,
        rev_row_idx: core::cmp::Reverse(idx),
    }
}

struct ExactDedupPartition<'a> {
    winners: Vec<usize>,
    by_cols: MatchRowDedupMap<'a>,
}

fn dedup_exact_normalized_match_rows<'a>(
    scored_rows: &[ScoredProjectedRowSpan],
    slab: &'a NormalizedMatchSlab,
    candidate_indices: &[usize],
) -> ExactDedupPartition<'a> {
    let mut by_cols =
        MatchRowDedupMap::with_capacity_and_hasher(candidate_indices.len(), Fnv1aBuildHasher);
    for &idx in candidate_indices {
        let cols = slab.row_cols(idx);
        match by_cols.entry(cols) {
            std::collections::hash_map::Entry::Occupied(mut occ) => {
                if exact_dedup_winner_key(scored_rows, idx)
                    > exact_dedup_winner_key(scored_rows, *occ.get())
                {
                    occ.insert(idx);
                }
            }
            std::collections::hash_map::Entry::Vacant(vac) => {
                vac.insert(idx);
            }
        }
    }
    let mut winners: Vec<usize> = by_cols.values().copied().collect();
    winners.sort_unstable();
    ExactDedupPartition { winners, by_cols }
}

fn dedup_sub_against_seen<'a>(
    scored_rows: &[ScoredProjectedRowSpan],
    slab: &'a NormalizedMatchSlab,
    sub_indices: &[usize],
    seen_passing: &mut MatchRowDedupMap<'a>,
) -> Vec<usize> {
    let mut local_seen =
        MatchRowDedupMap::with_capacity_and_hasher(sub_indices.len(), Fnv1aBuildHasher);
    for &idx in sub_indices {
        let cols = slab.row_cols(idx);
        if seen_passing.contains_key(cols) {
            continue;
        }
        match local_seen.entry(cols) {
            std::collections::hash_map::Entry::Occupied(mut occ) => {
                if exact_dedup_winner_key(scored_rows, idx)
                    > exact_dedup_winner_key(scored_rows, *occ.get())
                {
                    occ.insert(idx);
                }
            }
            std::collections::hash_map::Entry::Vacant(vac) => {
                vac.insert(idx);
            }
        }
    }
    let mut out = Vec::with_capacity(local_seen.len());
    for (cols, idx) in local_seen {
        seen_passing.insert(cols, idx);
        out.push(idx);
    }
    out.sort_unstable();
    out
}

fn dedup_fallback_against_seen<'a>(
    scored_rows: &[ScoredProjectedRowSpan],
    slab: &'a NormalizedMatchSlab,
    fallback_indices: &[usize],
    seen_passing: &MatchRowDedupMap<'a>,
) -> Vec<usize> {
    let mut local_seen =
        MatchRowDedupMap::with_capacity_and_hasher(fallback_indices.len(), Fnv1aBuildHasher);
    for &idx in fallback_indices {
        let cols = slab.row_cols(idx);
        if seen_passing.contains_key(cols) {
            continue;
        }
        match local_seen.entry(cols) {
            std::collections::hash_map::Entry::Occupied(mut occ) => {
                if exact_dedup_winner_key(scored_rows, idx)
                    > exact_dedup_winner_key(scored_rows, *occ.get())
                {
                    occ.insert(idx);
                }
            }
            std::collections::hash_map::Entry::Vacant(vac) => {
                vac.insert(idx);
            }
        }
    }
    let mut out: Vec<usize> = local_seen.into_values().collect();
    out.sort_unstable();
    out
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum NearDupComparison {
    AtOrAbove = 1,
    StrictlyAbove = 2,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct NearDupThreshold {
    max_id_num: usize,
    max_id_den: usize,
    cmp: NearDupComparison,
}

impl NearDupThreshold {
    const DEFAULT_90_AT_OR_ABOVE: Self = Self {
        max_id_num: 9,
        max_id_den: 10,
        cmp: NearDupComparison::AtOrAbove,
    };

    const DEFAULT_95_AT_OR_ABOVE: Self = Self {
        max_id_num: 19,
        max_id_den: 20,
        cmp: NearDupComparison::AtOrAbove,
    };

    #[inline]
    const fn min_required_matches(self, denom: usize) -> usize {
        let prod = denom.saturating_mul(self.max_id_num);
        match self.cmp {
            NearDupComparison::AtOrAbove => prod.div_ceil(self.max_id_den),
            NearDupComparison::StrictlyAbove => (prod / self.max_id_den).saturating_add(1),
        }
    }

    #[inline]
    const fn is_near_dup(self, matches: usize, denom: usize) -> bool {
        let lhs = matches.saturating_mul(self.max_id_den);
        let rhs = denom.saturating_mul(self.max_id_num);
        match self.cmp {
            NearDupComparison::AtOrAbove => lhs >= rhs,
            NearDupComparison::StrictlyAbove => lhs > rhs,
        }
    }
}

#[inline]
const fn within_cluster_prune_threshold(ceiling: ClonePruneCeiling) -> Option<NearDupThreshold> {
    match ceiling {
        ClonePruneCeiling::Default90Within95Bucket => {
            Some(NearDupThreshold::DEFAULT_90_AT_OR_ABOVE)
        }
        ClonePruneCeiling::MaxPercent(p) => Some(NearDupThreshold {
            max_id_num: p.get() as usize,
            max_id_den: 100,
            cmp: NearDupComparison::StrictlyAbove,
        }),
        ClonePruneCeiling::Disabled => None,
    }
}

#[inline]
const fn bucket_clone_prune_threshold(ceiling: ClonePruneCeiling) -> Option<NearDupThreshold> {
    match ceiling {
        ClonePruneCeiling::Default90Within95Bucket => {
            Some(NearDupThreshold::DEFAULT_95_AT_OR_ABOVE)
        }
        ClonePruneCeiling::MaxPercent(p) => {
            let pct = if p.get() > 95 { p.get() } else { 95 };
            Some(NearDupThreshold {
                max_id_num: pct as usize,
                max_id_den: 100,
                cmp: NearDupComparison::StrictlyAbove,
            })
        }
        ClonePruneCeiling::Disabled => None,
    }
}

#[derive(Copy, Clone, Debug)]
struct BucketNearDupConfig {
    min_shared_cols: usize,
    threshold: NearDupThreshold,
    max_reps: usize,
}

struct BucketPrunePartition {
    diverse: Vec<usize>,
    near_dup: Vec<usize>,
}

fn prune_bucket_near_duplicates(
    bucket: &[usize],
    slab: &NormalizedMatchSlab,
    cfg: BucketNearDupConfig,
) -> BucketPrunePartition {
    let mut reps: Vec<(usize, usize, usize)> = Vec::with_capacity(bucket.len().min(cfg.max_reps));
    let mut diverse: Vec<usize> = Vec::with_capacity(bucket.len());
    let mut near_dup: Vec<usize> = Vec::new();
    for &row_idx in bucket {
        let cand_non_gap = slab.row_non_gap(row_idx);
        let (cs0, ce0) = slab.row_span0(row_idx);
        let cand_cols = slab.row_cols(row_idx);
        let mut is_near_dup = false;
        for &(rep_idx, rs0, re0) in &reps {
            let denom = cand_non_gap.min(slab.row_non_gap(rep_idx));
            if denom < cfg.min_shared_cols {
                continue;
            }
            let ov_s = cs0.max(rs0);
            let ov_e = ce0.min(re0);
            if ov_e.saturating_sub(ov_s) < cfg.threshold.min_required_matches(denom) {
                continue;
            }
            let (_, matches) = pvault_core::simd::count_shared_non_gap_and_matches(
                &cand_cols[ov_s..ov_e],
                &slab.row_cols(rep_idx)[ov_s..ov_e],
            );
            if cfg.threshold.is_near_dup(matches, denom) {
                is_near_dup = true;
                break;
            }
        }
        if is_near_dup {
            near_dup.push(row_idx);
        } else {
            diverse.push(row_idx);
            if reps.len() < cfg.max_reps {
                reps.push((row_idx, cs0, ce0));
            }
        }
    }
    BucketPrunePartition { diverse, near_dup }
}

fn select_overcap_pruned_stratified_indices(
    scored_rows: &[ScoredProjectedRowSpan],
    slab: &NormalizedMatchSlab,
    buckets: &[Vec<usize>; 10],
    max_total: usize,
    clone_prune_ceiling: ClonePruneCeiling,
) -> Vec<usize> {
    let Some(threshold) = within_cluster_prune_threshold(clone_prune_ceiling) else {
        let caps: [usize; 10] = core::array::from_fn(|b| buckets[b].len());
        return select_stratified_column_balanced(scored_rows, slab, buckets, &caps, max_total);
    };
    let cfg = BucketNearDupConfig {
        min_shared_cols: 16.min(slab.query_len).max(1),
        threshold,
        max_reps: MAX_BUCKET_PRUNE_REPS,
    };
    let pruned: Vec<BucketPrunePartition> = buckets
        .par_iter()
        .map(|bucket| prune_bucket_near_duplicates(bucket, slab, cfg))
        .collect();
    let mut pruned_iter = pruned.into_iter();
    let mut diverse_buckets: [Vec<usize>; 10] = core::array::from_fn(|_| Vec::new());
    let mut near_dup_buckets: [Vec<usize>; 10] = core::array::from_fn(|_| Vec::new());
    for b in 0..10 {
        if let Some(part) = pruned_iter.next() {
            diverse_buckets[b] = part.diverse;
            near_dup_buckets[b] = part.near_dup;
        }
    }
    let diverse_caps: [usize; 10] = core::array::from_fn(|b| diverse_buckets[b].len());
    let mut selected = select_stratified_column_balanced(
        scored_rows,
        slab,
        &diverse_buckets,
        &diverse_caps,
        max_total,
    );
    let backfill_floor = ALL_BUCKET_CLONE_PRUNE_MIN_ROWS.min(max_total);
    let rem = backfill_floor.saturating_sub(selected.len());
    if rem > 0 {
        let near_dup_caps: [usize; 10] = core::array::from_fn(|b| near_dup_buckets[b].len());
        let backfill_quotas = compute_stratified_cluster_quotas(&near_dup_caps, rem);
        for (bucket, quota) in near_dup_buckets.iter().zip(backfill_quotas) {
            if quota == 0 {
                continue;
            }
            for pos in crate::reader::search::select_strided_indices_pub(bucket.len(), quota) {
                selected.push(bucket[pos]);
            }
        }
    }
    selected
}

pub(super) struct ProjectedSlabPackSpec<'a, S: VaultStorage> {
    pub(super) reader: &'a VaultReader<S>,
    pub(super) header_format: MsaHeaderFormat,
    pub(super) max_total: usize,
    pub(super) within_cluster_prune: WithinClusterPruneStats,
    pub(super) clone_prune_ceiling: ClonePruneCeiling,
}

fn pack_scored_projected_indices_into_slab<S: VaultStorage>(
    reader: &VaultReader<S>,
    header_format: MsaHeaderFormat,
    scored_rows: &[ScoredProjectedRowSpan],
    bufs: &[Vec<u8>],
    ordered_indices: &[usize],
    touched_extents: &mut Vec<ByteExtent>,
) -> ExportedA3mSlab {
    if ordered_indices.is_empty() {
        return ExportedA3mSlab::default();
    }
    let surviving_headers = if header_format == MsaHeaderFormat::Accession {
        let mut sids = Vec::with_capacity(ordered_indices.len());
        for &idx in ordered_indices {
            if let Some(sid) = scored_rows.get(idx).and_then(|r| r.span.seq_id) {
                sids.push(sid);
            }
        }
        let meta = reader.metadata();
        meta.collect_header_page_extents(&sids, touched_extents);
        Some(meta.get_headers_batch(&sids))
    } else {
        None
    };

    let seq_bytes_total: usize = ordered_indices
        .iter()
        .filter_map(|&idx| scored_rows.get(idx))
        .map(|r| (r.span.seq_len as usize).saturating_add(64))
        .sum();
    let mut chunks = Vec::new();
    let mut cur = crate::reader::A3mChunkSlab {
        rows: Vec::with_capacity(ordered_indices.len()),
        buf: Vec::with_capacity(seq_bytes_total.min((u32::MAX as usize) / 2)),
    };
    let mut hdr_scratch = Vec::with_capacity(128);
    let mut batch_cursor = 0usize;
    let mut total_rows = 0usize;

    for &idx in ordered_indices {
        let Some(row) = scored_rows.get(idx) else {
            continue;
        };
        hdr_scratch.clear();
        if let Some(seq_id) = row.span.seq_id {
            if let Some(ref batch) = surviving_headers {
                match batch.get(batch_cursor) {
                    Some(Ok((acc, desc))) => {
                        let acc_tok = crate::reader::export::format_accession_with_emitted_span(
                            acc,
                            row.seq_len,
                            row.row_span,
                        );
                        hdr_scratch.extend_from_slice(acc_tok.as_bytes());
                        if !desc.is_empty() {
                            hdr_scratch.push(b' ');
                            hdr_scratch.extend_from_slice(desc.as_bytes());
                        }
                    }
                    _ => crate::reader::export::write_ordinal_seq_header_into(
                        seq_id.get(),
                        None,
                        &mut hdr_scratch,
                    ),
                }
                batch_cursor += 1;
            } else {
                crate::reader::export::write_member_a3m_header_with_span_into(
                    reader,
                    seq_id,
                    row.seq_len,
                    row.row_span,
                    header_format,
                    &mut hdr_scratch,
                );
            }
        }
        let seq = row.seq(bufs);
        if !cur.rows.is_empty()
            && cur
                .buf
                .len()
                .saturating_add(hdr_scratch.len())
                .saturating_add(seq.len())
                > (u32::MAX as usize) / 2
        {
            chunks.push(std::mem::take(&mut cur));
        }
        if cur
            .push_row_slices(row.span.seq_id, &hdr_scratch, seq)
            .is_ok()
        {
            total_rows += 1;
        }
    }
    if !cur.rows.is_empty() {
        chunks.push(cur);
    }
    ExportedA3mSlab { chunks, total_rows }
}

#[must_use]
pub(super) fn filter_and_stratify_scored_projected_slab<S: VaultStorage>(
    query_len: usize,
    decoded: &mut DecodedStratifiedMembers,
    spec: &ProjectedSlabPackSpec<'_, S>,
) -> ExportedA3mSlab {
    let ordered_indices = select_stratified_and_front_loaded_indices(
        query_len,
        &mut decoded.scored_spans,
        &decoded.cluster_bufs,
        spec.max_total,
        spec.within_cluster_prune,
        spec.clone_prune_ceiling,
    );
    pack_scored_projected_indices_into_slab(
        spec.reader,
        spec.header_format,
        &decoded.scored_spans,
        &decoded.cluster_bufs,
        &ordered_indices,
        &mut decoded.touched_extents,
    )
}

/// Materializes decoded projected rows directly in cluster-rank order up to `max_total` without
/// coverage/identity filtering, duplicate pruning, or diversity front-loading (`ColabFoldFilterMode::NoFilter`,
/// `INV-CF-NOFILTER-BOUNDED-7`).
#[must_use]
pub(super) fn materialize_unfiltered_scored_projected_slab<S: VaultStorage>(
    decoded: &mut DecodedStratifiedMembers,
    reader: &VaultReader<S>,
    header_format: MsaHeaderFormat,
    max_total: usize,
) -> ExportedA3mSlab {
    let count = decoded.scored_spans.len().min(max_total);
    if count == 0 {
        return ExportedA3mSlab::default();
    }
    let ordered_indices: Vec<usize> = (0..count).collect();
    pack_scored_projected_indices_into_slab(
        reader,
        header_format,
        &decoded.scored_spans,
        &decoded.cluster_bufs,
        &ordered_indices,
        &mut decoded.touched_extents,
    )
}

/// Maximum number of `< 80%` mutually non-redundant Tier-1 lineages tracked during
/// `HHfilter`-style diversity front-loading (`INV-CF-HHFILTER-FRONTLOAD-2`).
const MAX_FRONT_LOADED_DIVERSE_REPS: usize = 1_024;

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum DiversityFrontLoadTier {
    Tier1Diverse = 1,
    Tier2Moderate = 2,
    Tier3Duplicate = 3,
}

#[derive(Copy, Clone, Debug)]
struct FrontLoadCandidateState {
    row_idx: usize,
    non_gap_cols: usize,
    span0: (usize, usize),
    checked_reps: usize,
    max_tier: DiversityFrontLoadTier,
    placed: bool,
}

fn front_load_diverse_with_slot_fn(
    slab: &NormalizedMatchSlab,
    selected_indices: Vec<usize>,
    slot_of: impl Fn(usize, usize) -> usize,
) -> Vec<usize> {
    if selected_indices.len() <= 1 || slab.query_len == 0 {
        return selected_indices;
    }

    let n_sel = selected_indices.len();
    let min_shared_cols = 16.min(slab.query_len).max(1);
    let mut tier1_rep_slots: Vec<(usize, usize, usize)> =
        Vec::with_capacity(n_sel.min(MAX_FRONT_LOADED_DIVERSE_REPS));
    let mut tier1_indices: Vec<usize> =
        Vec::with_capacity(n_sel.min(MAX_FRONT_LOADED_DIVERSE_REPS));
    let mut tier2_indices: Vec<usize> = Vec::new();
    let mut tier3_indices: Vec<usize> = Vec::new();

    for (pos, &row_idx) in selected_indices.iter().enumerate() {
        if tier1_rep_slots.len() >= MAX_FRONT_LOADED_DIVERSE_REPS {
            tier2_indices.push(row_idx);
            continue;
        }
        let slot = slot_of(pos, row_idx);
        let cand_non_gap = slab.row_non_gap(slot);
        let (cs0, ce0) = slab.row_span0(slot);
        let cand_cols = slab.row_cols(slot);
        let mut tier = DiversityFrontLoadTier::Tier1Diverse;

        for &(rep_slot, rs0, re0) in &tier1_rep_slots {
            let denom = cand_non_gap.min(slab.row_non_gap(rep_slot));
            if denom < min_shared_cols {
                continue;
            }
            let ov_s = cs0.max(rs0);
            let ov_e = ce0.min(re0);
            let min_matches_80 = denom.saturating_mul(4).div_ceil(5);
            if ov_e.saturating_sub(ov_s) < min_matches_80 {
                continue;
            }
            let (_shared_non_gap, matches) = pvault_core::simd::count_shared_non_gap_and_matches(
                &cand_cols[ov_s..ov_e],
                &slab.row_cols(rep_slot)[ov_s..ov_e],
            );
            if matches.saturating_mul(10) >= denom.saturating_mul(9) {
                tier = DiversityFrontLoadTier::Tier3Duplicate;
                break;
            } else if matches.saturating_mul(5) >= denom.saturating_mul(4) {
                tier = DiversityFrontLoadTier::Tier2Moderate;
            }
        }

        match tier {
            DiversityFrontLoadTier::Tier1Diverse => {
                tier1_rep_slots.push((slot, cs0, ce0));
                tier1_indices.push(row_idx);
            }
            DiversityFrontLoadTier::Tier2Moderate => {
                tier2_indices.push(row_idx);
            }
            DiversityFrontLoadTier::Tier3Duplicate => {
                tier3_indices.push(row_idx);
            }
        }
    }

    tier1_indices.extend(tier2_indices);
    tier1_indices.extend(tier3_indices);
    tier1_indices
}

struct MultidomainFrontLoadCtx<'a> {
    slab: &'a NormalizedMatchSlab,
    total_col_depth: &'a [u32],
    min_shared_cols: usize,
    accepted_col_depth: Vec<u32>,
    accepted_rep_slots: Vec<usize>,
    candidates: Vec<FrontLoadCandidateState>,
    front_loaded: Vec<usize>,
}

impl<'a> MultidomainFrontLoadCtx<'a> {
    fn new(
        scored_rows: &[ScoredProjectedRowSpan],
        slab: &'a NormalizedMatchSlab,
        selected_indices: &[usize],
        total_col_depth: &'a [u32],
    ) -> Self {
        let query_len = slab.query_len;
        let mut candidates: Vec<FrontLoadCandidateState> = selected_indices
            .iter()
            .map(|&row_idx| FrontLoadCandidateState {
                row_idx,
                non_gap_cols: slab.row_non_gap(row_idx),
                span0: row_aligned_span0(&scored_rows[row_idx], query_len),
                checked_reps: 0,
                max_tier: DiversityFrontLoadTier::Tier1Diverse,
                placed: false,
            })
            .collect();
        // Canonical `MsaFilter.cpp:210` (`sortPairDesc` on `nres[k]`): longest multi-domain
        // bridging orthologs are evaluated ahead of single-domain fragments.
        candidates.sort_unstable_by(|a, b| {
            b.non_gap_cols
                .cmp(&a.non_gap_cols)
                .then_with(|| a.row_idx.cmp(&b.row_idx))
        });
        Self {
            slab,
            total_col_depth,
            min_shared_cols: 16.min(query_len).max(1),
            accepted_col_depth: vec![0u32; query_len],
            accepted_rep_slots: Vec::with_capacity(
                selected_indices.len().min(MAX_FRONT_LOADED_DIVERSE_REPS),
            ),
            candidates,
            front_loaded: Vec::with_capacity(selected_indices.len()),
        }
    }

    fn evaluate_candidate_tier(&mut self, cand_pos: usize) -> DiversityFrontLoadTier {
        let cand = &mut self.candidates[cand_pos];
        if cand.max_tier == DiversityFrontLoadTier::Tier3Duplicate {
            cand.checked_reps = self.accepted_rep_slots.len();
            return DiversityFrontLoadTier::Tier3Duplicate;
        }
        let cand_non_gap = cand.non_gap_cols;
        let (cs0, ce0) = self.slab.row_span0(cand.row_idx);
        let cand_cols = self.slab.row_cols(cand.row_idx);
        let mut tier = cand.max_tier;
        for &rep_slot in &self.accepted_rep_slots[cand.checked_reps..] {
            let denom = cand_non_gap.min(self.slab.row_non_gap(rep_slot));
            if denom < self.min_shared_cols {
                continue;
            }
            let (rs0, re0) = self.slab.row_span0(rep_slot);
            let ov_s = cs0.max(rs0);
            let ov_e = ce0.min(re0);
            let min_matches_80 = denom.saturating_mul(4).div_ceil(5);
            if ov_e.saturating_sub(ov_s) < min_matches_80 {
                continue;
            }
            let (_, matches) = pvault_core::simd::count_shared_non_gap_and_matches(
                &cand_cols[ov_s..ov_e],
                &self.slab.row_cols(rep_slot)[ov_s..ov_e],
            );
            if matches.saturating_mul(10) >= denom.saturating_mul(9) {
                tier = DiversityFrontLoadTier::Tier3Duplicate;
                break;
            } else if matches.saturating_mul(5) >= denom.saturating_mul(4) {
                tier = DiversityFrontLoadTier::Tier2Moderate;
            }
        }
        cand.checked_reps = self.accepted_rep_slots.len();
        cand.max_tier = tier;
        tier
    }

    fn row_has_observed_deficit(
        &self,
        row_idx: usize,
        span0: (usize, usize),
        active_deficit: &[bool],
        min_deficit: usize,
    ) -> bool {
        let cols = self.slab.row_cols(row_idx);
        let mut hits = 0usize;
        for col in span0.0..span0.1 {
            if active_deficit[col] && cols[col] != b'-' {
                hits += 1;
                if hits >= min_deficit {
                    return true;
                }
            }
        }
        false
    }

    fn build_pass_a_deficit(
        &self,
        level: u32,
        active_deficit: &mut [bool],
        prefix: &mut [usize],
    ) -> usize {
        prefix[0] = 0;
        let mut count = 0usize;
        for col in 0..self.slab.query_len {
            let is_def = self.accepted_col_depth[col] < level
                && self.accepted_col_depth[col] < self.total_col_depth[col];
            active_deficit[col] = is_def;
            count += usize::from(is_def);
            prefix[col + 1] = count;
        }
        count
    }

    fn build_pass_b_deficit(
        &self,
        level: u32,
        min_run_len: usize,
        active_deficit: &mut [bool],
        prefix: &mut [usize],
    ) -> usize {
        let q_len = self.slab.query_len;
        active_deficit.fill(false);
        let mut col = 0usize;
        while col < q_len {
            let is_def = self.accepted_col_depth[col] < level
                && self.accepted_col_depth[col] < self.total_col_depth[col];
            if !is_def {
                col += 1;
                continue;
            }
            let run_start = col;
            while col < q_len
                && self.accepted_col_depth[col] < level
                && self.accepted_col_depth[col] < self.total_col_depth[col]
            {
                col += 1;
            }
            if col - run_start >= min_run_len {
                active_deficit[run_start..col].fill(true);
            }
        }
        prefix[0] = 0;
        let mut count = 0usize;
        for (idx, &is_def) in active_deficit.iter().enumerate() {
            count += usize::from(is_def);
            prefix[idx + 1] = count;
        }
        count
    }

    fn refresh_prefix_from_mask(active_deficit: &[bool], prefix: &mut [usize]) {
        prefix[0] = 0;
        let mut acc = 0usize;
        for (idx, &is_def) in active_deficit.iter().enumerate() {
            acc += usize::from(is_def);
            prefix[idx + 1] = acc;
        }
    }

    fn accept_candidate_and_refresh(
        &mut self,
        cand_pos: usize,
        level: u32,
        min_run_len: Option<usize>,
        active_deficit: &mut [bool],
        prefix: &mut [usize],
        remaining_deficit: &mut usize,
    ) {
        let row_idx = self.candidates[cand_pos].row_idx;
        self.candidates[cand_pos].placed = true;
        self.front_loaded.push(row_idx);
        if self.accepted_rep_slots.len() < MAX_FRONT_LOADED_DIVERSE_REPS {
            self.accepted_rep_slots.push(row_idx);
        }
        let mut any_saturated = false;
        for (col, &b) in self.slab.row_cols(row_idx).iter().enumerate() {
            if b == b'-' {
                continue;
            }
            let next_d = self.accepted_col_depth[col].saturating_add(1);
            self.accepted_col_depth[col] = next_d;
            if active_deficit[col] && (next_d >= level || next_d >= self.total_col_depth[col]) {
                active_deficit[col] = false;
                *remaining_deficit = remaining_deficit.saturating_sub(1);
                any_saturated = true;
            }
        }
        if any_saturated {
            if let Some(min_run) = min_run_len {
                *remaining_deficit =
                    self.build_pass_b_deficit(level, min_run, active_deficit, prefix);
            } else if *remaining_deficit > 0 {
                Self::refresh_prefix_from_mask(active_deficit, prefix);
            }
        }
    }

    fn run_level_pass(
        &mut self,
        level: u32,
        allowed_tier: DiversityFrontLoadTier,
        min_run_len: Option<usize>,
        active_deficit: &mut [bool],
        prefix: &mut [usize],
    ) -> usize {
        let mut remaining_deficit = match min_run_len {
            Some(min_run) => self.build_pass_b_deficit(level, min_run, active_deficit, prefix),
            None => self.build_pass_a_deficit(level, active_deficit, prefix),
        };
        let min_active = min_run_len.unwrap_or(1);
        if remaining_deficit < min_active {
            return 0;
        }
        let mut placed_count = 0usize;
        for pos in 0..self.candidates.len() {
            if self.front_loaded.len() >= MAX_FRONT_LOADED_DIVERSE_REPS
                || remaining_deficit < min_active
            {
                break;
            }
            let cand = self.candidates[pos];
            if cand.placed || cand.max_tier > allowed_tier || cand.non_gap_cols == 0 {
                continue;
            }
            let min_deficit = (cand.non_gap_cols / 4).clamp(1, 16);
            if prefix[cand.span0.1].saturating_sub(prefix[cand.span0.0]) < min_deficit {
                continue;
            }
            if !self.row_has_observed_deficit(cand.row_idx, cand.span0, active_deficit, min_deficit)
            {
                continue;
            }
            if self.evaluate_candidate_tier(pos) > allowed_tier {
                continue;
            }
            self.accept_candidate_and_refresh(
                pos,
                level,
                min_run_len,
                active_deficit,
                prefix,
                &mut remaining_deficit,
            );
            placed_count += 1;
        }
        placed_count
    }

    fn next_monotonic_level(
        &self,
        level: u32,
        step: u32,
        cap: u32,
        placed_in_level: usize,
    ) -> Option<u32> {
        if level >= cap {
            return None;
        }
        if placed_in_level > 0 {
            return Some(level.saturating_add(step).min(cap));
        }
        let mut min_above = u32::MAX;
        for (&acc, &tot) in self
            .accepted_col_depth
            .iter()
            .zip(self.total_col_depth.iter())
        {
            let target = tot.min(cap);
            if acc >= level && acc < target {
                min_above = min_above.min(acc);
            }
        }
        if min_above == u32::MAX {
            return None;
        }
        Some(
            min_above
                .saturating_add(step)
                .max(level.saturating_add(step))
                .min(cap),
        )
    }

    fn finish(mut self) -> Vec<usize> {
        let mut tail: Vec<(DiversityFrontLoadTier, usize, usize)> = Vec::with_capacity(
            self.candidates
                .len()
                .saturating_sub(self.front_loaded.len()),
        );
        for cand in self.candidates {
            if !cand.placed {
                tail.push((cand.max_tier, cand.non_gap_cols, cand.row_idx));
            }
        }
        tail.sort_unstable_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        self.front_loaded.extend(tail.into_iter().map(|t| t.2));
        self.front_loaded
    }
}

fn front_load_diverse_projected_indices_with_slab(
    scored_rows: &[ScoredProjectedRowSpan],
    slab: &NormalizedMatchSlab,
    selected_indices: Vec<usize>,
) -> Vec<usize> {
    if selected_indices.len() <= 1 || slab.query_len == 0 {
        return selected_indices;
    }
    let total_col_depth = compute_total_col_depth(slab, &selected_indices);
    if !has_column_depth_imbalance(
        scored_rows,
        slab.query_len,
        &selected_indices,
        &total_col_depth,
    ) {
        return front_load_diverse_with_slot_fn(slab, selected_indices, |_pos, row_idx| row_idx);
    }

    let q_len = slab.query_len;
    let cap = u32::try_from(MAX_FRONT_LOADED_DIVERSE_REPS).unwrap_or(1_024);
    let step = 16u32;
    let min_pass_b_deficit_cols = (q_len / 10).clamp(20, 40).min(q_len);
    let mut ctx =
        MultidomainFrontLoadCtx::new(scored_rows, slab, &selected_indices, &total_col_depth);
    let mut active_deficit = vec![false; q_len];
    let mut prefix = vec![0usize; q_len + 1];
    let mut level = step;

    while ctx.front_loaded.len() < MAX_FRONT_LOADED_DIVERSE_REPS {
        let placed_a = ctx.run_level_pass(
            level,
            DiversityFrontLoadTier::Tier1Diverse,
            None,
            &mut active_deficit,
            &mut prefix,
        );
        let placed_b = if ctx.front_loaded.len() < MAX_FRONT_LOADED_DIVERSE_REPS {
            ctx.run_level_pass(
                level,
                DiversityFrontLoadTier::Tier2Moderate,
                Some(min_pass_b_deficit_cols),
                &mut active_deficit,
                &mut prefix,
            )
        } else {
            0
        };
        let Some(next_level) = ctx.next_monotonic_level(level, step, cap, placed_a + placed_b)
        else {
            break;
        };
        level = next_level;
    }

    ctx.finish()
}

/// Reorders `selected_indices` into 3 priority tiers without dropping any rows:
/// 1. **Tier 1 (`< 80%` shared-column identity to all prior Tier-1 reps, up to `1,024` reps)**:
///    Mutually non-redundant evolutionary lineages placed at the front of the `.a3m`
///    alignment (`Meff_80 @ 1,000` window).
/// 2. **Tier 2 (`80%..90%` shared-column identity to a prior Tier-1 rep, or remaining rows after cap)**:
///    Moderately diverse clade variants placed immediately after Tier 1.
/// 3. **Tier 3 (`>= 90%` shared-column identity to a prior Tier-1 rep)**:
///    Near-duplicate isolates moved to the tail of the `.a3m`.
pub(crate) fn front_load_diverse_projected_indices<'a, F>(
    query_len: usize,
    seq_at: F,
    selected_indices: Vec<usize>,
) -> Vec<usize>
where
    F: Fn(usize) -> &'a [u8],
{
    if selected_indices.len() <= 1 || query_len == 0 {
        return selected_indices;
    }
    let slab = NormalizedMatchSlab::from_indexed_seqs(query_len, &selected_indices, seq_at);
    front_load_diverse_with_slot_fn(&slab, selected_indices, |pos, _row_idx| pos)
}

pub(crate) fn align_centroid_for_projection_slices(
    q_res: &[Residue],
    query_pssm: Option<&QueryPssmProfile>,
    profile: &crate::reader::CentroidProfile,
) -> Option<SequenceDelta> {
    with_tls_aligner_scratch(|scratch| {
        scratch.target_aa.clear();
        scratch.target_aa.extend_from_slice(&profile.residues);
        if let Some(pssm) = query_pssm
            && let Some(aln) = align_pssm_local_sw_scratch_target_centroid(
                q_res,
                pssm,
                PssmLocalCentroidSpec {
                    opts: PssmAlignmentOptions {
                        min_pct_id: 0,
                        comp_bias: CompositionBiasMode::Disabled,
                        scoring_mode: ScoringMode::StandardBlosum62,
                        centroid_entropy_bins: Some(&profile.entropy_bins),
                    },
                    min_score: 1,
                    precomputed_comp_bias: None,
                    target_comp_bias: TargetCompBiasMode::Disabled,
                },
                scratch,
            )
        {
            return Some(aln.query_to_centroid);
        }
        align_query_local_sw_scratch_target(
            q_res,
            SeqLocalCentroidSpec {
                opts: SeqAlignmentOptions {
                    min_pct_id: 0,
                    min_score: 1,
                    comp_bias: CompositionBiasMode::Disabled,
                    scoring_mode: ScoringMode::StandardBlosum62,
                    centroid_entropy_bins: Some(&profile.entropy_bins),
                    precomputed_comp_bias: None,
                },
                pass1_profile: None,
                target_comp_bias: TargetCompBiasMode::Disabled,
            },
            scratch,
        )
        .map(|aln| aln.query_to_centroid)
    })
}

fn align_centroid_for_projection(
    dctx: &ClusterDecodeContext<'_>,
    profile: &crate::reader::CentroidProfile,
) -> Option<SequenceDelta> {
    align_centroid_for_projection_slices(dctx.q_res, dctx.query_pssm, profile)
}

fn delta_query_span(delta: &SequenceDelta) -> Option<ConstructSpan1> {
    use pvault_core::types::DeltaOp;
    let mut q_pos = usize::from(delta.start_pos);
    let mut first_q: Option<usize> = None;
    let mut last_q = 0usize;
    for op in &delta.ops {
        match op {
            DeltaOp::Match { len } => {
                let n = usize::from(len.get());
                if first_q.is_none() {
                    first_q = Some(q_pos + 1);
                }
                q_pos += n;
                last_q = q_pos;
            }
            DeltaOp::Substitute { ranks } => {
                if first_q.is_none() {
                    first_q = Some(q_pos + 1);
                }
                q_pos += ranks.len();
                last_q = q_pos;
            }
            DeltaOp::Delete { len } => {
                q_pos += usize::from(len.get());
            }
            DeltaOp::Insert { .. } => {}
        }
    }
    first_q.and_then(|fq| {
        ConstructSpan1::from_raw_1based(
            u16::try_from(fq).unwrap_or(u16::MAX),
            u16::try_from(last_q.max(fq)).unwrap_or(u16::MAX),
        )
    })
}

pub(crate) struct DirectPssmRealignSpec<'a, S: VaultStorage> {
    pub reader: &'a VaultReader<S>,
    pub tctx: &'a TransitiveQueryContext<'a>,
    pub pssm: &'a QueryPssmProfile,
    pub domain_span: Option<ConstructSpan1>,
    pub seq_id: SeqId,
    pub seq_len: u16,
    pub post_guard: RealignPostGuard,
}

/// Runs skip-guarded `MMseqs2 expandaln`-equivalent direct `QueryPssmProfile` DP realignment on an
/// overhang-clipped non-centroid homolog, computing its internal indel profile, clipping terminal
/// overhangs, and replacing `seq_buf[seq_start..]` atomically iff:
/// 1. The `>= 50%` shorter-span overlap guard passes,
/// 2. The pure local core-span Gotoh objective (`score_a3m_row_gotoh_unbiased`) improves, and
/// 3. Any `spec.post_guard` (e.g., paired overlap + `qsc_gapped` floor) passes on `direct_scratch`
///    *before* overwriting `seq_buf[seq_start..]` (`INV-COLABFOLD-EXPANDALN-1`).
pub(crate) fn realign_projected_member_if_beneficial<S: VaultStorage>(
    spec: &DirectPssmRealignSpec<'_, S>,
    seq_buf: &mut Vec<u8>,
    seq_start: usize,
    row_span: &mut EmittedRowSpan,
    direct_scratch: &mut Vec<u8>,
) -> bool {
    let query_len = spec.tctx.query.len();
    if query_len == 0 {
        return false;
    }
    let trans_profile = compute_projected_indel_profile(query_len, &seq_buf[seq_start..]);
    if !trans_profile.needs_direct_pssm_realignment(spec.seq_len, query_len) {
        return false;
    }
    with_tls_aligner_scratch(|scratch| {
        if spec
            .reader
            .decode_cluster_member_residues_into(spec.tctx, spec.seq_id, &mut scratch.target_aa)
            .is_err()
            || scratch.target_aa.is_empty()
        {
            return false;
        }
        let Some(aln) = align_pssm_local_sw_scratch_target_centroid(
            spec.tctx.query,
            spec.pssm,
            PssmLocalCentroidSpec {
                opts: PssmAlignmentOptions {
                    min_pct_id: 0,
                    comp_bias: CompositionBiasMode::Disabled,
                    scoring_mode: ScoringMode::StandardBlosum62,
                    centroid_entropy_bins: None,
                },
                min_score: 1,
                precomputed_comp_bias: None,
                target_comp_bias: TargetCompBiasMode::Disabled,
            },
            scratch,
        ) else {
            return false;
        };
        let Ok(raw_direct_a3m) = transcode_to_a3m(spec.tctx.query, &aln.query_to_centroid) else {
            return false;
        };
        direct_scratch.clear();
        direct_scratch.extend_from_slice(&raw_direct_a3m);
        let decoded_len = u16::try_from(scratch.target_aa.len()).unwrap_or(u16::MAX);
        let direct_span = clip_a3m_terminal_target_overhangs_in_place(
            direct_scratch,
            0,
            query_len,
            EmittedRowSpan::full_length(decoded_len),
        );
        let direct_profile = compute_projected_indel_profile(query_len, direct_scratch);
        let Some(direct_q_span) = direct_profile.aligned_query_span else {
            return false;
        };

        let trans_qcov = (usize::from(trans_profile.non_gap_cols) * 100) / query_len;
        if trans_qcov >= 30 {
            if let Some(trans_q_span) = trans_profile.aligned_query_span
                && !direct_q_span.overlaps_shorter_pct(trans_q_span, 50)
            {
                return false;
            }
        } else if let Some(dom_span) = spec.domain_span
            && dom_span.len() * 2 <= query_len
            && !direct_q_span.overlaps_shorter_pct(dom_span, 50)
        {
            return false;
        }

        // Pre-commit atomic post-guard check on `direct_scratch` before mutating `seq_buf`.
        if !spec
            .post_guard
            .allows_direct_candidate(spec.tctx.query, direct_scratch)
        {
            return false;
        }

        let trans_score = spec
            .pssm
            .score_a3m_row_gotoh_unbiased_signed(&seq_buf[seq_start..]);
        let direct_score = spec
            .pssm
            .score_a3m_row_gotoh_unbiased_signed(direct_scratch);
        // Guard against Local-SW trimming weakly conserved homologous terminal strands/helices
        // for marginal score gains while preserving monotonicity on negative-scoring misaligned
        // transitive projections (`INV-REALIGN-TERMINAL-MARGIN-1`, Robinson & Robinson 1991;
        // Henikoff & Henikoff 1992): zero-column-loss fixes incur zero margin, while dropping
        // columns requires > 2.0 half-bits/col (1.0 bit/col, strictly exceeding the ~-1.0
        // half-bit/col random background expectation).
        let dropped_cols = trans_profile
            .non_gap_cols
            .saturating_sub(direct_profile.non_gap_cols);
        let required_score = trans_score.saturating_add(i32::from(dropped_cols).saturating_mul(2));
        let improves = direct_score > required_score
            || (dropped_cols == 0
                && direct_score == trans_score
                && direct_profile.total_internal_indels() < trans_profile.total_internal_indels());
        if improves {
            seq_buf.truncate(seq_start);
            seq_buf.extend_from_slice(direct_scratch);
            *row_span = direct_span;
        }
        improves
    })
}

/// Cohesive parameter bundle for [`project_clip_and_maybe_realign_member_into`].
pub(crate) struct MemberProjectionSpec<'a, S: VaultStorage> {
    pub reader: &'a VaultReader<S>,
    pub tctx: &'a TransitiveQueryContext<'a>,
    pub seq_id: SeqId,
    pub seq_len: u16,
    pub realign_pssm: Option<&'a QueryPssmProfile>,
    pub domain_span: Option<ConstructSpan1>,
    pub post_guard: RealignPostGuard,
}

/// Unified transitive projection + terminal overhang clipping + optional direct-PSSM realignment
/// helper shared by unpaired `uniref.a3m` and paired `pair.a3m` decoders.
pub(crate) fn project_clip_and_maybe_realign_member_into<S: VaultStorage>(
    spec: &MemberProjectionSpec<'_, S>,
    seq_buf: &mut Vec<u8>,
    direct_scratch: &mut Vec<u8>,
) -> anyhow::Result<EmittedRowSpan> {
    let query_len = spec.tctx.query.len();
    let seq_start = seq_buf.len();
    let (_, raw_row_span) =
        spec.reader
            .project_member_to_query_a3m_into(spec.tctx, spec.seq_id, None, seq_buf)?;
    let mut row_span =
        clip_a3m_terminal_target_overhangs_in_place(seq_buf, seq_start, query_len, raw_row_span);
    if spec.seq_id.get() != spec.tctx.meta.first_seq_id
        && let Some(pssm) = spec.realign_pssm
    {
        let _ = realign_projected_member_if_beneficial(
            &DirectPssmRealignSpec {
                reader: spec.reader,
                tctx: spec.tctx,
                pssm,
                domain_span: spec.domain_span,
                seq_id: spec.seq_id,
                seq_len: spec.seq_len,
                post_guard: spec.post_guard,
            },
            seq_buf,
            seq_start,
            &mut row_span,
            direct_scratch,
        );
    }
    Ok(row_span)
}

fn select_refined_centroid_alignment(
    dctx: &ClusterDecodeContext<'_>,
    plan: &PreparedClusterPlan<'_>,
    profile: &crate::reader::CentroidProfile,
) -> Option<SequenceDelta> {
    if plan.hit_pct_id >= 50 || plan.meta.member_count <= 1 || dctx.query_pssm.is_none() {
        return None;
    }
    let cand = align_centroid_for_projection(dctx, profile)?;
    let keep = if let Some(dom) = plan.domain_span
        && dom.len() * 2 <= dctx.q_res.len()
    {
        delta_query_span(&cand).is_some_and(|ref_span| spans1_overlap(ref_span, dom, 10))
    } else {
        true
    };
    keep.then_some(cand)
}

struct MemberSlabDecodeEnv<'a, S: VaultStorage> {
    reader: &'a VaultReader<S>,
    tctx: &'a TransitiveQueryContext<'a>,
    dctx: &'a ClusterDecodeContext<'a>,
    seq_dir: &'a pvault_storage::format::SeqDirView<'a>,
    domain_span: Option<ConstructSpan1>,
    domain_group: Option<u16>,
}

fn decode_single_projected_member_into_slab<S: VaultStorage>(
    env: &MemberSlabDecodeEnv<'_, S>,
    raw_id: u32,
    slab: &mut ProjectedClusterSlab,
    direct_scratch: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let seq_id = SeqId::new(raw_id).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_id}"))?;
    let seq_len = env
        .seq_dir
        .seq_lens()
        .get(raw_id as usize)
        .copied()
        .unwrap_or(0);
    let seq_start = slab.buf.len();
    let row_span = project_clip_and_maybe_realign_member_into(
        &MemberProjectionSpec {
            reader: env.reader,
            tctx: env.tctx,
            seq_id,
            seq_len,
            realign_pssm: env.dctx.query_pssm,
            domain_span: env.domain_span,
            post_guard: RealignPostGuard::None,
        },
        &mut slab.buf,
        direct_scratch,
    )?;

    let m = compute_projected_a3m_metrics(env.dctx.q_res, &slab.buf[seq_start..], env.domain_span);
    let seq_len_written = slab.buf.len() - seq_start;
    // Defer cold Zone-2 `.pvpack` HeaderPage resolution until final post-filter packing
    // (`INV-HEADER-BATCH-DEFER-4`), avoiding disk reads on pruned/filtered candidate rows.
    let span = crate::reader::ExportedA3mRowSpan {
        seq_id: Some(seq_id),
        header_start: 0,
        header_len: 0,
        seq_start: u32::try_from(seq_start)
            .map_err(|_| anyhow::anyhow!("Projected cluster slab seq_start exceeds u32::MAX"))?,
        seq_len: u32::try_from(seq_len_written).map_err(|_| {
            anyhow::anyhow!("Projected A3M seq_len {seq_len_written} exceeds u32::MAX")
        })?,
    };
    slab.rows.push(ScoredProjectedRowSpan {
        cluster_idx: 0,
        span,
        seq_len,
        row_span,
        qcov: m.qcov,
        qid: m.qid,
        domain_cov: m.domain_cov,
        domain_group: env.domain_group,
        non_gap_cols: m.non_gap_cols,
        x_cols: m.x_cols,
        aligned_query_span: m.aligned_query_span,
        qsc_gapped: m.qsc_gapped,
        qsc_mmseqs: m.qsc_mmseqs,
    });
    Ok(())
}

fn decode_projected_cluster_members<S: VaultStorage>(
    reader: &VaultReader<S>,
    dctx: &ClusterDecodeContext<'_>,
    plan: &PreparedClusterPlan<'_>,
) -> anyhow::Result<Vec<ProjectedClusterSlab>> {
    let cluster_id = plan.cluster_id;
    let meta = &plan.meta;
    let selected_raw_ids = plan.selected_raw_ids.as_slice();
    let profile = reader.unpack_centroid_profile(cluster_id)?;
    let refined_q_to_c = select_refined_centroid_alignment(dctx, plan, &profile);
    let q_to_c_ref = refined_q_to_c.as_ref().unwrap_or(plan.hit_q_to_c);

    let block_bytes = if selected_raw_ids.len() == 1 && selected_raw_ids[0] == meta.first_seq_id {
        Bytes::new()
    } else {
        let extent = meta
            .delta_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
        reader.storage().fetch_extent(extent)?
    };
    let tctx = TransitiveQueryContext {
        cluster_id,
        meta,
        profile: &profile,
        query: dctx.q_res,
        q_to_c: q_to_c_ref,
        block_bytes: &block_bytes,
    };

    let min_grain = pvault_storage::config::PvaultResourceConfig::global()
        .query
        .rayon_grain_for_centroid_len(profile.residues.len())
        .max(1);
    let seq_dir = reader.index_view().seq_dir();
    let env = MemberSlabDecodeEnv {
        reader,
        tctx: &tctx,
        dctx,
        seq_dir: &seq_dir,
        domain_span: if plan.hit_cov_query < 50 {
            plan.domain_span
        } else {
            None
        },
        domain_group: Some(plan.domain_group),
    };
    let cap_hint = dctx.q_res.len() + 32;

    selected_raw_ids
        .par_chunks(min_grain)
        .map(|chunk_ids| {
            let mut slab = ProjectedClusterSlab {
                rows: Vec::with_capacity(chunk_ids.len()),
                buf: Vec::with_capacity(chunk_ids.len() * cap_hint),
            };
            let mut direct_scratch = Vec::with_capacity(cap_hint);
            for &raw_id in chunk_ids {
                decode_single_projected_member_into_slab(
                    &env,
                    raw_id,
                    &mut slab,
                    &mut direct_scratch,
                )?;
            }
            Ok(slab)
        })
        .collect()
}
