//! Homology Search, Prosite Scan, & Metadata Facet Filtering (`pvault_query::reader::search`).

pub use super::motif_and_facet_search::{ClusterFacetFilter, PrositeMemberHit, PrositeScanMode};
pub use crate::reader::lookup::{
    ColumnConstraint, DomainBrick, LookupQuery, ProteinDomainArchitecture, SequenceLookupRecord,
    evaluate_column_constraint, project_delta_columns,
};

use crate::prosite::PrositePattern;
use pvault_core::packed::{packed_5bit_byte_len, unpack_entropy_2bit, unpack_residues_5bit_into};
use pvault_core::search::{
    AlignerScratch, CentroidAlignment, CompositionBiasMode, EValueThreshold, HomologSearchPassMode,
    MultiQueryKmerScorer, PrefilterScore, PssmAlignmentOptions, PssmSeedCentroid,
    PssmSyncmerExpansionConfig, QueryKmerScorer, QueryPssmProfile, ScoringMode,
    SeqAlignmentOptions, SyncmerBucketId, align_pssm_to_scratch_target_with_score_floor,
    align_query_to_scratch_target_with_score_floor, compute_karlin_altschul_stats_with_num_seqs,
    compute_local_composition_bias, expand_pssm_open_syncmers, extract_open_syncmers_residues,
    homolog_centroid_len_bounds, min_raw_score_for_e_value_with_num_seqs,
    rescale_score_to_blosum62_half_bits, with_tls_aligner_scratch,
};
use pvault_core::types::{ClusterId, EntropyBin, RawClusterMeta, Residue, SeqId, SequenceDelta};
use pvault_storage::backend::VaultStorage;
use pvault_storage::reader::VaultReader;
use pvault_storage::syncmer_index::{
    SYNCMER_SHORTLIST_GATE, SyncmerBatchQuerySpec, query_syncmer_shortlist_batch,
    query_syncmer_shortlist_with_bounds,
};
use rayon::prelude::*;
use roaring::RoaringBitmap;

const SHORTLIST_CAP_SINGLE_PASS: usize = 256;
const SHORTLIST_CAP_TWO_PASS: usize = 4_096;
const SHORTLIST_CAP_SPARSE_QUERY: usize = 8_192;
const SPARSE_PASS1_HIT_THRESHOLD: usize = 128;
const MAX_PASS1_PROFILE_POOL: usize = 512;
const MAX_PASS1_PROFILE_SEEDS: usize = 64;
const MAX_PASS2_SYNCMER_SEEDS: usize = 32;
const MAX_PASS2_COHORT_SIZE: usize = 8;
const MAX_PASS2_COHORT_BUCKETS: usize = 256;
const MAX_PASS2_STAGE1_CANDIDATES: usize = 131_072;
const MAX_PASS2_KMER_SCORERS: usize = 15;
const PASS2_TWILIGHT_MIN_PCT_ID: u8 = 10;
const PASS2_TWILIGHT_MIN_QUERY_COV: u8 = 40;
const PASS2_TWILIGHT_MIN_COV: u8 = 50;
const PASS2_DEEP_TWILIGHT_MAX_E_VALUE: f64 = 1.0e-2;
const PASS2_TWILIGHT_MAX_E_VALUE: f64 = 1.0e-1;
const PASS2_SHORT_QUERY_MAX_E_VALUE: f64 = 10.0;
const MULTIDOMAIN_UNIT_MAX_E_VALUE: f64 = 1.0e-3;
const MAX_REPEATS_PER_CLUSTER: usize = 8;
const MAX_UNCOVERED_DOMAIN_SPANS: usize = 4;
const MIN_UNCOVERED_DOMAIN_LEN: usize = 40;

/// Returns `true` iff two 1-based inclusive query spans `[s_a, e_a]` and `[s_b, e_b]`
/// overlap by more than `max_slack_aa` residues or `>= 20%` of the shorter span.
#[inline]
#[must_use]
pub(crate) fn spans_1based_overlap(a: (u16, u16), b: (u16, u16), max_slack_aa: usize) -> bool {
    let (s_a, e_a) = (usize::from(a.0), usize::from(a.1));
    let (s_b, e_b) = (usize::from(b.0), usize::from(b.1));
    if e_a == 0 || e_b == 0 || e_a < s_a || e_b < s_b {
        return false;
    }
    let ov_start = s_a.max(s_b);
    let ov_end = e_a.min(e_b);
    if ov_end < ov_start {
        return false;
    }
    let ov = ov_end - ov_start + 1;
    let min_len = (e_a - s_a + 1).min(e_b - s_b + 1);
    ov > max_slack_aa || ov * 5 >= min_len
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum TwilightAcceptancePolicy {
    StrictKmerPrefilter,
    PssmShortlistFloor,
}

#[inline]
#[must_use]
pub(crate) fn select_strided_indices_pub(len: usize, quota: usize) -> Vec<usize> {
    select_strided_indices(len, quota)
}

#[inline]
fn select_strided_indices(len: usize, quota: usize) -> Vec<usize> {
    let q = quota.min(len);
    if q == 0 {
        return Vec::new();
    }
    if q == len {
        return (0..len).collect();
    }
    if q == 1 {
        return vec![0];
    }
    let mut out = Vec::with_capacity(q);
    let m_minus_1 = (len - 1) as u64;
    let q_minus_1 = (q - 1) as u64;
    let mut last_idx: Option<usize> = None;
    for i in 0..q {
        let raw_idx = usize::try_from(((i as u64) * m_minus_1) / q_minus_1).unwrap_or(len - 1);
        let idx = last_idx.map_or(raw_idx, |prev| raw_idx.max(prev + 1));
        if idx >= len {
            break;
        }
        out.push(idx);
        last_idx = Some(idx);
    }
    out
}

/// Summary of a transitive homolog search match against a cluster centroid + its projected members.
#[derive(Clone, Debug, PartialEq)]
pub struct TransitiveClusterHit {
    pub cluster_id: ClusterId,
    pub centroid_seq_id: SeqId,
    pub alignment_score: i32,
    pub bit_score: f32,
    pub e_value: f64,
    pub pct_id_to_query: u8,
    pub pct_id_aligned: u8,
    pub core_pct_id: u8,
    pub cov_query: u8,
    pub cov_target: u8,
    pub query_start: u16,
    pub query_end: u16,
    pub centroid_start: u16,
    pub centroid_end: u16,
    pub centroid_len: u16,
    pub member_count: u32,
    pub aln_len: u32,
    pub matches_1d: u16,
    pub mismatches_1d: u16,
    pub gap_opens: u16,
    pub cigar: String,
    pub query_to_centroid: SequenceDelta,
}

/// Pre-aligned homologous centroid seed (`(residues, query_to_centroid_delta, pct_id_aligned, member_count)`)
/// extracted from Section 3 `CentroidArena` for cross-vault Pass 2 profile transfer (`INV-CF-CROSS-VAULT-PROFILE-1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeedCentroidEntry {
    pub residues: Vec<Residue>,
    pub query_to_centroid: SequenceDelta,
    pub pct_id_aligned: u8,
    pub member_count: u32,
}

/// Parameters controlling statistical & entropy-weighted homology search.
#[derive(Clone, Debug)]
pub struct HomologSearchParams<'a> {
    pub min_pct_id: u8,
    pub min_cov: u8,
    pub max_e_value: Option<EValueThreshold>,
    pub comp_bias: CompositionBiasMode,
    pub scoring_mode: ScoringMode,
    pub pass_mode: HomologSearchPassMode,
    pub candidate_seqs: Option<&'a RoaringBitmap>,
    pub external_seed_centroids: &'a [SeedCentroidEntry],
}

impl Default for HomologSearchParams<'_> {
    fn default() -> Self {
        Self {
            min_pct_id: 20,
            min_cov: 0,
            max_e_value: None,
            comp_bias: CompositionBiasMode::Disabled,
            scoring_mode: ScoringMode::StandardBlosum62,
            pass_mode: HomologSearchPassMode::SinglePassFast,
            candidate_seqs: None,
            external_seed_centroids: &[],
        }
    }
}

/// Zero-cost packed Stage 0 Syncmer cluster candidate vote (`(cluster_id << 8) | votes`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PackedClusterVote(u64);

impl PackedClusterVote {
    /// Packs `cluster_id` in the upper 32 bits (`bits 8..40`) and `votes` in the low 8 bits (`bits 0..8`).
    #[inline]
    #[must_use]
    pub const fn pack(cluster_id: u32, votes: u8) -> Self {
        Self(((cluster_id as u64) << 8) | (votes as u64))
    }

    /// Extracts the 32-bit `cluster_id` (`bits 8..40`).
    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "upper bits hold u32 ClusterId"
    )]
    pub const fn cluster_id(self) -> u32 {
        (self.0 >> 8) as u32
    }

    /// Extracts the 8-bit `votes` weight (`bits 0..8`).
    #[inline]
    #[must_use]
    pub const fn votes(self) -> u8 {
        (self.0 & 0xFF) as u8
    }
}

/// Coalesced Stage 0 Syncmer cluster candidate with accumulated vote count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stage0ClusterCandidate {
    pub cluster_id: u32,
    pub votes: u8,
}

pub trait VaultSearchExt<S: VaultStorage> {
    fn scan_centroids_prosite(
        &self,
        pattern: &PrositePattern,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> RoaringBitmap;

    fn scan_centroid_seq_ids_prosite(
        &self,
        pattern: &PrositePattern,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> RoaringBitmap;

    fn scan_cluster_members_prosite(
        &self,
        cluster_id: ClusterId,
        pattern: &PrositePattern,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<Vec<PrositeMemberHit>>;

    fn search_homologous_clusters(
        &self,
        query: &[Residue],
        min_pct_id: u8,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> Vec<TransitiveClusterHit>;

    fn search_homologous_clusters_with_params(
        &self,
        query: &[Residue],
        params: &HomologSearchParams<'_>,
    ) -> Vec<TransitiveClusterHit>;

    fn search_audit_homologous_clusters(
        &self,
        query: &[Residue],
        explicit_cid: Option<ClusterId>,
        pass_mode: HomologSearchPassMode,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> Vec<TransitiveClusterHit>;

    fn extract_seed_centroids(
        &self,
        query: &[Residue],
        hits: &[TransitiveClusterHit],
        max_seeds: usize,
    ) -> Vec<SeedCentroidEntry>;

    fn filter_cluster_members(
        &self,
        cluster_id: ClusterId,
        filter: &ClusterFacetFilter<'_>,
    ) -> anyhow::Result<RoaringBitmap>;
}

/// Borrowed execution context for two-stage homology search across `CentroidArena`.
struct HomologSearchContext<'a, S: VaultStorage> {
    reader: &'a VaultReader<S>,
    query: &'a [Residue],
    full_query_len: usize,
    full_query_len_u16: u16,
    params: &'a HomologSearchParams<'a>,
    min_centroid_len: u16,
    max_centroid_len: u16,
    db_total_residues: u64,
    db_num_seqs: u64,
    query_comp_bias: Vec<i8>,
}

struct Pass2RepeatProbeSpec<'a> {
    c_idx: usize,
    meta: &'a RawClusterMeta,
    pssm: &'a QueryPssmProfile,
    opts: PssmAlignmentOptions<'a>,
    min_score: i32,
    policy: TwilightAcceptancePolicy,
    base_idx: usize,
}

impl<'a, S: VaultStorage> HomologSearchContext<'a, S> {
    fn new(
        reader: &'a VaultReader<S>,
        query: &'a [Residue],
        params: &'a HomologSearchParams<'a>,
    ) -> Self {
        let bounds = homolog_centroid_len_bounds(query.len());
        Self::new_with_bounds_and_full_len(reader, query, params, bounds, query.len())
    }

    fn new_with_bounds_and_full_len(
        reader: &'a VaultReader<S>,
        query: &'a [Residue],
        params: &'a HomologSearchParams<'a>,
        centroid_len_bounds: (u16, u16),
        full_query_len: usize,
    ) -> Self {
        let view = reader.index_view();
        let (min_centroid_len, max_centroid_len) = centroid_len_bounds;
        let full_len = full_query_len.max(query.len());
        let full_query_len_u16 = u16::try_from(full_len).unwrap_or(u16::MAX);
        let db_num_seqs = (view.num_clusters() as u64).max(1);
        let actual_residues = (view.centroid_arena().len() as u64).saturating_mul(8) / 5;
        let db_total_residues = actual_residues.max(db_num_seqs);
        let mut query_comp_bias = Vec::new();
        if matches!(params.comp_bias, CompositionBiasMode::LocalSlidingWindow20) {
            compute_local_composition_bias(query, &mut query_comp_bias);
        }
        Self {
            reader,
            query,
            full_query_len: full_len,
            full_query_len_u16,
            params,
            min_centroid_len,
            max_centroid_len,
            db_total_residues,
            db_num_seqs,
            query_comp_bias,
        }
    }

    #[inline]
    fn precomputed_comp_bias(&self) -> Option<&[i8]> {
        matches!(
            self.params.comp_bias,
            CompositionBiasMode::LocalSlidingWindow20
        )
        .then_some(self.query_comp_bias.as_slice())
    }

    #[inline]
    fn full_cov_query_for(&self, aln: &CentroidAlignment, aligned_cols: usize) -> u8 {
        if self.query.len() == self.full_query_len {
            aln.cov_query
        } else {
            u8::try_from(((aligned_cols * 100) / self.full_query_len.max(1)).min(100))
                .unwrap_or(100)
        }
    }

    #[inline]
    fn min_pass1_score_for_len(&self, centroid_len: u16) -> i32 {
        if let Some(max_ev) = self.params.max_e_value {
            let ev_floor = min_raw_score_for_e_value_with_num_seqs(
                self.full_query_len_u16,
                centroid_len,
                self.db_total_residues,
                self.db_num_seqs,
                max_ev.get(),
            );
            if self.params.min_pct_id > 0 {
                return ev_floor.max(1);
            }
            return ev_floor;
        }
        if self.params.min_pct_id == 0 {
            return i32::MIN;
        }
        if self.full_query_len < 40 {
            return 1;
        }
        let ev_floor = min_raw_score_for_e_value_with_num_seqs(
            self.full_query_len_u16,
            centroid_len,
            self.db_total_residues,
            self.db_num_seqs,
            PASS2_TWILIGHT_MAX_E_VALUE,
        );
        if centroid_len <= self.full_query_len_u16 {
            let min_len_scaled_score = i32::from(self.full_query_len_u16 / 3).max(28);
            ev_floor.min(min_len_scaled_score).max(1)
        } else {
            ev_floor.max(1)
        }
    }

    #[inline]
    fn min_pass2_score_for_len(&self, centroid_len: u16) -> i32 {
        if let Some(user_max_ev) = self.params.max_e_value {
            return min_raw_score_for_e_value_with_num_seqs(
                self.full_query_len_u16,
                centroid_len,
                self.db_total_residues,
                self.db_num_seqs,
                user_max_ev.get(),
            )
            .max(1);
        }
        let max_possible_ev = if self.full_query_len < 40 {
            PASS2_SHORT_QUERY_MAX_E_VALUE
        } else {
            PASS2_TWILIGHT_MAX_E_VALUE
        };
        let ev_floor = min_raw_score_for_e_value_with_num_seqs(
            self.full_query_len_u16,
            centroid_len,
            self.db_total_residues,
            self.db_num_seqs,
            max_possible_ev,
        );
        let min_len_scaled_score = i32::from(self.full_query_len_u16 / 3).max(28);
        ev_floor.min(min_len_scaled_score).max(1)
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit centroid_data_offset maps into 64-bit slice"
    )]
    fn unpack_target_residues(&self, meta: &RawClusterMeta, scratch: &mut AlignerScratch) -> bool {
        let arena = self.reader.index_view().centroid_arena();
        let len = meta.centroid_len as usize;
        let off = meta.centroid_data_offset as usize;
        let aa_bytes = packed_5bit_byte_len(len);
        let Some(slice) = arena.get(off..off + aa_bytes) else {
            return false;
        };
        unpack_residues_5bit_into(slice, len, &mut scratch.target_aa)
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_idx fits in u32 ClusterId"
    )]
    fn unpack_centroid_entropy(&self, c_idx: usize, len: usize) -> Option<Vec<EntropyBin>> {
        if !matches!(self.params.scoring_mode, ScoringMode::EntropyWeightedCore) {
            return None;
        }
        let cid = ClusterId::new(c_idx as u32)?;
        self.reader
            .index_view()
            .centroid_entropy_slice(cid)
            .map(|es| unpack_entropy_2bit(es, len))
    }

    #[inline]
    const fn pass2_min_pct_id(&self) -> u8 {
        if self.params.min_pct_id >= 15 {
            if self.params.min_pct_id < PASS2_TWILIGHT_MIN_PCT_ID {
                self.params.min_pct_id
            } else {
                PASS2_TWILIGHT_MIN_PCT_ID
            }
        } else {
            self.params.min_pct_id
        }
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_idx fits in u32 ClusterId"
    )]
    fn build_transitive_hit(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
        aln: &CentroidAlignment,
        full_cov_query: u8,
        local_offset_0based: usize,
        ka: pvault_core::search::KarlinAltschulStats,
    ) -> Option<TransitiveClusterHit> {
        let len = meta.centroid_len as usize;
        let off_u16 = u16::try_from(local_offset_0based).unwrap_or(u16::MAX);
        let lca = aln.alignment.as_ref()?.with_query_offset(off_u16)?;
        let query_start = lca.query_span.start_1based();
        let query_end = lca.query_span.end_1based();
        let centroid_start = lca.target_span.start_1based();
        let centroid_end = lca.target_span.end_1based();
        let pct_id_to_query = if self.full_query_len > len.saturating_mul(2)
            || self.query.len() < self.full_query_len
            || local_offset_0based > 0
        {
            u8::try_from(
                ((usize::from(aln.pct_id_aligned) * usize::from(full_cov_query)) / 100).min(100),
            )
            .unwrap_or(aln.pct_id)
        } else {
            aln.pct_id
        };
        let mut query_to_centroid = aln.query_to_centroid.clone();
        if off_u16 > 0 {
            query_to_centroid.start_pos = query_to_centroid.start_pos.saturating_add(off_u16);
        }
        Some(TransitiveClusterHit {
            cluster_id: ClusterId::new(c_idx as u32)?,
            centroid_seq_id: SeqId::new(meta.first_seq_id)?,
            alignment_score: aln.score,
            bit_score: ka.bit_score,
            e_value: ka.e_value,
            pct_id_to_query,
            pct_id_aligned: aln.pct_id_aligned,
            core_pct_id: aln.core_pct_id,
            cov_query: full_cov_query,
            cov_target: aln.cov_target,
            query_start,
            query_end,
            centroid_start,
            centroid_end,
            centroid_len: meta.centroid_len,
            member_count: meta.member_count,
            aln_len: lca.aln_len.get(),
            matches_1d: lca.matches_1d,
            mismatches_1d: lca.mismatches_1d,
            gap_opens: lca.gap_opens,
            cigar: lca.cigar,
            query_to_centroid,
        })
    }

    #[inline]
    fn finalize_hit_with_offset(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
        aln: &CentroidAlignment,
        ent_bins: Option<&[EntropyBin]>,
        local_offset_0based: usize,
    ) -> Option<TransitiveClusterHit> {
        if self.params.min_pct_id > 0 && aln.score <= 0 {
            return None;
        }
        let is_sub_unit_regime = usize::from(meta.centroid_len) * 2 <= self.full_query_len
            || self.query.len() < self.full_query_len
            || local_offset_0based > 0;
        let aligned_cols = if is_sub_unit_regime {
            aln.aligned_cols()
        } else {
            0
        };
        let full_cov_query = if self.query.len() == self.full_query_len && local_offset_0based == 0
        {
            aln.cov_query
        } else {
            let cols = if aligned_cols > 0 {
                aligned_cols
            } else {
                aln.aligned_cols()
            };
            self.full_cov_query_for(aln, cols)
        };
        if full_cov_query < self.params.min_cov && aln.cov_target < self.params.min_cov {
            return None;
        }
        if (self.query.len() < self.full_query_len || local_offset_0based > 0)
            && full_cov_query < self.params.min_cov
        {
            return None;
        }
        let scaled_score =
            rescale_score_to_blosum62_half_bits(aln.score, self.params.scoring_mode, ent_bins);
        let ka = compute_karlin_altschul_stats_with_num_seqs(
            scaled_score,
            self.full_query_len_u16,
            meta.centroid_len,
            self.db_total_residues,
            self.db_num_seqs,
        );
        if let Some(max_ev) = self.params.max_e_value {
            if ka.e_value > max_ev.get() {
                return None;
            }
        } else if self.params.min_pct_id > 0 && self.full_query_len >= 40 {
            let min_len_scaled_score = i32::from(self.full_query_len_u16 / 3).max(28);
            let passes_len_scaled_homolog = meta.centroid_len <= self.full_query_len_u16
                && full_cov_query >= 60
                && scaled_score >= min_len_scaled_score;
            let passes_global_twilight = full_cov_query >= PASS2_TWILIGHT_MIN_COV
                && ka.e_value <= PASS2_TWILIGHT_MAX_E_VALUE;
            let passes_domain_unit = is_sub_unit_regime
                && aln.cov_target >= 60
                && aligned_cols >= 25
                && ka.e_value <= MULTIDOMAIN_UNIT_MAX_E_VALUE;
            if !passes_len_scaled_homolog && !passes_global_twilight && !passes_domain_unit {
                return None;
            }
        }
        self.build_transitive_hit(c_idx, meta, aln, full_cov_query, local_offset_0based, ka)
    }

    #[inline]
    fn finalize_hit(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
        aln: &CentroidAlignment,
        ent_bins: Option<&[EntropyBin]>,
    ) -> Option<TransitiveClusterHit> {
        self.finalize_hit_with_offset(c_idx, meta, aln, ent_bins, 0)
    }

    #[inline]
    fn finalize_pass2_hit_with_offset(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
        aln: &CentroidAlignment,
        pssm: &QueryPssmProfile,
        ent_bins: Option<&[EntropyBin]>,
        policy_and_offset: (TwilightAcceptancePolicy, usize),
    ) -> Option<TransitiveClusterHit> {
        let (policy, local_offset_0based) = policy_and_offset;
        let is_sub_unit_regime = usize::from(meta.centroid_len) * 2 <= self.full_query_len
            || self.query.len() < self.full_query_len
            || local_offset_0based > 0;
        let aligned_cols = if is_sub_unit_regime {
            aln.aligned_cols()
        } else {
            0
        };
        let full_cov_query = if self.query.len() == self.full_query_len && local_offset_0based == 0
        {
            aln.cov_query
        } else {
            self.full_cov_query_for(aln, aligned_cols)
        };
        if (self.query.len() < self.full_query_len || local_offset_0based > 0)
            && full_cov_query < self.params.min_cov
        {
            return None;
        }
        let is_domain_unit_candidate =
            is_sub_unit_regime && aln.cov_target >= 60 && aligned_cols >= 25;
        let effective_pct = if full_cov_query >= PASS2_TWILIGHT_MIN_COV || is_domain_unit_candidate
        {
            aln.pct_id.max(aln.pct_id_aligned).max(aln.core_pct_id)
        } else {
            aln.pct_id
        };
        let min_pct = match policy {
            TwilightAcceptancePolicy::PssmShortlistFloor => PASS2_TWILIGHT_MIN_PCT_ID,
            TwilightAcceptancePolicy::StrictKmerPrefilter => PASS2_TWILIGHT_MIN_PCT_ID.max(12),
        };
        if (effective_pct < min_pct && effective_pct < self.params.min_pct_id) || aln.score <= 0 {
            return None;
        }
        let req_cov = self.params.min_cov.max(PASS2_TWILIGHT_MIN_COV);
        let passes_global_cov = full_cov_query >= PASS2_TWILIGHT_MIN_QUERY_COV
            && (full_cov_query >= req_cov || aln.cov_target >= req_cov);
        if !passes_global_cov && !is_domain_unit_candidate {
            return None;
        }
        let scaled_score =
            pssm.rescale_score_to_half_bits(aln.score, self.params.scoring_mode, ent_bins);
        let ka = compute_karlin_altschul_stats_with_num_seqs(
            scaled_score,
            self.full_query_len_u16,
            meta.centroid_len,
            self.db_total_residues,
            self.db_num_seqs,
        );
        let twilight_ev_cap = if self.full_query_len < 40 && effective_pct >= self.params.min_pct_id
        {
            PASS2_SHORT_QUERY_MAX_E_VALUE
        } else if effective_pct >= self.params.min_pct_id
            || (full_cov_query >= 60 && aln.pct_id_aligned >= 15)
            || (matches!(policy, TwilightAcceptancePolicy::PssmShortlistFloor)
                && full_cov_query >= 50
                && aln.pct_id_aligned >= 12)
        {
            PASS2_TWILIGHT_MAX_E_VALUE
        } else {
            PASS2_DEEP_TWILIGHT_MAX_E_VALUE
        };
        if let Some(user_max_ev) = self.params.max_e_value {
            if ka.e_value > user_max_ev.get() {
                return None;
            }
        } else if !passes_global_cov {
            if ka.e_value > MULTIDOMAIN_UNIT_MAX_E_VALUE {
                return None;
            }
        } else {
            let min_len_scaled_score = i32::from(self.full_query_len_u16 / 3).max(28);
            let passes_len_scaled_homolog = full_cov_query >= 60
                && effective_pct >= self.params.min_pct_id
                && scaled_score >= min_len_scaled_score;
            if !passes_len_scaled_homolog && ka.e_value > twilight_ev_cap {
                return None;
            }
        }
        self.build_transitive_hit(c_idx, meta, aln, full_cov_query, local_offset_0based, ka)
    }

    #[inline]
    const fn shortlist_cap(&self) -> usize {
        match self.params.pass_mode {
            HomologSearchPassMode::SinglePassFast => SHORTLIST_CAP_SINGLE_PASS,
            HomologSearchPassMode::TwoPassAdaptive
            | HomologSearchPassMode::TwoPassForced
            | HomologSearchPassMode::ThreePassIterative => SHORTLIST_CAP_TWO_PASS,
        }
    }

    #[inline]
    fn align_pass1_candidate(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
        scratch: &mut AlignerScratch,
    ) -> Option<TransitiveClusterHit> {
        if !self.unpack_target_residues(meta, scratch) {
            return None;
        }
        let ent_bins = self.unpack_centroid_entropy(c_idx, meta.centroid_len as usize);
        let min_score = self.min_pass1_score_for_len(meta.centroid_len);
        let aln = align_query_to_scratch_target_with_score_floor(
            self.query,
            SeqAlignmentOptions {
                min_pct_id: self.params.min_pct_id,
                min_score,
                comp_bias: self.params.comp_bias,
                scoring_mode: self.params.scoring_mode,
                centroid_entropy_bins: ent_bins.as_deref(),
                precomputed_comp_bias: self.precomputed_comp_bias(),
            },
            scratch,
        )?;
        self.finalize_hit(c_idx, meta, &aln, ent_bins.as_deref())
    }

    fn push_pass1_candidate_hits(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
        scratch: &mut AlignerScratch,
        out: &mut Vec<TransitiveClusterHit>,
    ) {
        if !self.unpack_target_residues(meta, scratch) {
            return;
        }
        let c_len = meta.centroid_len as usize;
        let ent_bins = self.unpack_centroid_entropy(c_idx, c_len);
        let min_score = self.min_pass1_score_for_len(meta.centroid_len);
        let Some(aln) = align_query_to_scratch_target_with_score_floor(
            self.query,
            SeqAlignmentOptions {
                min_pct_id: self.params.min_pct_id,
                min_score,
                comp_bias: self.params.comp_bias,
                scoring_mode: self.params.scoring_mode,
                centroid_entropy_bins: ent_bins.as_deref(),
                precomputed_comp_bias: self.precomputed_comp_bias(),
            },
            scratch,
        ) else {
            return;
        };
        let Some(primary) = self.finalize_hit(c_idx, meta, &aln, ent_bins.as_deref()) else {
            return;
        };
        let min_repeat_seg = c_len.div_ceil(2).max(20);
        let p_s0 = usize::from(primary.query_start.saturating_sub(1));
        let p_e0 = usize::from(primary.query_end).min(self.query.len());
        let base_idx = out.len();
        out.push(primary);
        if p_e0 <= p_s0
            || (p_e0 - p_s0) < 15
            || (p_s0 < min_repeat_seg && self.query.len().saturating_sub(p_e0) < min_repeat_seg)
        {
            return;
        }
        let mut work = Vec::with_capacity(4);
        if p_s0 >= min_repeat_seg {
            work.push((0usize, p_s0));
        }
        if self.query.len().saturating_sub(p_e0) >= min_repeat_seg {
            work.push((p_e0, self.query.len()));
        }
        while (out.len() - base_idx) < MAX_REPEATS_PER_CLUSTER
            && let Some((seg_s0, seg_e0)) = work.pop()
        {
            let sub_q = &self.query[seg_s0..seg_e0];
            let sub_bias = self.precomputed_comp_bias().map(|b| &b[seg_s0..seg_e0]);
            let Some(sub_aln) = align_query_to_scratch_target_with_score_floor(
                sub_q,
                SeqAlignmentOptions {
                    min_pct_id: self.params.min_pct_id,
                    min_score,
                    comp_bias: self.params.comp_bias,
                    scoring_mode: self.params.scoring_mode,
                    centroid_entropy_bins: ent_bins.as_deref(),
                    precomputed_comp_bias: sub_bias,
                },
                scratch,
            ) else {
                continue;
            };
            if sub_aln.aligned_cols() < 15 {
                continue;
            }
            let Some(rep_hit) =
                self.finalize_hit_with_offset(c_idx, meta, &sub_aln, ent_bins.as_deref(), seg_s0)
            else {
                continue;
            };
            let rep_span = (rep_hit.query_start, rep_hit.query_end);
            if rep_span.0 == 0
                || rep_span.1 < rep_span.0
                || out[base_idx..]
                    .iter()
                    .any(|h| spans_1based_overlap((h.query_start, h.query_end), rep_span, 4))
            {
                continue;
            }
            let r_s0 = usize::from(rep_span.0.saturating_sub(1)).max(seg_s0);
            let r_e0 = usize::from(rep_span.1).min(seg_e0);
            out.push(rep_hit);
            if r_s0.saturating_sub(seg_s0) >= min_repeat_seg {
                work.push((seg_s0, r_s0));
            }
            if seg_e0.saturating_sub(r_e0) >= min_repeat_seg {
                work.push((r_e0, seg_e0));
            }
        }
    }

    fn expand_sparse_pass1_syncmer_shortlist(
        &self,
        syncmer_view: pvault_storage::syncmer_index::SyncmerIndexView<'_>,
        view: &pvault_storage::format::PinnedIndexView<'_>,
        shortlist: &mut Vec<usize>,
    ) {
        if shortlist.len() >= SPARSE_PASS1_HIT_THRESHOLD
            || self.query.len() < 8
            || self.params.min_pct_id >= 50
        {
            return;
        }
        let prior_pssm = QueryPssmProfile::from_query_blosum62_prior(self.query);
        let mut expanded_buckets = Vec::new();
        expand_pssm_open_syncmers(
            self.query,
            &prior_pssm,
            PssmSyncmerExpansionConfig {
                min_alt_log_odds: 2,
                max_mutations_per_window: 2,
                max_total_buckets: 256,
            },
            &mut expanded_buckets,
        );
        if expanded_buckets.is_empty() {
            return;
        }
        let specs = [SyncmerBatchQuerySpec {
            buckets: &expanded_buckets,
            query_len: self.query.len(),
            centroid_len_bounds: Some((self.min_centroid_len, self.max_centroid_len)),
            excluded_clusters: None,
            shortlist_gate: SYNCMER_SHORTLIST_GATE,
        }];
        let mut batch =
            query_syncmer_shortlist_batch(syncmer_view, &specs, view, self.params.candidate_seqs);
        if let Some(Some(extra)) = batch.pop() {
            shortlist.extend(extra);
            shortlist.sort_unstable();
            shortlist.dedup();
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit centroid_data_offset maps into 64-bit slice and c_idx fits in u32"
    )]
    fn scan_pass1_dense_fallback(
        &self,
        view: &pvault_storage::format::PinnedIndexView<'_>,
        scorer: &QueryKmerScorer,
        shortlist_cap: usize,
    ) -> pvault_core::sort::TopKU64Selector {
        let total_clusters = view.num_clusters();
        let arena = view.centroid_arena();
        let candidate_seqs = self.params.candidate_seqs;
        let _seq_guard = self.reader.scoped_sequential_centroids();
        let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
        let chunk_len = total_clusters.div_ceil(target_chunks).clamp(256, 32_768);
        let num_chunks = total_clusters.div_ceil(chunk_len);
        (0..num_chunks)
            .into_par_iter()
            .fold(
                || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_cap),
                |mut sel, chunk_idx| {
                    let start_c = chunk_idx * chunk_len;
                    let end_c = (start_c + chunk_len).min(total_clusters);
                    let mut running_off = ClusterId::new(start_c as u32)
                        .and_then(|cid| view.canonical_seq_offset(cid))
                        .unwrap_or(0) as usize;
                    for c_idx in start_c..end_c {
                        let Some(cid) = ClusterId::new(c_idx as u32) else {
                            continue;
                        };
                        let Some(len) = view.cluster_centroid_len(cid) else {
                            continue;
                        };
                        let off = running_off;
                        let aa_bytes = packed_5bit_byte_len(len as usize);
                        running_off += aa_bytes;
                        if len < self.min_centroid_len || len > self.max_centroid_len {
                            continue;
                        }
                        if let Some(filter_bm) = candidate_seqs
                            && filter_bm.range_cardinality(view.cluster_seq_id_range(cid)) == 0
                        {
                            continue;
                        }
                        let Some(slice) = arena.get(off..off + aa_bytes) else {
                            continue;
                        };
                        let outcome =
                            scorer.evaluate_packed_centroid(slice, len, self.params.min_pct_id);
                        if outcome.is_candidate() {
                            sel.push_raw_u64(outcome.score().pack_desc_u64(c_idx as u32));
                        }
                    }
                    sel
                },
            )
            .reduce(
                || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_cap),
                pvault_core::sort::TopKU64Selector::merge,
            )
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit centroid_data_offset maps into 64-bit slice"
    )]
    fn run_pass1(&self) -> Vec<TransitiveClusterHit> {
        let view = self.reader.index_view();
        let total_clusters = view.num_clusters();
        let arena = view.centroid_arena();
        let candidate_seqs = self.params.candidate_seqs;
        let shortlist_cap = self.shortlist_cap();

        if self.query.len() < 5 || total_clusters <= shortlist_cap {
            return (0..total_clusters)
                .into_par_iter()
                .fold(Vec::new, |mut acc, c_idx| {
                    if let Some(cid) = ClusterId::new(c_idx as u32)
                        && let Some(meta) = view.cluster_meta(cid)
                    {
                        if let Some(filter_bm) = candidate_seqs
                            && filter_bm.range_cardinality(meta.seq_id_range()) == 0
                        {
                            return acc;
                        }
                        with_tls_aligner_scratch(|scratch| {
                            self.push_pass1_candidate_hits(c_idx, &meta, scratch, &mut acc);
                        });
                    }
                    acc
                })
                .reduce(Vec::new, |mut a, b| {
                    a.extend(b);
                    a
                });
        }

        let scorer = QueryKmerScorer::new(self.query);
        let stage0_shortlist = view.syncmer_index().and_then(|syncmer_view| {
            let mut shortlist = query_syncmer_shortlist_with_bounds(
                syncmer_view,
                self.query,
                &view,
                candidate_seqs,
                (self.min_centroid_len, self.max_centroid_len),
                SYNCMER_SHORTLIST_GATE,
            )?;
            self.expand_sparse_pass1_syncmer_shortlist(syncmer_view, &view, &mut shortlist);
            Some(shortlist)
        });

        let score_candidate = |c_idx: usize, meta: &RawClusterMeta, check_bm: bool| {
            let len = meta.centroid_len;
            if len < self.min_centroid_len || len > self.max_centroid_len {
                return None;
            }
            if check_bm
                && let Some(filter_bm) = candidate_seqs
                && filter_bm.range_cardinality(meta.seq_id_range()) == 0
            {
                return None;
            }
            let off = meta.centroid_data_offset as usize;
            let aa_bytes = packed_5bit_byte_len(len as usize);
            let slice = arena.get(off..off + aa_bytes)?;
            let outcome = scorer.evaluate_packed_centroid(slice, len, self.params.min_pct_id);
            outcome
                .is_candidate()
                .then(|| outcome.score().pack_desc_u64(c_idx as u32))
        };

        let merged_sel = if let Some(shortlist) = stage0_shortlist {
            shortlist
                .into_par_iter()
                .fold(
                    || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_cap),
                    |mut sel, c_idx| {
                        if let Some(cid) = ClusterId::new(c_idx as u32)
                            && let Some(meta) = view.cluster_meta(cid)
                            && let Some(key) = score_candidate(c_idx, &meta, false)
                        {
                            sel.push_raw_u64(key);
                        }
                        sel
                    },
                )
                .reduce(
                    || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_cap),
                    pvault_core::sort::TopKU64Selector::merge,
                )
        } else {
            self.scan_pass1_dense_fallback(&view, &scorer, shortlist_cap)
        };

        let candidates = merged_sel.into_id_sorted_usize_vec();

        candidates
            .into_par_iter()
            .fold(Vec::new, |mut acc, c_idx| {
                if let Some(cid) = ClusterId::new(c_idx as u32)
                    && let Some(meta) = view.cluster_meta(cid)
                {
                    with_tls_aligner_scratch(|scratch| {
                        self.push_pass1_candidate_hits(c_idx, &meta, scratch, &mut acc);
                    });
                }
                acc
            })
            .reduce(Vec::new, |mut a, b| {
                a.extend(b);
                a
            })
    }

    fn build_explicit_cluster_hit(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
    ) -> Option<TransitiveClusterHit> {
        with_tls_aligner_scratch(|scratch| {
            if let Some(hit) = self.align_pass1_candidate(c_idx, meta, scratch) {
                return Some(hit);
            }
            if !self.unpack_target_residues(meta, scratch) {
                return None;
            }
            let aln = pvault_core::align_query_to_centroid(self.query, &scratch.target_aa);
            let ka = compute_karlin_altschul_stats_with_num_seqs(
                aln.score.max(1),
                self.full_query_len_u16,
                meta.centroid_len,
                self.db_total_residues,
                self.db_num_seqs,
            );
            self.build_transitive_hit(c_idx, meta, &aln, aln.cov_query, 0, ka)
        })
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit centroid_data_offset maps into 64-bit slice and c_idx fits in u32"
    )]
    fn try_fast_audit_pass1(&self) -> Option<Vec<TransitiveClusterHit>> {
        let view = self.reader.index_view();
        let syncmer_view = view.syncmer_index()?;
        let shortlist = query_syncmer_shortlist_with_bounds(
            syncmer_view,
            self.query,
            &view,
            self.params.candidate_seqs,
            (self.min_centroid_len, self.max_centroid_len),
            SYNCMER_SHORTLIST_GATE,
        )?;
        if shortlist.is_empty() {
            return None;
        }
        let candidates = if shortlist.len() <= 32 {
            shortlist
        } else {
            let arena = view.centroid_arena();
            let scorer = QueryKmerScorer::new(self.query);
            let mut sel = pvault_core::sort::TopKU64Selector::with_capacity(32);
            for c_idx in shortlist {
                if let Some(cid) = ClusterId::new(c_idx as u32)
                    && let Some(meta) = view.cluster_meta(cid)
                {
                    let len = meta.centroid_len;
                    if len < self.min_centroid_len || len > self.max_centroid_len {
                        continue;
                    }
                    let off = meta.centroid_data_offset as usize;
                    let aa_bytes = packed_5bit_byte_len(len as usize);
                    if let Some(slice) = arena.get(off..off + aa_bytes) {
                        let outcome =
                            scorer.evaluate_packed_centroid(slice, len, self.params.min_pct_id);
                        if outcome.is_candidate() {
                            sel.push_raw_u64(outcome.score().pack_desc_u64(c_idx as u32));
                        }
                    }
                }
            }
            sel.into_id_sorted_usize_vec()
        };
        let mut hits: Vec<TransitiveClusterHit> = candidates
            .into_par_iter()
            .fold(Vec::new, |mut acc, c_idx| {
                if let Some(cid) = ClusterId::new(c_idx as u32)
                    && let Some(meta) = view.cluster_meta(cid)
                {
                    with_tls_aligner_scratch(|scratch| {
                        self.push_pass1_candidate_hits(c_idx, &meta, scratch, &mut acc);
                    });
                }
                acc
            })
            .reduce(Vec::new, |mut a, b| {
                a.extend(b);
                a
            });
        sort_homolog_hits(&mut hits);
        (!hits.is_empty()).then_some(hits)
    }

    fn should_run_pass2(&self, hits: &[TransitiveClusterHit]) -> bool {
        if self.query.len() < 5
            || (hits.is_empty() && self.params.external_seed_centroids.is_empty())
        {
            return false;
        }
        match self.params.pass_mode {
            HomologSearchPassMode::SinglePassFast => false,
            HomologSearchPassMode::TwoPassAdaptive => {
                hits.len() < 256
                    || hits
                        .iter()
                        .take(256)
                        .fold(0u32, |acc, h| acc.saturating_add(h.member_count))
                        < 6_000
            }
            HomologSearchPassMode::TwoPassForced | HomologSearchPassMode::ThreePassIterative => {
                true
            }
        }
    }

    fn should_run_pass3(&self, hits: &[TransitiveClusterHit], pass2_added: usize) -> bool {
        if pass2_added == 0 || self.query.len() < 5 || hits.is_empty() {
            return false;
        }
        match self.params.pass_mode {
            HomologSearchPassMode::SinglePassFast | HomologSearchPassMode::TwoPassAdaptive => false,
            HomologSearchPassMode::TwoPassForced => {
                hits.len() < 512
                    || hits
                        .iter()
                        .take(512)
                        .fold(0u32, |acc, h| acc.saturating_add(h.member_count))
                        < 10_000
            }
            HomologSearchPassMode::ThreePassIterative => true,
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit centroid_data_offset maps into 64-bit slice and c_idx fits in u32"
    )]
    fn collect_pass2_seed_centroids(
        &self,
        hits: &[TransitiveClusterHit],
        frontier_offset: usize,
        seed_cache: &mut std::collections::HashMap<ClusterId, SeedCentroidEntry>,
    ) -> (Vec<SeedCentroidEntry>, Vec<usize>) {
        let view = self.reader.index_view();
        let arena = view.centroid_arena();
        let seed_indices = select_frontier_seed_indices(hits.len(), frontier_offset);
        let ext_len = self
            .params
            .external_seed_centroids
            .len()
            .min(MAX_PASS1_PROFILE_SEEDS);
        let mut local_seeds = Vec::with_capacity(seed_indices.len());
        for idx in seed_indices {
            let is_frontier = frontier_offset > 0 && idx >= frontier_offset;
            let hit = &hits[idx];
            if let Some(cached) = seed_cache.get(&hit.cluster_id) {
                let mut entry = cached.clone();
                entry.query_to_centroid = hit.query_to_centroid.clone();
                entry.pct_id_aligned = hit.pct_id_aligned;
                local_seeds.push((entry, is_frontier));
                continue;
            }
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
            let entry = SeedCentroidEntry {
                residues: centroid_aa,
                query_to_centroid: hit.query_to_centroid.clone(),
                pct_id_aligned: hit.pct_id_aligned,
                member_count: hit.member_count,
            };
            seed_cache.insert(hit.cluster_id, entry.clone());
            local_seeds.push((entry, is_frontier));
        }
        interleave_local_and_external_seeds(
            local_seeds,
            &self.params.external_seed_centroids[..ext_len],
        )
    }

    fn build_pass2_multi_kmer_scorer(
        &self,
        seed_centroids: &[SeedCentroidEntry],
    ) -> MultiQueryKmerScorer {
        let kmer_indices = select_strided_indices(seed_centroids.len(), MAX_PASS2_KMER_SCORERS);
        let mut scorers = Vec::with_capacity(1 + kmer_indices.len());
        scorers.push(QueryKmerScorer::new(self.query));
        for idx in kmer_indices {
            scorers.push(QueryKmerScorer::new(&seed_centroids[idx].residues));
        }
        MultiQueryKmerScorer::from_scorers(&scorers)
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit centroid_data_offset maps into 64-bit slice"
    )]
    fn score_pass2_candidate_packed(
        &self,
        arena: &[u8],
        multi_scorer: &MultiQueryKmerScorer,
        meta: &RawClusterMeta,
        cand: (u32, u8, TwilightAcceptancePolicy),
    ) -> Option<u64> {
        let (c_idx, stage0_votes, policy) = cand;
        let len = meta.centroid_len;
        if len < self.min_centroid_len || len > self.max_centroid_len {
            return None;
        }
        let off = meta.centroid_data_offset as usize;
        let aa_bytes = packed_5bit_byte_len(len as usize);
        let slice = arena.get(off..off + aa_bytes)?;
        let pssm_min_pct_id = self.pass2_min_pct_id();
        let (accepted, mut best_score) =
            multi_scorer.evaluate_packed_centroid(slice, len, pssm_min_pct_id);
        if accepted {
            best_score.best_diagonal_hits = best_score.best_diagonal_hits.max(1);
            best_score.exact_3mer_hits = best_score
                .exact_3mer_hits
                .saturating_add(u16::from(stage0_votes.min(4)));
        } else if stage0_votes >= 2
            || matches!(policy, TwilightAcceptancePolicy::PssmShortlistFloor)
        {
            best_score = PrefilterScore {
                best_diagonal_hits: 0,
                exact_3mer_hits: u16::from(stage0_votes.min(4)).max(1),
            };
        } else {
            return None;
        }
        Some(best_score.pack_desc_u64(c_idx))
    }

    fn collect_pass2_syncmer_candidates(
        &self,
        syncmer_view: pvault_storage::syncmer_index::SyncmerIndexView<'_>,
        view: &pvault_storage::format::PinnedIndexView<'_>,
        seen_clusters: &RoaringBitmap,
        shortlist_spec: &ProfilePassShortlistSpec<'_>,
    ) -> Vec<Stage0ClusterCandidate> {
        let seed_centroids = shortlist_spec.seed_centroids;
        let pssm = shortlist_spec.pssm;
        let candidate_seqs = self.params.candidate_seqs;
        let mut query_buckets = Vec::new();
        if !shortlist_spec.tier.is_pass3_frontier() {
            query_buckets.reserve(self.query.len());
            extract_open_syncmers_residues(self.query, &mut query_buckets);
        }

        let csrs = extract_pass2_seed_and_cohort_bucket_csrs(
            seed_centroids,
            shortlist_spec
                .tier
                .is_pass3_frontier()
                .then_some(shortlist_spec.frontier_seed_positions),
        );
        let syncmer_indices: Vec<usize> = if shortlist_spec.tier.is_pass3_frontier() {
            select_strided_indices(
                shortlist_spec.frontier_seed_positions.len(),
                MAX_PASS2_SYNCMER_SEEDS / 2,
            )
            .into_iter()
            .map(|r| shortlist_spec.frontier_seed_positions[r])
            .collect()
        } else {
            select_strided_indices(seed_centroids.len(), MAX_PASS2_SYNCMER_SEEDS)
        };

        let mut expanded_buckets = Vec::new();
        expand_pssm_open_syncmers(
            self.query,
            pssm,
            PssmSyncmerExpansionConfig {
                min_alt_log_odds: 2,
                max_mutations_per_window: 3,
                max_total_buckets: 384,
            },
            &mut expanded_buckets,
        );

        let total_specs =
            1 + syncmer_indices.len() + csrs.num_cohorts + usize::from(csrs.has_family_cohort) + 1;
        let mut specs: Vec<SyncmerBatchQuerySpec<'_>> = Vec::with_capacity(total_specs);
        let mut weights: Vec<u8> = Vec::with_capacity(total_specs);
        let q_len = self.query.len();
        let bounds = (self.min_centroid_len, self.max_centroid_len);

        if !query_buckets.is_empty() {
            push_or_merge_pass2_syncmer_spec(
                &mut specs,
                &mut weights,
                mk_pass2_syncmer_spec(&query_buckets, q_len, bounds, seen_clusters),
                3,
            );
        }
        for &idx in &syncmer_indices {
            let (s, e) = (csrs.seed_offsets[idx], csrs.seed_offsets[idx + 1]);
            push_or_merge_pass2_syncmer_spec(
                &mut specs,
                &mut weights,
                mk_pass2_syncmer_spec(&csrs.seed_data[s..e], q_len, bounds, seen_clusters),
                2,
            );
        }
        for c_idx in 0..csrs.num_cohorts {
            let (s, e) = (csrs.cohort_offsets[c_idx], csrs.cohort_offsets[c_idx + 1]);
            push_or_merge_pass2_syncmer_spec(
                &mut specs,
                &mut weights,
                mk_pass2_syncmer_spec(&csrs.cohort_data[s..e], q_len, bounds, seen_clusters),
                1,
            );
        }
        if csrs.has_family_cohort {
            let s = csrs.cohort_offsets[csrs.num_cohorts];
            let e = csrs.cohort_offsets[csrs.num_cohorts + 1];
            push_or_merge_pass2_syncmer_spec(
                &mut specs,
                &mut weights,
                mk_pass2_syncmer_spec(&csrs.cohort_data[s..e], q_len, bounds, seen_clusters),
                2,
            );
        }
        push_or_merge_pass2_syncmer_spec(
            &mut specs,
            &mut weights,
            mk_pass2_syncmer_spec(&expanded_buckets, q_len, bounds, seen_clusters),
            2,
        );

        let batch_results =
            query_syncmer_shortlist_batch(syncmer_view, &specs, view, candidate_seqs);
        let mut raw_cands: Vec<PackedClusterVote> = Vec::with_capacity(32_768);
        for (opt_cands, weight) in batch_results.into_iter().zip(weights) {
            if let Some(cands) = opt_cands {
                push_weighted_stage0_candidates(&cands, &mut raw_cands, weight);
            }
        }
        coalesce_and_cap_stage0_votes(raw_cands)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_idx fits in u32 ClusterId"
    )]
    fn collect_small_vault_pass2_shortlist(
        &self,
        view: &pvault_storage::format::PinnedIndexView<'_>,
        seen_clusters: &RoaringBitmap,
    ) -> Vec<usize> {
        let total_clusters = view.num_clusters();
        let candidate_seqs = self.params.candidate_seqs;
        let mut pass2_shortlist = Vec::new();
        for c_idx in 0..total_clusters {
            if seen_clusters.contains(c_idx as u32) {
                continue;
            }
            let Some(cid) = ClusterId::new(c_idx as u32) else {
                continue;
            };
            if let Some(filter_bm) = candidate_seqs
                && filter_bm.range_cardinality(view.cluster_seq_id_range(cid)) == 0
            {
                continue;
            }
            pass2_shortlist.push(c_idx);
        }
        pass2_shortlist
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_idx fits in u32 ClusterId"
    )]
    fn build_pass2_shortlist(
        &self,
        seen_clusters: &RoaringBitmap,
        shortlist_spec: &ProfilePassShortlistSpec<'_>,
    ) -> Vec<usize> {
        let view = self.reader.index_view();
        let total_clusters = view.num_clusters();
        let candidate_seqs = self.params.candidate_seqs;
        let shortlist_cap = if shortlist_spec.tier.is_sparse() {
            self.shortlist_cap().max(SHORTLIST_CAP_SPARSE_QUERY)
        } else if shortlist_spec.tier.is_pass3_dense() {
            (self.shortlist_cap() / 2).max(SHORTLIST_CAP_SINGLE_PASS)
        } else {
            self.shortlist_cap()
        };

        if total_clusters <= shortlist_cap {
            return self.collect_small_vault_pass2_shortlist(&view, seen_clusters);
        }

        let arena = view.centroid_arena();
        let multi_scorer = self.build_pass2_multi_kmer_scorer(shortlist_spec.seed_centroids);
        let policy = if shortlist_spec.tier.is_sparse() {
            TwilightAcceptancePolicy::PssmShortlistFloor
        } else {
            TwilightAcceptancePolicy::StrictKmerPrefilter
        };

        if let Some(syncmer_view) = view.syncmer_index() {
            let cand_votes = self.collect_pass2_syncmer_candidates(
                syncmer_view,
                &view,
                seen_clusters,
                shortlist_spec,
            );
            let merged_sel = cand_votes
                .into_par_iter()
                .fold(
                    || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_cap),
                    |mut sel, cand| {
                        let raw_cid = cand.cluster_id;
                        let votes = cand.votes;
                        if let Some(cid) = ClusterId::new(raw_cid)
                            && let Some(meta) = view.cluster_meta(cid)
                            && let Some(key) = self.score_pass2_candidate_packed(
                                arena,
                                &multi_scorer,
                                &meta,
                                (raw_cid, votes, policy),
                            )
                        {
                            sel.push_raw_u64(key);
                        }
                        sel
                    },
                )
                .reduce(
                    || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_cap),
                    pvault_core::sort::TopKU64Selector::merge,
                );
            return merged_sel.into_id_sorted_usize_vec();
        }

        let merged_sel = (0..total_clusters)
            .into_par_iter()
            .fold(
                || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_cap),
                |mut sel, c_idx| {
                    let raw_cid = c_idx as u32;
                    if seen_clusters.contains(raw_cid) {
                        return sel;
                    }
                    if let Some(cid) = ClusterId::new(raw_cid)
                        && let Some(meta) = view.cluster_meta(cid)
                    {
                        if let Some(filter_bm) = candidate_seqs
                            && filter_bm.range_cardinality(meta.seq_id_range()) == 0
                        {
                            return sel;
                        }
                        if let Some(key) = self.score_pass2_candidate_packed(
                            arena,
                            &multi_scorer,
                            &meta,
                            (raw_cid, 0, TwilightAcceptancePolicy::StrictKmerPrefilter),
                        ) {
                            sel.push_raw_u64(key);
                        }
                    }
                    sel
                },
            )
            .reduce(
                || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_cap),
                pvault_core::sort::TopKU64Selector::merge,
            );
        merged_sel.into_id_sorted_usize_vec()
    }

    fn push_pass2_candidate_hits(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
        pssm: &QueryPssmProfile,
        pssm_min_pct_id: u8,
        policy: TwilightAcceptancePolicy,
        out: &mut Vec<TransitiveClusterHit>,
    ) {
        with_tls_aligner_scratch(|scratch| {
            if !self.unpack_target_residues(meta, scratch) {
                return;
            }
            let c_len = meta.centroid_len as usize;
            let ent_bins = self.unpack_centroid_entropy(c_idx, c_len);
            let min_score = self.min_pass2_score_for_len(meta.centroid_len);
            let opts = PssmAlignmentOptions {
                min_pct_id: pssm_min_pct_id,
                comp_bias: self.params.comp_bias,
                scoring_mode: self.params.scoring_mode,
                centroid_entropy_bins: ent_bins.as_deref(),
            };
            let Some(aln) = align_pssm_to_scratch_target_with_score_floor(
                self.query,
                pssm,
                opts,
                min_score,
                self.precomputed_comp_bias(),
                scratch,
            ) else {
                return;
            };
            let Some(primary) = self.finalize_pass2_hit_with_offset(
                c_idx,
                meta,
                &aln,
                pssm,
                ent_bins.as_deref(),
                (policy, 0),
            ) else {
                return;
            };
            let base_idx = out.len();
            out.push(primary);
            self.probe_disjoint_pass2_repeats(
                &Pass2RepeatProbeSpec {
                    c_idx,
                    meta,
                    pssm,
                    opts,
                    min_score,
                    policy,
                    base_idx,
                },
                scratch,
                out,
            );
        });
    }

    fn probe_disjoint_pass2_repeats(
        &self,
        spec: &Pass2RepeatProbeSpec<'_>,
        scratch: &mut AlignerScratch,
        out: &mut Vec<TransitiveClusterHit>,
    ) {
        let primary = &out[spec.base_idx];
        let min_repeat_seg = (spec.meta.centroid_len as usize).div_ceil(2).max(20);
        let p_s0 = usize::from(primary.query_start.saturating_sub(1));
        let p_e0 = usize::from(primary.query_end).min(self.query.len());
        if p_e0 <= p_s0
            || (p_e0 - p_s0) < 15
            || (p_s0 < min_repeat_seg && self.query.len().saturating_sub(p_e0) < min_repeat_seg)
        {
            return;
        }
        let mut work = Vec::with_capacity(4);
        if p_s0 >= min_repeat_seg {
            work.push((0usize, p_s0));
        }
        if self.query.len().saturating_sub(p_e0) >= min_repeat_seg {
            work.push((p_e0, self.query.len()));
        }
        while (out.len() - spec.base_idx) < MAX_REPEATS_PER_CLUSTER
            && let Some((seg_s0, seg_e0)) = work.pop()
        {
            let sub_q = &self.query[seg_s0..seg_e0];
            let sub_pssm = spec.pssm.slice_subwindow(sub_q, seg_s0, seg_e0);
            let sub_bias = self.precomputed_comp_bias().map(|b| &b[seg_s0..seg_e0]);
            let Some(sub_aln) = align_pssm_to_scratch_target_with_score_floor(
                sub_q,
                &sub_pssm,
                spec.opts,
                spec.min_score,
                sub_bias,
                scratch,
            ) else {
                continue;
            };
            if sub_aln.aligned_cols() < 15 {
                continue;
            }
            let Some(rep_hit) = self.finalize_pass2_hit_with_offset(
                spec.c_idx,
                spec.meta,
                &sub_aln,
                &sub_pssm,
                spec.opts.centroid_entropy_bins,
                (spec.policy, seg_s0),
            ) else {
                continue;
            };
            let rep_span = (rep_hit.query_start, rep_hit.query_end);
            if rep_span.0 == 0
                || rep_span.1 < rep_span.0
                || out[spec.base_idx..]
                    .iter()
                    .any(|h| spans_1based_overlap((h.query_start, h.query_end), rep_span, 4))
            {
                continue;
            }
            let r_s0 = usize::from(rep_span.0.saturating_sub(1)).max(seg_s0);
            let r_e0 = usize::from(rep_span.1).min(seg_e0);
            out.push(rep_hit);
            if r_s0.saturating_sub(seg_s0) >= min_repeat_seg {
                work.push((seg_s0, r_s0));
            }
            if seg_e0.saturating_sub(r_e0) >= min_repeat_seg {
                work.push((r_e0, seg_e0));
            }
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_idx fits in u32 ClusterId"
    )]
    fn run_profile_pass(
        &self,
        hits: &mut Vec<TransitiveClusterHit>,
        seen_clusters: &mut RoaringBitmap,
        frontier_offset: usize,
        seed_cache: &mut std::collections::HashMap<ClusterId, SeedCentroidEntry>,
    ) -> usize {
        let tier = ProfilePassTier::classify(hits, frontier_offset);
        let (seed_centroids, frontier_seed_positions) =
            self.collect_pass2_seed_centroids(hits, frontier_offset, seed_cache);
        if seed_centroids.is_empty() {
            return 0;
        }
        let seed_refs: Vec<PssmSeedCentroid<'_>> = seed_centroids
            .iter()
            .map(|entry| PssmSeedCentroid {
                residues: entry.residues.as_slice(),
                query_to_centroid: &entry.query_to_centroid,
                pct_id_aligned: entry.pct_id_aligned,
                member_count: entry.member_count,
            })
            .collect();
        let pssm = QueryPssmProfile::from_seed_centroids(self.query, &seed_refs);
        let shortlist_spec = ProfilePassShortlistSpec {
            seed_centroids: &seed_centroids,
            frontier_seed_positions: &frontier_seed_positions,
            pssm: &pssm,
            tier,
        };
        let pass2_shortlist = self.build_pass2_shortlist(seen_clusters, &shortlist_spec);
        if pass2_shortlist.is_empty() {
            return 0;
        }
        for &c_idx in &pass2_shortlist {
            seen_clusters.insert(c_idx as u32);
        }

        let pssm_min_pct_id = self.pass2_min_pct_id();
        let policy = if tier.is_sparse() {
            TwilightAcceptancePolicy::PssmShortlistFloor
        } else {
            TwilightAcceptancePolicy::StrictKmerPrefilter
        };
        let view = self.reader.index_view();

        let mut pass2_hits: Vec<TransitiveClusterHit> = pass2_shortlist
            .into_par_iter()
            .fold(Vec::new, |mut acc, c_idx| {
                if let Some(cid) = ClusterId::new(c_idx as u32)
                    && let Some(meta) = view.cluster_meta(cid)
                    && meta.centroid_len >= self.min_centroid_len
                    && meta.centroid_len <= self.max_centroid_len
                {
                    self.push_pass2_candidate_hits(
                        c_idx,
                        &meta,
                        &pssm,
                        pssm_min_pct_id,
                        policy,
                        &mut acc,
                    );
                }
                acc
            })
            .reduce(Vec::new, |mut a, b| {
                a.extend(b);
                a
            });

        let added = pass2_hits.len();
        if added > 0 {
            sort_homolog_hits(&mut pass2_hits);
            hits.extend(pass2_hits);
        }
        added
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ProfilePassTier {
    Pass2Standard,
    Pass2Sparse,
    Pass3FrontierSparse,
    Pass3FrontierStandard,
    Pass3FrontierDense,
}

impl ProfilePassTier {
    #[inline]
    fn classify(hits: &[TransitiveClusterHit], frontier_offset: usize) -> Self {
        let is_sparse = is_sparse_hit_set(hits);
        if frontier_offset == 0 {
            if is_sparse {
                Self::Pass2Sparse
            } else {
                Self::Pass2Standard
            }
        } else if is_sparse {
            Self::Pass3FrontierSparse
        } else if hits.len() >= 128 {
            Self::Pass3FrontierDense
        } else {
            Self::Pass3FrontierStandard
        }
    }

    #[inline]
    const fn is_sparse(self) -> bool {
        matches!(self, Self::Pass2Sparse | Self::Pass3FrontierSparse)
    }

    #[inline]
    const fn is_pass3_frontier(self) -> bool {
        matches!(
            self,
            Self::Pass3FrontierSparse | Self::Pass3FrontierStandard | Self::Pass3FrontierDense
        )
    }

    #[inline]
    const fn is_pass3_dense(self) -> bool {
        matches!(self, Self::Pass3FrontierDense)
    }
}

struct ProfilePassShortlistSpec<'a> {
    seed_centroids: &'a [SeedCentroidEntry],
    frontier_seed_positions: &'a [usize],
    pssm: &'a QueryPssmProfile,
    tier: ProfilePassTier,
}

fn select_frontier_seed_indices(hits_len: usize, frontier_offset: usize) -> Vec<usize> {
    if frontier_offset == 0 || frontier_offset >= hits_len {
        return select_strided_indices(
            hits_len.min(MAX_PASS1_PROFILE_POOL),
            MAX_PASS1_PROFILE_SEEDS,
        );
    }
    let frontier_len = (hits_len - frontier_offset).min(MAX_PASS1_PROFILE_POOL);
    let frontier_quota = ((MAX_PASS1_PROFILE_SEEDS * 3) / 4).min(frontier_len);
    let core_quota = MAX_PASS1_PROFILE_SEEDS.saturating_sub(frontier_quota);
    let core_len = frontier_offset.min(MAX_PASS1_PROFILE_POOL);

    let frontier_rel = select_strided_indices(frontier_len, frontier_quota);
    let core_idxs = select_strided_indices(core_len, core_quota);
    let mut out = Vec::with_capacity(frontier_rel.len() + core_idxs.len());
    for rel in frontier_rel {
        out.push(frontier_offset + rel);
    }
    out.extend(core_idxs);
    out
}

fn interleave_local_and_external_seeds(
    local_seeds: Vec<(SeedCentroidEntry, bool)>,
    ext_slice: &[SeedCentroidEntry],
) -> (Vec<SeedCentroidEntry>, Vec<usize>) {
    let mut seed_centroids = Vec::with_capacity(MAX_PASS1_PROFILE_SEEDS);
    let mut frontier_positions = Vec::new();
    let mut local_iter = local_seeds.into_iter();
    let mut ext_iter = ext_slice.iter();
    while seed_centroids.len() < MAX_PASS1_PROFILE_SEEDS {
        let mut progressed = false;
        if let Some((loc, is_frontier)) = local_iter.next() {
            if is_frontier {
                frontier_positions.push(seed_centroids.len());
            }
            seed_centroids.push(loc);
            progressed = true;
            if seed_centroids.len() >= MAX_PASS1_PROFILE_SEEDS {
                break;
            }
        }
        if let Some(ext) = ext_iter.next() {
            seed_centroids.push(ext.clone());
            progressed = true;
        }
        if !progressed {
            break;
        }
    }
    (seed_centroids, frontier_positions)
}

#[inline]
const fn mk_pass2_syncmer_spec<'a>(
    buckets: &'a [SyncmerBucketId],
    query_len: usize,
    centroid_len_bounds: (u16, u16),
    excluded_clusters: &'a RoaringBitmap,
) -> SyncmerBatchQuerySpec<'a> {
    SyncmerBatchQuerySpec {
        buckets,
        query_len,
        centroid_len_bounds: Some(centroid_len_bounds),
        excluded_clusters: Some(excluded_clusters),
        shortlist_gate: SYNCMER_SHORTLIST_GATE,
    }
}

fn push_or_merge_pass2_syncmer_spec<'a>(
    specs: &mut Vec<SyncmerBatchQuerySpec<'a>>,
    weights: &mut Vec<u8>,
    candidate_spec: SyncmerBatchQuerySpec<'a>,
    weight: u8,
) {
    if candidate_spec.buckets.is_empty() {
        return;
    }
    let cand_bounds = candidate_spec
        .centroid_len_bounds
        .unwrap_or_else(|| homolog_centroid_len_bounds(candidate_spec.query_len));
    for (existing, existing_weight) in specs.iter().zip(weights.iter_mut()) {
        let existing_bounds = existing
            .centroid_len_bounds
            .unwrap_or_else(|| homolog_centroid_len_bounds(existing.query_len));
        if existing.buckets == candidate_spec.buckets
            && existing.shortlist_gate == candidate_spec.shortlist_gate
            && existing_bounds == cand_bounds
        {
            *existing_weight = existing_weight.saturating_add(weight);
            return;
        }
    }
    specs.push(candidate_spec);
    weights.push(weight);
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "c_idx fits in u32 ClusterId"
)]
fn push_weighted_stage0_candidates(
    cands: &[usize],
    raw_cands: &mut Vec<PackedClusterVote>,
    weight: u8,
) {
    raw_cands.reserve(cands.len());
    for &c_idx in cands {
        raw_cands.push(PackedClusterVote::pack(c_idx as u32, weight));
    }
}

#[inline]
fn is_sparse_hit_set(hits: &[TransitiveClusterHit]) -> bool {
    hits.len() < SPARSE_PASS1_HIT_THRESHOLD
        || (hits.len() < 256
            && hits
                .iter()
                .fold(0u32, |acc, h| acc.saturating_add(h.member_count))
                < 3_000)
}

struct Pass2BucketCsrs {
    seed_offsets: Vec<usize>,
    seed_data: Vec<SyncmerBucketId>,
    cohort_offsets: Vec<usize>,
    cohort_data: Vec<SyncmerBucketId>,
    num_cohorts: usize,
    has_family_cohort: bool,
}

fn extract_pass2_seed_and_cohort_bucket_csrs(
    seed_centroids: &[SeedCentroidEntry],
    frontier_indices: Option<&[usize]>,
) -> Pass2BucketCsrs {
    let mut seed_offsets: Vec<usize> = Vec::with_capacity(seed_centroids.len() + 1);
    let mut seed_data: Vec<SyncmerBucketId> = Vec::with_capacity(seed_centroids.len() * 64);
    let mut tmp_buckets: Vec<SyncmerBucketId> = Vec::with_capacity(128);
    seed_offsets.push(0);
    for (idx, seed) in seed_centroids.iter().enumerate() {
        if frontier_indices.is_none_or(|f| f.binary_search(&idx).is_ok()) {
            extract_open_syncmers_residues(&seed.residues, &mut tmp_buckets);
            seed_data.extend_from_slice(&tmp_buckets);
        }
        seed_offsets.push(seed_data.len());
    }

    let default_indices: Vec<usize>;
    let active_indices: &[usize] = if let Some(f) = frontier_indices {
        f
    } else {
        default_indices = (0..seed_centroids.len()).collect();
        &default_indices
    };
    let mut cohort_offsets: Vec<usize> = Vec::with_capacity(16);
    let mut cohort_data: Vec<SyncmerBucketId> = Vec::with_capacity(2048);
    cohort_offsets.push(0);
    for cohort in active_indices.chunks(MAX_PASS2_COHORT_SIZE) {
        if cohort.len() < 2 {
            continue;
        }
        build_seed_cohort_buckets_from_csr(
            &seed_offsets,
            &seed_data,
            cohort,
            MAX_PASS2_COHORT_BUCKETS,
            &mut tmp_buckets,
        );
        cohort_data.extend_from_slice(&tmp_buckets);
        cohort_offsets.push(cohort_data.len());
    }
    let num_cohorts = cohort_offsets.len() - 1;
    let has_family_cohort = active_indices.len() > MAX_PASS2_COHORT_SIZE;
    if has_family_cohort {
        build_seed_cohort_buckets_from_csr(
            &seed_offsets,
            &seed_data,
            active_indices,
            MAX_PASS2_COHORT_BUCKETS * 2,
            &mut tmp_buckets,
        );
        cohort_data.extend_from_slice(&tmp_buckets);
        cohort_offsets.push(cohort_data.len());
    }
    Pass2BucketCsrs {
        seed_offsets,
        seed_data,
        cohort_offsets,
        cohort_data,
        num_cohorts,
        has_family_cohort,
    }
}

fn build_seed_cohort_buckets_from_csr(
    seed_bucket_offsets: &[usize],
    seed_bucket_data: &[SyncmerBucketId],
    cohort: &[usize],
    max_buckets: usize,
    out_buckets: &mut Vec<SyncmerBucketId>,
) {
    out_buckets.clear();
    for &idx in cohort {
        let s = seed_bucket_offsets[idx];
        let e = seed_bucket_offsets[idx + 1];
        out_buckets.extend_from_slice(&seed_bucket_data[s..e]);
    }
    out_buckets.sort_unstable();
    out_buckets.dedup();
    if out_buckets.len() > max_buckets {
        let keep = select_strided_indices(out_buckets.len(), max_buckets);
        let mut trimmed = Vec::with_capacity(keep.len());
        for k in keep {
            trimmed.push(out_buckets[k]);
        }
        *out_buckets = trimmed;
    }
}

fn coalesce_and_cap_stage0_votes(
    mut raw_cands: Vec<PackedClusterVote>,
) -> Vec<Stage0ClusterCandidate> {
    if raw_cands.is_empty() {
        return Vec::new();
    }
    raw_cands.sort_unstable();
    let mut coalesced: Vec<Stage0ClusterCandidate> =
        Vec::with_capacity(raw_cands.len().min(MAX_PASS2_STAGE1_CANDIDATES));
    let first = raw_cands[0];
    let mut cur_cid = first.cluster_id();
    let mut cur_votes = first.votes();
    for &packed in &raw_cands[1..] {
        let cid = packed.cluster_id();
        let w = packed.votes();
        if cid == cur_cid {
            cur_votes = cur_votes.saturating_add(w);
        } else {
            coalesced.push(Stage0ClusterCandidate {
                cluster_id: cur_cid,
                votes: cur_votes,
            });
            cur_cid = cid;
            cur_votes = w;
        }
    }
    coalesced.push(Stage0ClusterCandidate {
        cluster_id: cur_cid,
        votes: cur_votes,
    });
    if coalesced.len() > MAX_PASS2_STAGE1_CANDIDATES {
        coalesced.select_nth_unstable_by(MAX_PASS2_STAGE1_CANDIDATES, |a, b| {
            b.votes
                .cmp(&a.votes)
                .then_with(|| a.cluster_id.cmp(&b.cluster_id))
        });
        coalesced.truncate(MAX_PASS2_STAGE1_CANDIDATES);
        coalesced.sort_unstable_by_key(|cand| cand.cluster_id);
    }
    coalesced
}

#[inline]
fn sort_homolog_hits(hits: &mut [TransitiveClusterHit]) {
    hits.sort_unstable_by(|a, b| {
        b.alignment_score
            .cmp(&a.alignment_score)
            .then_with(|| b.pct_id_aligned.cmp(&a.pct_id_aligned))
            .then_with(|| b.cov_query.cmp(&a.cov_query))
            .then_with(|| a.cluster_id.get().cmp(&b.cluster_id.get()))
            .then_with(|| a.query_start.cmp(&b.query_start))
    });
}

fn partition_domain_leaders_first(hits: &mut [TransitiveClusterHit]) {
    if hits.len() <= 2 {
        return;
    }
    let primary_span = (hits[0].query_start, hits[0].query_end);
    if hits[1..]
        .iter()
        .all(|h| spans_1based_overlap(primary_span, (h.query_start, h.query_end), 10))
    {
        return;
    }
    let mut leaders: Vec<TransitiveClusterHit> = Vec::with_capacity(8);
    let mut rest: Vec<TransitiveClusterHit> = Vec::with_capacity(hits.len());
    for hit in hits.iter().cloned() {
        let span = (hit.query_start, hit.query_end);
        let span_len = usize::from(span.1.saturating_sub(span.0)).saturating_add(1);
        if leaders.len() < 16
            && span.1 >= span.0
            && span_len >= 15
            && !leaders
                .iter()
                .any(|l| spans_1based_overlap((l.query_start, l.query_end), span, 10))
        {
            leaders.push(hit);
        } else {
            rest.push(hit);
        }
    }
    let leader_len = leaders.len();
    for (dst, src) in hits[..leader_len].iter_mut().zip(leaders) {
        *dst = src;
    }
    for (dst, src) in hits[leader_len..].iter_mut().zip(rest) {
        *dst = src;
    }
}

fn extract_uncovered_domain_segments(
    query_len: usize,
    hits: &[TransitiveClusterHit],
) -> Vec<(usize, usize)> {
    let mut covered = vec![false; query_len];
    for hit in hits {
        if hit.query_start == 0 || hit.query_end < hit.query_start {
            continue;
        }
        let s0 = usize::from(hit.query_start - 1).min(query_len);
        let e0 = usize::from(hit.query_end).min(query_len);
        for slot in &mut covered[s0..e0] {
            *slot = true;
        }
    }
    let mut segments = Vec::new();
    let mut cur_start: Option<usize> = None;
    for (idx, &is_cov) in covered.iter().enumerate() {
        if !is_cov {
            if cur_start.is_none() {
                cur_start = Some(idx);
            }
        } else if let Some(s0) = cur_start.take()
            && idx.saturating_sub(s0) >= MIN_UNCOVERED_DOMAIN_LEN
        {
            segments.push((s0, idx));
        }
    }
    if let Some(s0) = cur_start
        && query_len.saturating_sub(s0) >= MIN_UNCOVERED_DOMAIN_LEN
    {
        segments.push((s0, query_len));
    }
    segments.sort_unstable_by(|a, b| (b.1 - b.0).cmp(&(a.1 - a.0)).then_with(|| a.0.cmp(&b.0)));
    segments.truncate(MAX_UNCOVERED_DOMAIN_SPANS);
    segments
}

fn run_window_homolog_search<S: VaultStorage>(
    reader: &VaultReader<S>,
    window_query: &[Residue],
    params: &HomologSearchParams<'_>,
    centroid_len_bounds: (u16, u16),
    full_query_len: usize,
) -> Vec<TransitiveClusterHit> {
    let ctx = HomologSearchContext::new_with_bounds_and_full_len(
        reader,
        window_query,
        params,
        centroid_len_bounds,
        full_query_len,
    );
    let mut hits = ctx.run_pass1();
    sort_homolog_hits(&mut hits);
    if ctx.should_run_pass2(&hits) {
        let mut seen_clusters = RoaringBitmap::new();
        for hit in &hits {
            seen_clusters.insert(hit.cluster_id.get());
        }
        let pass1_len = hits.len();
        let mut seed_cache = std::collections::HashMap::with_capacity(MAX_PASS1_PROFILE_SEEDS * 2);
        let pass2_added = ctx.run_profile_pass(&mut hits, &mut seen_clusters, 0, &mut seed_cache);
        if ctx.should_run_pass3(&hits, pass2_added) {
            let _ = ctx.run_profile_pass(&mut hits, &mut seen_clusters, pass1_len, &mut seed_cache);
        }
    }
    hits
}

fn run_audit_window_search<S: VaultStorage>(
    reader: &VaultReader<S>,
    window_query: &[Residue],
    params: &HomologSearchParams<'_>,
    centroid_len_bounds: (u16, u16),
    full_query_len: usize,
) -> Vec<TransitiveClusterHit> {
    if !matches!(
        params.pass_mode,
        HomologSearchPassMode::TwoPassForced | HomologSearchPassMode::ThreePassIterative
    ) {
        let ctx = HomologSearchContext::new_with_bounds_and_full_len(
            reader,
            window_query,
            params,
            centroid_len_bounds,
            full_query_len,
        );
        if let Some(mut fast_hits) = ctx.try_fast_audit_pass1() {
            sort_homolog_hits(&mut fast_hits);
            return fast_hits;
        }
        let mut pass1_hits = ctx.run_pass1();
        sort_homolog_hits(&mut pass1_hits);
        if !pass1_hits.is_empty() {
            return pass1_hits;
        }
    }
    run_window_homolog_search(
        reader,
        window_query,
        params,
        centroid_len_bounds,
        full_query_len,
    )
}

fn finalize_multidomain_homolog_hits<F>(
    query: &[Residue],
    params: &HomologSearchParams<'_>,
    default_bounds: (u16, u16),
    hits: &mut Vec<TransitiveClusterHit>,
    mut sub_search: F,
) where
    F: FnMut(&[Residue], (u16, u16)) -> Vec<TransitiveClusterHit>,
{
    let full_len = query.len();
    if hits.is_empty() && full_len >= 60 && default_bounds.0 > 20 {
        *hits = sub_search(query, (20, default_bounds.1));
        sort_homolog_hits(hits);
    }
    if hits.is_empty() || full_len < 60 {
        return;
    }
    let top_s0 = usize::from(hits[0].query_start.saturating_sub(1));
    let top_e0 = usize::from(hits[0].query_end).min(full_len);
    if top_e0 > top_s0
        && top_s0 < MIN_UNCOVERED_DOMAIN_LEN
        && full_len.saturating_sub(top_e0) < MIN_UNCOVERED_DOMAIN_LEN
    {
        partition_domain_leaders_first(hits);
        return;
    }
    let uncovered = extract_uncovered_domain_segments(full_len, hits);
    let mut added_any = false;
    for (seg_s0, seg_e0) in uncovered {
        let seg_len = seg_e0 - seg_s0;
        let max_possible_cov = u8::try_from(((seg_len * 100) / full_len).min(100)).unwrap_or(100);
        if params.min_cov > max_possible_cov {
            continue;
        }
        let seg_bounds = (20, homolog_centroid_len_bounds(seg_len).1);
        let sub_hits = sub_search(&query[seg_s0..seg_e0], seg_bounds);
        let off_u16 = u16::try_from(seg_s0).unwrap_or(u16::MAX);
        for mut sh in sub_hits {
            sh.query_to_centroid.start_pos = sh.query_to_centroid.start_pos.saturating_add(off_u16);
            sh.query_start = sh.query_start.saturating_add(off_u16);
            sh.query_end = sh.query_end.saturating_add(off_u16);
            if sh.cov_query < params.min_cov {
                continue;
            }
            let sh_span = (sh.query_start, sh.query_end);
            let is_dup = hits.iter().any(|eh| {
                eh.cluster_id == sh.cluster_id
                    && spans_1based_overlap((eh.query_start, eh.query_end), sh_span, 10)
            });
            if !is_dup {
                hits.push(sh);
                added_any = true;
            }
        }
    }
    if added_any {
        sort_homolog_hits(hits);
    }
    partition_domain_leaders_first(hits);
}

impl<S: VaultStorage> VaultSearchExt<S> for VaultReader<S> {
    /// Scans all cluster centroids in the pinned `CentroidArena` using a compiled bit-parallel
    /// `PrositePattern` (`rayon` data-parallel, zero I/O), expanding matching centroids to their cluster members.
    fn scan_centroids_prosite(
        &self,
        pattern: &PrositePattern,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        super::motif_and_facet_search::scan_centroids_prosite(self, pattern, candidate_seqs)
    }

    /// Scans all cluster centroids in the pinned `CentroidArena` using a compiled bit-parallel
    /// `PrositePattern`, returning only matching centroid `SeqId`s (`first_seq_id`).
    fn scan_centroid_seq_ids_prosite(
        &self,
        pattern: &PrositePattern,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        super::motif_and_facet_search::scan_centroid_seq_ids_prosite(self, pattern, candidate_seqs)
    }

    /// Deep member-level PROSITE/ELM motif scanner:
    /// Lazily fetches the Section 5 cluster delta block only when non-centroid members are present.
    fn scan_cluster_members_prosite(
        &self,
        cluster_id: ClusterId,
        pattern: &PrositePattern,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<Vec<PrositeMemberHit>> {
        super::motif_and_facet_search::scan_cluster_members_prosite(
            self,
            cluster_id,
            pattern,
            candidate_seqs,
        )
    }

    /// Aligns `query` in parallel across all (or filtered) centroids in the pinned `CentroidArena`
    /// using the two-stage `QueryKmerScorer` + 64-bit SWAR thresholded affine-gap DP pipeline.
    fn search_homologous_clusters(
        &self,
        query: &[Residue],
        min_pct_id: u8,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> Vec<TransitiveClusterHit> {
        self.search_homologous_clusters_with_params(
            query,
            &HomologSearchParams {
                min_pct_id,
                min_cov: 0,
                max_e_value: None,
                comp_bias: CompositionBiasMode::Disabled,
                scoring_mode: ScoringMode::StandardBlosum62,
                pass_mode: HomologSearchPassMode::SinglePassFast,
                candidate_seqs,
                external_seed_centroids: &[],
            },
        )
    }

    /// Statistical & entropy-weighted homology search across all (or filtered) centroids.
    fn search_homologous_clusters_with_params(
        &self,
        query: &[Residue],
        params: &HomologSearchParams<'_>,
    ) -> Vec<TransitiveClusterHit> {
        let default_bounds = homolog_centroid_len_bounds(query.len());
        let mut hits = run_window_homolog_search(self, query, params, default_bounds, query.len());
        let sub_params = HomologSearchParams {
            external_seed_centroids: &[],
            ..*params
        };
        finalize_multidomain_homolog_hits(
            query,
            params,
            default_bounds,
            &mut hits,
            |sub_q, bounds| {
                run_window_homolog_search(self, sub_q, &sub_params, bounds, query.len())
            },
        );
        hits
    }

    fn search_audit_homologous_clusters(
        &self,
        query: &[Residue],
        explicit_cid: Option<ClusterId>,
        pass_mode: HomologSearchPassMode,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> Vec<TransitiveClusterHit> {
        let params = HomologSearchParams {
            min_pct_id: 20,
            min_cov: 0,
            max_e_value: None,
            comp_bias: CompositionBiasMode::LocalSlidingWindow20,
            scoring_mode: ScoringMode::StandardBlosum62,
            pass_mode,
            candidate_seqs,
            external_seed_centroids: &[],
        };
        if let Some(cid) = explicit_cid {
            let ctx = HomologSearchContext::new(self, query, &params);
            if let Some(meta) = self.index_view().cluster_meta(cid)
                && let Some(hit) = ctx.build_explicit_cluster_hit(cid.get() as usize, &meta)
            {
                return vec![hit];
            }
        }
        let default_bounds = homolog_centroid_len_bounds(query.len());
        let mut hits = run_audit_window_search(self, query, &params, default_bounds, query.len());
        finalize_multidomain_homolog_hits(
            query,
            &params,
            default_bounds,
            &mut hits,
            |sub_q, bounds| run_audit_window_search(self, sub_q, &params, bounds, query.len()),
        );
        hits
    }

    /// Extracts up to `max_seeds` strided seed centroids from `hits` aligned to `query`
    /// for cross-vault profile-to-sequence search (`Mirdita et al., 2022`).
    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit centroid_data_offset maps into 64-bit slice"
    )]
    fn extract_seed_centroids(
        &self,
        query: &[Residue],
        hits: &[TransitiveClusterHit],
        max_seeds: usize,
    ) -> Vec<SeedCentroidEntry> {
        if hits.is_empty() || query.len() < 5 || max_seeds == 0 {
            return Vec::new();
        }
        let view = self.index_view();
        let arena = view.centroid_arena();
        let pool_len = hits.len().min(MAX_PASS1_PROFILE_POOL);
        let seed_indices = select_strided_indices(pool_len, max_seeds.min(MAX_PASS1_PROFILE_SEEDS));
        let mut seed_centroids = Vec::with_capacity(seed_indices.len());
        for idx in seed_indices {
            let hit = &hits[idx];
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
            seed_centroids.push(SeedCentroidEntry {
                residues: centroid_aa,
                query_to_centroid: hit.query_to_centroid.clone(),
                pct_id_aligned: hit.pct_id_aligned,
                member_count: hit.member_count,
            });
        }
        seed_centroids
    }

    /// Live Facet Filter (`< 1 ms`), including negative taxonomy exclusion (`exclude_tax_ids`).
    fn filter_cluster_members(
        &self,
        cluster_id: ClusterId,
        filter: &ClusterFacetFilter<'_>,
    ) -> anyhow::Result<RoaringBitmap> {
        super::motif_and_facet_search::filter_cluster_members(self, cluster_id, filter)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        PackedClusterVote, SYNCMER_SHORTLIST_GATE, Stage0ClusterCandidate, SyncmerBatchQuerySpec,
        SyncmerBucketId, coalesce_and_cap_stage0_votes, push_or_merge_pass2_syncmer_spec,
        select_frontier_seed_indices, select_strided_indices,
    };

    #[test]
    fn test_push_or_merge_pass2_syncmer_spec_deduplicates_identical_buckets_and_bounds() {
        let b0 = [
            SyncmerBucketId::new(10).expect("valid"),
            SyncmerBucketId::new(25).expect("valid"),
        ];
        let b0_dup = [
            SyncmerBucketId::new(10).expect("valid"),
            SyncmerBucketId::new(25).expect("valid"),
        ];
        let b1 = [SyncmerBucketId::new(99).expect("valid")];

        let mut specs = Vec::new();
        let mut weights = Vec::new();

        // Empty buckets are ignored
        push_or_merge_pass2_syncmer_spec(
            &mut specs,
            &mut weights,
            SyncmerBatchQuerySpec {
                buckets: &[],
                query_len: 100,
                centroid_len_bounds: None,
                excluded_clusters: None,
                shortlist_gate: SYNCMER_SHORTLIST_GATE,
            },
            3,
        );
        assert!(specs.is_empty());

        push_or_merge_pass2_syncmer_spec(
            &mut specs,
            &mut weights,
            SyncmerBatchQuerySpec {
                buckets: &b0,
                query_len: 100,
                centroid_len_bounds: None,
                excluded_clusters: None,
                shortlist_gate: SYNCMER_SHORTLIST_GATE,
            },
            3,
        );
        // Identical buckets and query_len bounds -> merges weight (3 + 2 = 5)
        push_or_merge_pass2_syncmer_spec(
            &mut specs,
            &mut weights,
            SyncmerBatchQuerySpec {
                buckets: &b0_dup,
                query_len: 100,
                centroid_len_bounds: None,
                excluded_clusters: None,
                shortlist_gate: SYNCMER_SHORTLIST_GATE,
            },
            2,
        );
        assert_eq!(specs.len(), 1);
        assert_eq!(weights, vec![5]);

        // Different query_len bounds -> kept separate
        push_or_merge_pass2_syncmer_spec(
            &mut specs,
            &mut weights,
            SyncmerBatchQuerySpec {
                buckets: &b0_dup,
                query_len: 300,
                centroid_len_bounds: None,
                excluded_clusters: None,
                shortlist_gate: SYNCMER_SHORTLIST_GATE,
            },
            2,
        );
        // Different buckets -> kept separate
        push_or_merge_pass2_syncmer_spec(
            &mut specs,
            &mut weights,
            SyncmerBatchQuerySpec {
                buckets: &b1,
                query_len: 100,
                centroid_len_bounds: None,
                excluded_clusters: None,
                shortlist_gate: SYNCMER_SHORTLIST_GATE,
            },
            1,
        );
        assert_eq!(specs.len(), 3);
        assert_eq!(weights, vec![5, 2, 1]);
    }

    #[test]
    fn test_select_strided_indices_bounds_and_monotonicity() {
        assert!(select_strided_indices(0, 8).is_empty());
        assert!(select_strided_indices(10, 0).is_empty());
        assert_eq!(select_strided_indices(10, 1), vec![0]);
        assert_eq!(select_strided_indices(4, 8), vec![0, 1, 2, 3]);
        let strided = select_strided_indices(64, 16);
        assert_eq!(strided.len(), 16);
        assert_eq!(strided[0], 0);
        assert_eq!(strided[15], 63);
        for w in strided.windows(2) {
            assert!(w[0] < w[1]);
        }
    }

    #[test]
    fn test_select_frontier_seed_indices_prioritizes_new_pass2_frontier() {
        let pass2_seeds = select_frontier_seed_indices(100, 0);
        assert_eq!(pass2_seeds.len(), 64);
        assert_eq!(pass2_seeds[0], 0);

        let pass3_seeds = select_frontier_seed_indices(120, 40);
        assert_eq!(pass3_seeds.len(), 64);
        // First 48 indices must come from the newly added Pass 2 frontier `[40..120)`
        assert!(
            pass3_seeds[..48]
                .iter()
                .all(|&idx| (40..120).contains(&idx))
        );
        // Remaining 16 indices come from Pass 1 core `[0..40)`
        assert!(pass3_seeds[48..].iter().all(|&idx| idx < 40));
    }

    #[test]
    fn test_coalesce_and_cap_stage0_votes_merges_runs_deterministically() {
        let raw = vec![
            PackedClusterVote::pack(42, 1),
            PackedClusterVote::pack(7, 1),
            PackedClusterVote::pack(42, 2),
            PackedClusterVote::pack(19, 1),
            PackedClusterVote::pack(7, 1),
            PackedClusterVote::pack(100, 1),
        ];
        assert_eq!(raw[0].cluster_id(), 42);
        assert_eq!(raw[0].votes(), 1);
        let coalesced = coalesce_and_cap_stage0_votes(raw);
        assert_eq!(
            coalesced,
            vec![
                Stage0ClusterCandidate {
                    cluster_id: 7,
                    votes: 2,
                },
                Stage0ClusterCandidate {
                    cluster_id: 19,
                    votes: 1,
                },
                Stage0ClusterCandidate {
                    cluster_id: 42,
                    votes: 3,
                },
                Stage0ClusterCandidate {
                    cluster_id: 100,
                    votes: 1,
                },
            ]
        );
    }

    #[test]
    fn test_tandem_repeat_homolog_search_emits_disjoint_repeat_spans() -> anyhow::Result<()> {
        use super::{HomologSearchParams, VaultSearchExt};
        use pvault_core::delta::decode_sequence;
        use pvault_core::types::{ClusterId, Residue, TopologyMode};
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::reader::VaultReader;
        use pvault_storage::writer::VaultWriter;
        use pvault_test_utils::parse_stockholm_stream;
        use std::io::Cursor;

        let repeat_unit = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRS";
        assert_eq!(repeat_unit.len(), 56);
        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID WD40_Repeat\n#=GF AC PF00400.1\nREP1_HUMAN/1-56 {repeat_unit}\nREP2_MOUSE/1-56 {repeat_unit}\n//\n"
        );
        let tmp = tempfile::tempdir()?;
        let vault_path = tmp.path().join("tandem_repeat.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        writer.finish(&vault_path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let linker = "GGGGSGGGGSGG";
        let query_ascii = format!("{repeat_unit}{linker}{repeat_unit}{linker}{repeat_unit}");
        let query: Vec<Residue> = query_ascii
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("valid"))
            .collect();
        let expected_rep: Vec<Residue> = repeat_unit
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("valid"))
            .collect();

        let hits = reader.search_homologous_clusters_with_params(
            &query,
            &HomologSearchParams {
                min_pct_id: 30,
                ..Default::default()
            },
        );
        assert_eq!(
            hits.len(),
            3,
            "3-repeat query must emit 3 disjoint hits against the repeat cluster: {hits:?}"
        );
        for hit in &hits {
            assert_eq!(hit.cluster_id, ClusterId::new(0).expect("cid"));
            assert_eq!(
                decode_sequence(&query, &hit.query_to_centroid)?,
                expected_rep,
                "Rebased query_to_centroid must decode exact repeat centroid from full query"
            );
        }
        let mut spans: Vec<(u16, u16)> =
            hits.iter().map(|h| (h.query_start, h.query_end)).collect();
        spans.sort_unstable();
        assert_eq!(spans, vec![(1, 56), (69, 124), (137, 192)]);
        Ok(())
    }

    #[test]
    fn test_two_domain_fusion_homolog_search_recalls_short_secondary_domain() -> anyhow::Result<()>
    {
        use super::{HomologSearchParams, VaultSearchExt, spans_1based_overlap};
        use pvault_core::delta::decode_sequence;
        use pvault_core::types::{ClusterId, Residue, TopologyMode};
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::reader::VaultReader;
        use pvault_storage::writer::VaultWriter;
        use pvault_test_utils::parse_stockholm_stream;
        use std::io::Cursor;

        // 200-aa Domain A + 60-aa Domain B (60 < 272 / 3 = 90 default min_centroid_len)
        let dom_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVG";
        let dom_b = "HPHWFRKCLVNDYTWQSMPCVGHKLMNPQRTWYCFGHIKLMNPQRSTVWYHPHWFRKCLV";
        assert_eq!(dom_a.len(), 200);
        assert_eq!(dom_b.len(), 60);
        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID DomA_Fam\n#=GF AC PF10001.1\nDOMA_HUMAN/1-200 {dom_a}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID DomB_Fam\n#=GF AC PF10002.1\nDOMB_HUMAN/1-60 {dom_b}\n//\n"
        );
        let tmp = tempfile::tempdir()?;
        let vault_path = tmp.path().join("two_domain_fusion.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        writer.finish(&vault_path)?;

        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
        let linker = "GGGGSGGGGSGG";
        let query_ascii = format!("{dom_a}{linker}{dom_b}");
        let query: Vec<Residue> = query_ascii
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("valid"))
            .collect();

        let hits = reader.search_homologous_clusters_with_params(
            &query,
            &HomologSearchParams {
                min_pct_id: 30,
                ..Default::default()
            },
        );
        assert_eq!(
            hits.len(),
            2,
            "Both DomA and short DomB must be recalled: {hits:?}"
        );
        assert_eq!(hits[0].cluster_id, ClusterId::new(0).expect("cid0"));
        assert_eq!((hits[0].query_start, hits[0].query_end), (1, 200));
        assert_eq!(hits[1].cluster_id, ClusterId::new(1).expect("cid1"));
        assert_eq!((hits[1].query_start, hits[1].query_end), (213, 272));
        assert!(
            !spans_1based_overlap(
                (hits[0].query_start, hits[0].query_end),
                (hits[1].query_start, hits[1].query_end),
                10,
            ),
            "DomA and DomB spans must be disjoint"
        );
        assert!(
            hits[1].cov_query <= 25,
            "DomB cov_query ({}) must be normalized against full 272-aa query",
            hits[1].cov_query
        );
        let expected_dom_b: Vec<Residue> = dom_b
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("valid"))
            .collect();
        assert_eq!(
            decode_sequence(&query, &hits[1].query_to_centroid)?,
            expected_dom_b
        );

        let audit_hits = reader.search_audit_homologous_clusters(
            &query,
            None,
            pvault_core::search::HomologSearchPassMode::SinglePassFast,
            None,
        );
        assert_eq!(
            audit_hits.len(),
            2,
            "Audit search must also recall both domains"
        );
        Ok(())
    }
}
