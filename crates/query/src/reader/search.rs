//! Homology Search, Prosite Scan, & Metadata Facet Filtering (`pvault_query::reader::search`).

pub use crate::reader::lookup::{
    ColumnConstraint, DomainBrick, LookupQuery, ProteinDomainArchitecture, SequenceLookupRecord,
    evaluate_column_constraint, project_delta_columns,
};

use pvault_codec::delta_codec::{DeltaDecodeContext, decode_record_to_sequence_with_lut_into};
use pvault_core::packed::{packed_5bit_byte_len, unpack_entropy_2bit, unpack_residues_5bit_into};
use pvault_core::search::{
    AlignerScratch, CentroidAlignment, CompositionBiasMode, EValueThreshold, HomologSearchPassMode,
    MotifSpan, PrefilterScore, PrositePattern, PssmSyncmerExpansionConfig, QueryKmerScorer,
    QueryPssmProfile, ScoringMode, align_pssm_to_scratch_target_with_options,
    align_query_to_centroid_with_options, align_query_to_scratch_target_with_options,
    compute_karlin_altschul_stats, expand_pssm_open_syncmers, homolog_centroid_len_bounds,
    with_tls_aligner_scratch,
};
use pvault_core::types::{
    BiophysicsColumnId, ClusterId, ClusterMemberRole, EntropyBin, LengthBucket, MemberPos,
    PercentageRange, RawClusterMeta, Residue, SeqId, SequenceDelta, TaxId,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::metadata::MonotonicRunBitmap;
use pvault_storage::reader::VaultReader;
use pvault_storage::syncmer_index::{
    SYNCMER_SHORTLIST_GATE, query_prosite_candidate_clusters, query_syncmer_shortlist,
    query_syncmer_shortlist_from_buckets,
};
use rayon::prelude::*;
use roaring::RoaringBitmap;

const SHORTLIST_CAP_SINGLE_PASS: usize = 256;
const SHORTLIST_CAP_TWO_PASS: usize = 2_048;
const SHORTLIST_CAP_SPARSE_QUERY: usize = 8_192;
const SPARSE_PASS1_HIT_THRESHOLD: usize = 256;
const MAX_PASS1_PROFILE_POOL: usize = 512;
const MAX_PASS1_PROFILE_SEEDS: usize = 64;
const MAX_PASS2_SYNCMER_SEEDS: usize = 32;
const MAX_PASS2_KMER_SCORERS: usize = 12;
const PASS2_TWILIGHT_MIN_PCT_ID: u8 = 10;
const PASS2_TWILIGHT_MIN_COV: u8 = 50;
const PASS2_TWILIGHT_MAX_E_VALUE: f64 = 1.0e-2;
const PASS2_TWILIGHT_MAX_E_VALUE_HIGH_COV: f64 = 1.0;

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
    pub cigar: String,
}

/// Pre-aligned homologous centroid seed (`(residues, query_to_centroid_delta, pct_id_aligned)`)
/// extracted from Section 3 `CentroidArena` for cross-vault Pass 2 profile transfer (`INV-CF-CROSS-VAULT-PROFILE-1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeedCentroidEntry {
    pub residues: Vec<Residue>,
    pub query_to_centroid: SequenceDelta,
    pub pct_id_aligned: u8,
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

/// PROSITE motif scanning scope (`1 byte`, non-zero niche: `size_of::<Option<PrositeScanMode>>() == 1`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum PrositeScanMode {
    /// Fast zero-I/O scan over 5-bit packed cluster centroids in Section 3 (`CentroidArena`).
    #[default]
    CentroidFast = 1,
    /// Deep member-level scan across decoded sequences in a cluster.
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
    pub seq_len_range: Option<core::ops::RangeInclusive<MemberPos>>,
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
    params: &'a HomologSearchParams<'a>,
    min_centroid_len: u16,
    max_centroid_len: u16,
    query_len_u16: u16,
    db_total_residues: u64,
}

impl<'a, S: VaultStorage> HomologSearchContext<'a, S> {
    fn new(
        reader: &'a VaultReader<S>,
        query: &'a [Residue],
        params: &'a HomologSearchParams<'a>,
    ) -> Self {
        let view = reader.index_view();
        let (min_centroid_len, max_centroid_len) = homolog_centroid_len_bounds(query.len());
        let query_len_u16 = u16::try_from(query.len()).unwrap_or(u16::MAX);
        // Scale Karlin-Altschul search space by representative centroid count (`num_clusters * 250`),
        // matching MMseqs2 profile-to-centroid E-value calibration (`Mirdita et al., 2022`).
        let db_total_residues = (view.num_clusters() as u64).max(1).saturating_mul(250);
        Self {
            reader,
            query,
            params,
            min_centroid_len,
            max_centroid_len,
            query_len_u16,
            db_total_residues,
        }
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
        ka: pvault_core::search::KarlinAltschulStats,
    ) -> Option<TransitiveClusterHit> {
        let len = meta.centroid_len as usize;
        let (query_start, query_end, centroid_start, centroid_end) = aln.alignment_span_1based();
        let cigar = aln.to_cigar_string();
        let pct_id_to_query = if self.query.len() > len.saturating_mul(2) {
            u8::try_from(
                ((usize::from(aln.pct_id_aligned) * usize::from(aln.cov_query)) / 100).min(100),
            )
            .unwrap_or(aln.pct_id)
        } else {
            aln.pct_id
        };
        Some(TransitiveClusterHit {
            cluster_id: ClusterId::new(c_idx as u32)?,
            centroid_seq_id: SeqId::new(meta.first_seq_id)?,
            alignment_score: aln.score,
            bit_score: ka.bit_score,
            e_value: ka.e_value,
            pct_id_to_query,
            pct_id_aligned: aln.pct_id_aligned,
            core_pct_id: aln.core_pct_id,
            cov_query: aln.cov_query,
            cov_target: aln.cov_target,
            query_start,
            query_end,
            centroid_start,
            centroid_end,
            centroid_len: meta.centroid_len,
            member_count: meta.member_count,
            cigar,
        })
    }

    #[inline]
    fn finalize_hit(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
        aln: &CentroidAlignment,
    ) -> Option<TransitiveClusterHit> {
        if self.params.min_pct_id > 0 && aln.score <= 0 {
            return None;
        }
        if aln.cov_query < self.params.min_cov && aln.cov_target < self.params.min_cov {
            return None;
        }
        let ka = compute_karlin_altschul_stats(
            aln.score,
            self.query_len_u16,
            meta.centroid_len,
            self.db_total_residues,
        );
        if let Some(max_ev) = self.params.max_e_value
            && ka.e_value > max_ev.get()
        {
            return None;
        }
        self.build_transitive_hit(c_idx, meta, aln, ka)
    }

    #[inline]
    fn finalize_pass2_hit(
        &self,
        c_idx: usize,
        meta: &RawClusterMeta,
        aln: &CentroidAlignment,
    ) -> Option<TransitiveClusterHit> {
        let effective_pct = if aln.cov_query >= PASS2_TWILIGHT_MIN_COV {
            aln.pct_id.max(aln.pct_id_aligned).max(aln.core_pct_id)
        } else {
            aln.pct_id
        };
        if effective_pct >= self.params.min_pct_id {
            return self.finalize_hit(c_idx, meta, aln);
        }
        if effective_pct < PASS2_TWILIGHT_MIN_PCT_ID || aln.score <= 0 {
            return None;
        }
        let req_cov = self.params.min_cov.max(PASS2_TWILIGHT_MIN_COV);
        if aln.cov_query < req_cov && aln.cov_target < req_cov {
            return None;
        }
        let ka = compute_karlin_altschul_stats(
            aln.score,
            self.query_len_u16,
            meta.centroid_len,
            self.db_total_residues,
        );
        let twilight_ev_cap = if aln.cov_query >= 60 && aln.pct_id_aligned >= 20 {
            PASS2_TWILIGHT_MAX_E_VALUE_HIGH_COV
        } else {
            PASS2_TWILIGHT_MAX_E_VALUE
        };
        let max_ev = self
            .params
            .max_e_value
            .map_or(twilight_ev_cap, |ev| ev.get().min(twilight_ev_cap));
        if ka.e_value > max_ev {
            return None;
        }
        self.build_transitive_hit(c_idx, meta, aln, ka)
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
        let aln = align_query_to_scratch_target_with_options(
            self.query,
            self.params.min_pct_id,
            self.params.comp_bias,
            self.params.scoring_mode,
            ent_bins.as_deref(),
            scratch,
        )?;
        self.finalize_hit(c_idx, meta, &aln)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit centroid_data_offset maps into 64-bit slice"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "two-stage SyncmerIndex + QueryKmerScorer + SWAR DP pass-1 homolog search across Range A and Range B"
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
                .filter_map(|c_idx| {
                    let cid = ClusterId::new(c_idx as u32)?;
                    let meta = view.cluster_meta(cid)?;
                    if let Some(filter_bm) = candidate_seqs
                        && filter_bm.range_cardinality(meta.seq_id_range()) == 0
                    {
                        return None;
                    }
                    with_tls_aligner_scratch(|scratch| {
                        self.align_pass1_candidate(c_idx, &meta, scratch)
                    })
                })
                .collect();
        }

        let scorer = QueryKmerScorer::new(self.query);
        let stage0_shortlist = view.syncmer_index().and_then(|syncmer_view| {
            query_syncmer_shortlist(syncmer_view, self.query, &view, candidate_seqs)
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
            let _seq_guard = self.reader.scoped_sequential_centroids();
            let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
            let chunk_len = total_clusters.div_ceil(target_chunks).clamp(256, 32_768);
            let num_chunks = total_clusters.div_ceil(chunk_len);
            let scorer_ref = &scorer;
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
                            let outcome = scorer_ref.evaluate_packed_centroid(
                                slice,
                                len,
                                self.params.min_pct_id,
                            );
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
        };

        let candidates = merged_sel.into_id_sorted_usize_vec();

        candidates
            .into_par_iter()
            .filter_map(|c_idx| {
                let cid = ClusterId::new(c_idx as u32)?;
                let meta = view.cluster_meta(cid)?;
                with_tls_aligner_scratch(|scratch| {
                    self.align_pass1_candidate(c_idx, &meta, scratch)
                })
            })
            .collect()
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
    ) -> Vec<SeedCentroidEntry> {
        let view = self.reader.index_view();
        let arena = view.centroid_arena();
        let pool_len = hits.len().min(MAX_PASS1_PROFILE_POOL);
        let seed_indices = select_strided_indices(pool_len, MAX_PASS1_PROFILE_SEEDS);
        let ext_len = self
            .params
            .external_seed_centroids
            .len()
            .min(MAX_PASS1_PROFILE_SEEDS);
        with_tls_aligner_scratch(|profile_scratch| {
            let mut local_seeds = Vec::with_capacity(seed_indices.len());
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
                if let Some(aln) = align_query_to_centroid_with_options(
                    self.query,
                    &centroid_aa,
                    0,
                    self.params.comp_bias,
                    self.params.scoring_mode,
                    None,
                    profile_scratch,
                ) {
                    local_seeds.push(SeedCentroidEntry {
                        residues: centroid_aa,
                        query_to_centroid: aln.query_to_centroid,
                        pct_id_aligned: hit.pct_id_aligned,
                    });
                }
            }
            let ext_slice = &self.params.external_seed_centroids[..ext_len];
            let mut seed_centroids = Vec::with_capacity(ext_slice.len() + local_seeds.len());
            let mut local_iter = local_seeds.into_iter();
            let mut ext_iter = ext_slice.iter();
            loop {
                let mut progressed = false;
                if let Some(loc) = local_iter.next() {
                    seed_centroids.push(loc);
                    progressed = true;
                }
                if let Some(ext) = ext_iter.next() {
                    seed_centroids.push(ext.clone());
                    progressed = true;
                }
                if !progressed {
                    break;
                }
            }
            seed_centroids
        })
    }

    fn build_pass2_kmer_scorers(
        &self,
        seed_centroids: &[SeedCentroidEntry],
    ) -> Vec<QueryKmerScorer> {
        let kmer_indices = select_strided_indices(seed_centroids.len(), MAX_PASS2_KMER_SCORERS);
        let mut scorers = Vec::with_capacity(1 + kmer_indices.len());
        scorers.push(QueryKmerScorer::new(self.query));
        for idx in kmer_indices {
            scorers.push(QueryKmerScorer::new(&seed_centroids[idx].residues));
        }
        scorers
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit centroid_data_offset maps into 64-bit slice"
    )]
    fn score_pass2_candidate_packed(
        &self,
        arena: &[u8],
        scorers: &[QueryKmerScorer],
        c_idx: u32,
        meta: &RawClusterMeta,
        policy: TwilightAcceptancePolicy,
    ) -> Option<u64> {
        let len = meta.centroid_len;
        if len < self.min_centroid_len || len > self.max_centroid_len {
            return None;
        }
        let off = meta.centroid_data_offset as usize;
        let aa_bytes = packed_5bit_byte_len(len as usize);
        let slice = arena.get(off..off + aa_bytes)?;
        let pssm_min_pct_id = self.pass2_min_pct_id();
        let mut best_score = PrefilterScore::default();
        let mut accepted = false;
        for scorer in scorers {
            let outcome = scorer.evaluate_packed_centroid(slice, len, pssm_min_pct_id);
            if outcome.is_candidate() {
                accepted = true;
                let s = outcome.score();
                if s > best_score {
                    best_score = s;
                }
            }
        }
        if !accepted && matches!(policy, TwilightAcceptancePolicy::PssmShortlistFloor) {
            accepted = true;
            best_score = PrefilterScore {
                best_diagonal_hits: 0,
                exact_3mer_hits: 1,
            };
        }
        accepted.then(|| best_score.pack_desc_u64(c_idx))
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_idx fits in u32 ClusterId"
    )]
    fn collect_pass2_syncmer_candidates(
        &self,
        syncmer_view: pvault_storage::syncmer_index::SyncmerIndexView<'_>,
        view: &pvault_storage::format::PinnedIndexView<'_>,
        seen_clusters: &RoaringBitmap,
        seed_centroids: &[SeedCentroidEntry],
        pssm: &QueryPssmProfile,
    ) -> Vec<u32> {
        let candidate_seqs = self.params.candidate_seqs;
        let syncmer_indices = select_strided_indices(seed_centroids.len(), MAX_PASS2_SYNCMER_SEEDS);
        let mut cand_bitmap = RoaringBitmap::new();
        for idx in syncmer_indices {
            if let Some(cands) = query_syncmer_shortlist(
                syncmer_view,
                &seed_centroids[idx].residues,
                view,
                candidate_seqs,
            ) {
                for c_idx in cands {
                    let cid_u32 = c_idx as u32;
                    if !seen_clusters.contains(cid_u32) {
                        cand_bitmap.insert(cid_u32);
                    }
                }
            }
        }
        let mut expanded_buckets = Vec::new();
        expand_pssm_open_syncmers(
            self.query,
            pssm,
            PssmSyncmerExpansionConfig {
                min_alt_log_odds: 4,
                max_mutations_per_window: 1,
                max_total_buckets: 256,
            },
            &mut expanded_buckets,
        );
        if let Some(pssm_cands) = query_syncmer_shortlist_from_buckets(
            syncmer_view,
            &expanded_buckets,
            self.query.len(),
            view,
            candidate_seqs,
            Some(seen_clusters),
            SYNCMER_SHORTLIST_GATE,
        ) {
            for c_idx in pssm_cands {
                cand_bitmap.insert(c_idx as u32);
            }
        }
        cand_bitmap.iter().collect()
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_idx fits in u32 ClusterId"
    )]
    fn build_pass2_shortlist(
        &self,
        seen_clusters: &RoaringBitmap,
        seed_centroids: &[SeedCentroidEntry],
        pssm: &QueryPssmProfile,
    ) -> Vec<usize> {
        let view = self.reader.index_view();
        let total_clusters = view.num_clusters();
        let candidate_seqs = self.params.candidate_seqs;
        let shortlist_cap = if seed_centroids.len() < SPARSE_PASS1_HIT_THRESHOLD {
            self.shortlist_cap().max(SHORTLIST_CAP_SPARSE_QUERY)
        } else {
            self.shortlist_cap()
        };

        if total_clusters <= shortlist_cap {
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
            return pass2_shortlist;
        }

        let arena = view.centroid_arena();
        let scorers = self.build_pass2_kmer_scorers(seed_centroids);

        if let Some(syncmer_view) = view.syncmer_index() {
            let cand_ids = self.collect_pass2_syncmer_candidates(
                syncmer_view,
                &view,
                seen_clusters,
                seed_centroids,
                pssm,
            );
            let policy = if seed_centroids.len() < 16 {
                TwilightAcceptancePolicy::PssmShortlistFloor
            } else {
                TwilightAcceptancePolicy::StrictKmerPrefilter
            };
            let merged_sel = cand_ids
                .into_par_iter()
                .fold(
                    || pvault_core::sort::TopKU64Selector::with_capacity(shortlist_cap),
                    |mut sel, raw_cid| {
                        if let Some(cid) = ClusterId::new(raw_cid)
                            && let Some(meta) = view.cluster_meta(cid)
                            && let Some(key) = self.score_pass2_candidate_packed(
                                arena, &scorers, raw_cid, &meta, policy,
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
                            &scorers,
                            raw_cid,
                            &meta,
                            TwilightAcceptancePolicy::StrictKmerPrefilter,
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

    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_idx fits in u32 ClusterId"
    )]
    fn run_profile_pass(
        &self,
        hits: &mut Vec<TransitiveClusterHit>,
        seen_clusters: &mut RoaringBitmap,
    ) -> usize {
        let seed_centroids = self.collect_pass2_seed_centroids(hits);
        if seed_centroids.is_empty() {
            return 0;
        }
        let seed_refs: Vec<(&[Residue], &SequenceDelta, u8)> = seed_centroids
            .iter()
            .map(|entry| {
                (
                    entry.residues.as_slice(),
                    &entry.query_to_centroid,
                    entry.pct_id_aligned,
                )
            })
            .collect();
        let pssm = QueryPssmProfile::from_pass1_centroids(self.query, &seed_refs);
        let pass2_shortlist = self.build_pass2_shortlist(seen_clusters, &seed_centroids, &pssm);
        if pass2_shortlist.is_empty() {
            return 0;
        }
        for &c_idx in &pass2_shortlist {
            seen_clusters.insert(c_idx as u32);
        }

        let pssm_min_pct_id = self.pass2_min_pct_id();
        let view = self.reader.index_view();

        let pass2_hits: Vec<TransitiveClusterHit> = pass2_shortlist
            .into_par_iter()
            .filter_map(|c_idx| {
                let cid = ClusterId::new(c_idx as u32)?;
                let meta = view.cluster_meta(cid)?;
                if meta.centroid_len < self.min_centroid_len
                    || meta.centroid_len > self.max_centroid_len
                {
                    return None;
                }
                with_tls_aligner_scratch(|scratch| {
                    if !self.unpack_target_residues(&meta, scratch) {
                        return None;
                    }
                    let ent_bins = self.unpack_centroid_entropy(c_idx, meta.centroid_len as usize);
                    let aln = align_pssm_to_scratch_target_with_options(
                        self.query,
                        &pssm,
                        pssm_min_pct_id,
                        self.params.comp_bias,
                        self.params.scoring_mode,
                        ent_bins.as_deref(),
                        scratch,
                    )?;
                    self.finalize_pass2_hit(c_idx, &meta, &aln)
                })
            })
            .collect();

        let added = pass2_hits.len();
        if added > 0 {
            hits.extend(pass2_hits);
            sort_homolog_hits(hits);
        }
        added
    }
}

#[inline]
fn sort_homolog_hits(hits: &mut [TransitiveClusterHit]) {
    pvault_core::sort::sort_by_u64_key_in_place(hits, |h| {
        let score_desc = !(h.alignment_score.cast_unsigned() ^ 0x8000_0000);
        (u64::from(score_desc) << 32) | u64::from(h.cluster_id.get())
    });
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CentroidScanOutputMode {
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
struct CentroidSoaPrefilter<'a> {
    min_len_u16: u16,
    max_len_u16: u16,
    min_cys_u8: u8,
    min_pro_u8: u8,
    min_trp_tyr_u8: u8,
    cys_col: Option<&'a [u8]>,
    pro_col: Option<&'a [u8]>,
    trp_tyr_col: Option<&'a [u8]>,
    hydro_col: Option<(&'a [u8], &'a [u8], [u8; 32])>,
}

impl<'a> CentroidSoaPrefilter<'a> {
    fn new(
        view: &'a pvault_storage::format::PinnedIndexView<'a>,
        pattern: &'a PrositePattern,
    ) -> Self {
        let comp = pattern.composition_bounds();
        let min_len_u16 = comp.min_len;
        let max_len_u16 = comp.max_len.unwrap_or(u16::MAX);
        let min_cys_u8 = u8::try_from(comp.min_cys.min(255)).unwrap_or(u8::MAX);
        let min_pro_u8 = u8::try_from(comp.min_pro.min(255)).unwrap_or(u8::MAX);
        let min_trp_tyr_u8 = u8::try_from(comp.min_trp_tyr.min(255)).unwrap_or(u8::MAX);
        let soa = view.soa_biophys();
        let cys_col = (min_cys_u8 > 0)
            .then(|| soa.map(|s| s.column(BiophysicsColumnId::CysCount)))
            .flatten();
        let pro_col = (min_pro_u8 > 0)
            .then(|| soa.map(|s| s.column(BiophysicsColumnId::ProCount)))
            .flatten();
        let trp_tyr_col = (min_trp_tyr_u8 > 0)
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
        Self {
            min_len_u16,
            max_len_u16,
            min_cys_u8,
            min_pro_u8,
            min_trp_tyr_u8,
            cys_col,
            pro_col,
            trp_tyr_col,
            hydro_col,
        }
    }

    #[inline]
    const fn matches_len(&self, len: u16) -> bool {
        len >= self.min_len_u16 && len <= self.max_len_u16
    }

    #[inline]
    fn passes(&self, first_seq_id: u32, len: u16) -> bool {
        if !self.matches_len(len) {
            return false;
        }
        let idx = first_seq_id as usize;
        if let Some(col) = self.cys_col
            && col.get(idx).is_some_and(|&v| v < self.min_cys_u8)
        {
            return false;
        }
        if let Some(col) = self.pro_col
            && col.get(idx).is_some_and(|&v| v < self.min_pro_u8)
        {
            return false;
        }
        if let Some(col) = self.trp_tyr_col
            && col.get(idx).is_some_and(|&v| v < self.min_trp_tyr_u8)
        {
            return false;
        }
        if let Some((h_col, wy_col, ref req_lut)) = self.hydro_col
            && let (Some(&h_biased), Some(&wy)) = (h_col.get(idx), wy_col.get(idx))
            && h_biased < req_lut[(wy as usize).min(31)]
        {
            return false;
        }
        true
    }
}

#[derive(Copy, Clone)]
struct CentroidMotifScanner<'a> {
    view: &'a pvault_storage::format::PinnedIndexView<'a>,
    arena: &'a [u8],
    pattern: &'a PrositePattern,
    candidate_seqs: Option<&'a RoaringBitmap>,
    mode: CentroidScanOutputMode,
    prefilter: CentroidSoaPrefilter<'a>,
}

impl<'a> CentroidMotifScanner<'a> {
    fn new(
        view: &'a pvault_storage::format::PinnedIndexView<'a>,
        pattern: &'a PrositePattern,
        candidate_seqs: Option<&'a RoaringBitmap>,
        mode: CentroidScanOutputMode,
    ) -> Self {
        Self {
            view,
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
        self.pattern.is_match_packed(slice, len)
    }

    fn scan_syncmer_shortlist(&self, shortlist: &[usize]) -> RoaringBitmap {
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

    fn scan_chunk(&self, start_c: usize, end_c: usize) -> RoaringBitmap {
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
            self.scan_range_a_slice(&self.view.clusters()[start_c..multi_end_c], &mut local_bm);
        }
        let single_start_c = start_c.max(num_multi_clusters);
        if single_start_c < end_c {
            self.scan_range_b_slice(single_start_c, end_c, &mut local_bm);
        }
        local_bm.into_bitmap()
    }

    fn scan_range_a_slice(
        &self,
        cluster_slice: &[RawClusterMeta],
        local_bm: &mut MonotonicRunBitmap,
    ) {
        let expand = self.mode.expands_cluster_members();
        for cmeta in cluster_slice {
            let len = cmeta.centroid_len;
            if !self.prefilter.matches_len(len) {
                continue;
            }
            let first_seq_id = cmeta.first_seq_id;
            let seq_range = cmeta.seq_id_range();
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
            #[expect(
                clippy::cast_possible_truncation,
                reason = "64-bit centroid_data_offset maps into 64-bit CentroidArena slice"
            )]
            let off = cmeta.centroid_data_offset as usize;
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

fn scan_centroids_prosite_with_mode<S: VaultStorage>(
    reader: &VaultReader<S>,
    pattern: &PrositePattern,
    candidate_seqs: Option<&RoaringBitmap>,
    mode: CentroidScanOutputMode,
) -> RoaringBitmap {
    let view = reader.index_view();
    let total_clusters = view.num_clusters();
    if total_clusters == 0 {
        return RoaringBitmap::new();
    }
    let scanner = CentroidMotifScanner::new(&view, pattern, candidate_seqs, mode);

    if let Some(syncmer_view) = view.syncmer_index()
        && let Some(shortlist) =
            query_prosite_candidate_clusters(syncmer_view, pattern, &view, candidate_seqs)
    {
        return scanner.scan_syncmer_shortlist(&shortlist);
    }

    let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
    let chunk_len = total_clusters.div_ceil(target_chunks).max(256);
    let mut out = {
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
        out &= filter_bm;
    }
    out
}

impl<S: VaultStorage> VaultSearchExt<S> for VaultReader<S> {
    /// Scans all cluster centroids in the pinned `CentroidArena` using a compiled bit-parallel
    /// `PrositePattern` (`rayon` data-parallel, zero I/O), expanding matching centroids to their cluster members.
    fn scan_centroids_prosite(
        &self,
        pattern: &PrositePattern,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        scan_centroids_prosite_with_mode(
            self,
            pattern,
            candidate_seqs,
            CentroidScanOutputMode::ExpandClusterMembers,
        )
    }

    /// Scans all cluster centroids in the pinned `CentroidArena` using a compiled bit-parallel
    /// `PrositePattern`, returning only matching centroid `SeqId`s (`first_seq_id`).
    fn scan_centroid_seq_ids_prosite(
        &self,
        pattern: &PrositePattern,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        scan_centroids_prosite_with_mode(
            self,
            pattern,
            candidate_seqs,
            CentroidScanOutputMode::CentroidSeqIdOnly,
        )
    }

    /// Deep member-level PROSITE/ELM motif scanner:
    /// Lazily fetches the Section 5 cluster delta block only when non-centroid members are present.
    fn scan_cluster_members_prosite(
        &self,
        cluster_id: ClusterId,
        pattern: &PrositePattern,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<Vec<PrositeMemberHit>> {
        let view = self.index_view();
        let meta = view
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))?;
        let profile = self.unpack_centroid_profile(cluster_id)?;
        let centroid_spans = pattern.find_all_spans(&profile.residues);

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
            let Some((entry, role)) = view.resolve_cluster_member(&meta, seq_id) else {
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
                        let fetched = self.storage().fetch_extent(extent)?;
                        block_bytes.insert(fetched)
                    };
                    let Some(rec) = role.slice_from_block(block) else {
                        continue;
                    };
                    let ctx = DeltaDecodeContext {
                        tables: &view.header().global_rans_cdfs,
                        luts: self.decode_luts(),
                        centroid: &profile.residues,
                        col_entropy_bins: &profile.entropy_bins,
                        pct_id_to_centroid: entry.pct_id_to_centroid,
                    };
                    seq_buf.clear();
                    if decode_record_to_sequence_with_lut_into(&ctx, rec, &mut seq_buf).is_err() {
                        continue;
                    }
                    let spans = pattern.find_all_spans(&seq_buf);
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
        let ctx = HomologSearchContext::new(self, query, params);
        let mut hits = ctx.run_pass1();
        sort_homolog_hits(&mut hits);
        if ctx.should_run_pass2(&hits) {
            let mut seen_clusters = RoaringBitmap::new();
            for hit in &hits {
                seen_clusters.insert(hit.cluster_id.get());
            }
            let pass2_added = ctx.run_profile_pass(&mut hits, &mut seen_clusters);
            if ctx.should_run_pass3(&hits, pass2_added) {
                let _ = ctx.run_profile_pass(&mut hits, &mut seen_clusters);
            }
        }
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
        with_tls_aligner_scratch(|profile_scratch| {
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
                if let Some(aln) = align_query_to_centroid_with_options(
                    query,
                    &centroid_aa,
                    0,
                    CompositionBiasMode::LocalSlidingWindow20,
                    ScoringMode::StandardBlosum62,
                    None,
                    profile_scratch,
                ) {
                    seed_centroids.push(SeedCentroidEntry {
                        residues: centroid_aa,
                        query_to_centroid: aln.query_to_centroid,
                        pct_id_aligned: hit.pct_id_aligned,
                    });
                }
            }
            seed_centroids
        })
    }

    /// Live Facet Filter (`< 1 ms`), including negative taxonomy exclusion (`exclude_tax_ids`).
    fn filter_cluster_members(
        &self,
        cluster_id: ClusterId,
        filter: &ClusterFacetFilter<'_>,
    ) -> anyhow::Result<RoaringBitmap> {
        let view = self.index_view();
        let meta = view
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))?;
        let seq_range = meta.seq_id_range();

        let mut candidates = RoaringBitmap::new();
        pvault_storage::metadata::insert_range_non_run(
            &mut candidates,
            seq_range.start,
            seq_range.end,
        );

        if let Some(cand_bm) = filter.candidate_seqs {
            candidates &= cand_bm;
            if candidates.is_empty() {
                return Ok(candidates);
            }
        }

        if !filter.tax_ids.is_empty() {
            let mut tax_union = RoaringBitmap::new();
            for &tax_id in filter.tax_ids {
                if let Some(bm) = self.metadata().bitmap_for_tax(tax_id) {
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
                if let Some(bm) = self.metadata().bitmap_for_tax(excl_tax) {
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
                len_union |= self.metadata().bitmap_for_length_bucket(lb);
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
            let Some(entry) = view.seq_entry_in_cluster(cluster_id, meta.first_seq_id, seq_id)
            else {
                continue;
            };
            if !filter.pct_id.contains_raw(entry.pct_id_to_centroid)
                || !filter.coverage.contains_raw(entry.cov_to_centroid)
            {
                continue;
            }
            if let Some(ref len_rng) = filter.seq_len_range
                && !len_rng.contains(&MemberPos(entry.seq_len))
            {
                continue;
            }
            refined.push_monotonic(raw_id);
        }

        Ok(refined.into_bitmap())
    }
}

#[cfg(test)]
mod tests {
    use super::select_strided_indices;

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
}
