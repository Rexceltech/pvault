//! Homology Search, Prosite Scan, & Metadata Facet Filtering (`pvault_query::reader::search`).

pub use crate::reader::lookup::{
    ColumnConstraint, DomainBrick, LookupQuery, ProteinDomainArchitecture, SequenceLookupRecord,
    evaluate_column_constraint, project_delta_columns,
};

use pvault_codec::delta_codec::{DeltaDecodeContext, decode_record_to_sequence_with_lut_into};
use pvault_core::packed::{packed_5bit_byte_len, unpack_entropy_2bit, unpack_residues_5bit_into};
use pvault_core::search::{
    AlignerScratch, CentroidAlignment, CompositionBiasMode, EValueThreshold, HomologSearchPassMode,
    MotifSpan, PrositePattern, QueryKmerScorer, QueryPssmProfile, ScoringMode,
    align_pssm_to_scratch_target_with_options, align_query_to_centroid_with_options,
    align_query_to_scratch_target_with_options, compute_karlin_altschul_stats,
    homolog_centroid_len_bounds, with_tls_aligner_scratch,
};
use pvault_core::types::{
    ClusterId, ClusterMemberRole, EditZoneMask, EntropyBin, LengthBucket, MemberPos,
    PercentageRange, RawClusterMeta, Residue, SeqId, SequenceDelta, TaxId,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::reader::VaultReader;
use pvault_storage::syncmer_index::{query_prosite_candidate_clusters, query_syncmer_shortlist};
use rayon::prelude::*;
use roaring::RoaringBitmap;

const SHORTLIST_CAP: usize = 256;
const MAX_PASS1_PROFILE_SEEDS: usize = 16;
const MAX_PASS2_SYNCMER_SEEDS: usize = 4;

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
        let db_total_residues = view.header().num_seqs.max(1).saturating_mul(250);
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
    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_idx fits in u32 ClusterId"
    )]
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

        if self.query.len() < 5 || total_clusters <= SHORTLIST_CAP {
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
                    || pvault_core::sort::TopKU64Selector::with_capacity(SHORTLIST_CAP),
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
                    || pvault_core::sort::TopKU64Selector::with_capacity(SHORTLIST_CAP),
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
                    || pvault_core::sort::TopKU64Selector::with_capacity(SHORTLIST_CAP),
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
                    || pvault_core::sort::TopKU64Selector::with_capacity(SHORTLIST_CAP),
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
        if hits.is_empty() || self.query.len() < 5 {
            return false;
        }
        match self.params.pass_mode {
            HomologSearchPassMode::SinglePassFast => false,
            HomologSearchPassMode::TwoPassAdaptive => {
                hits.len() < 8
                    || hits
                        .iter()
                        .take(8)
                        .fold(0u32, |acc, h| acc.saturating_add(h.member_count))
                        < 512
            }
            HomologSearchPassMode::TwoPassForced => true,
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit centroid_data_offset maps into 64-bit slice and c_idx fits in u32"
    )]
    fn collect_pass2_seed_centroids(
        &self,
        hits: &[TransitiveClusterHit],
    ) -> Vec<(Vec<Residue>, SequenceDelta, u8)> {
        let view = self.reader.index_view();
        let arena = view.centroid_arena();
        with_tls_aligner_scratch(|profile_scratch| {
            let mut seed_centroids = Vec::with_capacity(hits.len().min(MAX_PASS1_PROFILE_SEEDS));

            for hit in hits.iter().take(MAX_PASS1_PROFILE_SEEDS) {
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
                    seed_centroids.push((centroid_aa, aln.query_to_centroid, hit.pct_id_aligned));
                }
            }
            seed_centroids
        })
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_idx fits in u32 ClusterId"
    )]
    fn build_pass2_shortlist(
        &self,
        hits: &[TransitiveClusterHit],
        seed_centroids: &[(Vec<Residue>, SequenceDelta, u8)],
    ) -> Vec<usize> {
        let view = self.reader.index_view();
        let total_clusters = view.num_clusters();
        let candidate_seqs = self.params.candidate_seqs;

        let mut seen_clusters = RoaringBitmap::new();
        for hit in hits {
            seen_clusters.insert(hit.cluster_id.get());
        }

        let mut pass2_shortlist = Vec::new();
        if total_clusters <= SHORTLIST_CAP {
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
        } else if let Some(syncmer_view) = view.syncmer_index() {
            let mut union_bm = RoaringBitmap::new();
            for (seed_res, _, _) in seed_centroids.iter().take(MAX_PASS2_SYNCMER_SEEDS) {
                if let Some(cands) =
                    query_syncmer_shortlist(syncmer_view, seed_res, &view, candidate_seqs)
                {
                    for c_idx in cands {
                        if !seen_clusters.contains(c_idx as u32) {
                            union_bm.insert(c_idx as u32);
                        }
                    }
                }
            }
            pass2_shortlist.extend(
                union_bm
                    .into_iter()
                    .take(SHORTLIST_CAP)
                    .map(|id| id as usize),
            );
        }
        pass2_shortlist
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_idx fits in u32 ClusterId"
    )]
    fn run_pass2(&self, hits: &mut Vec<TransitiveClusterHit>) {
        let seed_centroids = self.collect_pass2_seed_centroids(hits);
        if seed_centroids.is_empty() {
            return;
        }
        let pass2_shortlist = self.build_pass2_shortlist(hits, &seed_centroids);
        if pass2_shortlist.is_empty() {
            return;
        }

        let seed_refs: Vec<(&[Residue], &SequenceDelta, u8)> = seed_centroids
            .iter()
            .map(|(res, delta, pct)| (res.as_slice(), delta, *pct))
            .collect();
        let pssm = QueryPssmProfile::from_pass1_centroids(self.query, &seed_refs);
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
                        self.params.min_pct_id,
                        self.params.comp_bias,
                        self.params.scoring_mode,
                        ent_bins.as_deref(),
                        scratch,
                    )?;
                    self.finalize_hit(c_idx, &meta, &aln)
                })
            })
            .collect();

        if !pass2_hits.is_empty() {
            hits.extend(pass2_hits);
            sort_homolog_hits(hits);
        }
    }
}

#[inline]
fn sort_homolog_hits(hits: &mut [TransitiveClusterHit]) {
    pvault_core::sort::sort_by_u64_key_in_place(hits, |h| {
        let score_desc = !(h.alignment_score.cast_unsigned() ^ 0x8000_0000);
        (u64::from(score_desc) << 32) | u64::from(h.cluster_id.get())
    });
}

impl<S: VaultStorage> VaultSearchExt<S> for VaultReader<S> {
    /// Scans all cluster centroids in the pinned `CentroidArena` using a compiled bit-parallel
    /// `PrositePattern` (`rayon` data-parallel, zero I/O).
    #[expect(
        clippy::too_many_lines,
        reason = "strict syncmer anchor prefilter + parallel 5-bit canonical sequence PROSITE motif scan across Range A and Range B"
    )]
    fn scan_centroids_prosite(
        &self,
        pattern: &PrositePattern,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let view = self.index_view();
        let total_clusters = view.num_clusters();
        if total_clusters == 0 {
            return RoaringBitmap::new();
        }
        let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
        let chunk_len = total_clusters.div_ceil(target_chunks).clamp(256, 32_768);
        let arena = view.centroid_aa_arena();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "pattern.min_len() is <= 64, which fits in u16"
        )]
        let min_len_u16 = pattern.min_len().min(usize::from(u16::MAX)) as u16;

        let test_centroid_at = |off: usize, len: u16| -> bool {
            if len < min_len_u16 {
                return false;
            }
            let aa_bytes = packed_5bit_byte_len(len as usize);
            let Some(slice) = arena.get(off..off + aa_bytes) else {
                return false;
            };
            pattern.is_match_packed(slice, len)
        };

        // Fast Path: If every branch of the pattern has strict 7-mer Open Syncmer anchors
        // or an exact N/C-terminal di-residue signature in `SyncmerIndex`, shortlist candidate centroids first.
        if let Some(syncmer_view) = view.syncmer_index()
            && let Some(shortlist) =
                query_prosite_candidate_clusters(syncmer_view, pattern, &view, candidate_seqs)
        {
            if shortlist.is_empty() {
                return RoaringBitmap::new();
            }
            let mut out = shortlist
                .par_chunks(1024)
                .map(|cid_chunk| {
                    let mut local_bm = RoaringBitmap::new();
                    for &c_idx in cid_chunk {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "c_idx fits in u32 ClusterId"
                        )]
                        let Some(cid) = ClusterId::new(c_idx as u32) else {
                            continue;
                        };
                        let Some(meta) = view.cluster_meta(cid) else {
                            continue;
                        };
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "64-bit centroid_data_offset maps directly into 64-bit CentroidArena slice"
                        )]
                        let off = meta.centroid_data_offset as usize;
                        if test_centroid_at(off, meta.centroid_len) {
                            local_bm.insert_range(meta.seq_id_range());
                        }
                    }
                    local_bm
                })
                .reduce(RoaringBitmap::new, |mut a, b| {
                    a |= b;
                    a
                });
            if let Some(filter_bm) = candidate_seqs {
                out &= filter_bm;
            }
            return out;
        }

        // Full Scan Path: Partition `0..total_clusters` into `target_chunks`
        // contiguous chunks (`8..=64` across active Rayon workers) and build disjoint `RoaringBitmap`s in parallel.
        let mut out = {
            let _seq_guard = self.scoped_sequential_centroids();
            let num_chunks = total_clusters.div_ceil(chunk_len);
            (0..num_chunks)
                .into_par_iter()
                .map(|chunk_idx| {
                    let start_c = chunk_idx * chunk_len;
                    let end_c = (start_c + chunk_len).min(total_clusters);
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "start_c fits in u32 ClusterId and 64-bit offset maps into slice"
                    )]
                    let mut running_off = ClusterId::new(start_c as u32)
                        .and_then(|cid| view.canonical_seq_offset(cid))
                        .unwrap_or(0) as usize;
                    let mut local_bm = RoaringBitmap::new();
                    for c_idx in start_c..end_c {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "c_idx fits in u32 ClusterId"
                        )]
                        let Some(cid) = ClusterId::new(c_idx as u32) else {
                            continue;
                        };
                        let Some(len) = view.cluster_centroid_len(cid) else {
                            continue;
                        };
                        let off = running_off;
                        running_off += packed_5bit_byte_len(len as usize);
                        if len < min_len_u16 {
                            continue;
                        }
                        if let Some(filter_bm) = candidate_seqs {
                            let seq_range = view.cluster_seq_id_range(cid);
                            if filter_bm.range_cardinality(seq_range.clone()) == 0 {
                                continue;
                            }
                            if test_centroid_at(off, len) {
                                local_bm.insert_range(seq_range);
                            }
                        } else if test_centroid_at(off, len) {
                            local_bm.insert_range(view.cluster_seq_id_range(cid));
                        }
                    }
                    local_bm
                })
                .reduce(RoaringBitmap::new, |mut a, b| {
                    a |= b;
                    a
                })
        };

        if let Some(filter_bm) = candidate_seqs {
            out &= filter_bm;
        }
        out
    }

    /// Deep member-level PROSITE/ELM motif scanner:
    /// Uses `EditZoneMask` to skip unmodified non-centroid members without rANS decoding,
    /// and lazily fetches the Section 5 cluster delta block only when modified members are present.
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
        let seq_dir = view.seq_dir();

        if meta.member_count > 1
            && centroid_spans.is_empty()
            && seq_dir
                .cluster_edit_zone_union(cluster_id)
                .is_some_and(EditZoneMask::is_unmodified)
        {
            return Ok(Vec::new());
        }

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
                    if seq_dir
                        .member_edit_zone(seq_id, cluster_id, meta.first_seq_id)
                        .is_some_and(EditZoneMask::is_unmodified)
                    {
                        if !centroid_spans.is_empty() {
                            hits.push(PrositeMemberHit {
                                seq_id,
                                cluster_id,
                                spans: centroid_spans.clone(),
                            });
                        }
                        continue;
                    }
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
            ctx.run_pass2(&mut hits);
        }
        hits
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
        candidates.insert_range(seq_range);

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

        let mut refined = RoaringBitmap::new();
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
            refined.insert(raw_id);
        }

        Ok(refined)
    }
}
