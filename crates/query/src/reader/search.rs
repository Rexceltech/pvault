//! Homology Search, Prosite Scan, & Metadata Facet Filtering (`pvault_query::reader::search`).

pub use crate::reader::lookup::{
    ColumnConstraint, DomainBrick, LookupQuery, ProteinDomainArchitecture, SequenceLookupRecord,
    evaluate_column_constraint, project_delta_columns,
};

use pvault_codec::delta_codec::{DeltaDecodeContext, decode_record_to_sequence_with_lut_into};
use pvault_core::packed::{packed_5bit_byte_len, unpack_entropy_2bit, unpack_residues_5bit_into};
use pvault_core::search::{
    AlignerScratch, CompositionBiasMode, EValueThreshold, HomologSearchPassMode, MotifSpan,
    PrefilterScore, PrositePattern, QueryKmerScorer, QueryPssmProfile, ScoringMode,
    align_pssm_to_scratch_target_with_options, align_query_to_centroid_with_options,
    align_query_to_scratch_target_with_options, compute_karlin_altschul_stats,
    homolog_centroid_len_bounds,
};
use pvault_core::types::{
    ClusterId, ClusterMemberRole, LengthBucket, MemberPos, PercentageRange, RawClusterMeta,
    Residue, SeqId, TaxId,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::reader::VaultReader;
use pvault_storage::syncmer_index::{
    query_prosite_strict_anchor_clusters, query_syncmer_shortlist,
};
use rayon::prelude::*;
use roaring::RoaringBitmap;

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

impl<S: VaultStorage> VaultSearchExt<S> for VaultReader<S> {
    /// Scans all cluster centroids in the pinned `CentroidArena` using a compiled bit-parallel
    /// `PrositePattern` (`rayon` data-parallel, zero I/O).
    fn scan_centroids_prosite(
        &self,
        pattern: &PrositePattern,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let view = self.index_view();
        let clusters = view.clusters();
        if clusters.is_empty() {
            return RoaringBitmap::new();
        }
        let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
        let chunk_len = clusters.len().div_ceil(target_chunks).clamp(256, 32_768);
        let arena = view.centroid_aa_arena();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "pattern.min_len() is <= 64, which fits in u16"
        )]
        let min_len_u16 = pattern.min_len().min(usize::from(u16::MAX)) as u16;

        let test_centroid = |meta: &RawClusterMeta| -> bool {
            let len = meta.centroid_len;
            if len < min_len_u16 {
                return false;
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "64-bit centroid_data_offset maps directly into 64-bit CentroidArena slice"
            )]
            let off = meta.centroid_data_offset as usize;
            let aa_bytes = packed_5bit_byte_len(len as usize);
            let Some(slice) = arena.get(off..off + aa_bytes) else {
                return false;
            };
            pattern.is_match_packed(slice, len)
        };

        // Fast Path: If the pattern contains >= 1 strictly context-free (`t = 2`)
        // Open Syncmer anchors and `SyncmerIndex` is present, shortlist candidate centroids first.
        let strict_anchors = pattern.strict_syncmer_anchors();
        if !strict_anchors.is_empty()
            && let Some(syncmer_view) = view.syncmer_index()
            && let Some(shortlist) = query_prosite_strict_anchor_clusters(
                syncmer_view,
                strict_anchors,
                pattern.min_len(),
                clusters,
                candidate_seqs,
            )
        {
            if shortlist.is_empty() {
                return RoaringBitmap::new();
            }
            let mut out = shortlist
                .par_chunks(1024)
                .map(|cid_chunk| {
                    let mut local_bm = RoaringBitmap::new();
                    for &c_idx in cid_chunk {
                        let Some(meta) = clusters.get(c_idx) else {
                            continue;
                        };
                        if test_centroid(meta) {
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

        // Full Scan Path: Partition `ClusterDir` into `target_chunks`
        // contiguous chunks (`8..=64` across active Rayon workers) and build disjoint `RoaringBitmap`s in parallel,
        // eliminating intermediate `Vec<Range<u32>>` allocation and single-threaded bitmap insertion.
        self.storage().advise_sequential_centroids(true);
        let mut out = clusters
            .par_chunks(chunk_len)
            .map(|cluster_chunk| {
                let mut local_bm = RoaringBitmap::new();
                for meta in cluster_chunk {
                    if meta.centroid_len < min_len_u16 {
                        continue;
                    }
                    let seq_range = meta.seq_id_range();
                    if let Some(filter_bm) = candidate_seqs
                        && filter_bm.range_cardinality(seq_range.clone()) == 0
                    {
                        continue;
                    }
                    if test_centroid(meta) {
                        local_bm.insert_range(seq_range);
                    }
                }
                local_bm
            })
            .reduce(RoaringBitmap::new, |mut a, b| {
                a |= b;
                a
            });
        self.storage().advise_sequential_centroids(false);

        if let Some(filter_bm) = candidate_seqs {
            out &= filter_bm;
        }
        out
    }

    /// Deep member-level PROSITE motif scanner:
    /// Fetches a single Section 5 cluster delta block, decodes member sequences into a reusable
    /// buffer, and returns all members matching `pattern` along with their 1-based [`MotifSpan`]s.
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
        let block_bytes = if meta.member_count > 1 {
            let extent = meta
                .delta_extent()
                .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
            self.storage().fetch_extent(extent)?
        } else {
            bytes::Bytes::new()
        };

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
            let Some((entry, role)) = view.resolve_cluster_member(meta, seq_id) else {
                continue;
            };
            let seq_slice: &[Residue] = match role {
                ClusterMemberRole::Centroid => &profile.residues,
                ClusterMemberRole::DeltaRecord { .. } => {
                    let Some(rec) = role.slice_from_block(&block_bytes) else {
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
                    &seq_buf
                }
            };
            let spans = pattern.find_all_spans(seq_slice);
            if !spans.is_empty() {
                hits.push(PrositeMemberHit {
                    seq_id,
                    cluster_id,
                    spans,
                });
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
    #[expect(
        clippy::cast_possible_truncation,
        clippy::too_many_lines,
        reason = "64-bit centroid_data_offset maps into 64-bit slice and c_idx fits in u32 ClusterId"
    )]
    fn search_homologous_clusters_with_params(
        &self,
        query: &[Residue],
        params: &HomologSearchParams<'_>,
    ) -> Vec<TransitiveClusterHit> {
        const SHORTLIST_CAP: usize = 256;

        let min_pct_id = params.min_pct_id;
        let candidate_seqs = params.candidate_seqs;
        let view = self.index_view();
        let clusters = view.clusters();
        let arena = view.centroid_arena();
        let scorer = QueryKmerScorer::new(query);
        let (min_centroid_len, max_centroid_len) = homolog_centroid_len_bounds(query.len());
        let query_len_u16 = u16::try_from(query.len()).unwrap_or(u16::MAX);
        let db_total_residues = view.header().num_seqs.max(1).saturating_mul(250);

        let align_candidate = |c_idx: usize,
                               meta: &RawClusterMeta,
                               scratch: &mut AlignerScratch| {
            let len = meta.centroid_len as usize;
            let off = meta.centroid_data_offset as usize;
            let aa_bytes = packed_5bit_byte_len(len);
            let slice = arena.get(off..off + aa_bytes)?;
            if !unpack_residues_5bit_into(slice, len, &mut scratch.target_aa) {
                return None;
            }
            let ent_bins = if matches!(params.scoring_mode, ScoringMode::EntropyWeightedCore) {
                let cid = ClusterId::new(c_idx as u32)?;
                view.centroid_entropy_slice(cid)
                    .map(|es| unpack_entropy_2bit(es, len))
            } else {
                None
            };

            let aln = align_query_to_scratch_target_with_options(
                query,
                min_pct_id,
                params.comp_bias,
                params.scoring_mode,
                ent_bins.as_deref(),
                scratch,
            )?;
            if min_pct_id > 0 && aln.score <= 0 {
                return None;
            }
            if aln.cov_query < params.min_cov && aln.cov_target < params.min_cov {
                return None;
            }
            let ka = compute_karlin_altschul_stats(
                aln.score,
                query_len_u16,
                meta.centroid_len,
                db_total_residues,
            );
            if let Some(max_ev) = params.max_e_value
                && ka.e_value > max_ev.get()
            {
                return None;
            }
            let (query_start, query_end, centroid_start, centroid_end) =
                aln.alignment_span_1based();
            let cigar = aln.to_cigar_string();
            let pct_id_to_query = if query.len() > len.saturating_mul(2) {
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
        };

        let mut hits: Vec<TransitiveClusterHit> =
            if query.len() < 5 || clusters.len() <= SHORTLIST_CAP {
                clusters
                    .par_iter()
                    .enumerate()
                    .map_init(AlignerScratch::new, |scratch, (c_idx, meta)| {
                        let seq_range = meta.seq_id_range();
                        if let Some(filter_bm) = candidate_seqs
                            && filter_bm.range_cardinality(seq_range) == 0
                        {
                            return None;
                        }
                        align_candidate(c_idx, meta, scratch)
                    })
                    .flatten()
                    .collect()
            } else {
                let stage0_shortlist = view.syncmer_index().and_then(|syncmer_view| {
                    query_syncmer_shortlist(syncmer_view, query, clusters, candidate_seqs)
                });

                let score_candidate = |c_idx: usize, meta: &RawClusterMeta, check_bm: bool| {
                    let len = meta.centroid_len;
                    if len < min_centroid_len || len > max_centroid_len {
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
                    let outcome = scorer.evaluate_packed_centroid(slice, len, min_pct_id);
                    outcome.is_candidate().then_some((outcome.score(), c_idx))
                };

                let mut candidates: Vec<(PrefilterScore, usize)> =
                    if let Some(shortlist) = stage0_shortlist {
                        shortlist
                            .into_par_iter()
                            .filter_map(|c_idx| score_candidate(c_idx, clusters.get(c_idx)?, false))
                            .collect()
                    } else {
                        self.storage().advise_sequential_centroids(true);
                        let cands = clusters
                            .par_iter()
                            .enumerate()
                            .filter_map(|(c_idx, meta)| score_candidate(c_idx, meta, true))
                            .collect();
                        self.storage().advise_sequential_centroids(false);
                        cands
                    };

                if candidates.len() > SHORTLIST_CAP {
                    candidates.select_nth_unstable_by(SHORTLIST_CAP, |a, b| {
                        b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                    });
                    candidates.truncate(SHORTLIST_CAP);
                }
                candidates.sort_unstable_by_key(|&(_, c_idx)| c_idx);

                candidates
                    .into_par_iter()
                    .map_init(AlignerScratch::new, |scratch, (_score, c_idx)| {
                        align_candidate(c_idx, &clusters[c_idx], scratch)
                    })
                    .flatten()
                    .collect()
            };

        hits.sort_unstable_by(|a, b| {
            b.alignment_score
                .cmp(&a.alignment_score)
                .then_with(|| a.cluster_id.cmp(&b.cluster_id))
        });

        let should_run_pass2 = match params.pass_mode {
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
        };

        if should_run_pass2 && !hits.is_empty() && query.len() >= 5 {
            const MAX_PASS1_PROFILE_SEEDS: usize = 16;
            const MAX_PASS2_SYNCMER_SEEDS: usize = 4;

            let mut profile_scratch = AlignerScratch::new();
            let mut seed_centroids: Vec<(Vec<Residue>, pvault_core::types::SequenceDelta, u8)> =
                Vec::with_capacity(hits.len().min(MAX_PASS1_PROFILE_SEEDS));

            for hit in hits.iter().take(MAX_PASS1_PROFILE_SEEDS) {
                let c_idx = hit.cluster_id.get() as usize;
                let Some(meta) = clusters.get(c_idx) else {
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
                    params.comp_bias,
                    params.scoring_mode,
                    None,
                    &mut profile_scratch,
                ) {
                    seed_centroids.push((centroid_aa, aln.query_to_centroid, hit.pct_id_aligned));
                }
            }

            if !seed_centroids.is_empty() {
                let seed_refs: Vec<(&[Residue], &pvault_core::types::SequenceDelta, u8)> =
                    seed_centroids
                        .iter()
                        .map(|(res, delta, pct)| (res.as_slice(), delta, *pct))
                        .collect();
                let pssm = QueryPssmProfile::from_pass1_centroids(query, &seed_refs);

                let mut seen_clusters = RoaringBitmap::new();
                for hit in &hits {
                    seen_clusters.insert(hit.cluster_id.get());
                }

                let mut pass2_shortlist: Vec<usize> = Vec::new();
                if clusters.len() <= SHORTLIST_CAP {
                    for (c_idx, meta) in clusters.iter().enumerate() {
                        if seen_clusters.contains(c_idx as u32) {
                            continue;
                        }
                        if let Some(filter_bm) = candidate_seqs
                            && filter_bm.range_cardinality(meta.seq_id_range()) == 0
                        {
                            continue;
                        }
                        pass2_shortlist.push(c_idx);
                    }
                } else if let Some(syncmer_view) = view.syncmer_index() {
                    let mut union_bm = RoaringBitmap::new();
                    for (seed_res, _, _) in seed_centroids.iter().take(MAX_PASS2_SYNCMER_SEEDS) {
                        if let Some(cands) = query_syncmer_shortlist(
                            syncmer_view,
                            seed_res,
                            clusters,
                            candidate_seqs,
                        ) {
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

                if !pass2_shortlist.is_empty() {
                    let pass2_hits: Vec<TransitiveClusterHit> = pass2_shortlist
                        .into_par_iter()
                        .map_init(AlignerScratch::new, |scratch, c_idx| {
                            let meta = clusters.get(c_idx)?;
                            let len = meta.centroid_len as usize;
                            if len < usize::from(min_centroid_len)
                                || len > usize::from(max_centroid_len)
                            {
                                return None;
                            }
                            let off = meta.centroid_data_offset as usize;
                            let aa_bytes = packed_5bit_byte_len(len);
                            let slice = arena.get(off..off + aa_bytes)?;
                            if !unpack_residues_5bit_into(slice, len, &mut scratch.target_aa) {
                                return None;
                            }
                            let ent_bins = if matches!(
                                params.scoring_mode,
                                ScoringMode::EntropyWeightedCore
                            ) {
                                let cid = ClusterId::new(c_idx as u32)?;
                                view.centroid_entropy_slice(cid)
                                    .map(|es| unpack_entropy_2bit(es, len))
                            } else {
                                None
                            };
                            let aln = align_pssm_to_scratch_target_with_options(
                                query,
                                &pssm,
                                min_pct_id,
                                params.comp_bias,
                                params.scoring_mode,
                                ent_bins.as_deref(),
                                scratch,
                            )?;
                            if min_pct_id > 0 && aln.score <= 0 {
                                return None;
                            }
                            if aln.cov_query < params.min_cov && aln.cov_target < params.min_cov {
                                return None;
                            }
                            let ka = compute_karlin_altschul_stats(
                                aln.score,
                                query_len_u16,
                                meta.centroid_len,
                                db_total_residues,
                            );
                            if let Some(max_ev) = params.max_e_value
                                && ka.e_value > max_ev.get()
                            {
                                return None;
                            }
                            let (query_start, query_end, centroid_start, centroid_end) =
                                aln.alignment_span_1based();
                            let cigar = aln.to_cigar_string();
                            let pct_id_to_query = if query.len() > len.saturating_mul(2) {
                                u8::try_from(
                                    ((usize::from(aln.pct_id_aligned)
                                        * usize::from(aln.cov_query))
                                        / 100)
                                        .min(100),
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
                        })
                        .flatten()
                        .collect();

                    if !pass2_hits.is_empty() {
                        hits.extend(pass2_hits);
                        hits.sort_unstable_by(|a, b| {
                            b.alignment_score
                                .cmp(&a.alignment_score)
                                .then_with(|| a.cluster_id.cmp(&b.cluster_id))
                        });
                    }
                }
            }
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

        let seq_dir = view.seqs();
        let mut refined = RoaringBitmap::new();
        for raw_id in candidates {
            let Some(entry) = seq_dir.get(raw_id as usize) else {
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
