//! Three-Stage `State3Di` Structural Homology Search & Direct Template Evaluation
//! (`pvault_query::reader::search_3di`).

use core::num::NonZeroU32;
use pvault_3d::nerf::{
    AnchoredTorsionFrame, BackboneResidueAtoms, FoldSimilarityClass, LddtInclusionRadius,
    compute_ca_lddt_normalized, compute_kabsch_tm_score_normalized,
};
use pvault_core::packed::{packed_5bit_byte_len, unpack_3di_5bit_into, unpack_residues_5bit_into};
use pvault_core::search::{
    AlignerScratch, Joint3DiAlignment, JointDpScore, PrefilterScore, Query3DiScorer,
    QueryKmerScorer, align_joint_1d_3di_into_scratch, align_joint_1d_3di_scratch_targets,
    compute_karlin_altschul_stats, extract_open_syncmers_3di, homolog_centroid_len_bounds,
    score_joint_1d_3di_scratch_targets, with_tls_aligner_scratch,
};
use pvault_core::simd::prefetch_read_l1;
use pvault_core::types::{
    ByteExtent, ClusterId, ExperimentalResolution, P3dChainId, RawConformationEntry,
    RawP3dChainEntry, Residue, STATE3DI_CHECKPOINT_STRIDE, SeqHash64, SeqId, SoaStructure3dView,
    State3Di, StructureSource, TaxId, decode_modality_scalar_quality,
};
use pvault_storage::backend::{ScopedSequentialGuard, VaultStorage};
use pvault_storage::format::PinnedIndexView;
use pvault_storage::p3d::format::{
    CrossTableJoinKey, P3dPinnedIndexView, P3dSourceFilter, P3dStructuralQueryInput,
    P3dStructuralSearchHitDto, ResolvedP3dChain,
};
use pvault_storage::p3d::reader::StructureVaultReader;
use pvault_storage::syncmer_index::{
    SYNCMER_SHORTLIST_GATE, SyncmerClusterIndex, query_syncmer_shortlist_from_buckets,
};
use rayon::prelude::*;
use std::borrow::Cow;

const SHORTLIST_CAP: usize = 256;

struct P3dSourceFilteredClusterIndex<'a> {
    chains: &'a [RawP3dChainEntry],
    soa: SoaStructure3dView<'a>,
    source_filter: P3dSourceFilter,
}

impl SyncmerClusterIndex for P3dSourceFilteredClusterIndex<'_> {
    #[inline]
    fn num_clusters(&self) -> usize {
        self.chains.len()
    }

    #[inline]
    fn cluster_centroid_len(&self, cid: ClusterId) -> Option<u16> {
        let idx = cid.get() as usize;
        if !self.source_filter.accepts(self.soa.source(idx)) {
            return None;
        }
        self.chains.get(idx).map(|c| c.span_len)
    }

    #[inline]
    fn cluster_seq_id_range(&self, cid: ClusterId) -> core::ops::Range<u32> {
        let raw = cid.get();
        raw..raw.saturating_add(1)
    }
}

struct PreparedStructuralQuery<'a> {
    query_aa: Cow<'a, [Residue]>,
    query_3di: Cow<'a, [State3Di]>,
    query_frame: Option<&'a AnchoredTorsionFrame>,
    use_1d: bool,
    has_real_query_3di: bool,
    w_1d: i32,
    w_3di: i32,
}

#[inline]
fn estimate_alignment_tm_score(pct_id: u8, cov_query: u8, cov_target: u8) -> f32 {
    (f32::from(pct_id) * 0.007 + f32::from(cov_query.min(cov_target)) * 0.003).clamp(0.05, 1.0)
}

struct ChainDtoProvenance {
    mean_plddt: Option<u8>,
    mean_b_factor: Option<f32>,
    resolution_angstroms: Option<f32>,
    source_label: String,
    license_label: String,
}

#[inline]
fn resolve_chain_dto_provenance(
    soa: &SoaStructure3dView<'_>,
    c_idx: usize,
    conf: Option<&RawConformationEntry>,
) -> ChainDtoProvenance {
    let src = soa
        .source(c_idx)
        .or_else(|| conf.and_then(RawConformationEntry::source));
    let src_for_quality = src.unwrap_or(StructureSource::AfdbSwissProt);
    let raw_q = conf.map_or_else(|| soa.mean_plddt_q(c_idx), |c| c.mean_quality_q);
    let (mean_plddt, mean_b_factor) = decode_modality_scalar_quality(src_for_quality, raw_q);
    let resolution_angstroms = soa.resolution(c_idx).map(ExperimentalResolution::angstroms);
    let lic = soa
        .license_kind(c_idx)
        .or_else(|| conf.and_then(RawConformationEntry::license_kind))
        .or_else(|| src.map(StructureSource::default_license_kind));
    ChainDtoProvenance {
        mean_plddt,
        mean_b_factor,
        resolution_angstroms,
        source_label: src.map_or("unknown", StructureSource::as_str).to_owned(),
        license_label: lic
            .map_or("unknown", pvault_core::types::LicenseKind::default_spdx_id)
            .to_owned(),
    }
}

fn unpack_candidate_into_scratch(
    view: &P3dPinnedIndexView<'_>,
    p1d_view: &PinnedIndexView<'_>,
    c_idx: usize,
    use_1d: bool,
    scratch: &mut AlignerScratch,
) -> Option<()> {
    let entry = view.chains().get(c_idx)?;
    let len = entry.span_len as usize;
    let off = view.state3di_offset(c_idx)?;
    let byte_len = packed_5bit_byte_len(len);
    let s3di_slice = view.state3di_data().get(off..off + byte_len)?;
    if !unpack_3di_5bit_into(s3di_slice, len, &mut scratch.target_3di) {
        return None;
    }
    if use_1d {
        let aa_slice = p1d_view.centroid_aa_arena().get(off..off + byte_len)?;
        if !unpack_residues_5bit_into(aa_slice, len, &mut scratch.target_aa) {
            return None;
        }
    } else {
        scratch.target_aa.clear();
    }
    Some(())
}

struct Stage1ScorerCtx<'a> {
    view: &'a P3dPinnedIndexView<'a>,
    p1d_view: &'a PinnedIndexView<'a>,
    prep: &'a PreparedStructuralQuery<'a>,
    source_filter: P3dSourceFilter,
    scorer_3di: Option<&'a Query3DiScorer>,
    scorer_1d: Option<&'a QueryKmerScorer>,
    min_len: u16,
    max_len: u16,
    state3di_data: &'a [u8],
    aa_arena: &'a [u8],
}

impl Stage1ScorerCtx<'_> {
    #[inline]
    fn score_chain(&self, c_idx: usize, len: u16, cur_off: usize, bypass_3di: bool) -> Option<u64> {
        let byte_len = packed_5bit_byte_len(len as usize);
        let s3di_slice = self.state3di_data.get(cur_off..cur_off + byte_len)?;
        let s3di_score = self.scorer_3di.map_or_else(PrefilterScore::default, |s3| {
            s3.score_packed_3di(s3di_slice, len)
        });
        let s1d_score = if let Some(s1d) = self.scorer_1d {
            self.aa_arena
                .get(cur_off..cur_off + byte_len)
                .map_or_else(PrefilterScore::default, |aa_slice| {
                    s1d.score_packed_centroid(aa_slice, len)
                })
        } else {
            PrefilterScore::default()
        };
        let combined = PrefilterScore {
            best_diagonal_hits: s3di_score
                .best_diagonal_hits
                .saturating_mul(2)
                .saturating_add(s1d_score.best_diagonal_hits),
            exact_3mer_hits: s3di_score
                .exact_3mer_hits
                .saturating_mul(2)
                .saturating_add(s1d_score.exact_3mer_hits),
        };
        if combined.best_diagonal_hits >= 1
            || combined.exact_3mer_hits >= 2
            || len <= 6
            || bypass_3di
        {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "chain ordinal c_idx fits in u32"
            )]
            Some(combined.pack_desc_u64(c_idx as u32))
        } else {
            None
        }
    }
}

/// Three-stage structural homology search & direct template evaluation extension trait
/// for [`StructureVaultReader<S>`].
pub trait StructureVaultSearchExt {
    /// Three-stage structural homology search over `.p3d` Section 3 (`State3DiArena`) and Section 5 (`ConformationArena`):
    /// - **Stage 1:** Parallel zero-I/O `Query3DiScorer` (+ `QueryKmerScorer`) scan across all chains in `State3DiArena`.
    /// - **Stage 2:** Parallel joint $1\text{D}\ (\text{BLOSUM62}) + 3\text{Di}\ (\text{Foldseek } 21\times 21)$ affine-gap DP on top 256 candidates.
    /// - **Stage 3:** Analytical Kabsch `TM-score` and superposition-free $C_\alpha$ `lDDT` ranking on the top `limit` hits.
    fn search_3di_homologs(
        &self,
        input: P3dStructuralQueryInput<'_>,
        min_pct_id_3di: u8,
        limit: NonZeroU32,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>>;

    /// Three-stage structural homology search over `.p3d` Section 3 (`State3DiArena`) and Section 5 (`ConformationArena`)
    /// with an explicit [`P3dSourceFilter`] (`INV-CF-EXP-TEMPLATES-3`).
    fn search_3di_homologs_with_filter(
        &self,
        input: P3dStructuralQueryInput<'_>,
        min_pct_id_3di: u8,
        limit: NonZeroU32,
        source_filter: P3dSourceFilter,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>>;

    /// Queries the companion `.p3d.p1d` 1D amino acid `SyncmerIndex` (if present) for the top
    /// `max_candidates` chains matching `query_residues` and `source_filter`.
    #[must_use]
    fn query_1d_syncmer_candidates(
        &self,
        query_residues: &[Residue],
        source_filter: P3dSourceFilter,
        max_candidates: usize,
    ) -> Vec<P3dChainId>;

    /// Evaluates a list of directly resolved `.p3d` candidate `P3dChainId`s against `query_residues`
    /// without scanning the full `State3DiArena`.
    #[must_use]
    fn evaluate_direct_template_candidates(
        &self,
        query_residues: &[Residue],
        candidate_cids: &[P3dChainId],
    ) -> Vec<P3dStructuralSearchHitDto>;

    /// Evaluates a list of directly resolved `.p3d` candidate `P3dChainId`s against `query_residues`
    /// and an optional seed `query_3di` profile without scanning the full `State3DiArena` (`INV-CF-TEMPLATE-RERANK-4`).
    #[must_use]
    fn evaluate_direct_template_candidates_with_3di(
        &self,
        query_residues: &[Residue],
        query_3di: Option<&[State3Di]>,
        candidate_cids: &[P3dChainId],
    ) -> Vec<P3dStructuralSearchHitDto>;
}

trait StructureVaultSearchInternal {
    fn prepare_structural_query<'a>(
        &self,
        input: P3dStructuralQueryInput<'a>,
        resolved_holder: &'a mut Option<ResolvedP3dChain>,
    ) -> anyhow::Result<Option<PreparedStructuralQuery<'a>>>;

    fn try_stage0_syncmer_3di_prefilter(
        ctx: &Stage1ScorerCtx<'_>,
        bypass_3di: bool,
    ) -> Option<Vec<usize>>;

    fn stage1_prefilter_3di_candidates(
        &self,
        view: &P3dPinnedIndexView<'_>,
        p1d_view: &PinnedIndexView<'_>,
        prep: &PreparedStructuralQuery<'_>,
        source_filter: P3dSourceFilter,
    ) -> Vec<usize>;

    fn stage2_align_shortlisted_candidates(
        view: &P3dPinnedIndexView<'_>,
        p1d_view: &PinnedIndexView<'_>,
        prep: &PreparedStructuralQuery<'_>,
        candidates: Vec<usize>,
        min_pct_id_3di: u8,
        limit: NonZeroU32,
    ) -> Vec<(usize, Joint3DiAlignment)>;

    fn evaluate_candidate_superposition(
        &self,
        cid: P3dChainId,
        query_atoms: Option<&[BackboneResidueAtoms]>,
        aln: &Joint3DiAlignment,
        paired_q: &mut Vec<BackboneResidueAtoms>,
        paired_t: &mut Vec<BackboneResidueAtoms>,
    ) -> anyhow::Result<(f32, Option<f32>, Option<f32>, FoldSimilarityClass)>;

    fn resolve_chain_header_and_tax(&self, chain_ord: u32) -> (String, String, Option<u32>);

    fn stage3_rank_and_assemble_hits(
        &self,
        view: &P3dPinnedIndexView<'_>,
        prep: &PreparedStructuralQuery<'_>,
        stage2_hits: Vec<(usize, Joint3DiAlignment)>,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>>;
}

impl<S: VaultStorage> StructureVaultSearchInternal for StructureVaultReader<S> {
    fn prepare_structural_query<'a>(
        &self,
        input: P3dStructuralQueryInput<'a>,
        resolved_holder: &'a mut Option<ResolvedP3dChain>,
    ) -> anyhow::Result<Option<PreparedStructuralQuery<'a>>> {
        let (query_aa, query_3di, query_frame, has_real_query_3di) = match input {
            P3dStructuralQueryInput::ByChainSelector(sel) => {
                let resolved = self.resolve_and_load_chain_by_p3d_selector(sel)?;
                let r = resolved_holder.insert(resolved);
                (
                    Cow::Borrowed(r.residues.as_slice()),
                    Cow::Borrowed(r.states_3di.as_slice()),
                    Some(&r.ensemble.state0),
                    true,
                )
            }
            P3dStructuralQueryInput::BySequenceAnd3Di {
                residues,
                states_3di,
                query_frame,
            } => (
                Cow::Borrowed(residues),
                Cow::Borrowed(states_3di),
                query_frame,
                true,
            ),
            P3dStructuralQueryInput::BySequenceOnly { residues } => {
                if residues.is_empty() {
                    return Ok(None);
                }
                let seq_hash = SeqHash64::compute(residues);
                let matched_cids = self.resolve_join(CrossTableJoinKey::BySeqHash(seq_hash));
                if let Some(&cid) = matched_cids.first()
                    && let Ok(resolved) = self.load_chain(cid)
                {
                    let r = resolved_holder.insert(resolved);
                    let q_aa = if r.residues.len() == r.states_3di.len() {
                        Cow::Borrowed(r.residues.as_slice())
                    } else {
                        Cow::Borrowed(residues)
                    };
                    (
                        q_aa,
                        Cow::Borrowed(r.states_3di.as_slice()),
                        Some(&r.ensemble.state0),
                        true,
                    )
                } else {
                    (
                        Cow::Borrowed(residues),
                        Cow::Owned(vec![State3Di::Unknown; residues.len()]),
                        None,
                        false,
                    )
                }
            }
        };

        if query_3di.is_empty() {
            return Ok(None);
        }

        let use_1d = !query_aa.is_empty();
        let (w_1d, w_3di) = match (use_1d, has_real_query_3di) {
            (true, true) => (1i32, 2i32),
            (true, false) => (2i32, 0i32),
            (false, _) => (0i32, 2i32),
        };

        Ok(Some(PreparedStructuralQuery {
            query_aa,
            query_3di,
            query_frame,
            use_1d,
            has_real_query_3di,
            w_1d,
            w_3di,
        }))
    }

    fn try_stage0_syncmer_3di_prefilter(
        ctx: &Stage1ScorerCtx<'_>,
        bypass_3di: bool,
    ) -> Option<Vec<usize>> {
        let chains = ctx.view.chains();
        let soa = ctx.view.soa_3d();
        let query_len = ctx.prep.query_3di.len();
        let cluster_idx = P3dSourceFilteredClusterIndex {
            chains,
            soa,
            source_filter: ctx.source_filter,
        };
        let mut shortlist = Vec::new();
        if ctx.prep.has_real_query_3di
            && !bypass_3di
            && let Some(syncmer_view) = ctx.view.syncmer_3di_index()
        {
            let mut query_3di_buckets = Vec::with_capacity(query_len);
            extract_open_syncmers_3di(&ctx.prep.query_3di, &mut query_3di_buckets);
            if let Some(hits_3di) = query_syncmer_shortlist_from_buckets(
                syncmer_view,
                &query_3di_buckets,
                query_len,
                &cluster_idx,
                None,
                None,
                SYNCMER_SHORTLIST_GATE,
            ) {
                shortlist.extend(hits_3di);
            }
        }
        if ctx.prep.use_1d
            && let Some(p1d_syncmer) = ctx.p1d_view.syncmer_index()
        {
            let mut query_1d_buckets = Vec::with_capacity(ctx.prep.query_aa.len());
            pvault_core::search::syncmer::extract_open_syncmers_residues(
                &ctx.prep.query_aa,
                &mut query_1d_buckets,
            );
            if let Some(shortlist_1d) = query_syncmer_shortlist_from_buckets(
                p1d_syncmer,
                &query_1d_buckets,
                ctx.prep.query_aa.len(),
                &cluster_idx,
                None,
                None,
                SYNCMER_SHORTLIST_GATE,
            ) {
                shortlist.extend(shortlist_1d);
                shortlist.sort_unstable();
                shortlist.dedup();
            }
        }
        if shortlist.is_empty() {
            return None;
        }
        let merged_sel = shortlist
            .par_chunks(64)
            .fold(
                || pvault_core::sort::TopKU64Selector::with_capacity(SHORTLIST_CAP),
                |mut sel, chunk| {
                    for &c_idx in chunk {
                        let Some(entry) = chains.get(c_idx) else {
                            continue;
                        };
                        let len = entry.span_len;
                        if len < ctx.min_len
                            || len > ctx.max_len
                            || !ctx.source_filter.accepts(soa.source(c_idx))
                        {
                            continue;
                        }
                        let Some(cur_off) = ctx.view.state3di_offset(c_idx) else {
                            continue;
                        };
                        if let Some(key) = ctx.score_chain(c_idx, len, cur_off, bypass_3di) {
                            sel.push_raw_u64(key);
                        }
                    }
                    sel
                },
            )
            .reduce(
                || pvault_core::sort::TopKU64Selector::with_capacity(SHORTLIST_CAP),
                pvault_core::sort::TopKU64Selector::merge,
            );
        let out = merged_sel.into_id_sorted_usize_vec();
        (!out.is_empty()).then_some(out)
    }

    fn stage1_prefilter_3di_candidates(
        &self,
        view: &P3dPinnedIndexView<'_>,
        p1d_view: &PinnedIndexView<'_>,
        prep: &PreparedStructuralQuery<'_>,
        source_filter: P3dSourceFilter,
    ) -> Vec<usize> {
        let chains = view.chains();
        let soa = view.soa_3d();
        if chains.len() <= SHORTLIST_CAP {
            return chains
                .iter()
                .enumerate()
                .filter(|&(idx, e)| e.span_len > 0 && source_filter.accepts(soa.source(idx)))
                .map(|(idx, _)| idx)
                .collect();
        }
        let query_len = prep.query_3di.len();
        let scorer_3di = prep
            .has_real_query_3di
            .then(|| Query3DiScorer::new(&prep.query_3di));
        let scorer_1d = prep.use_1d.then(|| QueryKmerScorer::new(&prep.query_aa));
        let (min_len, max_len) = homolog_centroid_len_bounds(query_len);
        let scorer_3di_is_short_bypass = scorer_3di
            .as_ref()
            .is_some_and(|s| matches!(s, Query3DiScorer::ShortBypass { .. }));
        let bypass_3di = query_len <= 6 || scorer_3di_is_short_bypass;

        let ctx = Stage1ScorerCtx {
            view,
            p1d_view,
            prep,
            source_filter,
            scorer_3di: scorer_3di.as_ref(),
            scorer_1d: scorer_1d.as_ref(),
            min_len,
            max_len,
            state3di_data: view.state3di_data(),
            aa_arena: p1d_view.centroid_aa_arena(),
        };

        if ((prep.has_real_query_3di && !bypass_3di) || prep.use_1d)
            && let Some(out) = Self::try_stage0_syncmer_3di_prefilter(&ctx, bypass_3di)
        {
            return out;
        }

        let state3di_cps = view.state3di_checkpoints();
        let _state3di_seq_guard = ScopedSequentialGuard::centroids(self.storage());
        let _p1d_aa_seq_guard = prep
            .use_1d
            .then(|| self.companion_p1d().scoped_sequential_centroids());
        let merged_sel = chains
            .par_chunks(STATE3DI_CHECKPOINT_STRIDE)
            .enumerate()
            .fold(
                || pvault_core::sort::TopKU64Selector::with_capacity(SHORTLIST_CAP),
                |mut sel, (cp_idx, chunk)| {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "64-bit checkpoint offset maps into 64-bit host slice index"
                    )]
                    let mut byte_off = state3di_cps.get(cp_idx).copied().unwrap_or(0) as usize;
                    let base_c_idx = cp_idx * STATE3DI_CHECKPOINT_STRIDE;

                    for (local_idx, entry) in chunk.iter().enumerate() {
                        let c_idx = base_c_idx + local_idx;
                        let len = entry.span_len;
                        let byte_len = packed_5bit_byte_len(len as usize);
                        let cur_off = byte_off;
                        byte_off += byte_len;

                        if len < min_len
                            || len > max_len
                            || !source_filter.accepts(soa.source(c_idx))
                        {
                            continue;
                        }
                        if let Some(pf_3di) = ctx.state3di_data.get(cur_off + 256..) {
                            prefetch_read_l1(pf_3di);
                        }
                        if ctx.scorer_1d.is_some()
                            && let Some(pf_aa) = ctx.aa_arena.get(cur_off + 256..)
                        {
                            prefetch_read_l1(pf_aa);
                        }
                        if let Some(key) = ctx.score_chain(c_idx, len, cur_off, bypass_3di) {
                            sel.push_raw_u64(key);
                        }
                    }
                    sel
                },
            )
            .reduce(
                || pvault_core::sort::TopKU64Selector::with_capacity(SHORTLIST_CAP),
                pvault_core::sort::TopKU64Selector::merge,
            );

        merged_sel.into_id_sorted_usize_vec()
    }

    fn stage2_align_shortlisted_candidates(
        view: &P3dPinnedIndexView<'_>,
        p1d_view: &PinnedIndexView<'_>,
        prep: &PreparedStructuralQuery<'_>,
        candidates: Vec<usize>,
        min_pct_id_3di: u8,
        limit: NonZeroU32,
    ) -> Vec<(usize, Joint3DiAlignment)> {
        // Stage 2: Parallel score-only joint 1D + 3Di affine-gap DP over shortlisted candidates
        // (zero Section 5 I/O, zero `scratch.trace` writes, and zero per-candidate heap allocations)
        let mut scored_candidates: Vec<(usize, JointDpScore)> = candidates
            .into_par_iter()
            .filter_map(|c_idx| {
                with_tls_aligner_scratch(|scratch| {
                    unpack_candidate_into_scratch(view, p1d_view, c_idx, prep.use_1d, scratch)?;
                    let dp_score = score_joint_1d_3di_scratch_targets(
                        &prep.query_aa,
                        &prep.query_3di,
                        prep.w_1d,
                        prep.w_3di,
                        scratch,
                    )?;
                    if dp_score.0 <= 0 && min_pct_id_3di > 0 {
                        return None;
                    }
                    Some((c_idx, dp_score))
                })
            })
            .collect();

        scored_candidates.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let cap = (limit.get().clamp(1, 128)) as usize;
        let mut stage2_hits: Vec<(usize, Joint3DiAlignment)> =
            Vec::with_capacity(cap.min(scored_candidates.len()));
        with_tls_aligner_scratch(|trace_scratch| {
            for (c_idx, _dp_score) in scored_candidates {
                if stage2_hits.len() >= cap {
                    break;
                }
                if unpack_candidate_into_scratch(view, p1d_view, c_idx, prep.use_1d, trace_scratch)
                    .is_none()
                {
                    continue;
                }
                let aln = align_joint_1d_3di_scratch_targets(
                    &prep.query_aa,
                    &prep.query_3di,
                    prep.w_1d,
                    prep.w_3di,
                    trace_scratch,
                );
                if min_pct_id_3di > 0
                    && aln.pct_id_3di < min_pct_id_3di
                    && aln.pct_id_1d < min_pct_id_3di
                {
                    continue;
                }
                if aln.score <= 0 && min_pct_id_3di > 0 {
                    continue;
                }
                stage2_hits.push((c_idx, aln));
            }
        });
        stage2_hits
    }

    fn evaluate_candidate_superposition(
        &self,
        cid: P3dChainId,
        query_atoms: Option<&[BackboneResidueAtoms]>,
        aln: &Joint3DiAlignment,
        paired_q: &mut Vec<BackboneResidueAtoms>,
        paired_t: &mut Vec<BackboneResidueAtoms>,
    ) -> anyhow::Result<(f32, Option<f32>, Option<f32>, FoldSimilarityClass)> {
        if let Some(q_atoms) = query_atoms
            && aln.aligned_pairs.len() >= 3
            && let Ok((t_frame, _, _)) = self.load_state0_frame(cid)
            && let Ok(t_res) = self.unpack_chain_residues(cid)
            && t_res.len() == t_frame.len()
        {
            let t_atoms = t_frame.reconstruct_full(&t_res)?;
            paired_q.clear();
            paired_t.clear();
            paired_q.reserve(aln.aligned_pairs.len());
            paired_t.reserve(aln.aligned_pairs.len());
            for &(qp, tp) in &aln.aligned_pairs {
                if let (Some(&qa), Some(&ta)) =
                    (q_atoms.get(usize::from(qp)), t_atoms.get(usize::from(tp)))
                {
                    paired_q.push(qa);
                    paired_t.push(ta);
                }
            }
            if paired_q.len() >= 3 {
                let tm_res = compute_kabsch_tm_score_normalized(paired_q, paired_t, t_atoms.len());
                let lddt_res = compute_ca_lddt_normalized(
                    q_atoms,
                    &t_atoms,
                    &aln.aligned_pairs,
                    LddtInclusionRadius::default(),
                );
                return Ok((
                    tm_res.tm_score,
                    Some(tm_res.superposed_rmsd),
                    Some(lddt_res.global_lddt),
                    tm_res.fold_class,
                ));
            }
        }
        let est_tm = estimate_alignment_tm_score(aln.pct_id_3di, aln.cov_query, aln.cov_target);
        Ok((
            est_tm,
            None,
            None,
            FoldSimilarityClass::from_tm_score(est_tm),
        ))
    }

    fn resolve_chain_header_and_tax(&self, chain_ord: u32) -> (String, String, Option<u32>) {
        if let Some(seq_id) = SeqId::new(chain_ord) {
            let (acc, desc) = self
                .metadata()
                .get_header(seq_id)
                .unwrap_or_else(|_| (format!("chain_{chain_ord}"), String::new()));
            let tid = self.metadata().seq_tax_id(seq_id).map(TaxId::get);
            (acc, desc, tid)
        } else {
            (format!("chain_{chain_ord}"), String::new(), None)
        }
    }

    fn stage3_rank_and_assemble_hits(
        &self,
        view: &P3dPinnedIndexView<'_>,
        prep: &PreparedStructuralQuery<'_>,
        stage2_hits: Vec<(usize, Joint3DiAlignment)>,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
        let chains = view.chains();
        let confs = view.confs();
        let query_atoms: Option<Vec<BackboneResidueAtoms>> = prep.query_frame.and_then(|qf| {
            (prep.query_aa.len() == qf.len())
                .then(|| qf.reconstruct_full(&prep.query_aa).ok())
                .flatten()
        });

        if query_atoms.is_some() && !stage2_hits.is_empty() {
            let mut prefetch_extents: Vec<ByteExtent> = stage2_hits
                .iter()
                .filter(|(_, aln)| aln.aligned_pairs.len() >= 3)
                .filter_map(|&(c_idx, _)| {
                    confs
                        .get(chains[c_idx].first_conf_id as usize)
                        .and_then(RawConformationEntry::frame_extent)
                })
                .collect();
            prefetch_extents.sort_unstable_by_key(|ext| ext.offset);
            let _ = self.storage().fetch_extents(&prefetch_extents);
        }

        let query_len_u16 = u16::try_from(prep.query_3di.len()).unwrap_or(u16::MAX);
        let db_total_residues = view.header().num_chains.max(1).saturating_mul(300);
        let weight_denom = (prep.w_1d + prep.w_3di).max(1);
        let mut results = Vec::with_capacity(stage2_hits.len());
        let mut paired_q = Vec::new();
        let mut paired_t = Vec::new();

        for (c_idx, aln) in stage2_hits {
            #[expect(clippy::cast_possible_truncation, reason = "chain ordinal fits in u32")]
            let chain_ord = c_idx as u32;
            let Some(cid) = P3dChainId::new(chain_ord) else {
                continue;
            };
            let entry = &chains[c_idx];
            let norm_score = (aln.score / weight_denom).max(1);
            let ka = compute_karlin_altschul_stats(
                norm_score,
                query_len_u16,
                entry.span_len,
                db_total_residues,
            );

            let soa = view.soa_3d();
            let prov =
                resolve_chain_dto_provenance(&soa, c_idx, confs.get(entry.first_conf_id as usize));

            let (tm_score, superposed_rmsd_angstroms, lddt, fold_class) = self
                .evaluate_candidate_superposition(
                    cid,
                    query_atoms.as_deref(),
                    &aln,
                    &mut paired_q,
                    &mut paired_t,
                )?;
            let (accession, description, tax_id) = self.resolve_chain_header_and_tax(chain_ord);
            let secondary_accession = self.secondary_accession(cid).map(str::to_owned);

            results.push(P3dStructuralSearchHitDto {
                chain_id: chain_ord,
                accession,
                secondary_accession,
                description,
                tax_id,
                span_len: entry.span_len,
                mean_plddt: prov.mean_plddt,
                mean_b_factor: prov.mean_b_factor,
                resolution_angstroms: prov.resolution_angstroms,
                source: prov.source_label,
                license: prov.license_label,
                alignment_score: aln.score,
                bit_score: ka.bit_score,
                e_value: ka.e_value,
                pct_id_1d: aln.pct_id_1d,
                pct_id_3di: aln.pct_id_3di,
                cov_query: aln.cov_query,
                cov_target: aln.cov_target,
                query_start: aln.query_start,
                query_end: aln.query_end,
                target_start: aln.target_start,
                target_end: aln.target_end,
                cigar: aln.cigar,
                tm_score,
                superposed_rmsd_angstroms,
                lddt,
                fold_similarity_class: fold_class.as_str().to_owned(),
            });
        }

        pvault_core::sort::sort_by_u64_key_with_tie_break_in_place(
            &mut results,
            |h| {
                let tm = h.tm_score.max(0.0);
                let tm_bits = if tm.is_finite() { tm.to_bits() } else { 0 };
                let align_desc = !(h.alignment_score.cast_unsigned() ^ 0x8000_0000);
                (u64::from(!tm_bits) << 32) | u64::from(align_desc)
            },
            |a, b| a.chain_id.cmp(&b.chain_id),
        );

        Ok(results)
    }
}

impl<S: VaultStorage> StructureVaultSearchExt for StructureVaultReader<S> {
    fn search_3di_homologs(
        &self,
        input: P3dStructuralQueryInput<'_>,
        min_pct_id_3di: u8,
        limit: NonZeroU32,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
        self.search_3di_homologs_with_filter(
            input,
            min_pct_id_3di,
            limit,
            P3dSourceFilter::AllSources,
        )
    }

    fn search_3di_homologs_with_filter(
        &self,
        input: P3dStructuralQueryInput<'_>,
        min_pct_id_3di: u8,
        limit: NonZeroU32,
        source_filter: P3dSourceFilter,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
        let view = self.index_view();
        if view.chains().is_empty() {
            return Ok(Vec::new());
        }

        let mut resolved_chain_holder: Option<ResolvedP3dChain> = None;
        let Some(prep) = self.prepare_structural_query(input, &mut resolved_chain_holder)? else {
            return Ok(Vec::new());
        };

        let p1d_view = self.companion_p1d().index_view();
        let candidates =
            self.stage1_prefilter_3di_candidates(&view, &p1d_view, &prep, source_filter);
        let stage2_hits = Self::stage2_align_shortlisted_candidates(
            &view,
            &p1d_view,
            &prep,
            candidates,
            min_pct_id_3di,
            limit,
        );
        self.stage3_rank_and_assemble_hits(&view, &prep, stage2_hits)
    }

    fn query_1d_syncmer_candidates(
        &self,
        query_residues: &[Residue],
        source_filter: P3dSourceFilter,
        max_candidates: usize,
    ) -> Vec<P3dChainId> {
        if query_residues.is_empty() || max_candidates == 0 {
            return Vec::new();
        }
        let view = self.index_view();
        let chains = view.chains();
        let soa = view.soa_3d();
        let p1d_view = self.companion_p1d().index_view();
        let Some(p1d_syncmer) = p1d_view.syncmer_index() else {
            return Vec::new();
        };
        let cluster_idx = P3dSourceFilteredClusterIndex {
            chains,
            soa,
            source_filter,
        };
        let mut query_1d_buckets = Vec::with_capacity(query_residues.len());
        pvault_core::search::syncmer::extract_open_syncmers_residues(
            query_residues,
            &mut query_1d_buckets,
        );
        let Some(shortlist) = query_syncmer_shortlist_from_buckets(
            p1d_syncmer,
            &query_1d_buckets,
            query_residues.len(),
            &cluster_idx,
            None,
            None,
            max_candidates.clamp(16, SYNCMER_SHORTLIST_GATE),
        ) else {
            return Vec::new();
        };
        shortlist
            .into_iter()
            .filter_map(|c_idx| {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "chain ordinal c_idx fits in u32"
                )]
                P3dChainId::new(c_idx as u32)
            })
            .take(max_candidates)
            .collect()
    }

    fn evaluate_direct_template_candidates(
        &self,
        query_residues: &[Residue],
        candidate_cids: &[P3dChainId],
    ) -> Vec<P3dStructuralSearchHitDto> {
        self.evaluate_direct_template_candidates_with_3di(query_residues, None, candidate_cids)
    }

    fn evaluate_direct_template_candidates_with_3di(
        &self,
        query_residues: &[Residue],
        query_3di: Option<&[State3Di]>,
        candidate_cids: &[P3dChainId],
    ) -> Vec<P3dStructuralSearchHitDto> {
        if query_residues.is_empty() || candidate_cids.is_empty() {
            return Vec::new();
        }
        let view = self.index_view();
        let soa = view.soa_3d();
        let chains = view.chains();
        let confs = view.confs();
        let db_total_residues = view.header().num_chains.max(1).saturating_mul(300);
        let query_len_u16 = u16::try_from(query_residues.len()).unwrap_or(u16::MAX);
        let has_real_3di = query_3di.is_some_and(|s| s.len() == query_residues.len());
        let fallback_3di;
        let active_query_3di: &[State3Di] = if let Some(s3di) = query_3di
            && s3di.len() == query_residues.len()
        {
            s3di
        } else {
            fallback_3di = vec![State3Di::Unknown; query_residues.len()];
            &fallback_3di
        };
        let mut out = Vec::with_capacity(candidate_cids.len());

        with_tls_aligner_scratch(|scratch| {
            for &cid in candidate_cids {
                let chain_ord = cid.get();
                let Some(entry) = chains.get(chain_ord as usize) else {
                    continue;
                };
                let Ok(target_3di) = self.unpack_chain_3di(cid) else {
                    continue;
                };
                if target_3di.is_empty() {
                    continue;
                }
                let target_aa = self.unpack_chain_residues(cid).unwrap_or_default();
                let (w_1d, w_3di) = match (!target_aa.is_empty(), has_real_3di) {
                    (true, true) => (1i32, 2i32),
                    (true, false) => (2i32, 0i32),
                    (false, _) => (0i32, 2i32),
                };
                let weight_denom = (w_1d + w_3di).max(1);
                let aln = align_joint_1d_3di_into_scratch(
                    query_residues,
                    active_query_3di,
                    &target_aa,
                    &target_3di,
                    w_1d,
                    w_3di,
                    scratch,
                );
                let norm_score = (aln.score / weight_denom).max(1);
                let ka = compute_karlin_altschul_stats(
                    norm_score,
                    query_len_u16,
                    entry.span_len,
                    db_total_residues,
                );
                let c_idx = chain_ord as usize;
                let prov = resolve_chain_dto_provenance(
                    &soa,
                    c_idx,
                    confs.get(entry.first_conf_id as usize),
                );
                let eff_pct = aln.pct_id_1d.max(aln.pct_id_3di);
                let est_tm = estimate_alignment_tm_score(eff_pct, aln.cov_query, aln.cov_target);
                let fold_class = FoldSimilarityClass::from_tm_score(est_tm);
                let (accession, description, tax_id) = self.resolve_chain_header_and_tax(chain_ord);

                out.push(P3dStructuralSearchHitDto {
                    chain_id: chain_ord,
                    accession,
                    secondary_accession: self.secondary_accession(cid).map(str::to_owned),
                    description,
                    tax_id,
                    span_len: entry.span_len,
                    mean_plddt: prov.mean_plddt,
                    mean_b_factor: prov.mean_b_factor,
                    resolution_angstroms: prov.resolution_angstroms,
                    source: prov.source_label,
                    license: prov.license_label,
                    alignment_score: aln.score,
                    bit_score: ka.bit_score,
                    e_value: ka.e_value,
                    pct_id_1d: aln.pct_id_1d,
                    pct_id_3di: aln.pct_id_3di,
                    cov_query: aln.cov_query,
                    cov_target: aln.cov_target,
                    query_start: aln.query_start,
                    query_end: aln.query_end,
                    target_start: aln.target_start,
                    target_end: aln.target_end,
                    cigar: aln.cigar,
                    tm_score: est_tm,
                    superposed_rmsd_angstroms: None,
                    lddt: None,
                    fold_similarity_class: fold_class.as_str().to_owned(),
                });
            }
        });
        out
    }
}
