//! Single-Chain Dual-Track 3D `.p3d` / AFDB Template Resolution & Candidate Ranking.

use crate::chain_eval::frames::{
    is_low_complexity_sequence, is_unmodeled_or_low_complexity_p3d_chain_with_table,
    is_unmodeled_or_low_complexity_p3d_template,
};
use crate::projection::{AtomConstructProjection, ProjectedIdentityCoverage};
use crate::surface_and_rescue::{
    AfdbDisorderTrack, DualTrackTemplateResolveSpec, ResolvedDualTrackTemplates,
};
use pvault_3d::PerResidue3dQuality;
use pvault_core::biophysics::{
    CleavageEvalOptions, ConstructCompartmentIntent, SignalPeptideOverride,
    evaluate_cleavage_and_mature_profile_with_options,
};
use pvault_core::types::{
    CanonicalSpan0, ClusterId, Construct, P3dChainId, PolymerGapRun, PolypeptideSlice, Residue,
    StructureSource,
};
use pvault_query::service::VaultService;
use pvault_query::service::colabfold::template_resolver::{
    SeqHashProbePolicy, for_each_seq_hash_p3d_candidate,
};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_query::service::structure3d::{
    AfdbDisorderRankKey, StructuralAccuracyTier, TemplateRankKey, TemplateRankingPolicy,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{
    AccessionDomainQuery, AfdbModelSelector, CrossTableJoinKey, LocalP3dMmapStorage,
    P3dChainSelector, P3dStructuralSearchHitDto, StructureVaultReader,
};

const MAX_EXP_PROMOTION_CANDIDATES: usize = 8;
/// Bounded WT-seek scan cap (`<= 32` distinct `(seq_hash64, span_len)` sequences) used strictly
/// while the incumbent is not yet a `100%`-WT experimental crystal (`INV-CORE-CANDIDATE-NO-STARVE-2`).
const MAX_EXP_PROMOTION_CANDIDATES_WT_SEEK: usize = 32;
const MAX_AFDB_DISORDER_CANDIDATE_LOADS: usize = 2;

/// Closed 3-state FASTA header 3D template pinning classification (`INV-3D-TEMPLATE-TIER-RANK-1`,
/// `INV-PR1-TEMPLATE-AUTHORITY-1`, `INV-PR1-COHERENCE-FIREWALL-5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum HeaderTemplatePin {
    /// `UniProt` accession/entry or arbitrary construct label; participates in unified tiered ranking.
    Unpinned = 0,
    /// Explicit `AlphaFold` selector (e.g., `AF-P01308-F1`).
    ExplicitAfdb = 1,
    /// Explicit `.p3d` chain ID (`chain_42`) or 4-character PDB chain (`2KQP_A`, `1BTL_A`).
    ExplicitChainOrPdb = 2,
}

const _: () = assert!(core::mem::size_of::<Option<HeaderTemplatePin>>() == 1);

fn is_explicit_pdb_chain_token(tok: &str) -> bool {
    let trimmed = tok
        .trim()
        .strip_prefix("pdb|")
        .or_else(|| tok.trim().strip_prefix("PDB|"))
        .unwrap_or_else(|| tok.trim());
    let base = trimmed.split('/').next().unwrap_or(trimmed);
    let Some((stem, chain)) = base.split_once('_') else {
        return false;
    };
    let sb = stem.as_bytes();
    sb.len() == 4
        && sb[0].is_ascii_digit()
        && sb[0] != b'0'
        && sb.iter().all(u8::is_ascii_alphanumeric)
        && !chain.is_empty()
        && chain.len() <= 4
        && chain.as_bytes().iter().all(u8::is_ascii_alphanumeric)
}

impl HeaderTemplatePin {
    pub(crate) fn classify(header: &str) -> (Self, Option<&str>) {
        let Some(tok) = header.split_whitespace().next() else {
            return (Self::Unpinned, None);
        };
        if AfdbModelSelector::parse(tok).is_some() {
            return (Self::ExplicitAfdb, Some(tok));
        }
        let is_explicit_chain_id = tok
            .get(..6)
            .is_some_and(|p| p.eq_ignore_ascii_case("chain_"))
            && matches!(
                P3dChainSelector::parse(tok),
                Some(P3dChainSelector::ByChainId(_))
            );
        if is_explicit_chain_id || is_explicit_pdb_chain_token(tok) {
            return (Self::ExplicitChainOrPdb, Some(tok));
        }
        (Self::Unpinned, Some(tok))
    }
}

/// Resolves the 0-based post-signal-peptide start index (`0` when absent or curated negative)
/// honoring N-terminal cassette tags such as `13-aa MGSSHHHHHHSSG` ahead of a buried signal
/// peptide (`INV-3D-TEMPLATE-TIER-RANK-1`, `INV-AUDIT-PARITY-3`).
pub(super) fn resolve_cassette_aware_sp_cleavage_pos(
    construct_slice: PolypeptideSlice<'_>,
    sp_override: SignalPeptideOverride,
) -> usize {
    if matches!(
        sp_override,
        SignalPeptideOverride::Curated {
            has_signal_peptide: false,
            ..
        }
    ) || !construct_slice.termini().has_intact_n_term()
    {
        return 0;
    }
    if let Some(sp_end) =
        pvault_core::biophysics::resolve_construct_sp_cleavage_end(construct_slice, sp_override)
    {
        return usize::from(sp_end);
    }
    let cleavage = evaluate_cleavage_and_mature_profile_with_options(
        construct_slice,
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions {
            sp_override,
            ..CleavageEvalOptions::default()
        },
    );
    let residues = construct_slice.residues();
    let Some(core_span) = cleavage.target_core_span else {
        return 0;
    };
    let core_s0 = usize::from(core_span.start_1based().saturating_sub(1));
    if core_s0 == 0 || core_s0 >= residues.len() {
        return 0;
    }
    let Some(sp_rel) = pvault_core::biophysics::resolve_construct_sp_cleavage_end(
        PolypeptideSlice::full_length(&residues[core_s0..]),
        SignalPeptideOverride::Predicted,
    ) else {
        return 0;
    };
    core_s0
        .saturating_add(usize::from(sp_rel))
        .min(residues.len())
}

/// Computes dimensionally homogeneous post-SP effective coverage for a Stage-5 structural hit.
fn structural_hit_effective_cov_pct(
    hit: &P3dStructuralSearchHitDto,
    construct_len: usize,
    sp_cleavage_pos: usize,
    is_experimental: bool,
) -> u8 {
    let raw_cov = hit.cov_query.min(100);
    let mature_len = construct_len.saturating_sub(sp_cleavage_pos);
    if !is_experimental || sp_cleavage_pos == 0 || mature_len == 0 || raw_cov < 50 {
        return raw_cov;
    }
    let q_s = usize::from(hit.query_span.start_1based());
    let q_e = usize::from(hit.query_span.end_1based());
    let mat_s = sp_cleavage_pos.saturating_add(1);
    let mat_e = construct_len;
    let overlap = if q_e >= mat_s && mat_e >= q_s {
        q_e.min(mat_e) - q_s.max(mat_s) + 1
    } else {
        0
    };
    let mature_aligned = overlap.min(hit.aln_len as usize);
    let mature_cov =
        u8::try_from(((mature_aligned.saturating_mul(100)) / mature_len).min(100)).unwrap_or(100);
    raw_cov.max(mature_cov)
}

fn optimistic_exp_cov_pct(span_len: u16, construct_len: usize, sp_cleavage_pos: usize) -> u8 {
    if construct_len == 0 {
        return 0;
    }
    let s = usize::from(span_len);
    let raw = u8::try_from(((s.min(construct_len).saturating_mul(100)) / construct_len).min(100))
        .unwrap_or(100);
    let mature_len = construct_len.saturating_sub(sp_cleavage_pos);
    if sp_cleavage_pos > 0 && mature_len > 0 && raw >= 50 {
        let mature = u8::try_from(((s.min(mature_len).saturating_mul(100)) / mature_len).min(100))
            .unwrap_or(100);
        raw.max(mature)
    } else {
        raw
    }
}

#[inline]
pub(crate) fn exact_target_cov_pct(aligned_pairs: usize, template_atom_len: usize) -> u8 {
    if template_atom_len == 0 {
        return 0;
    }
    u8::try_from((aligned_pairs.saturating_mul(100) / template_atom_len).min(100)).unwrap_or(100)
}

#[inline]
pub(crate) fn compute_template_rank_key(
    p3d_ctx: &PrecomputedCluster3d,
    cov: ProjectedIdentityCoverage,
    p3d_view: Option<&pvault_storage::p3d::P3dPinnedIndexView<'_>>,
    policy: Option<TemplateRankingPolicy<'_>>,
) -> TemplateRankKey {
    let is_exp = p3d_ctx
        .resolved_3d
        .structure_source
        .is_some_and(StructureSource::is_experimental);
    let cov_target_pct = exact_target_cov_pct(cov.aligned_pairs, p3d_ctx.unsliced_atom_len());
    let aligned_aa = u16::try_from(cov.aligned_pairs).unwrap_or(u16::MAX);
    let base = TemplateRankKey::from_precomputed_3d(
        p3d_ctx,
        cov.pct_id_1d,
        aligned_aa,
        cov.effective_cov_pct(is_exp),
        cov_target_pct,
    );
    match (p3d_ctx.p3d_chain_id(), p3d_view) {
        (Some(cid), Some(v)) => base.with_optional_ranking_policy_in_view(cid, v, policy),
        (Some(cid), None) => base.with_optional_ranking_policy(cid, policy),
        (None, _) => base,
    }
}

fn evaluate_precomputed_rank_key(
    p3d_ctx: &PrecomputedCluster3d,
    construct_residues: &[Residue],
    sp_cleavage_pos: usize,
    policy: Option<TemplateRankingPolicy<'_>>,
) -> TemplateRankKey {
    let proj = AtomConstructProjection::<Construct>::build(p3d_ctx, construct_residues);
    let cov = proj.projected_identity_and_coverage(
        p3d_ctx.active_3d_residues(),
        construct_residues,
        sp_cleavage_pos,
    );
    compute_template_rank_key(p3d_ctx, cov, None, policy)
}

struct ProjectedPromotionEval {
    rank_key: Option<TemplateRankKey>,
    cov: ProjectedIdentityCoverage,
}

/// Single-pass construct-to-template Gotoh projection returning the projection and identity/coverage
/// stats alongside `rank_key: Some(...)` iff the primary construct homology floor (`>= 50%`
/// coverage, `>= 40%` 1D identity) is met (`INV-3D-TEMPLATE-TIER-RANK-1`, `AUDIT-KI-06`).
///
/// Retaining the projection when `rank_key` is `None` lets `promote_best_experimental_candidate`
/// cache qualifying sub-50%-coverage mature PDB templates (`>= 80%` ID, `>= 40` aligned pairs)
/// without duplicate decoding or blacklisting them in `decoded_exp_cids`.
fn project_precomputed_for_promotion_with_view(
    p3d_ctx: &PrecomputedCluster3d,
    construct_residues: &[Residue],
    sp_cleavage_pos: usize,
    p3d_view: Option<&pvault_storage::p3d::P3dPinnedIndexView<'_>>,
    policy: Option<TemplateRankingPolicy<'_>>,
) -> Option<ProjectedPromotionEval> {
    if is_unmodeled_or_low_complexity_p3d_template(p3d_ctx) {
        return None;
    }
    let proj = AtomConstructProjection::<Construct>::build(p3d_ctx, construct_residues);
    let cov = proj.projected_identity_and_coverage(
        p3d_ctx.active_3d_residues(),
        construct_residues,
        sp_cleavage_pos,
    );
    let rank_key = cov
        .meets_construct_homology(construct_residues.len())
        .then(|| compute_template_rank_key(p3d_ctx, cov, p3d_view, policy));
    Some(ProjectedPromotionEval { rank_key, cov })
}

fn project_precomputed_for_promotion(
    p3d_ctx: &PrecomputedCluster3d,
    construct_residues: &[Residue],
    sp_cleavage_pos: usize,
    policy: Option<TemplateRankingPolicy<'_>>,
) -> Option<ProjectedPromotionEval> {
    project_precomputed_for_promotion_with_view(
        p3d_ctx,
        construct_residues,
        sp_cleavage_pos,
        None,
        policy,
    )
}

/// Mature-coverage-first total-order rank key for secondary experimental PDB corroboration
pub(super) fn validate_afdb_disorder_candidate_arc(
    loaded: std::sync::Arc<PrecomputedCluster3d>,
    construct_residues: &[Residue],
) -> Option<AfdbDisorderTrack> {
    if is_unmodeled_or_low_complexity_p3d_template(&loaded) {
        return None;
    }
    if loaded
        .resolved_3d
        .structure_source
        .is_some_and(StructureSource::is_experimental)
    {
        return None;
    }
    if !matches!(
        loaded.quality_track(),
        PerResidue3dQuality::PredictedPlddt(_)
    ) {
        return None;
    }
    let proj = AtomConstructProjection::build(&loaded, construct_residues);
    let cov =
        proj.projected_identity_and_coverage(loaded.active_3d_residues(), construct_residues, 0);
    if !cov.meets_afdb_disorder_gate(construct_residues.len()) {
        return None;
    }
    Some(AfdbDisorderTrack {
        p3d: loaded,
        projection: proj,
    })
}

pub(super) fn precomputed_template_matches_pdb_id(
    p3d_ctx: &PrecomputedCluster3d,
    pdb_id: &str,
) -> bool {
    let Some(acc) = p3d_ctx.resolved_3d.primary_accession.as_deref() else {
        return false;
    };
    let cid_raw = p3d_ctx.p3d_chain_id().map_or(0, P3dChainId::get);
    let stem = pvault_query::service::colabfold::normalize_colabfold_template_id(acc, cid_raw);
    stem.len() == 4 && stem.eq_ignore_ascii_case(pdb_id)
}

fn push_unique_expanded_probes<'a>(raw: &'a str, out: &mut Vec<&'a str>) {
    let mut push = |tok: &'a str| {
        let t = tok.trim();
        if !t.is_empty() && !out.iter().any(|ex| ex.eq_ignore_ascii_case(t)) {
            out.push(t);
        }
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    for probe in AccessionDomainQuery::parse(trimmed).join_probes() {
        push(probe);
    }
    if let Some(af) = AfdbModelSelector::parse(trimmed) {
        push(af.ac);
    }
}

fn push_accession_probes_for_template<'a>(
    p3d_ctx: &'a PrecomputedCluster3d,
    out: &mut Vec<&'a str>,
) {
    if let Some(sec) = p3d_ctx.resolved_3d.secondary_accession.as_deref() {
        push_unique_expanded_probes(sec, out);
    }
    if let Some(prim) = p3d_ctx.resolved_3d.primary_accession.as_deref() {
        push_unique_expanded_probes(prim, out);
    }
}

fn for_each_by_accession_uncertified_cid(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    template: &PrecomputedCluster3d,
    is_certified: impl Fn(P3dChainId) -> bool,
    mut f: impl FnMut(P3dChainId),
) {
    let mut probes = Vec::new();
    push_accession_probes_for_template(template, &mut probes);
    for probe in probes {
        for cid in p3d.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
            if !is_certified(cid) {
                f(cid);
            }
        }
    }
}

fn for_each_accession_join_chain(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    raw_probe: &str,
    mut f: impl FnMut(P3dChainId),
) {
    let mut probes = Vec::new();
    push_unique_expanded_probes(raw_probe, &mut probes);
    for probe in probes {
        for cid in p3d.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
            f(cid);
        }
    }
}

/// Proper chimeric sub-range slice descriptor from a `.p3djoin` entry (`INV-W12-DISULFIDE-SSOT-TWILIGHT-3`, `P0-3a`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct P3dJoinSliceSpec {
    chain_start_0based: u16,
    chain_atom_len: u16,
}

/// Unpinned experimental template promotion candidates partitioned into certified
/// (`.p3djoin` / Stage-5 homology-verified) vs. unverified `ByAccession` fallback lists.
/// Candidate pair separating best-first heuristic ordering (`sort_key`) from a strict mathematical
/// lower-bound key (`lb_key <= exact_key`) for branch-and-bound pruning (`P0-3a`).
#[derive(Copy, Clone)]
struct RankedExpCandidate {
    cid: P3dChainId,
    join_slice: Option<P3dJoinSliceSpec>,
    sort_key: TemplateRankKey,
    lb_key: TemplateRankKey,
}

struct PartitionedExpCandidates {
    certified: Vec<RankedExpCandidate>,
    unverified: Vec<RankedExpCandidate>,
}

fn rank_stage5_structural_hit(
    h: &P3dStructuralSearchHitDto,
    p3d_view: Option<&pvault_storage::p3d::P3dPinnedIndexView<'_>>,
    construct_len: usize,
    sp_cleavage_pos: usize,
    policy: Option<TemplateRankingPolicy<'_>>,
) -> (TemplateRankKey, TemplateRankKey) {
    let construct_len_u32 = u32::try_from(construct_len).unwrap_or(u32::MAX);
    let construct_len_u16 = u16::try_from(construct_len).unwrap_or(u16::MAX);
    let view_cid =
        p3d_view.and_then(|v| P3dChainId::new(h.chain_id).filter(|&c| v.chain_entry(c).is_some()));
    let is_exp = p3d_view
        .and_then(|v| view_cid.and_then(|c| v.soa_3d().source(c.get() as usize)))
        .map_or_else(
            || StructureSource::is_experimental_label(&h.source),
            StructureSource::is_experimental,
        );
    let eff_cov = structural_hit_effective_cov_pct(h, construct_len, sp_cleavage_pos, is_exp);
    let aligned_aa = u16::try_from(h.aln_len).unwrap_or(u16::MAX);
    let mut sort_key =
        TemplateRankKey::from_structural_hit(h, p3d_view, aligned_aa, eff_cov, h.cov_target);
    let mut lb_key = if let (Some(v), Some(cid)) = (p3d_view, view_cid) {
        sort_key = sort_key.with_optional_ranking_policy_in_view(cid, v, policy);
        let span_len = v.chain_entry(cid).map_or(0, |e| e.span_len);
        let opt_aligned = span_len.min(construct_len_u16).max(aligned_aa);
        let lb_eff_cov = optimistic_exp_cov_pct(span_len, construct_len, sp_cleavage_pos);
        let lb_cov_target = pvault_query::service::structure3d::optimistic_target_cov_pct(
            u32::from(span_len),
            construct_len_u32,
        );
        sort_key.with_coverage_and_identity(100, opt_aligned, lb_eff_cov, lb_cov_target)
    } else {
        if let Some(cid) = view_cid {
            sort_key = sort_key.with_optional_ranking_policy(cid, policy);
        }
        let target_span_len = u32::from(h.target_span.len_u16());
        let opt_t = pvault_query::service::structure3d::optimistic_target_cov_pct(
            target_span_len,
            construct_len_u32,
        );
        TemplateRankKey::from_structural_hit(
            h,
            None,
            construct_len_u16,
            100,
            opt_t.max(h.cov_target),
        )
        .with_coverage_and_identity(100, construct_len_u16, 100, opt_t.max(h.cov_target))
    };
    lb_key.neg_tm_milli = sort_key.neg_tm_milli;
    (sort_key, lb_key)
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_stage5_structural_3d_fallback(
        self,
        chain_residues: &[Residue],
        structural_hits: &[P3dStructuralSearchHitDto],
        sp_cleavage_pos: usize,
        policy: Option<TemplateRankingPolicy<'_>>,
    ) -> Option<(PrecomputedCluster3d, TemplateRankKey)> {
        let p3d_view = self.structure_vault().map(|p| p.index_view());
        let construct_len = chain_residues.len();
        let mut eligible: Vec<(&P3dStructuralSearchHitDto, TemplateRankKey, TemplateRankKey)> =
            structural_hits
                .iter()
                .filter(|h| h.pct_id_1d >= 40 && h.cov_query >= 50)
                .map(|h| {
                    let (sort_key, lb_key) = rank_stage5_structural_hit(
                        h,
                        p3d_view.as_ref(),
                        construct_len,
                        sp_cleavage_pos,
                        policy,
                    );
                    (h, sort_key, lb_key)
                })
                .collect();
        if eligible.is_empty() {
            return None;
        }
        eligible.sort_unstable_by_key(|&(_, sort_key, _)| sort_key);
        let packed_table = self
            .structure_vault()
            .and_then(|p3d| p3d.packed_residue_table());
        let mut best: Option<(PrecomputedCluster3d, TemplateRankKey)> = None;
        for (hit, sort_key, lb_key) in eligible.into_iter().take(MAX_EXP_PROMOTION_CANDIDATES) {
            if best.as_ref().is_some_and(|(_, bk)| lb_key >= *bk) {
                continue;
            }
            let Some(p3d_cid) = P3dChainId::new(hit.chain_id) else {
                continue;
            };
            if is_unmodeled_or_low_complexity_p3d_chain_with_table(packed_table.as_ref(), p3d_cid) {
                continue;
            }
            let Some(loaded) = self.load_p3d_chain_as_precomputed(p3d_cid) else {
                continue;
            };
            let Some(mut exact_key) =
                project_precomputed_for_promotion(&loaded, chain_residues, sp_cleavage_pos, policy)
                    .and_then(|v| v.rank_key)
            else {
                continue;
            };
            exact_key.neg_tm_milli = sort_key.neg_tm_milli;
            if best.as_ref().is_none_or(|(_, bk)| exact_key < *bk) {
                best = Some((loaded, exact_key));
            }
        }
        best
    }

    fn collect_large_experimental_domain_candidates(
        self,
        spec: &DualTrackTemplateResolveSpec<'_>,
        p3d_view: &pvault_storage::p3d::P3dPinnedIndexView<'_>,
        sp_cleavage_pos: usize,
        policy: Option<TemplateRankingPolicy<'_>>,
    ) -> Vec<(P3dChainId, Option<u16>)> {
        const MIN_LARGE_EXP_DOMAIN_AA_U16: u16 = 100;
        const MIN_LARGE_EXP_DOMAIN_AA_U32: u32 = 100;

        let construct_len = spec.construct_slice.len();
        let mut candidates: Vec<(P3dChainId, u16, u16, Option<u16>)> = Vec::new();
        for h in spec.structural_hits {
            if h.pct_id_1d >= 50
                && h.aln_len >= MIN_LARGE_EXP_DOMAIN_AA_U32
                && StructureSource::is_experimental_label(&h.source)
                && let Some(cid) = P3dChainId::new(h.chain_id)
                && let Some(q) = crate::multimer::P3dExpChainQuality::from_view(p3d_view, cid)
            {
                let (sort_key, _) = rank_stage5_structural_hit(
                    h,
                    Some(p3d_view),
                    construct_len,
                    sp_cleavage_pos,
                    policy,
                );
                candidates.push((
                    cid,
                    q.span_len,
                    q.resolution_nulls_last,
                    Some(sort_key.neg_tm_milli),
                ));
            }
        }
        self.for_each_p3d_join_entry_for_anchor(spec.exact_member_anchor, spec.target_cid, |e| {
            if let Some(q) = crate::multimer::P3dExpChainQuality::from_view(p3d_view, e.chain_id)
                && q.span_len >= MIN_LARGE_EXP_DOMAIN_AA_U16
            {
                candidates.push((e.chain_id, q.span_len, q.resolution_nulls_last, None));
            }
        });
        candidates.sort_unstable_by_key(|&(cid, _, _, neg_tm)| (cid.get(), neg_tm.is_none()));
        candidates.dedup_by_key(|(cid, _, _, _)| *cid);
        candidates.sort_unstable_by_key(|&(cid, span_len, res, _)| {
            (core::cmp::Reverse(span_len), res, cid.get())
        });
        candidates
            .into_iter()
            .take(MAX_EXP_PROMOTION_CANDIDATES)
            .map(|(cid, _, _, neg_tm)| (cid, neg_tm))
            .collect()
    }

    /// Fallback strictly for very large multi-domain constructs (`construct_len >= 200`, e.g.,
    /// BRCA2 `P51587` `3,418 aa` exceeding AFDB length bounds) when NO `>= 50%`-coverage template
    /// (`TemplateCoverageTier::PrimaryConstructCover`) was found: admits the best verified
    /// `GlobularCompact` experimental PDB/EM/NMR domain covering `>= 100 aa` at `>= 50%` projected
    /// 1D identity (`1MIU_A` ~650 aa at `78%` ID) from `.p3d.p1d` hits or `.p3djoin` links.
    fn resolve_large_experimental_domain_fallback(
        self,
        spec: &DualTrackTemplateResolveSpec<'_>,
        sp_cleavage_pos: usize,
        policy: Option<TemplateRankingPolicy<'_>>,
    ) -> Option<(PrecomputedCluster3d, TemplateRankKey)> {
        const MIN_LARGE_EXP_DOMAIN_AA: usize = 100;
        const MIN_LARGE_EXP_DOMAIN_ID_PCT: usize = 50;

        let chain_residues = spec.construct_slice.residues();
        if chain_residues.len() < MIN_LARGE_EXP_DOMAIN_AA.saturating_mul(2) {
            return None;
        }
        let p3d = self.structure_vault()?;
        let p3d_view = p3d.index_view();
        let candidates = self.collect_large_experimental_domain_candidates(
            spec,
            &p3d_view,
            sp_cleavage_pos,
            policy,
        );
        if candidates.is_empty() {
            return None;
        }
        let packed_table = p3d.packed_residue_table();
        let mut best: Option<(PrecomputedCluster3d, TemplateRankKey)> = None;
        for (p3d_cid, neg_tm_opt) in candidates {
            if is_unmodeled_or_low_complexity_p3d_chain_with_table(packed_table.as_ref(), p3d_cid) {
                continue;
            }
            let Some(loaded) = self.load_p3d_chain_as_precomputed(p3d_cid) else {
                continue;
            };
            if is_unmodeled_or_low_complexity_p3d_template(&loaded)
                || !loaded
                    .resolved_3d
                    .structure_source
                    .is_some_and(StructureSource::is_experimental)
            {
                continue;
            }
            let proj = AtomConstructProjection::<Construct>::build(&loaded, chain_residues);
            let cov = proj.projected_identity_and_coverage(
                loaded.active_3d_residues(),
                chain_residues,
                sp_cleavage_pos,
            );
            if cov.aligned_pairs < MIN_LARGE_EXP_DOMAIN_AA
                || cov.exact_matches.saturating_mul(100)
                    < cov
                        .aligned_pairs
                        .saturating_mul(MIN_LARGE_EXP_DOMAIN_ID_PCT)
                || loaded.disorder_contacts().fold_authority
                    != pvault_3d::GlobularFoldAuthority::GlobularCompact
            {
                continue;
            }
            let mut exact_key = compute_template_rank_key(&loaded, cov, Some(&p3d_view), policy);
            if let Some(neg_tm) = neg_tm_opt {
                exact_key.neg_tm_milli = neg_tm;
            }
            if best.as_ref().is_none_or(|(_, bk)| exact_key < *bk) {
                best = Some((loaded, exact_key));
            }
        }
        best
    }
}

struct ExpPromotionState {
    best_primary: Option<PrecomputedCluster3d>,
    best_key: Option<TemplateRankKey>,
    cached_predicted: Option<PrecomputedCluster3d>,
}

#[derive(Copy, Clone)]
struct ExpRankCtx<'a> {
    p3d_view: &'a pvault_storage::p3d::P3dPinnedIndexView<'a>,
    incumbent_cid: Option<P3dChainId>,
    construct_len: usize,
    sp_cleavage_pos: usize,
    policy: Option<TemplateRankingPolicy<'a>>,
}

#[derive(Copy, Clone)]
struct ExpCoverageEstimate {
    est_pct_id: u8,
    explicit_aligned_aa: Option<u16>,
    explicit_cov: Option<u8>,
    explicit_cov_target: Option<u8>,
    join_slice: Option<P3dJoinSliceSpec>,
}

/// Ordering invariant of a candidate slice passed into `promote_best_experimental_candidate`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ExpCandidateOrder {
    /// Sorted by heuristic `sort_key` (`certified`); failing `lb_key >= best_key` skips only that entry.
    BySortKey = 0,
    /// Sorted by provable `lb_key` (`unverified`); failing `lb_key >= best_key` terminates the loop.
    ByLowerBound = 1,
}

#[derive(Copy, Clone)]
struct ExpPromoQuery<'a> {
    residues: &'a [Residue],
    sp_cleavage_pos: usize,
    policy: Option<TemplateRankingPolicy<'a>>,
}

struct ProjectionCovMemoEntry {
    active_seq: Vec<Residue>,
    atoms_len: usize,
    span: Option<CanonicalSpan0>,
    gap_runs: Vec<PolymerGapRun>,
    cov: ProjectedIdentityCoverage,
}

/// Request-scoped memoization of `ProjectedIdentityCoverage` across sequence- and geometry-frame-
/// identical experimental templates (`<= MAX_EXP_PROMOTION_CANDIDATES`, `INV-L6-REQUEST-SCOPED-5`).
#[derive(Default)]
struct ProjectionCovMemo {
    entries: Vec<ProjectionCovMemoEntry>,
}

impl ProjectionCovMemo {
    fn lookup(&self, loaded: &PrecomputedCluster3d) -> Option<ProjectedIdentityCoverage> {
        if loaded.is_subrange_sliced() {
            return None;
        }
        let atoms_len = loaded.atoms0.len();
        let active_full = loaded.active_3d_residues();
        let active_seq = &active_full[..atoms_len.min(active_full.len())];
        let span = loaded.resolved_3d.span;
        let gap_runs = loaded.resolved_3d.ensemble.state0.gap_runs.as_slice();
        self.entries
            .iter()
            .find(|e| {
                e.atoms_len == atoms_len
                    && e.span == span
                    && e.active_seq.as_slice() == active_seq
                    && e.gap_runs.as_slice() == gap_runs
            })
            .map(|e| e.cov)
    }

    fn record(&mut self, loaded: &PrecomputedCluster3d, cov: ProjectedIdentityCoverage) {
        if loaded.is_subrange_sliced() || self.entries.len() >= MAX_EXP_PROMOTION_CANDIDATES_WT_SEEK
        {
            return;
        }
        let atoms_len = loaded.atoms0.len();
        let active_full = loaded.active_3d_residues();
        let active_seq = active_full[..atoms_len.min(active_full.len())].to_vec();
        self.entries.push(ProjectionCovMemoEntry {
            active_seq,
            atoms_len,
            span: loaded.resolved_3d.span,
            gap_runs: loaded.resolved_3d.ensemble.state0.gap_runs.clone(),
            cov,
        });
    }
}

#[derive(Copy, Clone)]
enum ExpCandidatePushMode {
    Certified(ExpCoverageEstimate),
    /// Lossless branch-and-bound push for `unverified` (`ByAccession`) experimental candidates:
    /// skips per-chain assembly-partner species checks and vector insertion whenever the optimistic
    /// pre-policy `lb_key` (`SameSpeciesOrMonomer <= CrossSpeciesHeteromer`) is already `>= best_key`
    /// (`INV-L6-RESOLVE-RANK-4`).
    UnverifiedPruned {
        incumbent_best_key: Option<TemplateRankKey>,
    },
}

fn push_exp_cid_candidate(
    dst: &mut Vec<RankedExpCandidate>,
    ctx: ExpRankCtx<'_>,
    cid: P3dChainId,
    mode: ExpCandidatePushMode,
) {
    let join_slice = match mode {
        ExpCandidatePushMode::Certified(est) => est.join_slice,
        ExpCandidatePushMode::UnverifiedPruned { .. } => None,
    };
    if Some(cid) == ctx.incumbent_cid && join_slice.is_none() {
        return;
    }
    let c_idx = cid.get() as usize;
    if !ctx
        .p3d_view
        .soa_3d()
        .source(c_idx)
        .is_some_and(StructureSource::is_experimental)
    {
        return;
    }
    let raw_span_len = ctx.p3d_view.chains().get(c_idx).map_or(0, |e| e.span_len);
    let effective_span_len = join_slice.map_or(raw_span_len, |s| s.chain_atom_len);
    let construct_len_u32 = u32::try_from(ctx.construct_len).unwrap_or(u32::MAX);
    let construct_len_u16 = u16::try_from(ctx.construct_len).unwrap_or(u16::MAX);
    let lb_aligned_aa = effective_span_len.min(construct_len_u16);
    let lb_eff_cov =
        optimistic_exp_cov_pct(effective_span_len, ctx.construct_len, ctx.sp_cleavage_pos);
    let lb_cov_target = pvault_query::service::structure3d::optimistic_target_cov_pct(
        u32::from(raw_span_len),
        construct_len_u32.min(u32::from(effective_span_len)),
    );
    let (sort_key, mut lb_key) = match mode {
        ExpCandidatePushMode::Certified(est) => {
            let sort_aligned = est.explicit_aligned_aa.unwrap_or(lb_aligned_aa);
            let sort_key = TemplateRankKey::from_p3d_chain_in_view(
                cid,
                ctx.p3d_view,
                est.est_pct_id,
                sort_aligned,
                est.explicit_cov.unwrap_or(lb_eff_cov),
                est.explicit_cov_target.unwrap_or(lb_cov_target),
            )
            .with_optional_ranking_policy_in_view(cid, ctx.p3d_view, ctx.policy);
            let lb_key = if est.est_pct_id == 100
                && est.explicit_aligned_aa.is_none()
                && est.explicit_cov.is_none()
                && est.explicit_cov_target.is_none()
            {
                sort_key
            } else {
                sort_key.with_coverage_and_identity(
                    100,
                    lb_aligned_aa.max(sort_aligned),
                    lb_eff_cov,
                    lb_cov_target,
                )
            };
            (sort_key, lb_key)
        }
        ExpCandidatePushMode::UnverifiedPruned { incumbent_best_key } => {
            let pre_policy_lb = TemplateRankKey::from_p3d_chain_in_view(
                cid,
                ctx.p3d_view,
                100,
                lb_aligned_aa,
                lb_eff_cov,
                lb_cov_target,
            );
            if incumbent_best_key.is_some_and(|bk| pre_policy_lb >= bk) {
                return;
            }
            let lb_key =
                pre_policy_lb.with_optional_ranking_policy_in_view(cid, ctx.p3d_view, ctx.policy);
            if incumbent_best_key.is_some_and(|bk| lb_key >= bk) {
                return;
            }
            (lb_key, lb_key)
        }
    };
    // INV-W12-DISULFIDE-SSOT-TWILIGHT-3 (`P0-3a`): slicing a chimeric PDB chain recomputes
    // per-slice mean B-factor (`recompute_sliced_quality()`), which can improve
    // `secondary_quality_key` relative to the unsliced `.p3d` header; zero it on `lb_key` so
    // branch-and-bound lower-bound soundness (`lb_key <= exact_key`) holds unconditionally.
    if join_slice.is_some() {
        lb_key.secondary_quality_key = 0;
    }
    dst.push(RankedExpCandidate {
        cid,
        join_slice,
        sort_key,
        lb_key,
    });
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    /// Iterates every `.p3djoin` entry associated with `exact_member_anchor` and/or the first
    /// 3D-linked sequence in `target_cid`.
    pub(super) fn for_each_p3d_join_entry_for_anchor(
        self,
        exact_member_anchor: Option<crate::ExactMemberAnchor>,
        target_cid: Option<ClusterId>,
        mut f: impl FnMut(&pvault_query::p3d_join::P3dJoinEntry),
    ) {
        let Some(join_idx) = self.p3d_join_bitmaps() else {
            return;
        };
        let mut entries = Vec::new();
        let sids = [
            exact_member_anchor.map(|a| a.seq_id),
            target_cid.and_then(|cid| self.first_3d_seq_in_cluster(cid)),
        ];
        for sid in sids.into_iter().flatten() {
            entries.clear();
            join_idx.collect_entries_for_seq(sid, &mut entries);
            for e in &entries {
                f(e);
            }
        }
    }

    /// Collects unpinned experimental promotion candidates split into:
    /// 1. `certified`: `.p3djoin`-certified & Stage-5 homology-verified `structural_hits`
    ///    (guaranteed never to be starved by unverified chimeric `ByAccession` fusions).
    /// 2. `unverified`: additional `ByAccession` experimental chains not already in `certified`.
    fn collect_unpinned_exp_candidates(
        self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        spec: &DualTrackTemplateResolveSpec<'_>,
        incumbent: Option<&PrecomputedCluster3d>,
        incumbent_best_key: Option<TemplateRankKey>,
        structural_hits: &[P3dStructuralSearchHitDto],
        sp_cleavage_pos: usize,
    ) -> PartitionedExpCandidates {
        let construct_len = spec.construct_slice.residues().len();
        let p3d_view = p3d.index_view();
        let policy = self.template_ranking_policy(spec.monomer_pref);
        let incumbent_cid = incumbent.and_then(PrecomputedCluster3d::p3d_chain_id);
        let rank_ctx = ExpRankCtx {
            p3d_view: &p3d_view,
            incumbent_cid,
            construct_len,
            sp_cleavage_pos,
            policy,
        };
        let mut certified: Vec<RankedExpCandidate> = Vec::new();
        let mut unverified: Vec<RankedExpCandidate> = Vec::new();

        self.collect_join_and_hit_exp_candidates(
            p3d,
            spec,
            rank_ctx,
            structural_hits,
            &mut certified,
        );

        certified.sort_unstable_by_key(|c| (c.cid.get(), c.join_slice, c.sort_key));
        certified.dedup_by_key(|c| (c.cid, c.join_slice));

        let mut inc_sec_acc: Option<&str> = None;
        if let Some(inc) = incumbent {
            inc_sec_acc = inc
                .p3d_chain_id()
                .and_then(|cid| p3d.secondary_accession(cid));
            for_each_by_accession_uncertified_cid(
                p3d,
                inc,
                |cid| {
                    certified
                        .binary_search_by_key(&cid.get(), |c| c.cid.get())
                        .is_ok()
                },
                |cid| {
                    push_exp_cid_candidate(
                        &mut unverified,
                        rank_ctx,
                        cid,
                        ExpCandidatePushMode::UnverifiedPruned { incumbent_best_key },
                    );
                },
            );
        }
        if let Some(top_cert) = certified.iter().min_by_key(|c| c.sort_key)
            && top_cert.sort_key.tie.neg_pct_id_1d.0 >= 90
            && let Some(sec_acc) = p3d.secondary_accession(top_cert.cid)
            && inc_sec_acc != Some(sec_acc)
        {
            for_each_accession_join_chain(p3d, sec_acc, |cid| {
                if certified
                    .binary_search_by_key(&cid.get(), |c| c.cid.get())
                    .is_err()
                {
                    push_exp_cid_candidate(
                        &mut unverified,
                        rank_ctx,
                        cid,
                        ExpCandidatePushMode::UnverifiedPruned { incumbent_best_key },
                    );
                }
            });
        }

        certified.sort_unstable_by_key(|c| c.sort_key);
        unverified.sort_unstable_by_key(|c| (c.cid.get(), c.lb_key));
        unverified.dedup_by_key(|c| c.cid);
        // INV-CORE-CANDIDATE-NO-STARVE-2: collapse duplicate chains sharing the exact same
        // `(seq_hash64, span_len)` (retaining the lowest `lb_key` representative per unique
        // sequence) so dozens of copies of an ultra-high-res mutant cannot exhaust the WT-seek
        // budget before a `100%`-WT crystal (`1ERM_A`/`1XPB_A`) is evaluated.
        let chains = p3d_view.chains();
        let seq_dedup_key = |cid: P3dChainId| -> (u64, u16, u32) {
            chains
                .get(cid.get() as usize)
                .map_or((0, 0, cid.get()), |e| {
                    if e.seq_hash64 != 0 {
                        (e.seq_hash64, e.span_len, 0)
                    } else {
                        (0, e.span_len, cid.get())
                    }
                })
        };
        unverified.sort_unstable_by_key(|c| (seq_dedup_key(c.cid), c.lb_key));
        unverified.dedup_by_key(|c| seq_dedup_key(c.cid));
        unverified.sort_unstable_by_key(|c| c.lb_key);
        PartitionedExpCandidates {
            certified,
            unverified,
        }
    }

    fn collect_join_and_hit_exp_candidates(
        self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        spec: &DualTrackTemplateResolveSpec<'_>,
        rank_ctx: ExpRankCtx<'_>,
        structural_hits: &[P3dStructuralSearchHitDto],
        certified: &mut Vec<RankedExpCandidate>,
    ) {
        let chains = rank_ctx.p3d_view.chains();
        let construct_len = rank_ctx.construct_len;
        // INV-TEMPLATE-UNIFIED-RESOLVER-1: probe exact raw + SP-stripped mature `BySeqHash`
        // candidates via the single canonical resolver before `.p3djoin` / Stage-5 hits.
        for_each_seq_hash_p3d_candidate(
            p3d,
            spec.construct_slice.residues(),
            SeqHashProbePolicy::RawAndSpMature {
                sp_cleavage_override: (rank_ctx.sp_cleavage_pos > 0)
                    .then_some(rank_ctx.sp_cleavage_pos),
                leading_trim: spec.leading_trim,
            },
            |cid| {
                push_exp_cid_candidate(
                    certified,
                    rank_ctx,
                    cid,
                    ExpCandidatePushMode::Certified(ExpCoverageEstimate {
                        est_pct_id: 100,
                        explicit_aligned_aa: None,
                        explicit_cov: None,
                        explicit_cov_target: None,
                        join_slice: None,
                    }),
                );
            },
        );
        let construct_len_u16 = u16::try_from(construct_len).unwrap_or(u16::MAX);
        self.for_each_p3d_join_entry_for_anchor(spec.exact_member_anchor, spec.target_cid, |e| {
            let est_pct_id = if e.flags.is_near_exact_mutant() {
                95
            } else {
                100
            };
            let est_cov =
                optimistic_exp_cov_pct(e.chain_atom_len, construct_len, rank_ctx.sp_cleavage_pos);
            let span_len = chains
                .get(e.chain_id.get() as usize)
                .map_or(e.chain_atom_len, |c| c.span_len);
            let join_slice = (e.chain_atom_len > 0
                && e.chain_atom_len < span_len
                && usize::from(e.chain_start_0based).saturating_add(usize::from(e.chain_atom_len))
                    <= usize::from(span_len))
            .then_some(P3dJoinSliceSpec {
                chain_start_0based: e.chain_start_0based,
                chain_atom_len: e.chain_atom_len,
            });
            let est_cov_target = pvault_query::service::structure3d::optimistic_target_cov_pct(
                u32::from(span_len),
                u32::from(e.chain_atom_len),
            );
            push_exp_cid_candidate(
                certified,
                rank_ctx,
                e.chain_id,
                ExpCandidatePushMode::Certified(ExpCoverageEstimate {
                    est_pct_id,
                    explicit_aligned_aa: Some(e.chain_atom_len.min(construct_len_u16)),
                    explicit_cov: Some(est_cov),
                    explicit_cov_target: Some(est_cov_target),
                    join_slice,
                }),
            );
        });
        push_structural_hit_exp_candidates(rank_ctx, structural_hits, certified);
    }
}

fn push_structural_hit_exp_candidates(
    rank_ctx: ExpRankCtx<'_>,
    structural_hits: &[P3dStructuralSearchHitDto],
    certified: &mut Vec<RankedExpCandidate>,
) {
    let soa = rank_ctx.p3d_view.soa_3d();
    let chains = rank_ctx.p3d_view.chains();
    let construct_len = rank_ctx.construct_len;
    let construct_len_u32 = u32::try_from(construct_len).unwrap_or(u32::MAX);
    let construct_len_u16 = u16::try_from(construct_len).unwrap_or(u16::MAX);
    for hit in structural_hits {
        if hit.pct_id_1d < 40 || hit.cov_query < 50 {
            continue;
        }
        let Some(cid) = P3dChainId::new(hit.chain_id) else {
            continue;
        };
        if Some(cid) == rank_ctx.incumbent_cid
            || !soa
                .source(cid.get() as usize)
                .is_some_and(StructureSource::is_experimental)
        {
            continue;
        }
        let eff_cov =
            structural_hit_effective_cov_pct(hit, construct_len, rank_ctx.sp_cleavage_pos, true);
        let hit_aligned_aa = u16::try_from(hit.aln_len).unwrap_or(u16::MAX);
        let sort_key = TemplateRankKey::from_structural_hit(
            hit,
            Some(rank_ctx.p3d_view),
            hit_aligned_aa,
            eff_cov,
            hit.cov_target,
        )
        .with_optional_ranking_policy_in_view(cid, rank_ctx.p3d_view, rank_ctx.policy);
        let span_len = chains.get(cid.get() as usize).map_or(0, |e| e.span_len);
        let lb_aligned_aa = span_len.min(construct_len_u16).max(hit_aligned_aa);
        let lb_eff_cov = optimistic_exp_cov_pct(span_len, construct_len, rank_ctx.sp_cleavage_pos);
        let lb_cov_target = pvault_query::service::structure3d::optimistic_target_cov_pct(
            u32::from(span_len),
            construct_len_u32,
        );
        let mut lb_key =
            sort_key.with_coverage_and_identity(100, lb_aligned_aa, lb_eff_cov, lb_cov_target);
        lb_key.neg_tm_milli = u16::MAX;
        certified.push(RankedExpCandidate {
            cid,
            join_slice: None,
            sort_key,
            lb_key,
        });
    }
}

/// Branch-and-bound soundness guard (`INV-W3-3`) for the zero-`NeRF` mismatch-budget pre-filter:
/// returns `true` strictly when `cand_lb` cannot beat `bk` on any `TemplateRankKey` field
/// preceding `exact_wt_tier` (fields 1–6 of `PreSpeciesAuthorityTier`) and cannot beat `bk` on
/// `partner_species_class`, guaranteeing that only candidates with `pct_id_1d >= bk.tie.neg_pct_id_1d.0`
/// can beat `bk`.
#[inline]
const fn can_apply_identity_mismatch_prefilter(
    cand_lb: TemplateRankKey,
    bk: TemplateRankKey,
) -> bool {
    let bk_pre = bk.authority.pre_species;
    let cand_pre = cand_lb.authority.pre_species;
    if !bk_pre.accuracy_tier.is_experimental() || bk.tie.neg_pct_id_1d.0 < 95 {
        return false;
    }
    let lb_prefix_eq_bk = cand_pre.matches_above_exact_wt(bk_pre);
    let species_cannot_beat_bk = bk.tie.neg_pct_id_1d.0 == 100
        || (cand_lb.authority.partner_species_class as u8
            >= bk.authority.partner_species_class as u8);
    lb_prefix_eq_bk && species_cannot_beat_bk
}

/// Counts in-register residue mismatches along an exact diagonal anchored at `(c0, q0)`, requiring
/// a strict 3-residue consecutive match past the mismatch (or offset by 1 for adjacent double
/// substitutions) so crystallographic missing loops and N/C cloning scars stop the walk instead of
/// falsely counting a coincidental 1-residue match as an in-register substitution (`INV-W3-3`).
fn diagonal_exceeds_mismatch_budget(
    cand: &[Residue],
    query: &[Residue],
    c0: usize,
    q0: usize,
    seed_len: usize,
    max_allowed_mismatches: usize,
) -> bool {
    let stays_in_register_fwd = |c: usize, q: usize| -> bool {
        (c + 3 < cand.len() && q + 3 < query.len() && cand[c + 1..=c + 3] == query[q + 1..=q + 3])
            || (c + 4 < cand.len()
                && q + 4 < query.len()
                && cand[c + 2..=c + 4] == query[q + 2..=q + 4])
    };
    let stays_in_register_bwd = |c: usize, q: usize| -> bool {
        (c >= 3 && q >= 3 && cand[c - 3..c] == query[q - 3..q])
            || (c >= 4 && q >= 4 && cand[c - 4..c - 1] == query[q - 4..q - 1])
    };
    let mut mismatches = 0usize;
    let mut c = c0 + seed_len;
    let mut q = q0 + seed_len;
    while c < cand.len() && q < query.len() {
        if cand[c] != query[q] {
            if stays_in_register_fwd(c, q) {
                mismatches += 1;
                if mismatches > max_allowed_mismatches {
                    return true;
                }
            } else if q + 4 == query.len()
                && c + 3 < cand.len()
                && cand[c + 1] == query[q + 1]
                && cand[c + 2] != query[q + 2]
                && cand[c + 3] == query[q + 3]
            {
                // Locked-frame 2-of-4 C-terminal isoform substitution (`X1 Y X2 Z` vs `A1 Y A2 Z`,
                // e.g. KRAS-4A `RVED` vs KRAS-4B `GVDD` at the exact end of a domain window).
                mismatches += 2;
                if mismatches > max_allowed_mismatches {
                    return true;
                }
                break;
            } else {
                break;
            }
        }
        c += 1;
        q += 1;
    }
    let mut cb = c0;
    let mut qb = q0;
    while cb > 0 && qb > 0 {
        cb -= 1;
        qb -= 1;
        if cand[cb] != query[qb] {
            if stays_in_register_bwd(cb, qb) {
                mismatches += 1;
                if mismatches > max_allowed_mismatches {
                    return true;
                }
            } else {
                break;
            }
        }
    }
    false
}

fn residues_exceed_identity_mismatch_budget(
    cand: &[Residue],
    query: &[Residue],
    min_pct_id_required: u8,
) -> bool {
    const SEED_LEN: usize = 8;
    let q_len = query.len();
    if q_len < SEED_LEN * 3 || cand.len() < SEED_LEN || min_pct_id_required < 95 {
        return false;
    }
    let max_allowed_mismatches =
        (q_len.saturating_mul(usize::from(100u8.saturating_sub(min_pct_id_required)))) / 100;
    for frac_num in [1usize, 3, 5] {
        let q_seed_start = (q_len.saturating_sub(SEED_LEN) * frac_num) / 6;
        let seed = &query[q_seed_start..q_seed_start + SEED_LEN];
        // Require the 8-mer anchor to be unique in BOTH `query` and `cand` so tandem repeats
        // (ZnF, LRR, WD40, EF-hand, G4S linkers) in either sequence never anchor off-register.
        if query[..q_seed_start].windows(SEED_LEN).any(|w| w == seed)
            || query[q_seed_start + 1..]
                .windows(SEED_LEN)
                .any(|w| w == seed)
        {
            continue;
        }
        let Some(c_seed_start) = cand.windows(SEED_LEN).position(|w| w == seed) else {
            continue;
        };
        if cand[c_seed_start + 1..]
            .windows(SEED_LEN)
            .any(|w| w == seed)
        {
            continue;
        }
        if diagonal_exceeds_mismatch_budget(
            cand,
            query,
            c_seed_start,
            q_seed_start,
            SEED_LEN,
            max_allowed_mismatches,
        ) {
            return true;
        }
    }
    false
}

/// Zero-`NeRF` pre-filter (`INV-CORE-CANDIDATE-NO-STARVE-2`): when a high-identity experimental
/// incumbent (`bk_pct_id >= 95%`) is already held and [`can_apply_identity_mismatch_prefilter`]
/// proves no earlier `TemplateRankKey` tier can improve, skips ultra-high-res point-mutant or
/// alternate-isoform crystals (e.g. KRAS-4B `G12C`/`G12D` when auditing KRAS-4A) whose unique-seed
/// in-register mismatch count strictly exceeds `(query.len() * (100 - bk_pct_id)) / 100`.
fn packed_chain_exceeds_identity_mismatch_budget(
    packed_table: Option<&pvault_storage::p3d::P3dPackedResidueTable<'_>>,
    cid: P3dChainId,
    query: &[Residue],
    min_pct_id_required: u8,
    buf: &mut Vec<Residue>,
) -> bool {
    const SEED_LEN: usize = 8;
    const MAX_PREFILTER_LEN: usize = 2_048;
    let Some(table) = packed_table else {
        return false;
    };
    if query.len() < SEED_LEN * 3 || min_pct_id_required < 95 {
        return false;
    }
    let Ok((packed, len)) = table.chain_residues_packed(cid) else {
        return false;
    };
    let c_len = usize::from(len);
    if !(SEED_LEN..=MAX_PREFILTER_LEN).contains(&c_len) {
        return false;
    }
    buf.clear();
    buf.reserve(c_len.saturating_sub(buf.capacity()));
    let _ = pvault_core::simd::visit_packed_residues_5bit(packed, len, |_idx, res| {
        buf.push(res);
        core::ops::ControlFlow::<()>::Continue(())
    });
    residues_exceed_identity_mismatch_budget(buf, query, min_pct_id_required)
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn promote_best_experimental_candidate(
        self,
        candidates: Vec<RankedExpCandidate>,
        order: ExpCandidateOrder,
        query: ExpPromoQuery<'_>,
        state: &mut ExpPromotionState,
        cov_memo: &mut ProjectionCovMemo,
    ) {
        let p3d_view = self.structure_vault().map(|p| p.index_view());
        let packed_table = self
            .structure_vault()
            .and_then(|p3d| p3d.packed_residue_table());
        let mut inspected = 0usize;
        let mut prefilter_buf: Vec<Residue> = Vec::new();
        for cand in candidates {
            let has_exact_wt_exp = state
                .best_key
                .is_some_and(|bk| bk.is_experimental() && bk.tie.neg_pct_id_1d.0 == 100);
            let cap = if has_exact_wt_exp {
                MAX_EXP_PROMOTION_CANDIDATES
            } else {
                MAX_EXP_PROMOTION_CANDIDATES_WT_SEEK
            };
            if inspected >= cap {
                break;
            }
            if state.best_key.is_some_and(|bk| cand.lb_key >= bk) {
                if order == ExpCandidateOrder::ByLowerBound {
                    break;
                }
                continue;
            }
            if order == ExpCandidateOrder::ByLowerBound
                && cand.join_slice.is_none()
                && let Some(bk) = state.best_key
                && can_apply_identity_mismatch_prefilter(cand.lb_key, bk)
                && packed_chain_exceeds_identity_mismatch_budget(
                    packed_table.as_ref(),
                    cand.cid,
                    query.residues,
                    bk.tie.neg_pct_id_1d.0,
                    &mut prefilter_buf,
                )
            {
                continue;
            }
            inspected += 1;
            if cand.join_slice.is_none()
                && is_unmodeled_or_low_complexity_p3d_chain_with_table(
                    packed_table.as_ref(),
                    cand.cid,
                )
            {
                continue;
            }
            let loaded_opt = if let Some(s) = cand.join_slice {
                self.load_p3d_chain_sliced_as_precomputed(
                    cand.cid,
                    s.chain_start_0based,
                    s.chain_atom_len,
                )
            } else {
                self.load_p3d_chain_as_precomputed(cand.cid)
            };
            let Some(loaded) = loaded_opt else {
                continue;
            };
            let best_primary_is_exp = state.best_primary.as_ref().is_some_and(|prev| {
                prev.resolved_3d
                    .structure_source
                    .is_some_and(StructureSource::is_experimental)
            });
            if best_primary_is_exp
                && !is_unmodeled_or_low_complexity_p3d_template(&loaded)
                && let Some(cov) = cov_memo.lookup(&loaded)
            {
                if cov.meets_construct_homology(query.residues.len()) {
                    let rank_key =
                        compute_template_rank_key(&loaded, cov, p3d_view.as_ref(), query.policy);
                    if state.best_key.is_none_or(|bk| rank_key < bk) {
                        state.best_primary = Some(loaded);
                        state.best_key = Some(rank_key);
                    }
                }
                continue;
            }
            let Some(eval) = project_precomputed_for_promotion_with_view(
                &loaded,
                query.residues,
                query.sp_cleavage_pos,
                p3d_view.as_ref(),
                query.policy,
            ) else {
                continue;
            };
            cov_memo.record(&loaded, eval.cov);
            if let Some(rank_key) = eval.rank_key
                && state.best_key.is_none_or(|bk| rank_key < bk)
            {
                if state.cached_predicted.is_none() && !best_primary_is_exp {
                    state.cached_predicted = state.best_primary.take();
                }
                state.best_primary = Some(loaded);
                state.best_key = Some(rank_key);
            }
        }
    }
}

/// Minimum effective post-SP coverage (`< 80%`) below which an experimental primary PDB triggers
/// deterministic auxiliary AFDB loading for `DualTrackMembraneSlabs3d` (`BetaOmp` / `AlphaTm`)
/// and Split-PDB DOMAK completeness (`INV-3`).
const AUX_AFDB_MIN_COVERAGE_PCT: usize = 80;
/// Minimum post-SP unmodeled residue count (`>= 60 aa`) triggering deterministic auxiliary AFDB
/// loading on experimental primary PDBs (`INV-3`).
const AUX_AFDB_UNMODELED_AA_TRIGGER: usize = 60;
/// Minimum query length (`>= 50 aa`) for the $O(1)$ Split-PDB vault-representative truncation
/// trigger (`INV-3`, excluding short cleaved mature peptides such as `3W7Y_B`).
const AUX_AFDB_SPLIT_PDB_MIN_QUERY_LEN: usize = 50;
/// Maximum query-to-representative length ratio (`< 80%`) and minimum missing length (`>= 30 aa`)
/// for the $O(1)$ Split-PDB truncation trigger (`INV-3`).
const AUX_AFDB_SPLIT_PDB_MAX_RATIO_PCT: usize = 80;
const AUX_AFDB_SPLIT_PDB_MIN_DELTA_AA: usize = 30;

/// Closed 1-byte policy controlling whether auxiliary full-length AFDB companion resolution is
/// permitted for non-disorder 3D topology/DOMAK consumers (`INV-3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum AuxiliaryAfdbPolicy {
    Disabled = 0,
    DeterministicNeeded = 1,
}

/// Optional already-decoded predicted AFDB carrier passed purely as a zero-I/O cache hit into
/// [`AuditSvc::reconcile_auxiliary_afdb_track`] (never alters deterministic predicate outcome).
pub(crate) enum AuxiliaryAfdbCacheHint {
    None,
    ValidatedTrack(AfdbDisorderTrack),
    UnvalidatedPredicted(std::sync::Arc<PrecomputedCluster3d>),
}

/// Cohesive query descriptor for `resolve_parallel_predicted_afdb_track`.
struct ParallelAfdbQuery<'a> {
    residues: &'a [Residue],
    primary_exp: &'a PrecomputedCluster3d,
    exact_member_sid: Option<pvault_core::types::SeqId>,
    target_cid: Option<ClusterId>,
    structural_hits: &'a [pvault_storage::p3d::P3dStructuralSearchHitDto],
}

/// Cohesive input descriptor for single-SSOT auxiliary AFDB track reconciliation across both
/// `templates.rs` and `catalog.rs::reconcile_solved_primary_template` (`INV-3`).
pub(crate) struct AuxiliaryAfdbReconcileSpec<'a> {
    pub(crate) construct_slice: PolypeptideSlice<'a>,
    pub(crate) sp_override: SignalPeptideOverride,
    pub(crate) sp_cleavage_pos: usize,
    pub(crate) target_cid: Option<ClusterId>,
    pub(crate) exact_member_sid: Option<pvault_core::types::SeqId>,
    pub(crate) structural_hits: &'a [pvault_storage::p3d::P3dStructuralSearchHitDto],
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn vault_representative_len_for_anchor(
        self,
        exact_member_sid: Option<pvault_core::types::SeqId>,
        target_cid: Option<ClusterId>,
    ) -> Option<usize> {
        let view = self.reader().index_view();
        if let Some(sid) = exact_member_sid
            && let Some(len) = view.seq_dir().seq_len(sid)
            && len > 0
        {
            return Some(usize::from(len));
        }
        target_cid
            .and_then(|cid| view.cluster_meta(cid))
            .map(|m| usize::from(m.centroid_len))
            .filter(|&len| len > 0)
    }

    /// Deterministic, path-independent predicate governing whether an experimental `primary`
    /// template requires a parallel full-length AFDB companion track for non-disorder 3D
    /// consumers (`DualTrackMembraneSlabs3d` under `INV-AUDIT-3D-SLAB-SSOT-3` and Split-PDB DOMAK
    /// completeness). Never used to rewrite experimental `unmodeled_3d_spans` (`INV-3`).
    fn primary_needs_auxiliary_afdb_track(
        self,
        primary: &PrecomputedCluster3d,
        spec: &AuxiliaryAfdbReconcileSpec<'_>,
    ) -> bool {
        if !primary
            .resolved_3d
            .structure_source
            .is_some_and(StructureSource::is_experimental)
        {
            return false;
        }
        let residues = spec.construct_slice.residues();
        if residues.is_empty() {
            return false;
        }
        let sp_pos = spec.sp_cleavage_pos.min(residues.len());
        let proj = AtomConstructProjection::<Construct>::build(primary, residues);
        let cov =
            proj.projected_identity_and_coverage(primary.active_3d_residues(), residues, sp_pos);
        let unmodeled_post_sp = (sp_pos..residues.len())
            .filter(|&q0| proj.construct_to_atom_usize(q0).is_none())
            .count();
        // Trigger 1: partial experimental PDB coverage (< 80% effective or >= 60 aa post-SP unmodeled).
        if usize::from(cov.effective_cov_pct(true)) < AUX_AFDB_MIN_COVERAGE_PCT
            || unmodeled_post_sp >= AUX_AFDB_UNMODELED_AA_TRIGGER
        {
            return true;
        }
        // Trigger 2: 1D Hessa predicts >= 1 TM helix (DualTrackMembraneSlabs3d / GPCR TM7 rescue).
        if pvault_core::biophysics::count_tm_helices_19_with_sp(
            spec.construct_slice,
            spec.sp_override,
        ) >= 1
        {
            return true;
        }
        // Trigger 3: O(1) Split-PDB truncation (construct >= 50 aa is < 80% and >= 30 aa shorter
        // than its matched `.pvault` representative).
        if residues.len() >= AUX_AFDB_SPLIT_PDB_MIN_QUERY_LEN
            && let Some(rep_len) =
                self.vault_representative_len_for_anchor(spec.exact_member_sid, spec.target_cid)
            && residues.len().saturating_mul(100)
                < rep_len.saturating_mul(AUX_AFDB_SPLIT_PDB_MAX_RATIO_PCT)
            && rep_len.saturating_sub(residues.len()) >= AUX_AFDB_SPLIT_PDB_MIN_DELTA_AA
        {
            return true;
        }
        // Trigger 4 (`INV-W12-NMR-AFDB-IDP-CROSSCHECK-5`): Experimental NMR / bound-state
        // templates (`resolution_angstroms.is_none()`, e.g., α-synuclein `1XQ8_A` on SDS micelles)
        // cross-check unbound AFDB `pLDDT` with zero extra disk I/O on X-ray / cryo-EM / AFDB chains.
        primary.resolved_3d.resolution_angstroms.is_none()
    }

    fn resolve_parallel_predicted_afdb_track(
        self,
        query: &ParallelAfdbQuery<'_>,
        cached_predicted: Option<std::sync::Arc<PrecomputedCluster3d>>,
    ) -> Option<AfdbDisorderTrack> {
        let residues = query.residues;
        if let Some(cached) = cached_predicted
            && let Some(track) = validate_afdb_disorder_candidate_arc(cached, residues)
        {
            return Some(track);
        }
        let p3d = self.structure_vault()?;
        let p3d_view = p3d.index_view();
        let soa = p3d_view.soa_3d();
        let construct_len_u16 = u16::try_from(residues.len()).unwrap_or(u16::MAX);
        let mut cids: Vec<P3dChainId> = Vec::new();

        let mut push_pred_cid = |cid: P3dChainId| {
            if !soa
                .source(cid.get() as usize)
                .is_some_and(StructureSource::is_experimental)
            {
                cids.push(cid);
            }
        };

        for_each_seq_hash_p3d_candidate(p3d, residues, SeqHashProbePolicy::RawOnly, |cid| {
            push_pred_cid(cid);
        });
        if let Some(join_idx) = self.p3d_join_bitmaps() {
            let mut entries = Vec::new();
            let sids = [
                query.exact_member_sid,
                query
                    .target_cid
                    .and_then(|cid| self.first_3d_seq_in_cluster(cid)),
            ];
            for sid in sids.into_iter().flatten() {
                entries.clear();
                join_idx.collect_entries_for_seq(sid, &mut entries);
                for e in &entries {
                    push_pred_cid(e.chain_id);
                }
            }
        }
        if let Some(sec) = query.primary_exp.resolved_3d.secondary_accession.as_deref() {
            for_each_accession_join_chain(p3d, sec, &mut push_pred_cid);
        }
        for hit in query.structural_hits {
            if hit.pct_id_1d >= 85
                && !StructureSource::is_experimental_label(&hit.source)
                && let Some(cid) = P3dChainId::new(hit.chain_id)
            {
                push_pred_cid(cid);
            }
        }
        if cids.is_empty() {
            return None;
        }
        cids.sort_unstable_by_key(|cid| cid.get());
        cids.dedup();
        cids.sort_unstable_by_key(|&cid| {
            AfdbDisorderRankKey::from_p3d_chain_in_view(cid, &p3d_view, construct_len_u16)
        });
        let packed_table = p3d.packed_residue_table();
        for cid in cids.into_iter().take(MAX_AFDB_DISORDER_CANDIDATE_LOADS) {
            if is_unmodeled_or_low_complexity_p3d_chain_with_table(packed_table.as_ref(), cid) {
                continue;
            }
            let Some(loaded) = self.load_p3d_chain_as_precomputed(cid) else {
                continue;
            };
            if let Some(track) =
                validate_afdb_disorder_candidate_arc(std::sync::Arc::new(loaded), residues)
            {
                return Some(track);
            }
        }
        None
    }

    /// Single-lookup lazy AFDB fallback strictly scoped to `try_admit_pdom_gap_fill_domains`
    /// (`INV-3`): never attaches an AFDB disorder overlay onto experimental PDB domains.
    pub(crate) fn resolve_gap_fill_afdb_track(
        self,
        residues: &[Residue],
        primary_exp: &PrecomputedCluster3d,
        target_cid: Option<ClusterId>,
        exact_member_sid: Option<pvault_core::types::SeqId>,
    ) -> Option<AfdbDisorderTrack> {
        self.resolve_parallel_predicted_afdb_track(
            &ParallelAfdbQuery {
                residues,
                primary_exp,
                exact_member_sid,
                target_cid,
                structural_hits: &[],
            },
            None,
        )
    }

    /// Single-SSOT auxiliary AFDB track reconciler shared by both `templates.rs` and
    /// `catalog.rs::reconcile_solved_primary_template` (`INV-3`), eliminating all path-dependent
    /// `cached_predicted` leakage and stale-track retention.
    pub(crate) fn reconcile_auxiliary_afdb_track(
        self,
        primary: &PrecomputedCluster3d,
        spec: &AuxiliaryAfdbReconcileSpec<'_>,
        cache_hint: AuxiliaryAfdbCacheHint,
    ) -> Option<AfdbDisorderTrack> {
        if !self.primary_needs_auxiliary_afdb_track(primary, spec) {
            return None;
        }
        let cached_predicted = match cache_hint {
            AuxiliaryAfdbCacheHint::ValidatedTrack(track) => return Some(track),
            AuxiliaryAfdbCacheHint::UnvalidatedPredicted(arc) => Some(arc),
            AuxiliaryAfdbCacheHint::None => None,
        };
        self.resolve_parallel_predicted_afdb_track(
            &ParallelAfdbQuery {
                residues: spec.construct_slice.residues(),
                primary_exp: primary,
                exact_member_sid: spec.exact_member_sid,
                target_cid: spec.target_cid,
                structural_hits: spec.structural_hits,
            },
            cached_predicted,
        )
    }

    fn finish_dual_track_resolution(
        self,
        spec: &DualTrackTemplateResolveSpec<'_>,
        sp_cleavage_pos: usize,
        primary: PrecomputedCluster3d,
        cache_hint: AuxiliaryAfdbCacheHint,
        aux_policy: AuxiliaryAfdbPolicy,
    ) -> ResolvedDualTrackTemplates {
        let afdb_disorder_track = match aux_policy {
            AuxiliaryAfdbPolicy::Disabled => None,
            AuxiliaryAfdbPolicy::DeterministicNeeded => {
                let aux_spec = AuxiliaryAfdbReconcileSpec {
                    construct_slice: spec.construct_slice,
                    sp_override: spec.sp_override,
                    sp_cleavage_pos,
                    target_cid: spec.target_cid,
                    exact_member_sid: spec.exact_member_anchor.map(|a| a.seq_id),
                    structural_hits: spec.structural_hits,
                };
                self.reconcile_auxiliary_afdb_track(&primary, &aux_spec, cache_hint)
            }
        };
        ResolvedDualTrackTemplates {
            primary_3d: Some(std::sync::Arc::new(primary)),
            afdb_disorder_track,
        }
    }

    fn run_unpinned_exp_promotion(
        self,
        spec: &DualTrackTemplateResolveSpec<'_>,
        stage5_evaluated: bool,
        sp_cleavage_pos: usize,
        promo_state: &mut ExpPromotionState,
    ) {
        let Some(p3d) = self.structure_vault() else {
            return;
        };
        let residues = spec.construct_slice.residues();
        let extra_hits = if stage5_evaluated {
            &[][..]
        } else {
            spec.structural_hits
        };
        let policy = self.template_ranking_policy(spec.monomer_pref);
        let PartitionedExpCandidates {
            certified: certified_exp,
            unverified: unverified_exp,
        } = self.collect_unpinned_exp_candidates(
            p3d,
            spec,
            promo_state.best_primary.as_ref(),
            promo_state.best_key,
            extra_hits,
            sp_cleavage_pos,
        );
        let query = ExpPromoQuery {
            residues,
            sp_cleavage_pos,
            policy,
        };
        let mut cov_memo = ProjectionCovMemo::default();
        self.promote_best_experimental_candidate(
            certified_exp,
            ExpCandidateOrder::BySortKey,
            query,
            promo_state,
            &mut cov_memo,
        );
        self.promote_best_experimental_candidate(
            unverified_exp,
            ExpCandidateOrder::ByLowerBound,
            query,
            promo_state,
            &mut cov_memo,
        );
    }

    /// Resolves only the primary (experimental-preferred) 3D template without loading any
    /// auxiliary AFDB companion track (used by composite domain windows).
    pub(crate) fn resolve_primary_3d_template_only(
        self,
        spec: &DualTrackTemplateResolveSpec<'_>,
    ) -> Option<std::sync::Arc<PrecomputedCluster3d>> {
        self.resolve_templates_inner(spec, AuxiliaryAfdbPolicy::Disabled)
            .primary_3d
    }

    /// Resolves the primary (experimental-preferred) 3D template and deterministic auxiliary AFDB
    /// companion track (strictly when `primary_needs_auxiliary_afdb_track` holds for non-disorder
    /// 3D topology/DOMAK consumers; zero AFDB overlay on experimental `unmodeled_3d_spans`).
    pub(crate) fn resolve_primary_and_disorder_3d_templates(
        self,
        spec: &DualTrackTemplateResolveSpec<'_>,
    ) -> ResolvedDualTrackTemplates {
        self.resolve_templates_inner(spec, AuxiliaryAfdbPolicy::DeterministicNeeded)
    }

    fn try_promote_afdb_over_low_res_experimental(
        self,
        spec: &DualTrackTemplateResolveSpec<'_>,
        sp_cleavage_pos: usize,
        policy: Option<pvault_query::service::structure3d::TemplateRankingPolicy<'_>>,
        primary: PrecomputedCluster3d,
        promo_state: &mut ExpPromotionState,
        aux_policy: AuxiliaryAfdbPolicy,
    ) -> ResolvedDualTrackTemplates {
        let residues = spec.construct_slice.residues();
        let afdb_track = self.resolve_parallel_predicted_afdb_track(
            &ParallelAfdbQuery {
                residues,
                primary_exp: &primary,
                exact_member_sid: spec.exact_member_anchor.map(|a| a.seq_id),
                target_cid: spec.target_cid,
                structural_hits: spec.structural_hits,
            },
            promo_state.cached_predicted.take().map(std::sync::Arc::new),
        );
        if let Some(track) = afdb_track {
            let p3d_view = self.structure_vault().map(|p| p.index_view());
            if let Some(eval) = project_precomputed_for_promotion_with_view(
                &track.p3d,
                residues,
                sp_cleavage_pos,
                p3d_view.as_ref(),
                policy,
            ) && let Some(afdb_key) = eval.rank_key
                && promo_state.best_key.is_none_or(|bk| afdb_key < bk)
            {
                return ResolvedDualTrackTemplates {
                    primary_3d: Some(track.p3d),
                    afdb_disorder_track: None,
                };
            }
            return self.finish_dual_track_resolution(
                spec,
                sp_cleavage_pos,
                primary,
                AuxiliaryAfdbCacheHint::ValidatedTrack(track),
                aux_policy,
            );
        }
        ResolvedDualTrackTemplates {
            primary_3d: Some(std::sync::Arc::new(primary)),
            afdb_disorder_track: None,
        }
    }

    fn resolve_templates_inner(
        self,
        spec: &DualTrackTemplateResolveSpec<'_>,
        aux_policy: AuxiliaryAfdbPolicy,
    ) -> ResolvedDualTrackTemplates {
        let residues = spec.construct_slice.residues();
        if is_low_complexity_sequence(residues) {
            return ResolvedDualTrackTemplates::default();
        }
        let sp_cleavage_pos =
            resolve_cassette_aware_sp_cleavage_pos(spec.construct_slice, spec.sp_override);
        let (pin, header_tok) = HeaderTemplatePin::classify(spec.header);

        if pin != HeaderTemplatePin::Unpinned
            && let Some(tok) = header_tok
            && let Some(pinned) = self.load_canonical_p3d_chain_as_precomputed(tok)
            && !is_unmodeled_or_low_complexity_p3d_template(&pinned)
            && VaultService::<S>::precomputed_3d_matches_construct_homology(&pinned, residues)
        {
            return self.finish_dual_track_resolution(
                spec,
                sp_cleavage_pos,
                pinned,
                AuxiliaryAfdbCacheHint::None,
                aux_policy,
            );
        }

        let policy = self.template_ranking_policy(spec.monomer_pref);
        let (best_primary, best_key, stage5_evaluated) = if let Some(initial) = self
            .resolve_chain_precomputed_3d(spec.header, residues, spec.target_cid)
            .filter(|loaded| !is_unmodeled_or_low_complexity_p3d_template(loaded))
        {
            let key = evaluate_precomputed_rank_key(&initial, residues, sp_cleavage_pos, policy);
            (Some(initial), Some(key), false)
        } else if let Some((stage5, key)) = self.resolve_stage5_structural_3d_fallback(
            residues,
            spec.structural_hits,
            sp_cleavage_pos,
            policy,
        ) {
            (Some(stage5), Some(key), true)
        } else {
            (None, None, true)
        };
        let mut promo_state = ExpPromotionState {
            best_primary,
            best_key,
            cached_predicted: None,
        };
        self.run_unpinned_exp_promotion(spec, stage5_evaluated, sp_cleavage_pos, &mut promo_state);

        let best_primary_is_surface_eligible =
            promo_state.best_key.is_some_and(|bk| {
                bk.authority.pre_species.coverage_tier
                == pvault_query::service::structure3d::TemplateCoverageTier::PrimaryConstructCover
            }) || promo_state.best_primary.as_ref().is_some_and(|p| {
                AtomConstructProjection::<Construct>::build(p, residues)
                    .has_sufficient_surface_3d_coverage(p, residues)
            });
        if !best_primary_is_surface_eligible
            && let Some((cand, cand_key)) =
                self.resolve_large_experimental_domain_fallback(spec, sp_cleavage_pos, policy)
        {
            promo_state.best_primary = Some(cand);
            promo_state.best_key = Some(cand_key);
        }
        let Some(primary) = promo_state.best_primary.take() else {
            return ResolvedDualTrackTemplates::default();
        };
        let needs_afdb_promotion = promo_state.best_key.is_some_and(|bk| {
            matches!(
                bk.authority.pre_species.accuracy_tier,
                StructuralAccuracyTier::UsableSidechainLowResOrNmrExperimental
                    | StructuralAccuracyTier::UnresolvedSidechainLowResExperimental
                    | StructuralAccuracyTier::LowConfidencePredicted
            )
        });
        if needs_afdb_promotion
            && primary
                .resolved_3d
                .structure_source
                .is_some_and(StructureSource::is_experimental)
        {
            return self.try_promote_afdb_over_low_res_experimental(
                spec,
                sp_cleavage_pos,
                policy,
                primary,
                &mut promo_state,
                aux_policy,
            );
        }
        let cache_hint = promo_state
            .cached_predicted
            .map(std::sync::Arc::new)
            .map_or(
                AuxiliaryAfdbCacheHint::None,
                AuxiliaryAfdbCacheHint::UnvalidatedPredicted,
            );
        self.finish_dual_track_resolution(spec, sp_cleavage_pos, primary, cache_hint, aux_policy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_query::service::structure3d::{
        AssemblyPartnerSpeciesClass, BidirectionalCompleteTier, BioHoloPriority,
        DisulfideResolutionTier, ExactWtTier, FoldedCoreCompleteTier, MonomerAuthorityTier,
        PreSpeciesAuthorityTier, TargetCompletenessTier, TemplateCoverageTier,
        TemplateIdentityTier, TemplatePostIdentityTieKey,
    };

    fn parse_res(s: &str) -> Vec<Residue> {
        s.bytes()
            .map(|b| Residue::from_ascii(b).expect("valid residue"))
            .collect()
    }

    fn mk_exp_rank_key(
        res_hundredths: u16,
        aligned_aa: u16,
        pct_id: u8,
        eff_cov: u8,
        cov_target: u8,
        species_class: AssemblyPartnerSpeciesClass,
    ) -> TemplateRankKey {
        let min_bidir = eff_cov.min(cov_target);
        let (accuracy_tier, resolution_hundredths_key) =
            StructuralAccuracyTier::from_modality_quality(true, res_hundredths, None);
        TemplateRankKey {
            authority: MonomerAuthorityTier {
                pre_species: PreSpeciesAuthorityTier {
                    identity_tier: TemplateIdentityTier::from_pct_id(pct_id),
                    coverage_tier: TemplateCoverageTier::from_aligned_and_pct(aligned_aa, eff_cov),
                    accuracy_tier,
                    target_completeness_tier: TargetCompletenessTier::from_pct(cov_target),
                    folded_core_complete_tier: FoldedCoreCompleteTier::from_pct(eff_cov),
                    bidirectional_complete_tier: BidirectionalCompleteTier::from_min_pct(min_bidir),
                    disulfide_resolution_tier: DisulfideResolutionTier::from_modality_resolution(
                        true,
                        res_hundredths,
                    ),
                    exact_wt_tier: ExactWtTier::from_pct_id(pct_id),
                },
                partner_species_class: species_class,
            },
            tie: TemplatePostIdentityTieKey {
                neg_pct_id_1d: core::cmp::Reverse(pct_id),
                neg_min_bidir_cov_pct: core::cmp::Reverse(min_bidir),
                neg_cov_pct: core::cmp::Reverse(eff_cov),
                resolution_hundredths_key,
                bio_holo_priority: BioHoloPriority::ApoOrInhibitorOnly,
            },
            source_rank: 0,
            secondary_quality_key: 40,
            neg_tm_milli: u16::MAX,
            chain_id: 1,
        }
    }

    #[test]
    fn identity_mismatch_prefilter_respects_all_earlier_template_rank_tiers() {
        // 1. Incumbent is 98% CrossSpeciesHeteromer; 96% SameSpeciesOrMonomer candidate beats it
        //    at field 8 (`assembly_partner_species_class`), so pre-filter MUST NOT apply.
        let bk_hetero = mk_exp_rank_key(
            200,
            180,
            98,
            100,
            100,
            AssemblyPartnerSpeciesClass::CrossSpeciesHeteromer,
        );
        let cand_mono = mk_exp_rank_key(
            160,
            180,
            100,
            100,
            100,
            AssemblyPartnerSpeciesClass::SameSpeciesOrMonomer,
        );
        assert!(
            !can_apply_identity_mismatch_prefilter(cand_mono, bk_hetero),
            "SameSpeciesOrMonomer candidate must not be pruned against 98% CrossSpeciesHeteromer"
        );

        // 2. Incumbent is 100%-WT partial (55% cov -> SubCoreCoverage); full-core standalone
        //    candidate beats it at fields 4-6, so pre-filter MUST NOT apply.
        let bk_partial = mk_exp_rank_key(
            200,
            110,
            100,
            55,
            100,
            AssemblyPartnerSpeciesClass::SameSpeciesOrMonomer,
        );
        assert_eq!(
            bk_partial.authority.pre_species.coverage_tier,
            TemplateCoverageTier::PrimaryConstructCover
        );
        assert_eq!(
            bk_partial.authority.pre_species.folded_core_complete_tier,
            FoldedCoreCompleteTier::SubCoreCoverage
        );
        let cand_full = mk_exp_rank_key(
            180,
            200,
            100,
            100,
            100,
            AssemblyPartnerSpeciesClass::SameSpeciesOrMonomer,
        );
        assert!(
            !can_apply_identity_mismatch_prefilter(cand_full, bk_partial),
            "Full-core standalone candidate must not be pruned against 100% 55%-coverage partial"
        );

        // 3. Same prefix tiers & same species class -> pre-filter applies cleanly.
        let bk_mono = mk_exp_rank_key(
            180,
            154,
            99,
            100,
            95,
            AssemblyPartnerSpeciesClass::SameSpeciesOrMonomer,
        );
        assert!(
            can_apply_identity_mismatch_prefilter(cand_mono, bk_mono),
            "Equal fields 1..=6 and non-improving species class must permit mismatch pre-filter"
        );
    }

    #[test]
    fn identity_mismatch_prefilter_handles_nterm_scars_gaps_and_tandem_repeats() {
        // 1. 100%-WT crystal with N-terminal cloning scar (`GS`) immediately left of the first
        //    8-mer seed (len = 48 -> q_seed_start = (40 * 1) / 6 = 6): backward scan stops at the
        //    scar boundary instead of falsely counting a tautological mismatch.
        let core = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNL";
        let query = parse_res(core);
        let mut scarred = parse_res(core);
        scarred[4] = Residue::G;
        scarred[5] = Residue::S;
        assert!(
            !residues_exceed_identity_mismatch_budget(&scarred[4..], &query, 100),
            "N-terminal cloning scar / loop gap immediately left of seed must not reject 100%-WT"
        );

        // 2. 100%-WT tandem-repeat construct where all 8-mer seeds appear twice: unique-seed guard
        //    must decline off-register anchoring and return false.
        let unit = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV";
        let tandem = parse_res(&format!("{unit}{unit}"));
        assert!(
            !residues_exceed_identity_mismatch_budget(&tandem, &tandem, 100),
            "100%-WT tandem-repeat construct must never be rejected by non-unique seed anchoring"
        );

        // 3. 100%-WT crystal missing a 2-residue flexible loop `[SG]` where `cand[c + 1] ==
        //    query[q + 1]` (`...KLE[SG]AGVT...` vs `...KLEAGVT...`): strict 3-residue
        //    re-synchronization check must stop at the loop gap rather than falsely pruning.
        let query_loop = parse_res("MKTAYIAKQRQISFVKSHFSRKLESGAGVTEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
        let cand_gapped = parse_res("MKTAYIAKQRQISFVKSHFSRKLEAGVTEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
        assert!(
            !residues_exceed_identity_mismatch_budget(&cand_gapped, &query_loop, 100),
            "100%-WT crystal missing a flexible [SG] loop with coincidental +1 match must not be pruned"
        );

        // 4. Tandem-repeat query `X1 + X2` sharing the 8-mer seed while differing by 1 residue vs
        //    a single-domain 100%-WT crystal `X2`: symmetric query+cand uniqueness must decline
        //    off-register anchoring onto `X1` and return false.
        let x1 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV";
        let x2 = "MKTAYIAKQRQISFVKSHFSWQLEERLGLIEVQAPILSRV";
        let query_tandem = parse_res(&format!("{x1}{x2}"));
        let cand_x2 = parse_res(x2);
        assert!(
            !residues_exceed_identity_mismatch_budget(&cand_x2, &query_tandem, 100),
            "Single-domain 100%-WT crystal X2 must not anchor off-register onto repeat copy X1 in query"
        );

        // 5. Genuine internal point mutation (flanked by identical runs) IS caught at 100% budget.
        let mut mutant = parse_res(core);
        mutant[24] = Residue::W;
        assert!(
            residues_exceed_identity_mismatch_budget(&mutant, &query, 100),
            "Genuine flanked point mutation must exceed 100%-WT mismatch budget"
        );
    }

    #[test]
    fn wave14a_prefilter_never_prunes_atomic_xray_candidate_against_twilight_incumbent() {
        // INV-W14A-DISULFIDE-RES-RANK-5: TFRC 1.85 A X-ray `6OKD_B` (97% ID, SameSpeciesHeteromer)
        // must NEVER be pruned by `can_apply_identity_mismatch_prefilter` against 2.40 A cryo-EM
        // twilight incumbent `11QC_A` (100% ID, SameSpeciesOrMonomer) because `cand_lb` has
        // `AtomicUnambiguous` vs incumbent `TwilightOrLower`.
        let bk_11qc = mk_exp_rank_key(
            240,
            600,
            100,
            84,
            100,
            AssemblyPartnerSpeciesClass::SameSpeciesOrMonomer,
        );
        let cand_lb_6okd = mk_exp_rank_key(
            185,
            580,
            100,
            81,
            100,
            AssemblyPartnerSpeciesClass::SameSpeciesHeteromer,
        );
        assert!(
            !can_apply_identity_mismatch_prefilter(cand_lb_6okd, bk_11qc),
            "1.85 A AtomicUnambiguous candidate must NOT be pre-filtered against 2.40 A TwilightOrLower incumbent"
        );
    }
}
