//! Single-Chain Dual-Track 3D `.p3d` / AFDB Template Resolution & Candidate Ranking.

use crate::chain_eval::frames::{
    is_low_complexity_sequence, is_unmodeled_or_low_complexity_p3d_chain_with_table,
    is_unmodeled_or_low_complexity_p3d_template,
};
use crate::chain_eval::organelle::{MIN_EXP_3D_CORROB_ALIGNED_PAIRS, MIN_EXP_3D_CORROB_PCT_ID};
use crate::projection::{AtomConstructProjection, ProjectedIdentityCoverage};
use crate::surface_and_rescue::{
    AfdbDisorderTrack, DualTrackTemplateResolveSpec, ResolvedDualTrackTemplates,
    SecondaryExperimentalRef,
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
    AfdbDisorderRankKey, TemplateRankKey, TemplateRankingPolicy,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{
    AccessionDomainQuery, AfdbModelSelector, CrossTableJoinKey, LocalP3dMmapStorage,
    P3dChainSelector, P3dStructuralSearchHitDto, StructureVaultReader,
};
use std::borrow::Cow;

const MAX_EXP_PROMOTION_CANDIDATES: usize = 8;
const MAX_AFDB_DISORDER_CANDIDATE_LOADS: usize = 2;
const MAX_SECONDARY_EXP_CANDIDATE_LOADS: usize = 4;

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
pub(super) fn exact_target_cov_pct(aligned_pairs: usize, template_atom_len: usize) -> u8 {
    if template_atom_len == 0 {
        return 0;
    }
    u8::try_from((aligned_pairs.saturating_mul(100) / template_atom_len).min(100)).unwrap_or(100)
}

#[inline]
fn compute_template_rank_key_in_view(
    p3d_ctx: &PrecomputedCluster3d,
    cov: ProjectedIdentityCoverage,
    p3d_view: &pvault_storage::p3d::P3dPinnedIndexView<'_>,
    policy: Option<TemplateRankingPolicy<'_>>,
) -> TemplateRankKey {
    let is_exp = p3d_ctx
        .resolved_3d
        .structure_source
        .is_some_and(StructureSource::is_experimental);
    let cov_target_pct = exact_target_cov_pct(cov.aligned_pairs, p3d_ctx.atoms0.len());
    TemplateRankKey::from_precomputed_3d(
        p3d_ctx,
        cov.pct_id_1d,
        cov.effective_cov_pct(is_exp),
        cov_target_pct,
    )
    .with_optional_ranking_policy_in_view(p3d_ctx.chain_id(), p3d_view, policy)
}

#[inline]
fn compute_template_rank_key(
    p3d_ctx: &PrecomputedCluster3d,
    cov: ProjectedIdentityCoverage,
    policy: Option<TemplateRankingPolicy<'_>>,
) -> TemplateRankKey {
    let is_exp = p3d_ctx
        .resolved_3d
        .structure_source
        .is_some_and(StructureSource::is_experimental);
    let cov_target_pct = exact_target_cov_pct(cov.aligned_pairs, p3d_ctx.atoms0.len());
    TemplateRankKey::from_precomputed_3d(
        p3d_ctx,
        cov.pct_id_1d,
        cov.effective_cov_pct(is_exp),
        cov_target_pct,
    )
    .with_optional_ranking_policy(p3d_ctx.chain_id(), policy)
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
    compute_template_rank_key(p3d_ctx, cov, policy)
}

pub(super) fn filter_non_poly_unknown_holo_hits<'a>(
    p3d: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    structural_hits: &'a [P3dStructuralSearchHitDto],
) -> Cow<'a, [P3dStructuralSearchHitDto]> {
    let Some(packed_table) = p3d.and_then(StructureVaultReader::packed_residue_table) else {
        return Cow::Borrowed(structural_hits);
    };
    let is_bad = |hit: &P3dStructuralSearchHitDto| {
        hit.pct_id_1d >= crate::chain_eval::holo_propagate::HOLO_PROPAGATION_MIN_PCT_ID
            && P3dChainId::new(hit.chain_id).is_some_and(|cid| {
                is_unmodeled_or_low_complexity_p3d_chain_with_table(Some(&packed_table), cid)
            })
    };
    if !structural_hits.iter().any(is_bad) {
        return Cow::Borrowed(structural_hits);
    }
    Cow::Owned(
        structural_hits
            .iter()
            .filter(|hit| !is_bad(hit))
            .cloned()
            .collect(),
    )
}

struct ProjectedPromotionEval {
    rank_key: Option<TemplateRankKey>,
    projection: AtomConstructProjection,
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
        .then(|| match p3d_view {
            Some(v) => compute_template_rank_key_in_view(p3d_ctx, cov, v, policy),
            None => compute_template_rank_key(p3d_ctx, cov, policy),
        });
    Some(ProjectedPromotionEval {
        rank_key,
        projection: proj,
        cov,
    })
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
/// (`AUDIT-KI-06`). Higher key strictly wins:
/// `(aligned_pairs desc, pct_id_1d desc, res_centi_a_key asc, chain_id asc)` where unannotated/NMR
/// resolution `0` canonicalizes to `u16::MAX`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct SecondaryExpRankKey {
    aligned_pairs: usize,
    pct_id_1d: u8,
    rev_res_centi_a: core::cmp::Reverse<u16>,
    rev_cid: core::cmp::Reverse<u32>,
}

impl SecondaryExpRankKey {
    #[inline]
    fn canonical_res_centi_a(
        p3d_view: &pvault_storage::p3d::P3dPinnedIndexView<'_>,
        cid: P3dChainId,
    ) -> u16 {
        let raw = p3d_view
            .soa_3d()
            .resolution_hundredths_at(cid.get() as usize);
        if raw == 0 { u16::MAX } else { raw }
    }

    #[inline]
    fn new(aligned_pairs: usize, pct_id_1d: u8, res_centi_a_key: u16, cid: P3dChainId) -> Self {
        Self {
            aligned_pairs,
            pct_id_1d,
            rev_res_centi_a: core::cmp::Reverse(res_centi_a_key),
            rev_cid: core::cmp::Reverse(cid.get()),
        }
    }
}

#[derive(Copy, Clone)]
struct SecondaryExpCandidate {
    cid: P3dChainId,
    est_key: SecondaryExpRankKey,
    ub_key: SecondaryExpRankKey,
}

fn push_secondary_exp_candidate(
    dst: &mut Vec<SecondaryExpCandidate>,
    p3d_view: &pvault_storage::p3d::P3dPinnedIndexView<'_>,
    cid: P3dChainId,
    est_aligned: usize,
    est_pct_id: u8,
    construct_len: usize,
) {
    let c_idx = cid.get() as usize;
    if !p3d_view
        .soa_3d()
        .source(c_idx)
        .is_some_and(StructureSource::is_experimental)
    {
        return;
    }
    let span_len = p3d_view
        .chains()
        .get(c_idx)
        .map_or(0usize, |e| usize::from(e.span_len));
    let ub_aligned = span_len.min(construct_len);
    if ub_aligned < MIN_EXP_3D_CORROB_ALIGNED_PAIRS {
        return;
    }
    let res_key = SecondaryExpRankKey::canonical_res_centi_a(p3d_view, cid);
    let est_key = SecondaryExpRankKey::new(est_aligned.min(ub_aligned), est_pct_id, res_key, cid);
    let ub_key = SecondaryExpRankKey::new(ub_aligned, 100, res_key, cid);
    dst.push(SecondaryExpCandidate {
        cid,
        est_key,
        ub_key,
    });
}

fn dedup_secondary_candidates(cands: &mut Vec<SecondaryExpCandidate>) {
    cands.sort_unstable_by(|a, b| {
        a.cid
            .get()
            .cmp(&b.cid.get())
            .then_with(|| b.est_key.cmp(&a.est_key))
    });
    cands.dedup_by_key(|c| c.cid);
}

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
    let stem = pvault_query::service::colabfold::normalize_colabfold_template_id(
        acc,
        p3d_ctx.chain_id().get(),
    );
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

/// Unpinned experimental template promotion candidates partitioned into certified
/// (`.p3djoin` / Stage-5 homology-verified) vs. unverified `ByAccession` fallback lists.
/// Candidate pair separating best-first heuristic ordering (`sort_key`) from a strict mathematical
/// lower-bound key (`lb_key <= exact_key`) for branch-and-bound pruning (`P0-3a`).
#[derive(Copy, Clone)]
struct RankedExpCandidate {
    cid: P3dChainId,
    sort_key: TemplateRankKey,
    lb_key: TemplateRankKey,
}

struct PartitionedExpCandidates {
    certified: Vec<RankedExpCandidate>,
    unverified: Vec<RankedExpCandidate>,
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
        let construct_len_u32 = u32::try_from(construct_len).unwrap_or(u32::MAX);
        let mut eligible: Vec<(&P3dStructuralSearchHitDto, TemplateRankKey, TemplateRankKey)> =
            structural_hits
                .iter()
                .filter(|h| h.pct_id_1d >= 40 && h.cov_query >= 50)
                .map(|h| {
                    let view_cid = p3d_view.as_ref().and_then(|v| {
                        P3dChainId::new(h.chain_id).filter(|&c| v.chain_entry(c).is_some())
                    });
                    let is_exp = p3d_view
                        .as_ref()
                        .and_then(|v| view_cid.and_then(|c| v.soa_3d().source(c.get() as usize)))
                        .map_or_else(
                            || StructureSource::is_experimental_label(&h.source),
                            StructureSource::is_experimental,
                        );
                    let eff_cov = structural_hit_effective_cov_pct(
                        h,
                        construct_len,
                        sp_cleavage_pos,
                        is_exp,
                    );
                    let mut sort_key = TemplateRankKey::from_structural_hit(
                        h,
                        p3d_view.as_ref(),
                        eff_cov,
                        h.cov_target,
                    );
                    let mut lb_key = if let (Some(v), Some(cid)) = (p3d_view.as_ref(), view_cid) {
                        sort_key = sort_key.with_optional_ranking_policy_in_view(cid, v, policy);
                        let span_len = v.chain_entry(cid).map_or(0, |e| e.span_len);
                        let lb_eff_cov =
                            optimistic_exp_cov_pct(span_len, construct_len, sp_cleavage_pos);
                        let lb_cov_target =
                            pvault_query::service::structure3d::optimistic_target_cov_pct(
                                u32::from(span_len),
                                construct_len_u32,
                            );
                        sort_key.with_coverage_and_identity(100, lb_eff_cov, lb_cov_target)
                    } else {
                        if let Some(cid) = view_cid {
                            sort_key = sort_key.with_optional_ranking_policy(cid, policy);
                        }
                        let target_span_len = u32::from(h.target_span.len_u16());
                        let opt_t = pvault_query::service::structure3d::optimistic_target_cov_pct(
                            target_span_len,
                            construct_len_u32,
                        );
                        let mut k = TemplateRankKey::from_structural_hit(
                            h,
                            None,
                            100,
                            opt_t.max(h.cov_target),
                        );
                        k.identity_tier =
                            pvault_query::service::structure3d::TemplateIdentityTier::IdenticalOrPointMutant;
                        k.neg_pct_id_1d = core::cmp::Reverse(100);
                        k
                    };
                    // Match `exact_key.neg_tm_milli` unconditionally so `lb_key <= exact_key`
                    // holds even on exact ties with finite `tm_score`.
                    lb_key.neg_tm_milli = sort_key.neg_tm_milli;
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
}

struct ExpPromotionState {
    best_primary: Option<PrecomputedCluster3d>,
    best_key: Option<TemplateRankKey>,
    cached_predicted: Option<PrecomputedCluster3d>,
    cached_secondary_exp: Option<(SecondaryExpRankKey, SecondaryExperimentalRef)>,
    decoded_exp_cids: Vec<P3dChainId>,
}

struct SecondaryExpHandoff {
    cached_secondary_exp: Option<(SecondaryExpRankKey, SecondaryExperimentalRef)>,
    decoded_exp_cids: Vec<P3dChainId>,
    sp_cleavage_pos: usize,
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
    explicit_cov: Option<u8>,
    explicit_cov_target: Option<u8>,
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
        if self.entries.len() >= MAX_EXP_PROMOTION_CANDIDATES {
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

fn push_ranked_exp_cid(
    dst: &mut Vec<RankedExpCandidate>,
    ctx: ExpRankCtx<'_>,
    cid: P3dChainId,
    est: ExpCoverageEstimate,
) {
    if Some(cid) == ctx.incumbent_cid {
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
    let span_len = ctx.p3d_view.chains().get(c_idx).map_or(0, |e| e.span_len);
    let construct_len_u32 = u32::try_from(ctx.construct_len).unwrap_or(u32::MAX);
    let lb_eff_cov = optimistic_exp_cov_pct(span_len, ctx.construct_len, ctx.sp_cleavage_pos);
    let lb_cov_target = pvault_query::service::structure3d::optimistic_target_cov_pct(
        u32::from(span_len),
        construct_len_u32,
    );
    let sort_key = TemplateRankKey::from_p3d_chain_in_view(
        cid,
        ctx.p3d_view,
        est.est_pct_id,
        est.explicit_cov.unwrap_or(lb_eff_cov),
        est.explicit_cov_target.unwrap_or(lb_cov_target),
    )
    .with_optional_ranking_policy_in_view(cid, ctx.p3d_view, ctx.policy);
    let lb_key =
        if est.est_pct_id == 100 && est.explicit_cov.is_none() && est.explicit_cov_target.is_none()
        {
            sort_key
        } else {
            sort_key.with_coverage_and_identity(100, lb_eff_cov, lb_cov_target)
        };
    dst.push(RankedExpCandidate {
        cid,
        sort_key,
        lb_key,
    });
}

/// Lossless branch-and-bound push for `unverified` (`ByAccession`) experimental candidates:
/// skips per-chain assembly-partner species checks and vector insertion whenever the optimistic
/// pre-policy `lb_key` (`SameSpeciesOrMonomer <= CrossSpeciesHeteromer`) is already `>= best_key`
/// (`INV-L6-RESOLVE-RANK-4`).
fn push_unverified_exp_cid(
    dst: &mut Vec<RankedExpCandidate>,
    ctx: ExpRankCtx<'_>,
    cid: P3dChainId,
    incumbent_best_key: Option<TemplateRankKey>,
) {
    if Some(cid) == ctx.incumbent_cid {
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
    let span_len = ctx.p3d_view.chains().get(c_idx).map_or(0, |e| e.span_len);
    let construct_len_u32 = u32::try_from(ctx.construct_len).unwrap_or(u32::MAX);
    let lb_eff_cov = optimistic_exp_cov_pct(span_len, ctx.construct_len, ctx.sp_cleavage_pos);
    let lb_cov_target = pvault_query::service::structure3d::optimistic_target_cov_pct(
        u32::from(span_len),
        construct_len_u32,
    );
    let pre_policy_lb =
        TemplateRankKey::from_p3d_chain_in_view(cid, ctx.p3d_view, 100, lb_eff_cov, lb_cov_target);
    if incumbent_best_key.is_some_and(|bk| pre_policy_lb >= bk) {
        return;
    }
    let lb_key = pre_policy_lb.with_optional_ranking_policy_in_view(cid, ctx.p3d_view, ctx.policy);
    if incumbent_best_key.is_some_and(|bk| lb_key >= bk) {
        return;
    }
    dst.push(RankedExpCandidate {
        cid,
        sort_key: lb_key,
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
        let incumbent_cid = incumbent.map(PrecomputedCluster3d::chain_id);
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

        certified.sort_unstable_by_key(|c| (c.cid.get(), c.sort_key));
        certified.dedup_by_key(|c| c.cid);

        if let Some(inc) = incumbent {
            for_each_by_accession_uncertified_cid(
                p3d,
                inc,
                |cid| {
                    certified
                        .binary_search_by_key(&cid.get(), |c| c.cid.get())
                        .is_ok()
                },
                |cid| {
                    push_unverified_exp_cid(&mut unverified, rank_ctx, cid, incumbent_best_key);
                },
            );
        }

        certified.sort_unstable_by_key(|c| c.sort_key);
        unverified.sort_unstable_by_key(|c| (c.cid.get(), c.lb_key));
        unverified.dedup_by_key(|c| c.cid);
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
        let soa = rank_ctx.p3d_view.soa_3d();
        let chains = rank_ctx.p3d_view.chains();
        let construct_len = rank_ctx.construct_len;
        let construct_len_u32 = u32::try_from(construct_len).unwrap_or(u32::MAX);
        // INV-TEMPLATE-UNIFIED-RESOLVER-1: probe exact raw + SP-stripped mature `BySeqHash`
        // candidates via the single canonical resolver before `.p3djoin` / Stage-5 hits.
        for_each_seq_hash_p3d_candidate(
            p3d,
            spec.construct_slice.residues(),
            SeqHashProbePolicy::RawAndSpMature {
                sp_cleavage_override: (rank_ctx.sp_cleavage_pos > 0)
                    .then_some(rank_ctx.sp_cleavage_pos),
            },
            |cid| {
                push_ranked_exp_cid(
                    certified,
                    rank_ctx,
                    cid,
                    ExpCoverageEstimate {
                        est_pct_id: 100,
                        explicit_cov: None,
                        explicit_cov_target: None,
                    },
                );
            },
        );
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
            let est_cov_target = pvault_query::service::structure3d::optimistic_target_cov_pct(
                u32::from(span_len),
                u32::from(e.chain_atom_len),
            );
            push_ranked_exp_cid(
                certified,
                rank_ctx,
                e.chain_id,
                ExpCoverageEstimate {
                    est_pct_id,
                    explicit_cov: Some(est_cov),
                    explicit_cov_target: Some(est_cov_target),
                },
            );
        });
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
            let eff_cov = structural_hit_effective_cov_pct(
                hit,
                construct_len,
                rank_ctx.sp_cleavage_pos,
                true,
            );
            let sort_key = TemplateRankKey::from_structural_hit(
                hit,
                Some(rank_ctx.p3d_view),
                eff_cov,
                hit.cov_target,
            )
            .with_optional_ranking_policy_in_view(
                cid,
                rank_ctx.p3d_view,
                rank_ctx.policy,
            );
            let span_len = chains.get(cid.get() as usize).map_or(0, |e| e.span_len);
            let lb_eff_cov =
                optimistic_exp_cov_pct(span_len, construct_len, rank_ctx.sp_cleavage_pos);
            let lb_cov_target = pvault_query::service::structure3d::optimistic_target_cov_pct(
                u32::from(span_len),
                construct_len_u32,
            );
            let mut lb_key = sort_key.with_coverage_and_identity(100, lb_eff_cov, lb_cov_target);
            lb_key.neg_tm_milli = u16::MAX;
            certified.push(RankedExpCandidate {
                cid,
                sort_key,
                lb_key,
            });
        }
    }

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
        for cand in candidates.into_iter().take(MAX_EXP_PROMOTION_CANDIDATES) {
            if state.best_key.is_some_and(|bk| cand.lb_key >= bk) {
                if order == ExpCandidateOrder::ByLowerBound {
                    break;
                }
                continue;
            }
            if is_unmodeled_or_low_complexity_p3d_chain_with_table(packed_table.as_ref(), cand.cid)
            {
                continue;
            }
            state.decoded_exp_cids.push(cand.cid);
            let Some(loaded) = self.load_p3d_chain_as_precomputed(cand.cid) else {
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
                    let rank_key = match p3d_view.as_ref() {
                        Some(v) => compute_template_rank_key_in_view(&loaded, cov, v, query.policy),
                        None => compute_template_rank_key(&loaded, cov, query.policy),
                    };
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
            } else if loaded
                .resolved_3d
                .structure_source
                .is_some_and(StructureSource::is_experimental)
                && eval.cov.pct_id_1d >= MIN_EXP_3D_CORROB_PCT_ID
                && eval.cov.aligned_pairs >= MIN_EXP_3D_CORROB_ALIGNED_PAIRS
                && let Some(ref view) = p3d_view
            {
                let res_key = SecondaryExpRankKey::canonical_res_centi_a(view, cand.cid);
                let sec_key = SecondaryExpRankKey::new(
                    eval.cov.aligned_pairs,
                    eval.cov.pct_id_1d,
                    res_key,
                    cand.cid,
                );
                if state
                    .cached_secondary_exp
                    .as_ref()
                    .is_none_or(|(bk, _)| sec_key > *bk)
                {
                    state.cached_secondary_exp = Some((
                        sec_key,
                        SecondaryExperimentalRef {
                            p3d: std::sync::Arc::new(loaded),
                            projection: eval.projection,
                        },
                    ));
                }
            }
        }
    }

    fn collect_secondary_exp_candidates(
        self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        spec: &DualTrackTemplateResolveSpec<'_>,
        primary_non_exp: &PrecomputedCluster3d,
        sp_cleavage_pos: usize,
    ) -> (Vec<SecondaryExpCandidate>, Vec<SecondaryExpCandidate>) {
        let residues = spec.construct_slice.residues();
        let construct_len = residues.len();
        let p3d_view = p3d.index_view();
        let chains = p3d_view.chains();
        let mut certified = Vec::new();
        let mut unverified = Vec::new();

        for_each_seq_hash_p3d_candidate(
            p3d,
            residues,
            SeqHashProbePolicy::RawAndSpMature {
                sp_cleavage_override: (sp_cleavage_pos > 0).then_some(sp_cleavage_pos),
            },
            |cid| {
                let span_len = chains
                    .get(cid.get() as usize)
                    .map_or(0usize, |c| usize::from(c.span_len));
                push_secondary_exp_candidate(
                    &mut certified,
                    &p3d_view,
                    cid,
                    span_len,
                    100,
                    construct_len,
                );
            },
        );
        self.for_each_p3d_join_entry_for_anchor(spec.exact_member_anchor, spec.target_cid, |e| {
            let est_id = if e.flags.is_near_exact_mutant() {
                95
            } else {
                100
            };
            push_secondary_exp_candidate(
                &mut certified,
                &p3d_view,
                e.chain_id,
                usize::from(e.chain_atom_len),
                est_id,
                construct_len,
            );
        });
        for hit in spec.structural_hits {
            if hit.pct_id_1d < MIN_EXP_3D_CORROB_PCT_ID
                || (hit.aln_len as usize) < MIN_EXP_3D_CORROB_ALIGNED_PAIRS
            {
                continue;
            }
            if let Some(cid) = P3dChainId::new(hit.chain_id) {
                push_secondary_exp_candidate(
                    &mut certified,
                    &p3d_view,
                    cid,
                    hit.aln_len as usize,
                    hit.pct_id_1d,
                    construct_len,
                );
            }
        }

        dedup_secondary_candidates(&mut certified);

        for_each_by_accession_uncertified_cid(
            p3d,
            primary_non_exp,
            |cid| {
                certified
                    .binary_search_by_key(&cid.get(), |c| c.cid.get())
                    .is_ok()
            },
            |cid| {
                let span_len = chains
                    .get(cid.get() as usize)
                    .map_or(0usize, |c| usize::from(c.span_len));
                push_secondary_exp_candidate(
                    &mut unverified,
                    &p3d_view,
                    cid,
                    span_len,
                    100,
                    construct_len,
                );
            },
        );

        dedup_secondary_candidates(&mut unverified);
        certified.sort_unstable_by_key(|a| std::cmp::Reverse(a.est_key));
        unverified.sort_unstable_by_key(|a| std::cmp::Reverse(a.ub_key));
        (certified, unverified)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SecondaryCandidateOrder {
    ByEstimatedKey,
    ByUpperBound,
}

struct SecondaryExpEvalState {
    decoded_exp_cids: Vec<P3dChainId>,
    remaining_loads: usize,
    best: Option<(SecondaryExpRankKey, SecondaryExperimentalRef)>,
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn evaluate_secondary_exp_candidates(
        self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        candidates: &[SecondaryExpCandidate],
        order: SecondaryCandidateOrder,
        residues: &[Residue],
        state: &mut SecondaryExpEvalState,
    ) {
        let p3d_view = p3d.index_view();
        let packed_table = p3d.packed_residue_table();
        for cand in candidates {
            if state.remaining_loads == 0 {
                break;
            }
            if state.decoded_exp_cids.contains(&cand.cid) {
                continue;
            }
            if state
                .best
                .as_ref()
                .is_some_and(|(bk, _)| cand.ub_key <= *bk)
            {
                if order == SecondaryCandidateOrder::ByUpperBound {
                    break;
                }
                continue;
            }
            if is_unmodeled_or_low_complexity_p3d_chain_with_table(packed_table.as_ref(), cand.cid)
            {
                continue;
            }
            state.remaining_loads -= 1;
            let Some(loaded) = self.load_p3d_chain_as_precomputed(cand.cid) else {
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
            let proj = AtomConstructProjection::build(&loaded, residues);
            let cov =
                proj.projected_identity_and_coverage(loaded.active_3d_residues(), residues, 0);
            if cov.pct_id_1d < MIN_EXP_3D_CORROB_PCT_ID
                || cov.aligned_pairs < MIN_EXP_3D_CORROB_ALIGNED_PAIRS
            {
                continue;
            }
            let res_key = SecondaryExpRankKey::canonical_res_centi_a(&p3d_view, cand.cid);
            let exact_key =
                SecondaryExpRankKey::new(cov.aligned_pairs, cov.pct_id_1d, res_key, cand.cid);
            if state.best.as_ref().is_none_or(|(bk, _)| exact_key > *bk) {
                state.best = Some((
                    exact_key,
                    SecondaryExperimentalRef {
                        p3d: std::sync::Arc::new(loaded),
                        projection: proj,
                    },
                ));
            }
        }
    }

    fn resolve_secondary_experimental_ref(
        self,
        spec: &DualTrackTemplateResolveSpec<'_>,
        primary_non_exp: &PrecomputedCluster3d,
        handoff: SecondaryExpHandoff,
    ) -> Option<SecondaryExperimentalRef> {
        let p3d = self.structure_vault()?;
        let residues = spec.construct_slice.residues();
        if residues.len() < MIN_EXP_3D_CORROB_ALIGNED_PAIRS {
            return None;
        }
        let (certified, unverified) = self.collect_secondary_exp_candidates(
            p3d,
            spec,
            primary_non_exp,
            handoff.sp_cleavage_pos,
        );
        let mut state = SecondaryExpEvalState {
            decoded_exp_cids: handoff.decoded_exp_cids,
            remaining_loads: MAX_SECONDARY_EXP_CANDIDATE_LOADS,
            best: handoff.cached_secondary_exp,
        };
        self.evaluate_secondary_exp_candidates(
            p3d,
            &certified,
            SecondaryCandidateOrder::ByEstimatedKey,
            residues,
            &mut state,
        );
        self.evaluate_secondary_exp_candidates(
            p3d,
            &unverified,
            SecondaryCandidateOrder::ByUpperBound,
            residues,
            &mut state,
        );
        state.best.map(|(_, sec_ref)| sec_ref)
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_parallel_afdb_disorder_track(
        self,
        spec: &DualTrackTemplateResolveSpec<'_>,
        primary_exp: &PrecomputedCluster3d,
        cached_predicted: Option<PrecomputedCluster3d>,
    ) -> Option<AfdbDisorderTrack> {
        let residues = spec.construct_slice.residues();
        if let Some(cached) = cached_predicted
            && let Some(track) =
                validate_afdb_disorder_candidate_arc(std::sync::Arc::new(cached), residues)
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
        self.for_each_p3d_join_entry_for_anchor(spec.exact_member_anchor, spec.target_cid, |e| {
            push_pred_cid(e.chain_id);
        });
        if let Some(sec) = primary_exp.resolved_3d.secondary_accession.as_deref() {
            for_each_accession_join_chain(p3d, sec, &mut push_pred_cid);
        }
        for hit in spec.structural_hits {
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

    fn finish_dual_track_resolution(
        self,
        spec: &DualTrackTemplateResolveSpec<'_>,
        primary: PrecomputedCluster3d,
        cached_predicted: Option<PrecomputedCluster3d>,
        sec_handoff: SecondaryExpHandoff,
    ) -> ResolvedDualTrackTemplates {
        let is_exp = primary
            .resolved_3d
            .structure_source
            .is_some_and(StructureSource::is_experimental);
        let (afdb_disorder_track, secondary_experimental_ref) = if is_exp {
            (
                self.resolve_parallel_afdb_disorder_track(spec, &primary, cached_predicted),
                None,
            )
        } else {
            (
                None,
                self.resolve_secondary_experimental_ref(spec, &primary, sec_handoff),
            )
        };
        ResolvedDualTrackTemplates {
            primary_3d: Some(std::sync::Arc::new(primary)),
            afdb_disorder_track,
            secondary_experimental_ref,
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

    /// Resolves the primary (experimental-preferred) 3D template and optional parallel AFDB
    /// disorder track under [`TemplateRankKey`] (`INV-3D-TEMPLATE-TIER-RANK-1`,
    /// `INV-3D-DUAL-TRACK-DISORDER-2`, `INV-AUDIT-PARITY-3`).
    pub(crate) fn resolve_primary_and_disorder_3d_templates(
        self,
        spec: &DualTrackTemplateResolveSpec<'_>,
    ) -> ResolvedDualTrackTemplates {
        let residues = spec.construct_slice.residues();
        if is_low_complexity_sequence(residues) {
            return ResolvedDualTrackTemplates {
                primary_3d: None,
                afdb_disorder_track: None,
                secondary_experimental_ref: None,
            };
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
                pinned,
                None,
                SecondaryExpHandoff {
                    cached_secondary_exp: None,
                    decoded_exp_cids: Vec::new(),
                    sp_cleavage_pos,
                },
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
            cached_secondary_exp: None,
            decoded_exp_cids: Vec::new(),
        };
        self.run_unpinned_exp_promotion(spec, stage5_evaluated, sp_cleavage_pos, &mut promo_state);

        let Some(primary) = promo_state.best_primary else {
            return ResolvedDualTrackTemplates {
                primary_3d: None,
                afdb_disorder_track: None,
                secondary_experimental_ref: None,
            };
        };
        self.finish_dual_track_resolution(
            spec,
            primary,
            promo_state.cached_predicted,
            SecondaryExpHandoff {
                cached_secondary_exp: promo_state.cached_secondary_exp,
                decoded_exp_cids: promo_state.decoded_exp_cids,
                sp_cleavage_pos,
            },
        )
    }
}
