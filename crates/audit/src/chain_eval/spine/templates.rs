//! Single-Chain Dual-Track 3D `.p3d` / AFDB Template Resolution & Candidate Ranking.

use crate::chain_eval::frames::{
    is_low_complexity_sequence, is_unmodeled_or_low_complexity_p3d_chain_packed,
    is_unmodeled_or_low_complexity_p3d_template,
};
use crate::chain_eval::organelle::{MIN_EXP_3D_CORROB_ALIGNED_PAIRS, MIN_EXP_3D_CORROB_PCT_ID};
use crate::projection::AtomConstructProjection;
use crate::surface_and_rescue::{
    AfdbDisorderTrack, DualTrackTemplateResolveSpec, ResolvedDualTrackTemplates,
    SecondaryExperimentalRef,
};
use pvault_3d::PerResidue3dQuality;
use pvault_core::biophysics::{
    CleavageEvalOptions, ConstructCompartmentIntent, SignalPeptideOverride,
    evaluate_cleavage_and_mature_profile_with_options,
};
use pvault_core::types::{Construct, P3dChainId, PolypeptideSlice, Residue, StructureSource};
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
    .with_optional_ranking_policy(precomputed_chain_id(p3d_ctx), policy)
}

pub(super) fn filter_non_poly_unknown_holo_hits<'a>(
    p3d: Option<&StructureVaultReader<LocalP3dMmapStorage>>,
    structural_hits: &'a [P3dStructuralSearchHitDto],
) -> Cow<'a, [P3dStructuralSearchHitDto]> {
    let Some(p3d) = p3d.filter(|p| p.has_packed_residues()) else {
        return Cow::Borrowed(structural_hits);
    };
    let mut any_rejected = false;
    for hit in structural_hits {
        if hit.pct_id_1d >= crate::chain_eval::holo_propagate::HOLO_PROPAGATION_MIN_PCT_ID
            && let Some(cid) = P3dChainId::new(hit.chain_id)
            && is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cid)
        {
            any_rejected = true;
            break;
        }
    }
    if !any_rejected {
        return Cow::Borrowed(structural_hits);
    }
    let filtered = structural_hits
        .iter()
        .filter(|hit| {
            hit.pct_id_1d < crate::chain_eval::holo_propagate::HOLO_PROPAGATION_MIN_PCT_ID
                || P3dChainId::new(hit.chain_id)
                    .is_none_or(|cid| !is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cid))
        })
        .cloned()
        .collect();
    Cow::Owned(filtered)
}

struct ProjectedPromotionEval {
    rank_key: Option<TemplateRankKey>,
    projection: AtomConstructProjection,
    aligned_pairs: usize,
    pct_id_1d: u8,
}

/// Single-pass construct-to-template Gotoh projection returning the projection and identity/coverage
/// stats alongside `rank_key: Some(...)` iff the primary construct homology floor (`>= 50%`
/// coverage, `>= 40%` 1D identity) is met (`INV-3D-TEMPLATE-TIER-RANK-1`, `AUDIT-KI-06`).
///
/// Retaining the projection when `rank_key` is `None` lets `promote_best_experimental_candidate`
/// cache qualifying sub-50%-coverage mature PDB templates (`>= 80%` ID, `>= 40` aligned pairs)
/// without duplicate decoding or blacklisting them in `decoded_exp_cids`.
fn project_precomputed_for_promotion(
    p3d_ctx: &PrecomputedCluster3d,
    construct_residues: &[Residue],
    sp_cleavage_pos: usize,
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
        .then(|| {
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
            .with_optional_ranking_policy(precomputed_chain_id(p3d_ctx), policy)
        });
    Some(ProjectedPromotionEval {
        rank_key,
        projection: proj,
        aligned_pairs: cov.aligned_pairs,
        pct_id_1d: cov.pct_id_1d,
    })
}

fn evaluate_verified_precomputed_rank_key(
    p3d_ctx: &PrecomputedCluster3d,
    construct_residues: &[Residue],
    sp_cleavage_pos: usize,
    policy: Option<TemplateRankingPolicy<'_>>,
) -> Option<TemplateRankKey> {
    project_precomputed_for_promotion(p3d_ctx, construct_residues, sp_cleavage_pos, policy)
        .and_then(|v| v.rank_key)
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

fn validate_afdb_disorder_candidate(
    loaded: PrecomputedCluster3d,
    construct_residues: &[Residue],
) -> Option<AfdbDisorderTrack> {
    validate_afdb_disorder_candidate_arc(std::sync::Arc::new(loaded), construct_residues)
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
        precomputed_chain_id(p3d_ctx).get(),
    );
    stem.len() == 4 && stem.eq_ignore_ascii_case(pdb_id)
}

pub(super) fn precomputed_chain_id(p3d_ctx: &PrecomputedCluster3d) -> P3dChainId {
    let pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault { chain_id } =
        p3d_ctx.resolved_3d.source;
    chain_id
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

/// Builds a provable branch-and-bound lower-bound key (`lb_key <= exact_key`) for `cid` in
/// `p3d_view` using `(pct_id_1d = 100, eff_cov = optimistic_exp_cov_pct(span_len, ...),
/// cov_target_pct = optimistic_target_cov_pct(span_len, construct_len))` (`P0-3a`).
#[inline]
fn build_p3d_chain_lower_bound_key(
    cid: P3dChainId,
    p3d_view: &pvault_storage::p3d::P3dPinnedIndexView<'_>,
    construct_len: usize,
    sp_cleavage_pos: usize,
    policy: Option<TemplateRankingPolicy<'_>>,
) -> TemplateRankKey {
    let span_len = p3d_view.chain_entry(cid).map_or(0, |e| e.span_len);
    let lb_eff_cov = optimistic_exp_cov_pct(span_len, construct_len, sp_cleavage_pos);
    let lb_cov_target = pvault_query::service::structure3d::optimistic_target_cov_pct(
        u32::from(span_len),
        u32::try_from(construct_len).unwrap_or(u32::MAX),
    );
    TemplateRankKey::from_p3d_chain_in_view(cid, p3d_view, 100, lb_eff_cov, lb_cov_target)
        .with_optional_ranking_policy(cid, policy)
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
                    if let Some(cid) = view_cid {
                        sort_key = sort_key.with_optional_ranking_policy(cid, policy);
                    }
                    let mut lb_key = if let (Some(v), Some(cid)) = (p3d_view.as_ref(), view_cid) {
                        build_p3d_chain_lower_bound_key(
                            cid,
                            v,
                            construct_len,
                            sp_cleavage_pos,
                            policy,
                        )
                    } else {
                        let target_span_len = u32::from(h.target_span.len_u16());
                        let opt_t = pvault_query::service::structure3d::optimistic_target_cov_pct(
                            target_span_len,
                            construct_len_u32,
                        );
                        let mut k =
                            TemplateRankKey::from_structural_hit(h, None, 100, opt_t.max(h.cov_target));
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
        let mut best: Option<(PrecomputedCluster3d, TemplateRankKey)> = None;
        for (hit, sort_key, lb_key) in eligible.into_iter().take(MAX_EXP_PROMOTION_CANDIDATES) {
            if best.as_ref().is_some_and(|(_, bk)| lb_key >= *bk) {
                continue;
            }
            let Some(p3d_cid) = P3dChainId::new(hit.chain_id) else {
                continue;
            };
            if self
                .structure_vault()
                .is_some_and(|p3d| is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, p3d_cid))
            {
                continue;
            }
            let Some(loaded) = self.load_p3d_chain_as_precomputed(p3d_cid) else {
                continue;
            };
            let Some(mut exact_key) = evaluate_verified_precomputed_rank_key(
                &loaded,
                chain_residues,
                sp_cleavage_pos,
                policy,
            ) else {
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

fn push_ranked_exp_cid(
    dst: &mut Vec<RankedExpCandidate>,
    p3d_view: &pvault_storage::p3d::P3dPinnedIndexView<'_>,
    incumbent_cid: Option<P3dChainId>,
    cid: P3dChainId,
    (est_pct_id, explicit_cov, explicit_cov_target): (u8, Option<u8>, Option<u8>),
    (construct_len, sp_cleavage_pos): (usize, usize),
    policy: Option<TemplateRankingPolicy<'_>>,
) {
    if Some(cid) == incumbent_cid {
        return;
    }
    let c_idx = cid.get() as usize;
    if !p3d_view
        .soa_3d()
        .source(c_idx)
        .is_some_and(StructureSource::is_experimental)
    {
        return;
    }
    let span_len = p3d_view.chains().get(c_idx).map_or(0, |e| e.span_len);
    let construct_len_u32 = u32::try_from(construct_len).unwrap_or(u32::MAX);
    let lb_eff_cov = optimistic_exp_cov_pct(span_len, construct_len, sp_cleavage_pos);
    let lb_cov_target = pvault_query::service::structure3d::optimistic_target_cov_pct(
        u32::from(span_len),
        construct_len_u32,
    );
    let sort_key = TemplateRankKey::from_p3d_chain_in_view(
        cid,
        p3d_view,
        est_pct_id,
        explicit_cov.unwrap_or(lb_eff_cov),
        explicit_cov_target.unwrap_or(lb_cov_target),
    )
    .with_optional_ranking_policy(cid, policy);
    let lb_key =
        TemplateRankKey::from_p3d_chain_in_view(cid, p3d_view, 100, lb_eff_cov, lb_cov_target)
            .with_optional_ranking_policy(cid, policy);
    dst.push(RankedExpCandidate {
        cid,
        sort_key,
        lb_key,
    });
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    /// Collects unpinned experimental promotion candidates split into:
    /// 1. `certified`: `.p3djoin`-certified & Stage-5 homology-verified `structural_hits`
    ///    (guaranteed never to be starved by unverified chimeric `ByAccession` fusions).
    /// 2. `unverified`: additional `ByAccession` experimental chains not already in `certified`.
    fn collect_unpinned_exp_candidates(
        self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        spec: &DualTrackTemplateResolveSpec<'_>,
        incumbent: Option<&PrecomputedCluster3d>,
        structural_hits: &[P3dStructuralSearchHitDto],
        sp_cleavage_pos: usize,
    ) -> PartitionedExpCandidates {
        let construct_len = spec.construct_slice.residues().len();
        let p3d_view = p3d.index_view();
        let policy = self.template_ranking_policy(spec.monomer_pref);
        let incumbent_cid = incumbent.map(precomputed_chain_id);
        let mut certified: Vec<RankedExpCandidate> = Vec::new();
        let mut unverified: Vec<RankedExpCandidate> = Vec::new();

        self.collect_join_and_hit_exp_candidates(
            p3d,
            spec,
            incumbent_cid,
            structural_hits,
            (construct_len, sp_cleavage_pos),
            &mut certified,
        );

        certified.sort_unstable_by_key(|c| (c.cid.get(), c.sort_key));
        certified.dedup_by_key(|c| c.cid);

        if let Some(inc) = incumbent {
            let mut probes = Vec::new();
            push_accession_probes_for_template(inc, &mut probes);
            for probe in probes {
                for cid in p3d.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
                    if certified
                        .binary_search_by_key(&cid.get(), |c| c.cid.get())
                        .is_err()
                    {
                        push_ranked_exp_cid(
                            &mut unverified,
                            &p3d_view,
                            incumbent_cid,
                            cid,
                            (100, None, None),
                            (construct_len, sp_cleavage_pos),
                            policy,
                        );
                    }
                }
            }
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
        incumbent_cid: Option<P3dChainId>,
        structural_hits: &[P3dStructuralSearchHitDto],
        (construct_len, sp_cleavage_pos): (usize, usize),
        certified: &mut Vec<RankedExpCandidate>,
    ) {
        let p3d_view = p3d.index_view();
        let policy = self.template_ranking_policy(spec.monomer_pref);
        let soa = p3d_view.soa_3d();
        let chains = p3d_view.chains();
        // INV-TEMPLATE-UNIFIED-RESOLVER-1: probe exact raw + SP-stripped mature `BySeqHash`
        // candidates via the single canonical resolver before `.p3djoin` / Stage-5 hits.
        for_each_seq_hash_p3d_candidate(
            p3d,
            spec.construct_slice.residues(),
            SeqHashProbePolicy::RawAndSpMature {
                sp_cleavage_override: (sp_cleavage_pos > 0).then_some(sp_cleavage_pos),
            },
            |cid| {
                push_ranked_exp_cid(
                    certified,
                    &p3d_view,
                    incumbent_cid,
                    cid,
                    (100, None, None),
                    (construct_len, sp_cleavage_pos),
                    policy,
                );
            },
        );
        if let Some(join_idx) = self.p3d_join_bitmaps() {
            let mut entries = Vec::new();
            let sids = [
                spec.exact_member_anchor.map(|a| a.seq_id),
                spec.target_cid
                    .and_then(|cid| self.first_3d_seq_in_cluster(cid)),
            ];
            for sid in sids.into_iter().flatten() {
                entries.clear();
                join_idx.collect_entries_for_seq(sid, &mut entries);
                for e in &entries {
                    let est_id = if e.flags.is_near_exact_mutant() {
                        95
                    } else {
                        100
                    };
                    let est_cov =
                        optimistic_exp_cov_pct(e.chain_atom_len, construct_len, sp_cleavage_pos);
                    let span_len = chains
                        .get(e.chain_id.get() as usize)
                        .map_or(e.chain_atom_len, |c| c.span_len);
                    let est_cov_target =
                        pvault_query::service::structure3d::optimistic_target_cov_pct(
                            u32::from(span_len),
                            u32::from(e.chain_atom_len),
                        );
                    push_ranked_exp_cid(
                        certified,
                        &p3d_view,
                        incumbent_cid,
                        e.chain_id,
                        (est_id, Some(est_cov), Some(est_cov_target)),
                        (construct_len, sp_cleavage_pos),
                        policy,
                    );
                }
            }
        }
        for hit in structural_hits {
            if hit.pct_id_1d < 40 || hit.cov_query < 50 {
                continue;
            }
            let Some(cid) = P3dChainId::new(hit.chain_id) else {
                continue;
            };
            if Some(cid) == incumbent_cid
                || !soa
                    .source(cid.get() as usize)
                    .is_some_and(StructureSource::is_experimental)
            {
                continue;
            }
            let eff_cov =
                structural_hit_effective_cov_pct(hit, construct_len, sp_cleavage_pos, true);
            let sort_key =
                TemplateRankKey::from_structural_hit(hit, Some(&p3d_view), eff_cov, hit.cov_target)
                    .with_optional_ranking_policy(cid, policy);
            let lb_key = build_p3d_chain_lower_bound_key(
                cid,
                &p3d_view,
                construct_len,
                sp_cleavage_pos,
                policy,
            );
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
        sorted_by_lb_key: bool,
        residues: &[Residue],
        sp_cleavage_pos: usize,
        policy: Option<TemplateRankingPolicy<'_>>,
        state: &mut ExpPromotionState,
    ) {
        let p3d_view = self.structure_vault().map(|p| p.index_view());
        for cand in candidates.into_iter().take(MAX_EXP_PROMOTION_CANDIDATES) {
            if state.best_key.is_some_and(|bk| cand.lb_key >= bk) {
                if sorted_by_lb_key {
                    break;
                }
                continue;
            }
            if self
                .structure_vault()
                .is_some_and(|p3d| is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cand.cid))
            {
                continue;
            }
            state.decoded_exp_cids.push(cand.cid);
            let Some(loaded) = self.load_p3d_chain_as_precomputed(cand.cid) else {
                continue;
            };
            let Some(eval) =
                project_precomputed_for_promotion(&loaded, residues, sp_cleavage_pos, policy)
            else {
                continue;
            };
            if let Some(rank_key) = eval.rank_key
                && state.best_key.is_none_or(|bk| rank_key < bk)
            {
                if state.cached_predicted.is_none()
                    && state.best_primary.as_ref().is_some_and(|prev| {
                        !prev
                            .resolved_3d
                            .structure_source
                            .is_some_and(StructureSource::is_experimental)
                    })
                {
                    state.cached_predicted = state.best_primary.take();
                }
                state.best_primary = Some(loaded);
                state.best_key = Some(rank_key);
            } else if loaded
                .resolved_3d
                .structure_source
                .is_some_and(StructureSource::is_experimental)
                && eval.pct_id_1d >= MIN_EXP_3D_CORROB_PCT_ID
                && eval.aligned_pairs >= MIN_EXP_3D_CORROB_ALIGNED_PAIRS
                && let Some(ref view) = p3d_view
            {
                let res_key = SecondaryExpRankKey::canonical_res_centi_a(view, cand.cid);
                let sec_key =
                    SecondaryExpRankKey::new(eval.aligned_pairs, eval.pct_id_1d, res_key, cand.cid);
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
        if let Some(join_idx) = self.p3d_join_bitmaps() {
            let mut entries = Vec::new();
            let sids = [
                spec.exact_member_anchor.map(|a| a.seq_id),
                spec.target_cid
                    .and_then(|cid| self.first_3d_seq_in_cluster(cid)),
            ];
            for sid in sids.into_iter().flatten() {
                entries.clear();
                join_idx.collect_entries_for_seq(sid, &mut entries);
                for e in &entries {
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
                }
            }
        }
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

        let mut probes = Vec::new();
        push_accession_probes_for_template(primary_non_exp, &mut probes);
        for probe in probes {
            for cid in p3d.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
                if certified
                    .binary_search_by_key(&cid.get(), |c| c.cid.get())
                    .is_err()
                {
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
                }
            }
        }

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
            if is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cand.cid) {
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
            && let Some(track) = validate_afdb_disorder_candidate(cached, residues)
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
                spec.exact_member_anchor.map(|a| a.seq_id),
                spec.target_cid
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
        for cid in cids.into_iter().take(MAX_AFDB_DISORDER_CANDIDATE_LOADS) {
            if is_unmodeled_or_low_complexity_p3d_chain_packed(p3d, cid) {
                continue;
            }
            let Some(loaded) = self.load_p3d_chain_as_precomputed(cid) else {
                continue;
            };
            if let Some(track) = validate_afdb_disorder_candidate(loaded, residues) {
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
            extra_hits,
            sp_cleavage_pos,
        );
        self.promote_best_experimental_candidate(
            certified_exp,
            false,
            residues,
            sp_cleavage_pos,
            policy,
            promo_state,
        );
        self.promote_best_experimental_candidate(
            unverified_exp,
            true,
            residues,
            sp_cleavage_pos,
            policy,
            promo_state,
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
