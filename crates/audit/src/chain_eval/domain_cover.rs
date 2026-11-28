//! Non-Overlapping Multi-Domain Cover Selection, Window Clamping, and Clade/Epistasis Evaluation.

use super::ChainEvolutionaryAnd3dExtras;
use super::frames::{ExpressedPolypeptide, MatureCargoView};
use super::outcomes::{
    CladeAlignmentStats, CladeEvalOutcome, DeepCladeEvidence, FitnessEvalOutcome, ReferenceAnchor,
    ShallowCladeReason,
};
use crate::dto::{
    ConstructAuditQuery, ConstructColumnViolationDto, ConstructDefectKind, DomainAttributionDto,
    ResolvedParentChain,
};
use crate::linkers_orthologs::PreDomakPdomResult;
use crate::structural_model::{DomainResidueMap, DomainTopologySpan};
use crate::surface_and_rescue::CLADE_MIN_NEFF;
use pvault_core::biophysics::{
    CleavageEvalOptions, ConstructCompartmentIntent,
    evaluate_cleavage_and_mature_profile_with_options,
};
use pvault_core::epistasis::{
    ColumnEpistasisReport, ConstructFitnessSummary, EpistasisGatingMode, FitnessScope,
    GLOCAL_MIN_DOMAIN_LEN, MIN_EPISTASIS_PAIRWISE_NEFF, MutationalEffectClass,
    PairwiseIndelIdentity, PottsSolvePolicy, PottsSolverRegime,
    compute_pairwise_indel_consistent_identity,
};
use pvault_core::types::{
    CentroidCol0, ClusterId, Construct, ConstructDefect, ConstructPos1, ConstructSpan1, DeltaOp,
    FrameProjection, ReferenceAccessionTier, Residue, SeqId,
};
use pvault_query::colabfold::ParsedFastaChain;
use pvault_query::reader::search::TransitiveClusterHit;
use pvault_query::reader::{
    Centroid3dCoreState, CladeConservationProfile, ConstructViolationEvalSpec,
    HoistedClusterEpistasisTable, VaultViewportExt, ViolationSeverityTier,
    evaluate_construct_domain_violations_with_3d_core,
    project_model_atom_contacts_to_centroid_cols, project_model_atom_core_states_to_centroid_cols,
};
use pvault_query::service::EpistasisPoolPass2Policy;
use pvault_query::service::discovery::{HoistedEpistasisBuildOptions, PrecomputedCluster3d};
use pvault_storage::backend::VaultStorage;

const MIN_PARENT_FITNESS_IDENTITY_PCT: f32 = 90.0;
/// Minimum scored mature-cargo query coverage (`75.0%`; Hopf et al. 2017) required for
/// whole-construct mutational ΔE fitness scoring (`INV-W1C-2`).
const MIN_PARENT_FITNESS_COVERAGE_PCT: f32 = 75.0;
/// Minimum scored mature-cargo coverage (`50.0%`) for unannotated domain-scoped mutational ΔE
/// scoring (`INV-PR4-FITNESS-SCOPE-1`).
const MIN_DOMAIN_SCOPED_CARGO_COV_PCT: f32 = 50.0;
/// Minimum scored mature-cargo coverage (`40.0%`) when an annotated `.pdom` globular domain
/// (`>= GLOCAL_MIN_DOMAIN_LEN`) achieves `>= 75.0%` within-domain aligned coverage
/// (`INV-PR4-FITNESS-SCOPE-1`).
const MIN_DOMAIN_SCOPED_ANNOTATED_CARGO_COV_PCT: f32 = 40.0;
/// Minimum within-domain coverage (`75.0%`) for an annotated globular `.pdom` domain to unlock
/// the `40.0%..50.0%` domain-scoped fitness pathway (`INV-PR4-FITNESS-SCOPE-1`).
const MIN_DOMAIN_SCOPED_WITHIN_DOMAIN_COV_PCT: usize = 75;
/// Minimum aligned mature columns and scored span width (`50 aa`, identical to
/// `GLOCAL_MIN_DOMAIN_LEN`) required for every admitted `DomainScoped` construct so Durbin glocal
/// zero-overhang scoring is strictly engaged (`INV-PR4-FITNESS-SCOPE-1`).
const MIN_DOMAIN_SCOPED_SPAN_AA: usize = GLOCAL_MIN_DOMAIN_LEN as usize;
/// Maximum number of sorted, deduplicated 1-based out-of-domain mutation positions surfaced on
/// `ConstructFitnessSummary.unscored_out_of_domain_positions` (`INV-PR4-FITNESS-SCOPE-1`).
const MAX_UNSCORED_OUT_OF_DOMAIN_POSITIONS: usize = 32;
/// Band-1 exact-length cluster member probe cap (`INV-W4A-2`).
const MAX_EXACT_LEN_PARENT_PROBES: usize = 64;
/// Band-2 fuzzy-length (`1..=max(6, L/20)`) cluster member probe cap (`INV-W4A-2`).
const MAX_FUZZY_LEN_PARENT_PROBES: usize = 32;
/// Minimum parent-relative differential log-odds drop (`<= -4.0` bits, `>= 16-fold` probability
/// collapse) required alongside `aa_freq < 0.01` and `StructuredBuried` 3D state for unanchored
/// radical buried-core substitution escalation (`INV-W4A-3`).
const RADICAL_BURIED_CORE_DELTA_E_MAX: f32 = -4.0;
const RADICAL_BURIED_CORE_MAX_AA_FREQ: f32 = 0.01;
const RADICAL_BURIED_CORE_MIN_OCCUPANCY: f32 = 0.70;
const RADICAL_BURIED_CORE_MIN_NON_GAP_COUNT: u32 = 5;
const MAX_AUDITED_DOMAIN_HITS: usize = 8;
/// Minimum uncovered interval length (`45 aa`; canonical autonomous globular fold minimum,
/// Wheelan et al. 2000; Finn et al. 2011) eligible for Pass-2 multi-domain cover search
/// (`INV-W2A-COVER-INTERVALS-1`).
const MIN_UNCOVERED_DOMAIN_SEGMENT_LEN: usize = 45;
/// Maximum number of uncovered segments searched during Pass-2 bounded iterative multi-domain
/// cover enrichment (`INV-W2A-PASS2-BOUNDED-2`, `P0-4`).
const MAX_PASS2_UNCOVERED_SEGMENTS: usize = 3;
/// Minimum cargo sequence length (`100 aa`) required before Pass-2 multi-domain cover search
/// can activate (`INV-W2A-PASS2-BOUNDED-2`).
const MIN_SEQ_LEN_FOR_PASS2_DOMAIN_COVER: usize = 100;

/// Cohesive Stage 2 per-domain cover segment binding a non-overlapping homolog hit, its
/// effective [`DomainTopologySpan`], flat [`DomainResidueMap`] bijection, primary flag, and
/// guaranteed non-empty domain label (`INV-PR4-DOMAIN-ARCH-SSOT-4`, `INV-STAGE23-DOMAIN-MAP-TOTALITY`).
pub(crate) struct DomainCoverSegment<'a> {
    pub(crate) hit: &'a TransitiveClusterHit,
    pub(crate) topology: DomainTopologySpan,
    pub(crate) residue_map: DomainResidueMap,
    pub(crate) is_primary: bool,
    pub(crate) label: String,
}

/// Stage 2 single-source-of-truth domain architecture constructed once per chain immediately after
/// cover + `.pdom` resolution (`INV-PR4-DOMAIN-ARCH-SSOT-4`).
pub(super) struct ChainDomainArchitecture<'a> {
    primary_cluster_id: Option<ClusterId>,
    domain_cover: Vec<&'a TransitiveClusterHit>,
    segments: Vec<DomainCoverSegment<'a>>,
    pre_domak_pdom: PreDomakPdomResult,
}

impl<'a> ChainDomainArchitecture<'a> {
    #[inline]
    pub(super) const fn primary_cluster_id(&self) -> Option<ClusterId> {
        self.primary_cluster_id
    }

    #[inline]
    pub(super) fn domain_cover(&self) -> &[&'a TransitiveClusterHit] {
        &self.domain_cover
    }

    #[inline]
    pub(super) fn segments(&self) -> &[DomainCoverSegment<'a>] {
        &self.segments
    }

    #[inline]
    pub(super) const fn pre_domak_pdom(&self) -> &PreDomakPdomResult {
        &self.pre_domak_pdom
    }

    #[inline]
    pub(super) fn pre_domak_pdom_mut(&mut self) -> &mut PreDomakPdomResult {
        &mut self.pre_domak_pdom
    }

    #[inline]
    pub(super) fn into_pre_domak_pdom(self) -> PreDomakPdomResult {
        self.pre_domak_pdom
    }

    /// Yields 0-based half-open `[s0, e0)` annotated globular `.pdom` spans with width
    /// `>= MIN_DOMAIN_SCOPED_SPAN_AA` (`50 aa`) for `RW-12` domain-scoped fitness admission.
    pub(super) fn annotated_globular_pdom_spans(
        &self,
    ) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.pre_domak_pdom.spans.iter().filter_map(|dom| {
            let s0 = usize::from(dom.span[0].saturating_sub(1));
            let e0 = usize::from(dom.span[1]);
            (e0.saturating_sub(s0) >= MIN_DOMAIN_SCOPED_SPAN_AA).then_some((s0, e0))
        })
    }

    /// Returns `Some(DomainAttributionDto)` iff `seg` originates from a non-primary domain cluster
    /// (`Some(seg.hit.cluster_id) != self.primary_cluster_id`, `INV-PR4-DOMAIN-ATTR-3`).
    pub(super) fn attribution_for_segment(
        &self,
        seg: &DomainCoverSegment<'_>,
    ) -> Option<DomainAttributionDto> {
        (Some(seg.hit.cluster_id) != self.primary_cluster_id).then(|| DomainAttributionDto {
            cluster_id: seg.hit.cluster_id,
            label: seg.label.clone(),
        })
    }
}

/// Cohesive parameter bundle for single-chain and multi-domain clade/epistasis evaluation.
pub(super) struct CladeEpistasisEvalInput<'a> {
    pub(super) chain: &'a ParsedFastaChain,
    pub(super) query: &'a ConstructAuditQuery<'a>,
    pub(super) explicit_parent: Option<&'a ResolvedParentChain>,
    pub(super) exact_member_anchor: Option<crate::ExactMemberAnchor>,
    pub(super) pre_resolved_3d: Option<&'a PrecomputedCluster3d>,
    pub(super) vetted_contacts: super::holo_propagate::VettedCofactorContacts<'a>,
    pub(super) vetted_primary_atom_contacts: super::holo_propagate::VettedPrimaryAtomContacts<'a>,
    pub(super) cleavage_opts: CleavageEvalOptions,
}

/// Result of prioritized exact-first bounded cluster parent lookup (`INV-W4A-2`).
enum ClusterParentMatch {
    ExactMember {
        accession: Option<String>,
    },
    HighIdentityMember {
        accession: Option<String>,
        residues: Vec<Residue>,
        pct_id: f32,
    },
    CentroidOnly {
        pct_id: f32,
    },
}

enum ExactLengthBandScan {
    ExactMatch { accession: Option<String> },
    BestHighIdentity(Option<(usize, SeqId, Vec<Residue>)>),
}

impl ClusterParentMatch {
    #[inline]
    const fn is_exact(&self) -> bool {
        matches!(self, Self::ExactMember { .. })
    }
}

/// Applies the uniform `DeepCladeEvidence` gate (`INV-W4A-7`) and projects `top_couplings` onto
/// `1-based` construct coordinates whenever `aligned_query_cols` is present (`INV-W4A-8`).
fn finalize_chain_epistasis_report(
    clade_profile: &CladeConservationProfile,
    hoisted: &HoistedClusterEpistasisTable,
    aligned_query_cols: Option<&[Option<CentroidCol0>]>,
) -> ColumnEpistasisReport {
    let mut report = hoisted.epistasis_report.clone();
    if DeepCladeEvidence::try_new(clade_profile.neff, usize::from(hoisted.sampled_rows)).is_none() {
        report.top_couplings.clear();
    }
    if let Some(cols) = aligned_query_cols {
        report.project_to_construct_1based(hoisted.centroid_residues.len(), cols, 0)
    } else {
        report
    }
}

/// Checks local 3-of-5 column alignment register coherence around centroid column `c` (`INV-W4A-3`).
fn has_local_centroid_register_coherence(
    c: usize,
    c_len: usize,
    proj: &FrameProjection<Construct, pvault_core::types::CentroidCol>,
) -> bool {
    if proj.is_one_to_one() {
        return c < c_len;
    }
    let Some(center_q) = proj
        .project_back_raw_0based(c)
        .map(pvault_core::types::Pos0::as_usize)
    else {
        return false;
    };
    let lo = c.saturating_sub(2);
    let hi = (c + 2).min(c_len.saturating_sub(1));
    let mut coherent = 0usize;
    for k in lo..=hi {
        if let Some(qk) = proj
            .project_back_raw_0based(k)
            .map(pvault_core::types::Pos0::as_usize)
            && qk.abs_diff(center_q) == k.abs_diff(c)
        {
            coherent += 1;
        }
    }
    coherent >= 3
}

struct ResolvedClusterEpistasis<'a> {
    cid: ClusterId,
    clade_profile: CladeConservationProfile,
    hoisted: HoistedClusterEpistasisTable,
    mature_view: Option<MatureCargoView<'a>>,
    is_empty_where: bool,
}

struct RadicalBuriedCoreCheck<'a> {
    mature_residues: &'a [Residue],
    parent_residues: &'a [Residue],
    clade_profile: &'a CladeConservationProfile,
    hoisted: &'a HoistedClusterEpistasisTable,
    p3d_opt: Option<&'a PrecomputedCluster3d>,
}

/// Detects parent-relative radical substitutions at buried 3D structured core sites
/// (`Centroid3dCoreState::StructuredBuried`, `aa_freq[mut] < 0.01`, parent-relative differential
/// log-odds `dms_delta_e[c][mut] - dms_delta_e[c][parent] <= -4.0`, `non_gap_count >= 5`,
/// `occupancy >= 0.70`, `neff >= 5.0`, local 3-of-5 register coherence; `INV-W4A-3`).
fn has_parent_relative_radical_buried_core_mutation(inp: &RadicalBuriedCoreCheck<'_>) -> bool {
    let Some(p3d) = inp.p3d_opt else {
        return false;
    };
    if !inp.clade_profile.neff.is_finite()
        || inp.clade_profile.neff < CLADE_MIN_NEFF
        || inp.mature_residues.is_empty()
        || inp.mature_residues == inp.parent_residues
    {
        return false;
    }
    let centroid = &inp.hoisted.centroid_residues;
    let c_len = centroid.len().min(inp.hoisted.dms_delta_e.len());
    if c_len == 0 {
        return false;
    }
    let buried_states = build_buried_structured_core_centroid_states(p3d, centroid);
    if !buried_states.contains(&Centroid3dCoreState::StructuredBuried) {
        return false;
    }
    let mut_proj = FrameProjection::<Construct, pvault_core::types::CentroidCol>::build(
        inp.mature_residues,
        centroid,
    );
    let parent_is_centroid = inp.parent_residues == centroid.as_slice();
    let parent_proj = (!parent_is_centroid).then(|| {
        FrameProjection::<Construct, pvault_core::types::CentroidCol>::build(
            inp.parent_residues,
            centroid,
        )
    });
    for col_stat in &inp.clade_profile.columns {
        let c = col_stat.col_idx.as_usize();
        if c >= c_len
            || buried_states.get(c).copied() != Some(Centroid3dCoreState::StructuredBuried)
            || col_stat.non_gap_count < RADICAL_BURIED_CORE_MIN_NON_GAP_COUNT
            || col_stat.occupancy < RADICAL_BURIED_CORE_MIN_OCCUPANCY
            || !has_local_centroid_register_coherence(c, c_len, &mut_proj)
        {
            continue;
        }
        let Some(mut_aa) = mut_proj
            .project_back_raw_0based(c)
            .and_then(|q| inp.mature_residues.get(q.as_usize()).copied())
        else {
            continue;
        };
        if !mut_aa.is_canonical() {
            continue;
        }
        let parent_aa = if let Some(ref pproj) = parent_proj {
            let Some(pa) = pproj
                .project_back_raw_0based(c)
                .and_then(|q| inp.parent_residues.get(q.as_usize()).copied())
            else {
                continue;
            };
            pa
        } else {
            centroid[c]
        };
        if !parent_aa.is_canonical() || mut_aa == parent_aa {
            continue;
        }
        let mut_idx = mut_aa.as_usize();
        let parent_idx = parent_aa.as_usize();
        if col_stat.aa_frequencies[mut_idx] >= RADICAL_BURIED_CORE_MAX_AA_FREQ {
            continue;
        }
        let diff_delta_e =
            inp.hoisted.dms_delta_e[c][mut_idx] - inp.hoisted.dms_delta_e[c][parent_idx];
        if diff_delta_e.is_finite() && diff_delta_e <= RADICAL_BURIED_CORE_DELTA_E_MAX {
            return true;
        }
    }
    false
}

fn resolve_mature_cargo_view_for_fitness(
    chain: &ParsedFastaChain,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
) -> Option<MatureCargoView<'_>> {
    let expressed = ExpressedPolypeptide::from_parsed_chain(chain);
    let cleavage_profile = evaluate_cleavage_and_mature_profile_with_options(
        expressed.as_slice(),
        intent,
        cleavage_opts,
    );
    MatureCargoView::target_core_from_cleavage_profile(expressed, &cleavage_profile)
}

#[inline]
fn mature_bounds_0based(mature: Option<MatureCargoView<'_>>) -> Option<(usize, usize)> {
    let view = mature?;
    let sp = view.expressed_span();
    let s0 = usize::from(sp.start_1based().saturating_sub(1));
    let e0 = usize::from(sp.end_1based());
    (e0 > s0).then_some((s0, e0))
}

#[expect(
    clippy::cast_precision_loss,
    reason = "construct mature length fits in f32 mantissa"
)]
#[inline]
fn aligned_coverage_pct(aligned_cols: usize, mature_len: usize) -> f32 {
    if mature_len == 0 {
        0.0
    } else {
        let clamped = aligned_cols.min(mature_len);
        ((clamped as f32) * 100.0 / (mature_len as f32)).clamp(0.0, 100.0)
    }
}

/// Counts aligned mature columns and computes their 1-based inclusive expressed/eval-frame
/// envelope strictly inside `mature_bounds` (`scored_span ⊆ mature_span`, `INV-PR4-FITNESS-SCOPE-1`),
/// translating domain-local indices exclusively through `residue_map`.
pub(crate) fn compute_mature_scored_span_and_count_with_map(
    win_cols_opt: Option<&[Option<CentroidCol0>]>,
    residue_map: &DomainResidueMap,
    mature_bounds: (usize, usize),
) -> (usize, Option<ConstructSpan1>) {
    let Some(cols) = win_cols_opt else {
        return (0, None);
    };
    let (mat_s0, mat_e0) = mature_bounds;
    let mut count = 0usize;
    let mut first_mat: Option<usize> = None;
    let mut last_mat: usize = 0;
    for (rel_i, opt_col) in cols.iter().enumerate() {
        let Some(full_i) = residue_map.local_to_construct0(rel_i) else {
            continue;
        };
        if opt_col.is_some() && full_i >= mat_s0 && full_i < mat_e0 {
            count += 1;
            first_mat = Some(first_mat.map_or(full_i, |prev| prev.min(full_i)));
            last_mat = last_mat.max(full_i);
        }
    }
    let span = first_mat.and_then(|lo| {
        ConstructSpan1::from_raw_1based(
            u16::try_from(lo.saturating_add(1)).unwrap_or(u16::MAX),
            u16::try_from(last_mat.saturating_add(1)).unwrap_or(u16::MAX),
        )
    });
    (count, span)
}

/// Counts aligned mature columns and computes their 1-based inclusive expressed/eval-frame
/// envelope strictly inside `mature_bounds` for a contiguous window starting at `win_s0`
/// (`scored_span ⊆ mature_span`, `INV-PR4-FITNESS-SCOPE-1`).
pub(crate) fn compute_mature_scored_span_and_count(
    win_cols_opt: Option<&[Option<CentroidCol0>]>,
    win_s0: usize,
    mature_bounds: (usize, usize),
) -> (usize, Option<ConstructSpan1>) {
    let Some(cols) = win_cols_opt else {
        return (0, None);
    };
    let map = DomainResidueMap::contiguous(win_s0, win_s0.saturating_add(cols.len()));
    compute_mature_scored_span_and_count_with_map(Some(cols), &map, mature_bounds)
}

#[inline]
fn union_construct_spans(
    a: Option<ConstructSpan1>,
    b: Option<ConstructSpan1>,
) -> Option<ConstructSpan1> {
    match (a, b) {
        (Some(x), Some(y)) => ConstructSpan1::from_raw_1based(
            x.start_1based().min(y.start_1based()),
            x.end_1based().max(y.end_1based()),
        ),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

pub(crate) struct FitnessScopeCandidate<'a> {
    pub(crate) aligned_cov_pct: f32,
    pub(crate) mature_aligned_cols: usize,
    pub(crate) scored_span: Option<ConstructSpan1>,
    pub(crate) unaudited_segments: &'a [ConstructSpan1],
    pub(crate) has_well_covered_annotated_domain: bool,
    pub(crate) excluded_globular_domain: bool,
    pub(crate) has_sub_glocal_fitness_window: bool,
}

/// Unified explicit-parent [`FitnessScope`] resolver shared across single-chain MSA, multi-domain
/// MSA, and standalone `Mpnn3dOnly` scoring (`INV-PR3-PARENT-EXACT-DIFF-5` Contract A).
///
/// Leaves [`resolve_fitness_scope`] (`INV-PR4-FITNESS-SCOPE-1`) completely unchanged for
/// unanchored/centroid audits while guaranteeing consistent `WholeCargo` vs. `DomainScoped` vs.
/// `None` (`AbstainedLowCoverage`) transitions for all `explicit_parent` audits.
pub(crate) fn resolve_explicit_parent_fitness_scope(
    mature_len: usize,
    parent_scored_cols: usize,
    scored_span: Option<ConstructSpan1>,
) -> Option<FitnessScope> {
    if mature_len == 0 || parent_scored_cols < MIN_DOMAIN_SCOPED_SPAN_AA {
        return None;
    }
    let cov_pct = aligned_coverage_pct(parent_scored_cols, mature_len);
    if !cov_pct.is_finite() {
        return None;
    }
    let outside_mature = mature_len.saturating_sub(parent_scored_cols);
    if cov_pct >= MIN_PARENT_FITNESS_COVERAGE_PCT
        && outside_mature < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN
    {
        return Some(FitnessScope::WholeCargo);
    }
    let span = scored_span?;
    if usize::from(span.len_u16()) < MIN_DOMAIN_SCOPED_SPAN_AA {
        return None;
    }
    let rounded_cov = ((cov_pct.clamp(0.1, 100.0)) * 10.0).round() / 10.0;
    Some(FitnessScope::DomainScoped {
        scored_span: span,
        cargo_coverage_pct: rounded_cov,
    })
}

/// Minimum aligned overlap (`30 aa`) and aligned-span identity (`50.0%`) required before an
/// explicit `parent` sequence activates parent-anchored fitness or conservation evaluation
/// (`INV-PR3-PARENT-EXACT-DIFF-5`).
const MIN_EXPLICIT_PARENT_ALIGNED_COLS: usize = 30;
const MIN_EXPLICIT_PARENT_ALIGNED_PCT_ID: f32 = 50.0;
/// Terminal padding (`<= 25 aa`) retained around `query`'s aligned span on `parent` when passing
/// `explicit_parent_residues` into `viewport.rs`, matching `classify_column_defect`'s `< 25 aa`
/// terminal deletion window while preventing `50–268 MiB` polyprotein Gotoh trace allocations.
const EXPLICIT_PARENT_VIEWPORT_PAD_AA: usize = 25;

/// Closed 1-byte classification of whether a construct's expressed N-terminal `Met1`
/// (`construct_pos0 == 0`) is a synthetic cloning initiator prepended onto an N-terminally
/// truncated internal domain (`INV-AUDIT-SYNTHETIC-M1-EXEMPT-4`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum InitiatorMet1Exemption {
    #[default]
    None = 0,
    ExemptLeadingMet1 = 1,
}

const _: () = assert!(core::mem::size_of::<InitiatorMet1Exemption>() == 1);
const _: () = assert!(core::mem::size_of::<Option<InitiatorMet1Exemption>>() == 1);

impl InitiatorMet1Exemption {
    #[inline]
    pub(super) const fn is_exempt(self) -> bool {
        matches!(self, Self::ExemptLeadingMet1)
    }
}

/// Minimum contiguous post-`Met1` local domain window (`5..=10 aa`) and exact WT identity (`>= 80%`)
/// required to classify leading `query[0] == Met` at `construct_pos0 == 0` as a synthetic cloning
/// initiator rather than a real N-terminal mutation or mismatch cluster
/// (`INV-AUDIT-SYNTHETIC-M1-EXEMPT-4`).
const SYNTHETIC_M1_MIN_BODY_WINDOW_AA: usize = 5;
const SYNTHETIC_M1_MAX_BODY_WINDOW_AA: usize = 10;

/// Detects whether `query_slice[0] == Residue::M` at expressed construct position `0` is a
/// synthetic cloning initiator `Met1` aligned to an internal non-Met reference residue
/// `ref_pos0 > 0` immediately preceding a contiguous `>= 80%`-identical WT domain body
/// (`INV-AUDIT-SYNTHETIC-M1-EXEMPT-4`).
pub(super) fn detect_synthetic_initiator_m1_from_projection(
    query_slice: &[Residue],
    ref_slice: &[Residue],
    proj: &FrameProjection<Construct, Construct>,
    starts_at_expressed_pos0: bool,
) -> InitiatorMet1Exemption {
    if !starts_at_expressed_pos0
        || query_slice.len() <= SYNTHETIC_M1_MIN_BODY_WINDOW_AA
        || query_slice[0] != Residue::M
    {
        return InitiatorMet1Exemption::None;
    }
    let (ref_pos0, body_ref_start0) = match proj
        .project_raw_0based(0)
        .map(pvault_core::types::Pos0::as_usize)
    {
        // Case A (e.g., p53 L93M where BLOSUM62(M, L) > 0): M1 aligns directly onto internal `ref_pos0 > 0`.
        Some(r0) if r0 > 0 => (r0, r0.saturating_add(1)),
        // Case B (e.g., EGFR E711M where BLOSUM62(M, E) < 0): local SW clips M1 (`None`) and anchors
        // `query[1]` onto internal `body_ref_start0 >= 2` (so replaced `ref_pos0 = b0 - 1 >= 1 > 0`).
        None => {
            let Some(b0) = proj
                .project_raw_0based(1)
                .map(pvault_core::types::Pos0::as_usize)
            else {
                return InitiatorMet1Exemption::None;
            };
            if b0 < 2 {
                return InitiatorMet1Exemption::None;
            }
            (b0 - 1, b0)
        }
        Some(_) => return InitiatorMet1Exemption::None,
    };
    if ref_slice.get(ref_pos0).copied() == Some(Residue::M) {
        return InitiatorMet1Exemption::None;
    }
    let window_len = (query_slice.len() - 1).min(SYNTHETIC_M1_MAX_BODY_WINDOW_AA);
    if body_ref_start0.saturating_add(window_len) > ref_slice.len() {
        return InitiatorMet1Exemption::None;
    }
    let mut exact = 0usize;
    for k in 0..window_len {
        let expected_ref = body_ref_start0 + k;
        if proj
            .project_raw_0based(1 + k)
            .map(pvault_core::types::Pos0::as_usize)
            == Some(expected_ref)
            && query_slice[1 + k] == ref_slice[expected_ref]
        {
            exact += 1;
        }
    }
    if exact.saturating_mul(5) >= window_len.saturating_mul(4) {
        InitiatorMet1Exemption::ExemptLeadingMet1
    } else {
        InitiatorMet1Exemption::None
    }
}

/// Convenience wrapper building a `FrameProjection` only when all cheap leading-`Met1`
/// preconditions pass (`INV-AUDIT-SYNTHETIC-M1-EXEMPT-4`).
pub(crate) fn detect_synthetic_initiator_m1_vs_ref(
    query_slice: &[Residue],
    ref_slice: &[Residue],
    starts_at_expressed_pos0: bool,
) -> InitiatorMet1Exemption {
    if !starts_at_expressed_pos0
        || query_slice.len() <= SYNTHETIC_M1_MIN_BODY_WINDOW_AA
        || ref_slice.len() <= SYNTHETIC_M1_MIN_BODY_WINDOW_AA
        || query_slice[0] != Residue::M
    {
        return InitiatorMet1Exemption::None;
    }
    let proj = FrameProjection::<Construct, Construct>::build(query_slice, ref_slice);
    detect_synthetic_initiator_m1_from_projection(query_slice, ref_slice, &proj, true)
}

/// Drops local index `0` from `residue_map`, shifting the leading segment's start by `+1` so
/// `&window_res[1..]` projects onto exact original 1-based construct coordinates while preserving
/// the unshifted `boundary_anchor` (`INV-AUDIT-SYNTHETIC-M1-EXEMPT-4`).
fn drop_leading_residue_from_map(
    residue_map: &DomainResidueMap,
    seq_len: usize,
) -> DomainResidueMap {
    let mut shifted_segs = Vec::with_capacity(residue_map.segments().len());
    let mut skipped_first = false;
    for seg in residue_map.segments() {
        if skipped_first {
            shifted_segs.push((seg.construct_start0, seg.construct_end0()));
        } else {
            skipped_first = true;
            if seg.len > 1 {
                shifted_segs.push((seg.construct_start0.saturating_add(1), seg.construct_end0()));
            }
        }
    }
    DomainResidueMap::from_segments_0based(&shifted_segs, seq_len)
}

/// Resolves the initial [`PottsSolvePolicy`] for a chain or domain before violation/fitness
/// evaluation (`INV-PLMDCA-LAZY-GATE-1`).
#[inline]
const fn initial_potts_solve_policy(
    query: &ConstructAuditQuery<'_>,
    explicit_parent: Option<&ResolvedParentChain>,
    is_primary_domain: bool,
) -> PottsSolvePolicy {
    if explicit_parent.is_some() || query.cluster_selector.is_some() || query.include_rescue {
        return PottsSolvePolicy::GenerativePlmDca;
    }
    if is_primary_domain && (query.batch_construct_seqs.is_some() || query.dms_span.is_some()) {
        return PottsSolvePolicy::GenerativePlmDca;
    }
    if is_primary_domain && query.include_epistasis {
        return PottsSolvePolicy::ContactMfDcaOnly;
    }
    PottsSolvePolicy::Skip
}

#[inline]
const fn potts_policy_rank(policy: PottsSolvePolicy) -> u8 {
    match policy {
        PottsSolvePolicy::Skip => 0,
        PottsSolvePolicy::ContactMfDcaOnly => 1,
        PottsSolvePolicy::GenerativePlmDca => 2,
    }
}

/// Returns the lattice supremum under `Skip < ContactMfDcaOnly < GenerativePlmDca`.
#[inline]
pub(crate) const fn join_potts_policy(
    a: PottsSolvePolicy,
    b: PottsSolvePolicy,
) -> PottsSolvePolicy {
    if potts_policy_rank(a) >= potts_policy_rank(b) {
        a
    } else {
        b
    }
}

#[inline]
const fn potts_policy_satisfies(cached: PottsSolvePolicy, required: PottsSolvePolicy) -> bool {
    potts_policy_rank(cached) >= potts_policy_rank(required)
}

/// Computes the exact set-union length of `TopologySpanKind::LowComplexityIdr` and
/// `TopologySpanKind::SignalPeptide` spans clipped to `[seg_s0, seg_e0)` (explicitly excluding
/// `TransmembraneHelix` so folded transmembrane domains preserve `FullAdaptive` Pass-2 pooling;
/// `INV-POOL-PASS2-POLICY-1`).
///
/// Sorts and merges clipped intervals so overlapping `SignalPeptide` + `LowComplexityIdr` spans
/// are never double-counted and the result is strictly in `[0, seg_e0 - seg_s0]` and invariant
/// to `topology_spans` order.
fn idr_or_sp_union_coverage_len(
    seg_s0: usize,
    seg_e0: usize,
    topology_spans: &[pvault_core::biophysics::TopologySpanDto],
) -> usize {
    let mut clipped: Vec<(usize, usize)> = Vec::new();
    for ts in topology_spans {
        if !matches!(
            ts.kind,
            pvault_core::biophysics::TopologySpanKind::LowComplexityIdr
                | pvault_core::biophysics::TopologySpanKind::SignalPeptide
        ) {
            continue;
        }
        let ts_s0 = usize::from(ts.span.start_1based().saturating_sub(1));
        let ts_e0 = usize::from(ts.span.end_1based());
        let ov_s = seg_s0.max(ts_s0);
        let ov_e = seg_e0.min(ts_e0);
        if ov_e > ov_s {
            clipped.push((ov_s, ov_e));
        }
    }
    if clipped.is_empty() {
        return 0;
    }
    clipped.sort_unstable_by_key(|&(s, e)| (s, e));
    let mut covered = 0usize;
    let mut cur_s = clipped[0].0;
    let mut cur_e = clipped[0].1;
    for &(s, e) in &clipped[1..] {
        if s <= cur_e {
            cur_e = cur_e.max(e);
        } else {
            covered = covered.saturating_add(cur_e.saturating_sub(cur_s));
            cur_s = s;
            cur_e = e;
        }
    }
    covered.saturating_add(cur_e.saturating_sub(cur_s))
}

fn is_subsegment_non_globular_idr_or_sp(
    residues: &[Residue],
    seg_s0: usize,
    seg_e0: usize,
    topology_spans: &[pvault_core::biophysics::TopologySpanDto],
) -> bool {
    let seg_len = seg_e0.saturating_sub(seg_s0);
    if seg_len == 0 || seg_e0 > residues.len() {
        return true;
    }
    if pvault_core::biophysics::is_extreme_low_complexity_homopolymer(&residues[seg_s0..seg_e0]) {
        return true;
    }
    let union_covered = idr_or_sp_union_coverage_len(seg_s0, seg_e0, topology_spans);
    union_covered.saturating_mul(10) >= seg_len.saturating_mul(7)
}

/// Returns `true` iff every contiguous sub-segment of `residue_map` is predominantly (`>= 70%`
/// exact interval-union coverage) `LowComplexityIdr` / `SignalPeptide` or an extreme homopolymer
/// (`INV-POOL-PASS2-POLICY-1`). Explicitly excludes `TransmembraneHelix` so folded multi-pass
/// transmembrane domains retain `FullAdaptive` Pass-2 pooling.
pub(crate) fn is_segment_non_globular_idr_or_sp_overhang(
    residues: &[Residue],
    residue_map: &DomainResidueMap,
    topology_spans: &[pvault_core::biophysics::TopologySpanDto],
) -> bool {
    let segs = residue_map.segments();
    if segs.is_empty() {
        return true;
    }
    segs.iter().all(|s| {
        is_subsegment_non_globular_idr_or_sp(
            residues,
            s.construct_start0,
            s.construct_end0(),
            topology_spans,
        )
    })
}

#[inline]
fn mature_overlap_len(residue_map: &DomainResidueMap, mature_bounds: (usize, usize)) -> usize {
    let (mat_s0, mat_e0) = mature_bounds;
    residue_map
        .segments()
        .iter()
        .map(|s| {
            s.construct_end0()
                .min(mat_e0)
                .saturating_sub(s.construct_start0.max(mat_s0))
        })
        .sum()
}

/// Resolves the [`EpistasisPoolPass2Policy`] for a primary chain or single-chain audit
/// (`INV-POOL-PASS2-POLICY-1`).
#[inline]
pub(crate) const fn initial_primary_pool_pass2_policy(
    query: &ConstructAuditQuery<'_>,
    explicit_parent: Option<&ResolvedParentChain>,
) -> EpistasisPoolPass2Policy {
    if query.include_epistasis
        || query.include_rescue
        || explicit_parent.is_some()
        || query.cluster_selector.is_some()
        || query.batch_construct_seqs.is_some()
        || query.dms_span.is_some()
    {
        EpistasisPoolPass2Policy::FullAdaptive
    } else {
        EpistasisPoolPass2Policy::Pass1Only
    }
}

/// Cohesive chain-level context for resolving per-segment [`EpistasisPoolPass2Policy`]
/// and pre-reducing per-`ClusterId` build plans (`INV-POOL-PASS2-POLICY-1`,
/// `INV-POOL-PASS2-PRE-REDUCE-5`).
pub(crate) struct SegmentPass2PolicyCtx<'a> {
    pub(crate) chain_residues: &'a [Residue],
    pub(crate) query: &'a ConstructAuditQuery<'a>,
    pub(crate) explicit_parent: Option<&'a ResolvedParentChain>,
    pub(crate) mature_bounds: Option<(usize, usize)>,
}

/// Resolves the [`EpistasisPoolPass2Policy`] for a multi-domain cover segment, lazily computing
/// 1D `topology_spans` at most once per chain strictly when a secondary segment passes both deep
/// audit flags and `>= 45 aa` total/mature length gates (`INV-POOL-PASS2-POLICY-1`,
/// `INV-POOL-PASS2-LAZY-TOPO-2`).
pub(crate) fn resolve_segment_pool_pass2_policy(
    ctx: &SegmentPass2PolicyCtx<'_>,
    residue_map: &DomainResidueMap,
    is_primary: bool,
    lazy_topo_spans: &mut Option<Vec<pvault_core::biophysics::TopologySpanDto>>,
) -> EpistasisPoolPass2Policy {
    if is_primary {
        return initial_primary_pool_pass2_policy(ctx.query, ctx.explicit_parent);
    }
    let deep_secondary_requested = ctx.query.include_epistasis
        || ctx.query.include_rescue
        || ctx.explicit_parent.is_some()
        || ctx.query.cluster_selector.is_some();
    if !deep_secondary_requested {
        return EpistasisPoolPass2Policy::Pass1Only;
    }
    if residue_map.domain_len() < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN {
        return EpistasisPoolPass2Policy::Pass1Only;
    }
    if let Some(mb) = ctx.mature_bounds
        && mature_overlap_len(residue_map, mb) < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN
    {
        return EpistasisPoolPass2Policy::Pass1Only;
    }
    let topo_spans = lazy_topo_spans.get_or_insert_with(|| {
        pvault_core::biophysics::compute_soluble_core_crop(
            pvault_core::types::PolypeptideSlice::full_length(ctx.chain_residues),
        )
        .topology_spans
    });
    if is_segment_non_globular_idr_or_sp_overhang(ctx.chain_residues, residue_map, topo_spans) {
        EpistasisPoolPass2Policy::Pass1Only
    } else {
        EpistasisPoolPass2Policy::FullAdaptive
    }
}

/// Pre-reduced per-`ClusterId` 3-field build supremum across all non-empty segments of a chain
/// (`INV-POOL-PASS2-PRE-REDUCE-5`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct PreReducedClusterBuildPlan {
    pub(crate) cluster_id: ClusterId,
    pub(crate) pass2_policy: EpistasisPoolPass2Policy,
    pub(crate) potts_policy: PottsSolvePolicy,
    pub(crate) use_primary_3d: bool,
}

/// Pre-reduces the exact per-`ClusterId` 3-field lattice supremum (`max(pass2_policy)`,
/// `max(potts_policy)`, `any(use_primary_3d)`) across all non-empty `segments` in a single
/// $O(K)$ pass (`K <= 8`) strictly before Phase A violation collection (`INV-POOL-PASS2-PRE-REDUCE-5`).
pub(crate) fn pre_reduce_multidomain_cluster_plans(
    ctx: &SegmentPass2PolicyCtx<'_>,
    has_primary_3d: bool,
    segments: &[DomainCoverSegment<'_>],
) -> Vec<PreReducedClusterBuildPlan> {
    let mut plans: Vec<PreReducedClusterBuildPlan> = Vec::with_capacity(segments.len());
    let mut lazy_topo_spans: Option<Vec<pvault_core::biophysics::TopologySpanDto>> = None;
    for seg in segments {
        if seg.residue_map.is_empty() {
            continue;
        }
        let pass2_policy = resolve_segment_pool_pass2_policy(
            ctx,
            &seg.residue_map,
            seg.is_primary,
            &mut lazy_topo_spans,
        );
        let potts_policy =
            initial_potts_solve_policy(ctx.query, ctx.explicit_parent, seg.is_primary);
        let use_primary_3d = seg.is_primary && has_primary_3d;
        if let Some(existing) = plans
            .iter_mut()
            .find(|p| p.cluster_id == seg.hit.cluster_id)
        {
            existing.pass2_policy = existing.pass2_policy.join(pass2_policy);
            existing.potts_policy = join_potts_policy(existing.potts_policy, potts_policy);
            existing.use_primary_3d |= use_primary_3d;
        } else {
            plans.push(PreReducedClusterBuildPlan {
                cluster_id: seg.hit.cluster_id,
                pass2_policy,
                potts_policy,
                use_primary_3d,
            });
        }
    }
    plans
}

#[derive(Copy, Clone, Debug)]
struct AlignedExplicitParentSlice {
    q_lo: usize,
    q_hi: usize,
    p_lo: usize,
    p_hi: usize,
    padded_p_lo: usize,
    padded_p_hi: usize,
    initiator_m1_exemption: InitiatorMet1Exemption,
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Protein chain lengths <= 16,384 fit losslessly in f32 mantissa"
)]
fn align_query_slice_to_explicit_parent(
    query_slice: &[Residue],
    parent_res: &[Residue],
    min_query_cov_pct: Option<usize>,
    starts_at_expressed_pos0: bool,
) -> Option<AlignedExplicitParentSlice> {
    if query_slice.is_empty() || parent_res.is_empty() {
        return None;
    }
    let proj = FrameProjection::<Construct, Construct>::build(query_slice, parent_res);
    let initiator_m1_exemption = detect_synthetic_initiator_m1_from_projection(
        query_slice,
        parent_res,
        &proj,
        starts_at_expressed_pos0,
    );
    let mut aligned_cols = 0usize;
    let mut exact_matches = 0usize;
    let mut first_q = None;
    let mut last_q = 0usize;
    let mut first_p = None;
    let mut last_p = 0usize;
    let start_qi = usize::from(initiator_m1_exemption.is_exempt());
    for (qi, &q_aa) in query_slice.iter().enumerate().skip(start_qi) {
        if let Some(p0) = proj.project_raw_0based(qi) {
            let pi = p0.as_usize();
            if let Some(&p_aa) = parent_res.get(pi) {
                aligned_cols += 1;
                if q_aa == p_aa {
                    exact_matches += 1;
                }
                first_q.get_or_insert(qi);
                last_q = qi;
                first_p.get_or_insert(pi);
                last_p = pi;
            }
        }
    }
    let (Some(q_lo), Some(p_lo)) = (first_q, first_p) else {
        return None;
    };
    if aligned_cols < MIN_EXPLICIT_PARENT_ALIGNED_COLS {
        return None;
    }
    let aligned_pct_id = (exact_matches as f32) * 100.0 / (aligned_cols as f32);
    if aligned_pct_id < MIN_EXPLICIT_PARENT_ALIGNED_PCT_ID {
        return None;
    }
    let effective_query_len = query_slice.len().saturating_sub(start_qi).max(1);
    if let Some(min_cov) = min_query_cov_pct
        && aligned_cols.saturating_mul(100) < effective_query_len.saturating_mul(min_cov)
    {
        return None;
    }
    let padded_p_lo = p_lo.saturating_sub(EXPLICIT_PARENT_VIEWPORT_PAD_AA);
    let padded_p_hi = last_p
        .saturating_add(EXPLICIT_PARENT_VIEWPORT_PAD_AA)
        .min(parent_res.len() - 1);
    Some(AlignedExplicitParentSlice {
        q_lo,
        q_hi: last_q,
        p_lo,
        p_hi: last_p,
        padded_p_lo,
        padded_p_hi,
        initiator_m1_exemption,
    })
}

/// Resolves the closed 4-surface [`FitnessScope`] governing whether mutational ΔE scoring runs as
/// `WholeCargo`, `DomainScoped`, or abstains (`None` -> `AbstainedLowCoverage`)
/// (`INV-PR4-FITNESS-SCOPE-1`).
pub(crate) fn resolve_fitness_scope(cand: &FitnessScopeCandidate<'_>) -> Option<FitnessScope> {
    if !cand.aligned_cov_pct.is_finite() {
        return None;
    }
    if cand.aligned_cov_pct >= MIN_PARENT_FITNESS_COVERAGE_PCT {
        return Some(FitnessScope::WholeCargo);
    }
    let scored_span = cand.scored_span?;
    if cand.mature_aligned_cols < MIN_DOMAIN_SCOPED_SPAN_AA
        || usize::from(scored_span.len_u16()) < MIN_DOMAIN_SCOPED_SPAN_AA
        || !cand.unaudited_segments.is_empty()
        || cand.excluded_globular_domain
        || cand.has_sub_glocal_fitness_window
    {
        return None;
    }
    let passes_cov_gate = cand.aligned_cov_pct >= MIN_DOMAIN_SCOPED_CARGO_COV_PCT
        || (cand.aligned_cov_pct >= MIN_DOMAIN_SCOPED_ANNOTATED_CARGO_COV_PCT
            && cand.has_well_covered_annotated_domain);
    if !passes_cov_gate {
        return None;
    }
    let rounded_cov = ((cand.aligned_cov_pct.clamp(0.1, 100.0)) * 10.0).round() / 10.0;
    Some(FitnessScope::DomainScoped {
        scored_span,
        cargo_coverage_pct: rounded_cov,
    })
}

fn has_well_covered_annotated_domain_single(
    arch: &ChainDomainArchitecture<'_>,
    mature_bounds: Option<(usize, usize)>,
    aligned_query_cols: Option<&[Option<CentroidCol0>]>,
) -> bool {
    let (Some((mat_s0, mat_e0)), Some(cols)) = (mature_bounds, aligned_query_cols) else {
        return false;
    };
    arch.annotated_globular_pdom_spans()
        .any(|(dom_s0, dom_e0)| {
            let eff_s0 = dom_s0.max(mat_s0);
            let eff_e0 = dom_e0.min(mat_e0);
            let eff_len = eff_e0.saturating_sub(eff_s0);
            if eff_len < MIN_DOMAIN_SCOPED_SPAN_AA {
                return false;
            }
            let (aligned_in_dom, _) =
                compute_mature_scored_span_and_count(Some(cols), 0, (eff_s0, eff_e0));
            aligned_in_dom.saturating_mul(100)
                >= eff_len.saturating_mul(MIN_DOMAIN_SCOPED_WITHIN_DOMAIN_COV_PCT)
        })
}

fn has_well_covered_annotated_domain_multidomain(
    arch: &ChainDomainArchitecture<'_>,
    mature_bounds: Option<(usize, usize)>,
    fitness_windows: &[(DomainResidueMap, Vec<Option<CentroidCol0>>)],
) -> bool {
    let Some((mat_s0, mat_e0)) = mature_bounds else {
        return false;
    };
    if fitness_windows.is_empty() {
        return false;
    }
    arch.annotated_globular_pdom_spans()
        .any(|(dom_s0, dom_e0)| {
            let eff_s0 = dom_s0.max(mat_s0);
            let eff_e0 = dom_e0.min(mat_e0);
            let eff_len = eff_e0.saturating_sub(eff_s0);
            if eff_len < MIN_DOMAIN_SCOPED_SPAN_AA {
                return false;
            }
            let aligned_in_dom: usize = fitness_windows
                .iter()
                .map(|(residue_map, cols)| {
                    compute_mature_scored_span_and_count_with_map(
                        Some(cols.as_slice()),
                        residue_map,
                        (eff_s0, eff_e0),
                    )
                    .0
                })
                .sum();
            aligned_in_dom.min(eff_len).saturating_mul(100)
                >= eff_len.saturating_mul(MIN_DOMAIN_SCOPED_WITHIN_DOMAIN_COV_PCT)
        })
}

/// Computes sorted, deduplicated 1-based eval-frame residue positions where `mature` differs from
/// `parent_residues` strictly outside `scored_span`, capped at `MAX_UNSCORED_OUT_OF_DOMAIN_POSITIONS`
/// (`INV-PR4-FITNESS-SCOPE-1`).
pub(crate) fn collect_unscored_out_of_domain_positions(
    mature: MatureCargoView<'_>,
    parent_residues: &[Residue],
    scored_span: ConstructSpan1,
) -> Vec<ConstructPos1> {
    let mat_s0 = usize::from(mature.expressed_span().start_1based().saturating_sub(1));
    collect_unscored_out_of_domain_positions_raw(
        mature.residues(),
        mat_s0,
        parent_residues,
        scored_span,
    )
}

pub(super) fn collect_unscored_out_of_domain_positions_raw(
    mature_res: &[Residue],
    mat_s0: usize,
    parent_residues: &[Residue],
    scored_span: ConstructSpan1,
) -> Vec<ConstructPos1> {
    if mature_res.is_empty() || parent_residues.is_empty() || mature_res == parent_residues {
        return Vec::new();
    }
    let sc_start = scored_span.start_1based();
    let sc_end = scored_span.end_1based();
    let mut out = Vec::new();
    if mature_res.len() == parent_residues.len() {
        for (m_idx, (&q_aa, &p_aa)) in mature_res.iter().zip(parent_residues.iter()).enumerate() {
            if q_aa == p_aa || !q_aa.is_canonical() || !p_aa.is_canonical() {
                continue;
            }
            let Some(pos1) =
                ConstructPos1::try_from_usize(mat_s0.saturating_add(m_idx).saturating_add(1))
            else {
                continue;
            };
            if pos1.get() < sc_start || pos1.get() > sc_end {
                out.push(pos1);
                if out.len() >= MAX_UNSCORED_OUT_OF_DOMAIN_POSITIONS {
                    break;
                }
            }
        }
    } else {
        let proj = FrameProjection::<Construct, pvault_core::types::CentroidCol>::build(
            mature_res,
            parent_residues,
        );
        for (m_idx, &q_aa) in mature_res.iter().enumerate() {
            if !q_aa.is_canonical() {
                continue;
            }
            let Some(p_idx) = proj
                .project_raw_0based(m_idx)
                .map(pvault_core::types::Pos0::as_usize)
            else {
                continue;
            };
            let Some(&p_aa) = parent_residues.get(p_idx) else {
                continue;
            };
            if q_aa == p_aa || !p_aa.is_canonical() {
                continue;
            }
            let Some(pos1) =
                ConstructPos1::try_from_usize(mat_s0.saturating_add(m_idx).saturating_add(1))
            else {
                continue;
            };
            if pos1.get() < sc_start || pos1.get() > sc_end {
                out.push(pos1);
                if out.len() >= MAX_UNSCORED_OUT_OF_DOMAIN_POSITIONS {
                    break;
                }
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Minimum solid-block length (`15 aa`) below which isolated SW micro-islands flanked by large
/// query insertions are stripped during [`extract_effective_domain_topology`] (`RW-4`).
const MICRO_ISLAND_MIN_SOLID_BLOCK_LEN: usize = 15;
/// Minimum flanking query-insertion gap (`10 aa` on BOTH sides) required to strip an interior
/// `< 15 aa` SW micro-island (`ADRB2-T4L` ICL3 insertion recovery).
const MICRO_ISLAND_INTERIOR_GAP_MIN: usize = 10;
/// Minimum query-insertion gap (`25 aa`) separating a terminal `< 15 aa` micro-island from its
/// sole neighbor block (`GFP-KRAS` `4867775` trailing 1-aa dots, while preserving legitimate
/// `10..=14 aa` terminal helices/strands across `10..=24 aa` loops).
const MICRO_ISLAND_TERMINAL_GAP_MIN: usize = 25;

#[inline]
fn clamp_span_to_seq_len(span: ConstructSpan1, seq_len: usize) -> ConstructSpan1 {
    if seq_len == 0 {
        return span;
    }
    let max_u16 = u16::try_from(seq_len).unwrap_or(u16::MAX);
    let s1 = span.start_1based().min(max_u16).max(1);
    let e1 = span.end_1based().min(max_u16).max(s1);
    ConstructSpan1::from_raw_1based(s1, e1).unwrap_or(span)
}

/// Sub-twilight-zone local identity ceiling (`< 25%`; `Rost 1999`) for stripping spurious
/// Smith-Waterman over-extension blocks separated by large gaps from a `>= 50%`-identity core.
const SW_OVEREXTENSION_SUB_TWILIGHT_ID_PCT: usize = 25;
/// Minimum core block length (`>= 45 aa`) and exact local identity (`>= 50%`) required before
/// sub-twilight-zone over-extension stripping can engage (preserving genuine uniform remote homologs).
const SW_CORE_BLOCK_MIN_LEN: usize = 45;
const SW_CORE_BLOCK_MIN_ID_PCT: usize = 50;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct AlignedQueryBlock {
    pub(crate) s0: usize,
    pub(crate) e0: usize,
    pub(crate) exact_matches: usize,
}

impl AlignedQueryBlock {
    #[inline]
    const fn len(self) -> usize {
        self.e0.saturating_sub(self.s0)
    }

    #[inline]
    const fn is_high_identity_core(self) -> bool {
        let n = self.len();
        n >= SW_CORE_BLOCK_MIN_LEN
            && self.exact_matches.saturating_mul(100) >= n.saturating_mul(SW_CORE_BLOCK_MIN_ID_PCT)
    }

    #[inline]
    const fn is_sub_twilight_overextension(self) -> bool {
        let n = self.len();
        n > 0
            && self.exact_matches.saturating_mul(100)
                < n.saturating_mul(SW_OVEREXTENSION_SUB_TWILIGHT_ID_PCT)
    }
}

fn collect_aligned_query_blocks(
    ops: &[DeltaOp],
    start_pos: u16,
    seq_len: usize,
) -> Vec<AlignedQueryBlock> {
    let mut blocks: Vec<AlignedQueryBlock> = Vec::new();
    let mut q_cursor = usize::from(start_pos);
    let mut cur_run: Option<AlignedQueryBlock> = None;
    let push_run = |blocks: &mut Vec<AlignedQueryBlock>, run: AlignedQueryBlock| {
        if let Some(prev) = blocks.last_mut()
            && run.s0.saturating_sub(prev.e0) < MICRO_ISLAND_INTERIOR_GAP_MIN
        {
            prev.e0 = prev.e0.max(run.e0);
            prev.exact_matches = prev.exact_matches.saturating_add(run.exact_matches);
        } else {
            blocks.push(run);
        }
    };
    for op in ops {
        match op {
            DeltaOp::Match { len } => {
                let n = usize::from(len.get());
                let s0 = q_cursor.min(seq_len);
                let e0 = q_cursor.saturating_add(n).min(seq_len);
                let clamped = e0.saturating_sub(s0);
                if clamped > 0 {
                    cur_run = Some(match cur_run {
                        Some(mut r) => {
                            r.e0 = e0;
                            r.exact_matches = r.exact_matches.saturating_add(clamped);
                            r
                        }
                        None => AlignedQueryBlock {
                            s0,
                            e0,
                            exact_matches: clamped,
                        },
                    });
                }
                q_cursor = q_cursor.saturating_add(n);
            }
            DeltaOp::Substitute { ranks } => {
                let n = ranks.len();
                let s0 = q_cursor.min(seq_len);
                let e0 = q_cursor.saturating_add(n).min(seq_len);
                if e0 > s0 {
                    cur_run = Some(match cur_run {
                        Some(mut r) => {
                            r.e0 = e0;
                            r
                        }
                        None => AlignedQueryBlock {
                            s0,
                            e0,
                            exact_matches: 0,
                        },
                    });
                }
                q_cursor = q_cursor.saturating_add(n);
            }
            DeltaOp::Insert { .. } => {}
            DeltaOp::Delete { len } => {
                if let Some(run) = cur_run.take() {
                    push_run(&mut blocks, run);
                }
                q_cursor = q_cursor.saturating_add(usize::from(len.get()));
            }
        }
    }
    if let Some(run) = cur_run {
        push_run(&mut blocks, run);
    }
    blocks
}

/// Maximum length (`24 aa`) and maximum exact identity (`< 45%`) for a strictly interior
/// Smith-Waterman micro-island stripped inside a large chimeric insertion (`INV-PR3-INTERIOR-ISLAND-7`,
/// `RW-13`, e.g., `2RH1_A` `ADRB2–T4L` 16-aa spurious interior block `296..=311`).
const INTERIOR_SPURIOUS_ISLAND_MAX_LEN: usize = 24;
const INTERIOR_SPURIOUS_ISLAND_MAX_ID_PCT: usize = 45;
const INTERIOR_SPURIOUS_ISLAND_WIDE_GAP_MIN: usize = 40;
const INTERIOR_SPURIOUS_ISLAND_ASYM_GAP_MIN: usize = 25;
const INTERIOR_SPURIOUS_ISLAND_SUM_GAP_MIN: usize = 80;

pub(crate) fn strip_micro_islands_fixed_point(blocks: &mut Vec<AlignedQueryBlock>) {
    let has_high_id_core = blocks.iter().any(|b| b.is_high_identity_core());
    loop {
        let n = blocks.len();
        if n <= 1 {
            break;
        }
        let mut next: Vec<AlignedQueryBlock> = Vec::with_capacity(n);
        for (i, &blk) in blocks.iter().enumerate() {
            let block_len = blk.len();
            let is_candidate_noise = block_len < MICRO_ISLAND_MIN_SOLID_BLOCK_LEN
                || (has_high_id_core && blk.is_sub_twilight_overextension());
            let is_spurious_interior_island = has_high_id_core
                && i > 0
                && i + 1 < n
                && block_len <= INTERIOR_SPURIOUS_ISLAND_MAX_LEN
                && blk.exact_matches.saturating_mul(100)
                    < block_len.saturating_mul(INTERIOR_SPURIOUS_ISLAND_MAX_ID_PCT);
            let drop_block = if i == 0 {
                is_candidate_noise
                    && blocks[1].s0.saturating_sub(blk.e0) >= MICRO_ISLAND_TERMINAL_GAP_MIN
            } else if i + 1 == n {
                is_candidate_noise
                    && blk.s0.saturating_sub(blocks[n - 2].e0) >= MICRO_ISLAND_TERMINAL_GAP_MIN
            } else {
                let left_gap = blk.s0.saturating_sub(blocks[i - 1].e0);
                let right_gap = blocks[i + 1].s0.saturating_sub(blk.e0);
                let noise_drop = is_candidate_noise
                    && left_gap >= MICRO_ISLAND_INTERIOR_GAP_MIN
                    && right_gap >= MICRO_ISLAND_INTERIOR_GAP_MIN;
                let island_drop = is_spurious_interior_island
                    && ((left_gap >= INTERIOR_SPURIOUS_ISLAND_WIDE_GAP_MIN
                        && right_gap >= INTERIOR_SPURIOUS_ISLAND_WIDE_GAP_MIN)
                        || (left_gap >= INTERIOR_SPURIOUS_ISLAND_ASYM_GAP_MIN
                            && right_gap >= INTERIOR_SPURIOUS_ISLAND_ASYM_GAP_MIN
                            && left_gap.saturating_add(right_gap)
                                >= INTERIOR_SPURIOUS_ISLAND_SUM_GAP_MIN));
                noise_drop || island_drop
            };
            if !drop_block {
                next.push(blk);
            }
        }
        if next.len() == n {
            break;
        }
        *blocks = next;
    }
}

/// Extracts the effective [`DomainTopologySpan`] for `hit` inside a construct of length `seq_len`
/// (`RW-4`), separating `>= 45 aa` internal query insertions (e.g., `ADRB2-T4L` ICL3 insertion
/// chimeras) and collapsing spurious terminal Smith-Waterman micro-islands and sub-twilight-zone
/// over-extensions (`GFP-KRAS` `4867775` / `KRAS-GFP` `29382523`).
///
/// Uses a zero-allocation fast path whenever `ops.is_empty()` or total query insertions (`Delete`)
/// are `< 45 aa`.
#[must_use]
pub(crate) fn extract_effective_domain_topology(
    hit: &TransitiveClusterHit,
    seq_len: usize,
) -> DomainTopologySpan {
    let fallback = clamp_span_to_seq_len(hit.query_span, seq_len);
    if seq_len == 0 || hit.query_to_centroid.ops.is_empty() {
        return DomainTopologySpan::Contiguous(fallback);
    }
    let total_query_insertions: usize = hit
        .query_to_centroid
        .ops
        .iter()
        .map(|op| match op {
            DeltaOp::Delete { len } => usize::from(len.get()),
            DeltaOp::Match { .. } | DeltaOp::Substitute { .. } | DeltaOp::Insert { .. } => 0,
        })
        .sum();
    if total_query_insertions < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN {
        return DomainTopologySpan::Contiguous(fallback);
    }

    let mut blocks = collect_aligned_query_blocks(
        &hit.query_to_centroid.ops,
        hit.query_to_centroid.start_pos,
        seq_len,
    );
    strip_micro_islands_fixed_point(&mut blocks);
    if blocks.is_empty() {
        return DomainTopologySpan::Contiguous(fallback);
    }

    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(blocks.len());
    for blk in blocks {
        if let Some(prev) = merged.last_mut()
            && blk.s0.saturating_sub(prev.1) < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN
        {
            prev.1 = prev.1.max(blk.e0);
        } else {
            merged.push((blk.s0, blk.e0));
        }
    }
    if merged.len() >= 2 {
        merged.retain(|&(s0, e0)| e0.saturating_sub(s0) >= MICRO_ISLAND_MIN_SOLID_BLOCK_LEN);
    }
    DomainTopologySpan::from_segments_0based(&merged, seq_len)
        .unwrap_or(DomainTopologySpan::Contiguous(fallback))
}

pub(crate) fn select_non_overlapping_domain_cover(
    cluster_hits: &[TransitiveClusterHit],
    seq_len: usize,
) -> Vec<&TransitiveClusterHit> {
    let Some(first) = cluster_hits.first() else {
        return Vec::new();
    };
    let mut cover = Vec::with_capacity(cluster_hits.len().min(MAX_AUDITED_DOMAIN_HITS));
    let mut cover_topos = Vec::with_capacity(cluster_hits.len().min(MAX_AUDITED_DOMAIN_HITS));
    cover.push(first);
    cover_topos.push(extract_effective_domain_topology(first, seq_len));
    for hit in &cluster_hits[1..] {
        if cover.len() >= MAX_AUDITED_DOMAIN_HITS {
            break;
        }
        let cand_topo = extract_effective_domain_topology(hit, seq_len);
        if cand_topo.total_len() < MICRO_ISLAND_MIN_SOLID_BLOCK_LEN {
            continue;
        }
        if !cover_topos.iter().any(|c| c.overlaps(&cand_topo, 10)) {
            cover.push(hit);
            cover_topos.push(cand_topo);
        }
    }
    cover
}

/// Pure $O(K \log K)$ interval complement computing 0-based half-open uncovered gaps `[s0, e0)`
/// inside `0..seq_len` relative to a non-overlapping domain cover (`Chvátal 1979`;
/// `Finn et al. 2011`; `INV-W2A-COVER-INTERVALS-1`), respecting discontinuous `>= 45 aa` internal
/// insertion gaps while preserving a zero-allocation $O(1)$ fast path for contiguous monomers.
pub(crate) fn find_uncovered_domain_segments(
    cover: &[&TransitiveClusterHit],
    seq_len: usize,
    min_segment_len: usize,
    max_segments: usize,
) -> Vec<(usize, usize)> {
    if seq_len == 0 || max_segments == 0 || min_segment_len > seq_len {
        return Vec::new();
    }
    let min_gap = min_segment_len.max(1);
    if cover.is_empty() {
        return if seq_len >= min_gap {
            vec![(0, seq_len)]
        } else {
            Vec::new()
        };
    }
    if cover.len() == 1 {
        let topo = extract_effective_domain_topology(cover[0], seq_len);
        if let DomainTopologySpan::Contiguous(sp) = topo {
            let s0 = usize::from(sp.start_1based().saturating_sub(1)).min(seq_len);
            let e0 = usize::from(sp.end_1based()).min(seq_len).max(s0);
            let left_len = s0;
            let right_len = seq_len.saturating_sub(e0);
            if left_len < min_gap && right_len < min_gap {
                return Vec::new();
            }
            let mut gaps = Vec::with_capacity(2);
            if left_len >= min_gap {
                gaps.push((0, s0));
            }
            if right_len >= min_gap {
                gaps.push((e0, seq_len));
            }
            gaps.sort_unstable_by(|a, b| (b.1 - b.0).cmp(&(a.1 - a.0)).then_with(|| a.0.cmp(&b.0)));
            gaps.truncate(max_segments);
            return gaps;
        }
        let mut intervals = Vec::with_capacity(topo.segments().len());
        topo.push_intervals_0based(seq_len, &mut intervals);
        return complement_sorted_intervals(&mut intervals, seq_len, min_gap, max_segments);
    }

    let mut intervals: Vec<(usize, usize)> = Vec::with_capacity(cover.len());
    for hit in cover {
        let topo = extract_effective_domain_topology(hit, seq_len);
        topo.push_intervals_0based(seq_len, &mut intervals);
    }
    complement_sorted_intervals(&mut intervals, seq_len, min_gap, max_segments)
}

fn complement_sorted_intervals(
    intervals: &mut [(usize, usize)],
    seq_len: usize,
    min_gap: usize,
    max_segments: usize,
) -> Vec<(usize, usize)> {
    if intervals.is_empty() {
        return if seq_len >= min_gap {
            vec![(0, seq_len)]
        } else {
            Vec::new()
        };
    }
    intervals.sort_unstable_by_key(|&(s0, e0)| (s0, e0));
    let mut gaps: Vec<(usize, usize)> = Vec::with_capacity(intervals.len() + 1);
    let mut cursor = 0usize;
    for &(s0, e0) in intervals.iter() {
        if s0 > cursor && s0 - cursor >= min_gap {
            gaps.push((cursor, s0));
        }
        cursor = cursor.max(e0);
    }
    if seq_len > cursor && seq_len - cursor >= min_gap {
        gaps.push((cursor, seq_len));
    }
    gaps.sort_unstable_by(|a, b| (b.1 - b.0).cmp(&(a.1 - a.0)).then_with(|| a.0.cmp(&b.0)));
    gaps.truncate(max_segments);
    gaps
}

/// Computes Pass-1 non-overlapping cover indices, effective topologies, and uncovered domain
/// segments in a single entry point, short-circuiting with zero heap allocations on covered
/// contiguous monomers (`INV-W2A-COVER-INTERVALS-1`, `INV-W2A-PASS2-BOUNDED-2`).
fn collect_pass1_cover_indices_and_uncovered(
    cluster_hits: &[TransitiveClusterHit],
    seq_len: usize,
) -> Option<crate::Pass1CoverUncoveredPlan> {
    let first = cluster_hits.first()?;
    if seq_len < MIN_SEQ_LEN_FOR_PASS2_DOMAIN_COVER {
        return None;
    }
    let first_topo = extract_effective_domain_topology(first, seq_len);
    // Exact zero-allocation O(1) monomer fast path: `cover[0] == cluster_hits[0]` always holds,
    // so if `first_topo` is `Contiguous` and leaves `< MIN_UNCOVERED_DOMAIN_SEGMENT_LEN` on both
    // flanks, the union of any non-overlapping cover provably leaves zero qualifying uncovered gaps.
    if let DomainTopologySpan::Contiguous(sp) = first_topo {
        let first_s0 = usize::from(sp.start_1based().saturating_sub(1)).min(seq_len);
        let first_e0 = usize::from(sp.end_1based()).min(seq_len).max(first_s0);
        if first_s0 < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN
            && seq_len.saturating_sub(first_e0) < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN
        {
            return None;
        }
    }

    let cap = cluster_hits.len().min(MAX_AUDITED_DOMAIN_HITS);
    let mut cover_indices = Vec::with_capacity(cap);
    let mut cover_topologies = Vec::with_capacity(cap);
    let mut intervals: Vec<(usize, usize)> = Vec::with_capacity(cap + 2);
    cover_indices.push(0);
    first_topo.push_intervals_0based(seq_len, &mut intervals);
    cover_topologies.push(first_topo);

    for (idx, hit) in cluster_hits.iter().enumerate().skip(1) {
        if cover_indices.len() >= MAX_AUDITED_DOMAIN_HITS {
            break;
        }
        let cand_topo = extract_effective_domain_topology(hit, seq_len);
        if cand_topo.total_len() < MICRO_ISLAND_MIN_SOLID_BLOCK_LEN {
            continue;
        }
        if !cover_topologies.iter().any(|c| c.overlaps(&cand_topo, 10)) {
            cover_indices.push(idx);
            cand_topo.push_intervals_0based(seq_len, &mut intervals);
            cover_topologies.push(cand_topo);
        }
    }
    let uncovered_segments = complement_sorted_intervals(
        &mut intervals,
        seq_len,
        MIN_UNCOVERED_DOMAIN_SEGMENT_LEN,
        MAX_PASS2_UNCOVERED_SEGMENTS,
    );
    (!uncovered_segments.is_empty()).then_some(crate::Pass1CoverUncoveredPlan {
        cover_indices,
        cover_topologies,
        uncovered_segments,
    })
}

/// Returns `true` iff the uncovered flank `[seg_s0, seg_e0)` is predominantly (`>= 70%`) covered
/// by 1D low-complexity/IDR, signal-peptide, or transmembrane topology spans or is an extreme
/// low-complexity homopolymer (`P0-4`), allowing both bounded iterative flank search and
/// `UNAUDITED_UNALIGNED_SEGMENT` reporting to skip non-globular overhangs with zero overhead on
/// standard monomers/multimers.
#[must_use]
pub(crate) fn is_flank_idr_or_sp_tm_overhang(
    residues: &[Residue],
    seg_s0: usize,
    seg_e0: usize,
    topology_spans: &[pvault_core::biophysics::TopologySpanDto],
) -> bool {
    let seg_len = seg_e0.saturating_sub(seg_s0);
    if seg_len == 0 || seg_e0 > residues.len() {
        return true;
    }
    if pvault_core::biophysics::is_extreme_low_complexity_homopolymer(&residues[seg_s0..seg_e0]) {
        return true;
    }
    let mut covered = 0usize;
    for ts in topology_spans {
        if !matches!(
            ts.kind,
            pvault_core::biophysics::TopologySpanKind::LowComplexityIdr
                | pvault_core::biophysics::TopologySpanKind::SignalPeptide
                | pvault_core::biophysics::TopologySpanKind::TransmembraneHelix
        ) {
            continue;
        }
        let ts_s0 = usize::from(ts.span.start_1based().saturating_sub(1));
        let ts_e0 = usize::from(ts.span.end_1based());
        let ov_s = seg_s0.max(ts_s0);
        let ov_e = seg_e0.min(ts_e0);
        if ov_e > ov_s {
            covered = covered.saturating_add(ov_e - ov_s);
        }
    }
    covered.saturating_mul(10) >= seg_len.saturating_mul(7)
}

/// Computes the honest aligned 1-based envelope and any remaining `>= 45 aa` unaudited non-tag
/// globular flanks from 0-based covered intervals `[s0, e0)` inside `residues` (`P0-4`).
pub(crate) fn compute_aligned_span_and_unaudited_segments(
    residues: &[Residue],
    mature_bounds: Option<(usize, usize)>,
    covered_intervals: &[(usize, usize)],
) -> (
    Option<pvault_core::types::ConstructSpan1>,
    Vec<pvault_core::types::ConstructSpan1>,
) {
    let seq_len = residues.len();
    if seq_len == 0 || covered_intervals.is_empty() {
        return (None, Vec::new());
    }
    let mut sorted: Vec<(usize, usize)> = covered_intervals
        .iter()
        .copied()
        .filter(|&(s, e)| e > s && s < seq_len)
        .map(|(s, e)| (s, e.min(seq_len)))
        .collect();
    if sorted.is_empty() {
        return (None, Vec::new());
    }
    sorted.sort_unstable();
    let min_s0 = sorted[0].0;
    let max_e0 = sorted.iter().map(|&(_, e)| e).max().unwrap_or(min_s0);
    let aligned_span = pvault_core::types::ConstructSpan1::from_raw_1based(
        u16::try_from(min_s0.saturating_add(1)).unwrap_or(u16::MAX),
        u16::try_from(max_e0).unwrap_or(u16::MAX),
    );

    // Search for uncovered non-tag globular flanks (`>= MIN_UNCOVERED_DOMAIN_SEGMENT_LEN`) within
    // the non-tag core bounds so affinity tags never emit `UNAUDITED_UNALIGNED_SEGMENT`.
    let (core_s0, core_e0) = mature_bounds.unwrap_or((0, seq_len));
    let core_s0 = core_s0.min(seq_len);
    let core_e0 = core_e0.min(seq_len).max(core_s0);
    let mut raw_gaps: Vec<(usize, usize)> = Vec::new();
    let mut cursor = core_s0;
    for (s0, e0) in sorted {
        let cs0 = s0.clamp(core_s0, core_e0);
        let ce0 = e0.clamp(core_s0, core_e0);
        if cs0 > cursor && cs0 - cursor >= MIN_UNCOVERED_DOMAIN_SEGMENT_LEN {
            raw_gaps.push((cursor, cs0));
        }
        cursor = cursor.max(ce0);
    }
    if core_e0 > cursor && core_e0 - cursor >= MIN_UNCOVERED_DOMAIN_SEGMENT_LEN {
        raw_gaps.push((cursor, core_e0));
    }
    if raw_gaps.is_empty() {
        return (aligned_span, Vec::new());
    }
    let topo = pvault_core::biophysics::compute_soluble_core_crop(
        pvault_core::types::PolypeptideSlice::full_length(residues),
    )
    .topology_spans;
    let unaudited = raw_gaps
        .into_iter()
        .filter(|&(gs0, ge0)| !is_flank_idr_or_sp_tm_overhang(residues, gs0, ge0, &topo))
        .filter_map(|(gs0, ge0)| {
            pvault_core::types::ConstructSpan1::from_raw_1based(
                u16::try_from(gs0.saturating_add(1)).unwrap_or(u16::MAX),
                u16::try_from(ge0).unwrap_or(u16::MAX),
            )
        })
        .collect();
    (aligned_span, unaudited)
}

/// Extracts maximal 0-based half-open covered construct intervals `[s0, e0)` from domain-local
/// per-residue centroid column alignments mapped through `residue_map`, splitting strictly at
/// every excision-seam segment boundary as well as any internal contiguous `None` run of length
/// `>= min_split_gap` (`MIN_UNCOVERED_DOMAIN_SEGMENT_LEN = 45 aa`, `INV-PR4-FITNESS-SCOPE-1`,
/// `INV-STAGE23-DOMAIN-MAP-TOTALITY`).
pub(crate) fn aligned_intervals_from_cols_with_map(
    cols: Option<&[Option<CentroidCol0>]>,
    residue_map: &DomainResidueMap,
    min_split_gap: usize,
) -> Vec<(usize, usize)> {
    let Some(cols) = cols else {
        return Vec::new();
    };
    let mut intervals = Vec::new();
    for seg in residue_map.segments() {
        let mut cur_start: Option<usize> = None;
        let mut cur_last_aligned: usize = 0;
        let mut none_run: usize = 0;
        let local_end = seg.local_end0().min(cols.len());
        for (rel, col) in cols
            .get(seg.local_start0..local_end)
            .unwrap_or(&[])
            .iter()
            .enumerate()
        {
            if col.is_some() {
                if let Some(s) = cur_start {
                    if none_run >= min_split_gap {
                        intervals.push((
                            seg.construct_start0 + s,
                            seg.construct_start0 + cur_last_aligned + 1,
                        ));
                        cur_start = Some(rel);
                    }
                } else {
                    cur_start = Some(rel);
                }
                cur_last_aligned = rel;
                none_run = 0;
            } else if cur_start.is_some() {
                none_run += 1;
            }
        }
        if let Some(s) = cur_start {
            intervals.push((
                seg.construct_start0 + s,
                seg.construct_start0 + cur_last_aligned + 1,
            ));
        }
    }
    intervals
}

/// Extracts maximal 0-based half-open covered intervals `[s0, e0)` from per-residue centroid
/// column alignments on a contiguous window starting at `offset0`, splitting whenever an internal
/// contiguous `None` run has length `>= min_split_gap`.
pub(crate) fn aligned_intervals_from_cols(
    cols: Option<&[Option<CentroidCol0>]>,
    offset0: usize,
    min_split_gap: usize,
) -> Vec<(usize, usize)> {
    let Some(cols) = cols else {
        return Vec::new();
    };
    let map = DomainResidueMap::contiguous(offset0, offset0.saturating_add(cols.len()));
    aligned_intervals_from_cols_with_map(Some(cols), &map, min_split_gap)
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    #[cfg(test)]
    #[must_use]
    pub(crate) fn find_uncovered_domain_segments(
        cover: &[&TransitiveClusterHit],
        seq_len: usize,
        min_segment_len: usize,
        max_segments: usize,
    ) -> Vec<(usize, usize)> {
        find_uncovered_domain_segments(cover, seq_len, min_segment_len, max_segments)
    }

    #[must_use]
    pub(crate) fn find_uncovered_domain_segments_from_cover(
        cover: &[&TransitiveClusterHit],
        seq_len: usize,
        min_segment_len: usize,
        max_segments: usize,
    ) -> Vec<(usize, usize)> {
        find_uncovered_domain_segments(cover, seq_len, min_segment_len, max_segments)
    }

    #[must_use]
    pub(crate) fn pass1_cover_indices_and_uncovered_segments(
        cluster_hits: &[TransitiveClusterHit],
        seq_len: usize,
    ) -> Option<crate::Pass1CoverUncoveredPlan> {
        collect_pass1_cover_indices_and_uncovered(cluster_hits, seq_len)
    }
}

const MAX_DOMAIN_WINDOW_FLANK_SLACK: usize = 4;

#[derive(Copy, Clone)]
struct FlattenedCoverSeg {
    domain_idx: usize,
    s0: usize,
    e0: usize,
    left_slack: usize,
    right_slack: usize,
}

/// Computes globally flattened, strictly pairwise-disjoint [`DomainTopologySpan`] and
/// [`DomainResidueMap`] pairs for every domain in `cover` (`RW-4`,
/// `INV-STAGE23-DOMAIN-MAP-TOTALITY`).
///
/// Applies `<= 4 aa` (`MAX_DOMAIN_WINDOW_FLANK_SLACK`) flank slack strictly to exterior domain
/// boundaries (`seg_idx == 0` left, `seg_idx == last` right; zero internal excision slack) and
/// clamps every consecutive flattened segment pair at its midpoint.
pub(crate) fn compute_domain_cover_topologies(
    cover: &[&TransitiveClusterHit],
    seq_len: usize,
) -> Vec<(DomainTopologySpan, DomainResidueMap)> {
    if cover.is_empty() {
        return Vec::new();
    }
    let raw_topos: Vec<DomainTopologySpan> = cover
        .iter()
        .map(|h| extract_effective_domain_topology(h, seq_len))
        .collect();
    let mut flat: Vec<FlattenedCoverSeg> = Vec::with_capacity(cover.len() + 2);
    for (domain_idx, (hit, topo)) in cover.iter().zip(raw_topos.iter()).enumerate() {
        let segs = topo.segments();
        let raw_left_slack = usize::from(hit.centroid_span.start_1based().saturating_sub(1))
            .min(MAX_DOMAIN_WINDOW_FLANK_SLACK);
        let raw_right_slack = usize::from(
            hit.centroid_len
                .saturating_sub(hit.centroid_span.end_1based()),
        )
        .min(MAX_DOMAIN_WINDOW_FLANK_SLACK);
        for (seg_idx, &sp) in segs.iter().enumerate() {
            let s0 = usize::from(sp.start_1based().saturating_sub(1)).min(seq_len);
            let e0 = usize::from(sp.end_1based()).min(seq_len).max(s0);
            if e0 <= s0 {
                continue;
            }
            flat.push(FlattenedCoverSeg {
                domain_idx,
                s0,
                e0,
                left_slack: if seg_idx == 0 { raw_left_slack } else { 0 },
                right_slack: if seg_idx + 1 == segs.len() {
                    raw_right_slack
                } else {
                    0
                },
            });
        }
    }
    flat.sort_unstable_by_key(|seg| (seg.s0, seg.e0, seg.domain_idx));

    let m = flat.len();
    let mut cuts = vec![0usize; m + 1];
    cuts[m] = seq_len;
    for i in 1..m {
        let prev = flat[i - 1];
        let next = flat[i];
        let lo = prev.s0.min(next.e0);
        let hi = prev.e0.max(next.s0).max(lo);
        let mid = usize::midpoint(prev.e0, next.s0);
        cuts[i] = mid.clamp(lo, hi).max(cuts[i - 1]).min(seq_len);
    }

    let mut per_domain: Vec<Vec<(usize, usize)>> = vec![Vec::new(); cover.len()];
    for (i, seg) in flat.into_iter().enumerate() {
        let left_bound = cuts[i];
        let right_bound = cuts[i + 1];
        let win_s0 = seg
            .s0
            .saturating_sub(seg.left_slack)
            .clamp(left_bound, right_bound);
        let win_e0 = seg
            .e0
            .saturating_add(seg.right_slack)
            .clamp(win_s0, right_bound);
        if win_e0 > win_s0 {
            per_domain[seg.domain_idx].push((win_s0, win_e0));
        }
    }

    raw_topos
        .into_iter()
        .zip(per_domain)
        .map(|(fallback_topo, segs)| {
            let map = DomainResidueMap::from_segments_0based(&segs, seq_len);
            let topo = map.to_topology_span(seq_len).unwrap_or(fallback_topo);
            (topo, map)
        })
        .collect()
}

#[cfg(test)]
pub(crate) fn compute_domain_cover_windows(
    cover: &[&TransitiveClusterHit],
    seq_len: usize,
) -> Vec<(usize, usize)> {
    compute_domain_cover_topologies(cover, seq_len)
        .into_iter()
        .map(|(topo, map)| {
            if let Some(first) = map.segments().first()
                && let Some(last) = map.segments().last()
            {
                (first.construct_start0, last.construct_end0())
            } else {
                let env = topo.envelope();
                let s0 = usize::from(env.start_1based().saturating_sub(1)).min(seq_len);
                let e0 = usize::from(env.end_1based()).min(seq_len).max(s0);
                (s0, e0)
            }
        })
        .collect()
}

fn merge_window_violations(
    acc: &mut Vec<ConstructColumnViolationDto>,
    incoming: Vec<ConstructColumnViolationDto>,
) {
    for v in incoming {
        if let Some(qpos) = v.query_pos_1based
            && let Some(existing) = acc
                .iter_mut()
                .find(|ex| ex.query_pos_1based == Some(qpos) && ex.defect_kind == v.defect_kind)
        {
            if v.severity_tier < existing.severity_tier {
                *existing = v;
            }
            continue;
        }
        acc.push(v);
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct MultiDomainFitnessAccumulator {
    pub(crate) summary: ConstructFitnessSummary,
    worst_mutated_tier: Option<MutationalEffectClass>,
}

impl MultiDomainFitnessAccumulator {
    pub(crate) fn push(&mut self, win_fit: &ConstructFitnessSummary) {
        self.summary.mutated_positions = self
            .summary
            .mutated_positions
            .saturating_add(win_fit.mutated_positions);
        self.summary.delta_e_indep += win_fit.delta_e_indep;
        self.summary.delta_e_epistatic += win_fit.delta_e_epistatic;
        self.summary.delta_e_total += win_fit.delta_e_total;
        if let Some(mpnn_val) = win_fit.mpnn_3d_delta_e {
            self.summary.mpnn_3d_delta_e =
                Some(self.summary.mpnn_3d_delta_e.unwrap_or(0.0) + mpnn_val);
        }
        self.summary.fitness_source = pvault_core::epistasis::FitnessSource::join_domain_sources(
            self.summary.fitness_source,
            win_fit.fitness_source,
        );
        if (win_fit.mutated_positions > 0
            || win_fit.effect_class == Some(MutationalEffectClass::Destabilizing))
            && let Some(ec) = win_fit.effect_class
        {
            self.worst_mutated_tier = Some(self.worst_mutated_tier.map_or(ec, |prev| prev.min(ec)));
        }
        let global_tier = MutationalEffectClass::from_delta_e(self.summary.delta_e_total);
        self.summary.effect_class = Some(
            self.worst_mutated_tier
                .map_or(global_tier, |worst| global_tier.min(worst)),
        );
    }
}

struct WindowViolationEvalArgs<'a> {
    centroid_res: &'a [Residue],
    window_res: &'a [Residue],
    full_chain_len: usize,
    residue_map: &'a DomainResidueMap,
    clade_profile: &'a CladeConservationProfile,
    contact_positions: &'a [CentroidCol0],
    p3d_opt: Option<&'a PrecomputedCluster3d>,
    is_exact_vault_member: bool,
    has_explicit_reference_parent: bool,
    explicit_parent_residues: Option<&'a [Residue]>,
    explicit_parent_m1_exemption: Option<InitiatorMet1Exemption>,
    best_parent_member_residues: Option<&'a [Residue]>,
    domain_attribution: Option<&'a DomainAttributionDto>,
}

/// Projects vetted holo cofactor contacts onto `0-based` centroid columns by unioning
/// construct-frame `vetted_contacts` (mapped into domain-local space via `residue_map`) with
/// direct-primary model-atom `vetted_primary_atom_contacts` (preserving indel fidelity on deleted
/// direct-primary pocket residues, `INV-COF-SSOT-1`, `INV-STAGE23-DOMAIN-MAP-TOTALITY`).
fn project_vetted_cofactor_contacts_to_centroid_cols(
    window_res: &[Residue],
    residue_map: &DomainResidueMap,
    centroid_residues: &[Residue],
    p3d_opt: Option<&PrecomputedCluster3d>,
    vetted_contacts: super::holo_propagate::VettedCofactorContacts<'_>,
    vetted_primary_atom_contacts: super::holo_propagate::VettedPrimaryAtomContacts<'_>,
) -> Vec<CentroidCol0> {
    if vetted_contacts.is_empty() && vetted_primary_atom_contacts.is_empty() {
        return Vec::new();
    }
    let mut projected = Vec::new();
    let local_contacts: Vec<u16> = if vetted_contacts.is_empty() {
        Vec::new()
    } else {
        vetted_contacts
            .as_slice()
            .iter()
            .filter_map(|&q0| {
                let local0 = residue_map.construct0_to_local(usize::from(q0))?;
                u16::try_from(local0).ok()
            })
            .collect()
    };
    if !local_contacts.is_empty() {
        projected.extend(project_model_atom_contacts_to_centroid_cols(
            window_res,
            centroid_residues,
            &local_contacts,
        ));
    }
    if let Some(p3d) = p3d_opt
        && !vetted_primary_atom_contacts.is_empty()
    {
        let p3d_res = p3d.active_3d_residues();
        let p3d_contacts = vetted_primary_atom_contacts.as_slice();
        // Fast path: avoid a duplicate NW alignment when direct-primary model residues and
        // contact indices are already identical to the projected construct window.
        if p3d_res != window_res || p3d_contacts != local_contacts.as_slice() {
            projected.extend(project_model_atom_contacts_to_centroid_cols(
                p3d_res,
                centroid_residues,
                p3d_contacts,
            ));
        }
    }
    projected.sort_unstable();
    projected.dedup();
    projected
}

/// Computes per-centroid-column 3D DSSP + `HSE-up` burial states (`Centroid3dCoreState`)
/// enforcing fail-closed `active_3d_residues.len() == atoms0.len()` bijection
/// (`INV-W3B-BURIED-CORE-DELETION-3`).
pub(crate) fn build_buried_structured_core_centroid_states(
    p3d: &PrecomputedCluster3d,
    centroid_residues: &[Residue],
) -> Vec<Centroid3dCoreState> {
    let atoms0 = &p3d.atoms0;
    let active_res = p3d.active_3d_residues();
    if atoms0.is_empty() || active_res.len() != atoms0.len() || centroid_residues.is_empty() {
        return Vec::new();
    }
    let gap_runs = p3d.resolved_3d.ensemble.state0.gap_runs.as_slice();
    let dssp = pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps(
        atoms0,
        Some(active_res),
        gap_runs,
    );
    let (hotspots, _) = pvault_3d::compute_spatial_conservation_and_hse(atoms0, None);
    let quality = p3d.quality_track();
    let exp_z = match quality {
        pvault_3d::PerResidue3dQuality::ExperimentalHalfBFactor(qs) => Some(
            pvault_3d::compute_experimental_bfactor_z_scores(qs, atoms0.len()),
        ),
        pvault_3d::PerResidue3dQuality::Unannotated
        | pvault_3d::PerResidue3dQuality::PredictedPlddt(_) => None,
    };
    let atom_states: Vec<Centroid3dCoreState> = (0..atoms0.len())
        .map(|a_idx| {
            if !dssp.is_core(a_idx) || !quality.is_globular_structured_at(exp_z.as_deref(), a_idx) {
                return Centroid3dCoreState::None;
            }
            if hotspots
                .get(a_idx)
                .is_some_and(|h| h.hse_up > pvault_3d::SURFACE_LIABILITY_HSE_UP_MAX)
            {
                Centroid3dCoreState::StructuredBuried
            } else {
                Centroid3dCoreState::StructuredExposed
            }
        })
        .collect();
    project_model_atom_core_states_to_centroid_cols(active_res, centroid_residues, &atom_states)
}

struct PrimaryDomainEvoBundle {
    clade_profile: CladeConservationProfile,
    aligned_query_cols: Option<Vec<Option<CentroidCol0>>>,
    gating_mode: EpistasisGatingMode,
    epistasis_report: ColumnEpistasisReport,
    hoisted: HoistedClusterEpistasisTable,
}

fn expand_window_cols_to_construct(
    win_cols_opt: Option<Vec<Option<CentroidCol0>>>,
    residue_map: &DomainResidueMap,
    full_seq_len: usize,
) -> Option<Vec<Option<CentroidCol0>>> {
    win_cols_opt.map(|local_cols| {
        let mut full = vec![None; full_seq_len];
        for (rel_i, col_opt) in local_cols.into_iter().enumerate() {
            if let Some(q0) = residue_map.local_to_construct0(rel_i)
                && let Some(slot) = full.get_mut(q0)
            {
                *slot = col_opt;
            }
        }
        full
    })
}

fn compute_window_aligned_identity_counts(
    window_res: &[Residue],
    centroid_res: &[Residue],
    cols_opt: Option<&[Option<CentroidCol0>]>,
) -> (usize, usize) {
    let min_seq_len = window_res.len().min(centroid_res.len());
    let Some(cols) = cols_opt else {
        if window_res == centroid_res && !window_res.is_empty() {
            return (window_res.len(), window_res.len());
        }
        return (0, min_seq_len.max(1));
    };
    let mut aligned = 0usize;
    let mut exact = 0usize;
    for (q_idx, &opt_col) in cols.iter().enumerate() {
        if let Some(col) = opt_col {
            aligned += 1;
            if window_res.get(q_idx) == centroid_res.get(col.as_usize()) {
                exact += 1;
            }
        }
    }
    let denom = aligned.max(min_seq_len.div_ceil(2)).max(1);
    (exact, denom)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "summed construct window lengths fit in f32 mantissa"
)]
fn aligned_identity_pct_from_counts(exact: usize, denom: usize) -> f32 {
    if denom == 0 {
        0.0
    } else {
        (exact as f32) * 100.0 / (denom as f32)
    }
}

/// Closed 1-byte severity cap summarizing active conservation violations for fitness lockstep
/// (`size_of::<FitnessViolationSeverityCap>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum FitnessViolationSeverityCap {
    #[default]
    None = 0,
    /// Active `CONSERVED_COLUMN_VIOLATION` warning: caps `Beneficial` down to `NearlyNeutral`.
    ConservedWarning = 1,
    /// Blocking `ULTRACONSERVED_VIOLATION` error: promotes `effect_class` to `Destabilizing`.
    UltraconservedError = 2,
}

const _: () = assert!(core::mem::size_of::<FitnessViolationSeverityCap>() == 1);

impl FitnessViolationSeverityCap {
    #[inline]
    fn from_violations(violations: &[ConstructColumnViolationDto]) -> Self {
        let mut cap = Self::None;
        for v in violations {
            let tier_cap = match v.severity_tier {
                ViolationSeverityTier::UltraconservedError => Self::UltraconservedError,
                ViolationSeverityTier::ConservativeWarning => Self::ConservedWarning,
                ViolationSeverityTier::CladeDivergenceInfo => Self::None,
            };
            cap = cap.max(tier_cap);
        }
        cap
    }
}

fn sort_construct_violations_by_priority(violations: &mut [ConstructColumnViolationDto]) {
    violations.sort_by(|a, b| {
        let a_h = if a.shannon_entropy_bits.is_finite() {
            a.shannon_entropy_bits
        } else {
            f32::INFINITY
        };
        let b_h = if b.shannon_entropy_bits.is_finite() {
            b.shannon_entropy_bits
        } else {
            f32::INFINITY
        };
        a.severity_tier
            .cmp(&b.severity_tier)
            .then_with(|| a_h.total_cmp(&b_h))
            .then_with(|| (!a.in_cofactor_contact).cmp(&(!b.in_cofactor_contact)))
            .then_with(|| {
                a.query_pos_1based
                    .map_or(u16::MAX, ConstructPos1::get)
                    .cmp(&b.query_pos_1based.map_or(u16::MAX, ConstructPos1::get))
            })
            .then_with(|| a.centroid_col_1based.cmp(&b.centroid_col_1based))
            .then_with(|| {
                a.domain_attribution
                    .as_ref()
                    .map(|d| d.cluster_id.get())
                    .cmp(&b.domain_attribution.as_ref().map(|d| d.cluster_id.get()))
            })
    });
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum FitnessAnchoringMode {
    ExplicitParent,
    Unanchored,
}

impl FitnessAnchoringMode {
    #[inline]
    const fn from_explicit(is_explicit: bool) -> Self {
        if is_explicit {
            Self::ExplicitParent
        } else {
            Self::Unanchored
        }
    }

    #[inline]
    const fn is_explicit(self) -> bool {
        matches!(self, Self::ExplicitParent)
    }
}

#[derive(Copy, Clone)]
pub(crate) struct FitnessUnanchoredGuard {
    pub(crate) anchoring: FitnessAnchoringMode,
    pub(crate) has_unanchored_impossible_site: bool,
    pub(crate) has_unanchored_ultraconserved_deletion: bool,
    pub(crate) violation_cap: FitnessViolationSeverityCap,
}

impl FitnessUnanchoredGuard {
    #[inline]
    fn from_violations(
        has_explicit_reference_parent: bool,
        has_unanchored_impossible_site: bool,
        violations: &[ConstructColumnViolationDto],
    ) -> Self {
        let anchoring = FitnessAnchoringMode::from_explicit(has_explicit_reference_parent);
        Self {
            anchoring,
            has_unanchored_impossible_site,
            has_unanchored_ultraconserved_deletion: has_high_confidence_core_deletion(
                violations, anchoring,
            ),
            violation_cap: FitnessViolationSeverityCap::from_violations(violations),
        }
    }
}

/// Anchor-scoped high-confidence internal core deletion predicate (`INV-W3B-BURIED-CORE-DELETION-3`,
/// `INV-COF-SSOT-UNANCHORED-2`):
/// - Under `ExplicitParent`: requires `UltraconservedError` deletion (never promotes single-col
///   moderate `ConservativeWarning` deletions).
/// - Under `Unanchored`: matches `ConservativeWarning` (the retired unanchored cap for high-confidence
///   core deletions) or `UltraconservedError`.
#[inline]
pub(crate) fn has_high_confidence_core_deletion(
    violations: &[ConstructColumnViolationDto],
    anchoring: FitnessAnchoringMode,
) -> bool {
    violations.iter().any(|v| {
        v.defect_kind == ConstructDefectKind::Deleted
            && match anchoring {
                FitnessAnchoringMode::ExplicitParent => {
                    v.severity_tier == ViolationSeverityTier::UltraconservedError
                }
                FitnessAnchoringMode::Unanchored => matches!(
                    v.severity_tier,
                    ViolationSeverityTier::UltraconservedError
                        | ViolationSeverityTier::ConservativeWarning
                ),
            }
    })
}

/// Cohesive guard flags governing `DomainScoped` admission in multi-domain cover evaluations
/// (`INV-PR4-FITNESS-SCOPE-1`).
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct DomainScopedFitnessGuards {
    pub(crate) has_well_covered_annotated_domain: bool,
    pub(crate) excluded_globular_domain: bool,
    pub(crate) has_sub_glocal_fitness_window: bool,
}

pub(crate) struct MultiDomainFitnessInput<'a> {
    pub(crate) any_evaluated: bool,
    pub(crate) max_domain_neff: f32,
    pub(crate) aligned_pct_id: f32,
    pub(crate) mature_len: usize,
    pub(crate) mature_fitness_aligned_cols: usize,
    pub(crate) scored_span: Option<ConstructSpan1>,
    pub(crate) unaudited_segments: &'a [ConstructSpan1],
    pub(crate) scope_guards: DomainScopedFitnessGuards,
    pub(crate) primary_centroid_acc: Option<String>,
    pub(crate) acc_fitness: MultiDomainFitnessAccumulator,
    pub(crate) unanchored_guard: FitnessUnanchoredGuard,
    pub(crate) explicit_parent: Option<&'a ResolvedParentChain>,
    pub(crate) mature_view: Option<MatureCargoView<'a>>,
    pub(crate) parent_exact: usize,
    pub(crate) parent_denom: usize,
    pub(crate) parent_scored_cols: usize,
    pub(crate) parent_scored_span: Option<ConstructSpan1>,
    pub(crate) parent_m1_exempt: bool,
}

#[derive(Copy, Clone, Default)]
struct ParentWindowGuardFlags {
    violation_cap: FitnessViolationSeverityCap,
    has_ultraconserved_deletion: bool,
}

fn apply_explicit_parent_fitness_lockstep(
    summary: &mut ConstructFitnessSummary,
    guard: FitnessUnanchoredGuard,
) {
    if summary.mutated_positions == 0
        && summary.reference_pct_id >= 99.95
        && summary.delta_e_total >= -0.05
    {
        summary.effect_class = Some(MutationalEffectClass::NearlyNeutral);
    } else {
        apply_fitness_effect_class_lockstep(summary, guard, false);
    }
}

fn build_multidomain_explicit_parent_fitness_outcome(
    inp: &MultiDomainFitnessInput<'_>,
    parent: &ResolvedParentChain,
) -> FitnessEvalOutcome {
    let anchor = ReferenceAnchor::ExplicitParent {
        label: parent.label.clone(),
    };
    let parent_pct_id = aligned_identity_pct_from_counts(inp.parent_exact, inp.parent_denom);
    if parent_pct_id < MIN_PARENT_FITNESS_IDENTITY_PCT {
        return FitnessEvalOutcome::AbstainedLowIdentity {
            aligned_pct_id: parent_pct_id,
            reference: anchor,
        };
    }
    if inp.max_domain_neff <= 1.5 {
        return FitnessEvalOutcome::AbstainedShallowClade {
            neff: inp.max_domain_neff,
            aligned_pct_id: parent_pct_id,
            reason: ShallowCladeReason::SingletonOrLowNeff,
        };
    }
    let Some(fitness_scope) = resolve_explicit_parent_fitness_scope(
        inp.mature_len,
        inp.parent_scored_cols,
        inp.parent_scored_span,
    ) else {
        return FitnessEvalOutcome::AbstainedLowCoverage {
            aligned_cov_pct: aligned_coverage_pct(inp.parent_scored_cols, inp.mature_len),
            reference: anchor,
        };
    };
    let mut summary = inp.acc_fitness.summary.clone();
    summary.reference_accession = Some(parent.label.clone());
    summary.reference_pct_id = (parent_pct_id * 10.0).round() / 10.0;
    summary.fitness_scope = Some(fitness_scope);
    summary.unscored_out_of_domain_positions = match (fitness_scope, inp.mature_view) {
        (FitnessScope::DomainScoped { scored_span, .. }, Some(mature)) => {
            let mut unscored =
                collect_unscored_out_of_domain_positions(mature, &parent.residues, scored_span);
            if inp.parent_m1_exempt {
                unscored.retain(|p| p.get() != 1);
            }
            unscored
        }
        _ => Vec::new(),
    };
    apply_explicit_parent_fitness_lockstep(&mut summary, inp.unanchored_guard);
    let aligned_u16 = u16::try_from(inp.parent_scored_cols).unwrap_or(u16::MAX);
    FitnessEvalOutcome::scored_with_aligned_cols(summary, anchor, aligned_u16)
}

pub(crate) fn build_multidomain_fitness_outcome(
    inp: MultiDomainFitnessInput<'_>,
) -> FitnessEvalOutcome {
    if !inp.any_evaluated || inp.mature_len == 0 {
        return FitnessEvalOutcome::NotApplicable;
    }
    if let Some(parent) = inp.explicit_parent {
        return build_multidomain_explicit_parent_fitness_outcome(&inp, parent);
    }
    let anchor = if inp.unanchored_guard.anchoring.is_explicit() {
        ReferenceAnchor::ExplicitClusterCentroid {
            centroid_acc: inp.primary_centroid_acc.clone(),
        }
    } else {
        ReferenceAnchor::AutoClusterCentroid {
            centroid_acc: inp.primary_centroid_acc.clone(),
        }
    };
    let aligned_cov_pct = aligned_coverage_pct(inp.mature_fitness_aligned_cols, inp.mature_len);
    if inp.aligned_pct_id < MIN_PARENT_FITNESS_IDENTITY_PCT {
        return FitnessEvalOutcome::AbstainedLowIdentity {
            aligned_pct_id: inp.aligned_pct_id,
            reference: anchor,
        };
    }
    if inp.max_domain_neff <= 1.5 {
        return FitnessEvalOutcome::AbstainedShallowClade {
            neff: inp.max_domain_neff,
            aligned_pct_id: inp.aligned_pct_id,
            reason: ShallowCladeReason::SingletonOrLowNeff,
        };
    }
    let Some(fitness_scope) = resolve_fitness_scope(&FitnessScopeCandidate {
        aligned_cov_pct,
        mature_aligned_cols: inp.mature_fitness_aligned_cols,
        scored_span: inp.scored_span,
        unaudited_segments: inp.unaudited_segments,
        has_well_covered_annotated_domain: inp.scope_guards.has_well_covered_annotated_domain,
        excluded_globular_domain: inp.scope_guards.excluded_globular_domain,
        has_sub_glocal_fitness_window: inp.scope_guards.has_sub_glocal_fitness_window,
    }) else {
        return FitnessEvalOutcome::AbstainedLowCoverage {
            aligned_cov_pct,
            reference: anchor,
        };
    };
    let mut summary = inp.acc_fitness.summary;
    summary.reference_accession = inp.primary_centroid_acc;
    summary.reference_pct_id = (inp.aligned_pct_id * 10.0).round() / 10.0;
    summary.fitness_scope = Some(fitness_scope);
    summary.unscored_out_of_domain_positions.clear();
    apply_fitness_effect_class_lockstep(&mut summary, inp.unanchored_guard, false);
    if !inp.unanchored_guard.anchoring.is_explicit()
        && summary.effect_class != Some(MutationalEffectClass::Destabilizing)
    {
        FitnessEvalOutcome::AbstainedUnanchoredOrtholog {
            aligned_pct_id: inp.aligned_pct_id,
            reference: anchor,
        }
    } else {
        let aligned_u16 = u16::try_from(inp.mature_fitness_aligned_cols).unwrap_or(u16::MAX);
        FitnessEvalOutcome::scored_with_aligned_cols(summary, anchor, aligned_u16)
    }
}

/// Cached per-domain clade profile, hoisted epistasis table, flat [`DomainResidueMap`], and
/// domain-local aligned columns reused by composite multi-domain `.p3d` projection with zero
/// duplicate alignment or MSA hoisting (`INV-D3-MULTIDOMAIN-3D-PROJECTION-4`, `INV-A2-4`,
/// `INV-STAGE23-DOMAIN-MAP-TOTALITY`).
pub(crate) struct CachedDomainEvoEntry {
    pub(crate) residue_map: DomainResidueMap,
    pub(crate) cluster_id: ClusterId,
    pub(crate) clade_profile: CladeConservationProfile,
    pub(crate) hoisted: HoistedClusterEpistasisTable,
    pub(crate) aligned_win_cols: Option<Vec<Option<CentroidCol0>>>,
}

fn finalize_multidomain_evo_extras(
    any_evaluated: bool,
    clade_outcome: CladeEvalOutcome,
    fitness_outcome: FitnessEvalOutcome,
    primary_bundle: Option<PrimaryDomainEvoBundle>,
    domain_evo_cache: Vec<CachedDomainEvoEntry>,
) -> (
    ChainEvolutionaryAnd3dExtras,
    Option<(
        EpistasisGatingMode,
        ColumnEpistasisReport,
        HoistedClusterEpistasisTable,
    )>,
) {
    if !any_evaluated {
        return (
            ChainEvolutionaryAnd3dExtras {
                clade_outcome,
                fitness_outcome,
                ..ChainEvolutionaryAnd3dExtras::default()
            },
            None,
        );
    }
    if let Some(primary) = primary_bundle {
        let clade_neff = Some(primary.clade_profile.neff);
        (
            ChainEvolutionaryAnd3dExtras {
                clade_outcome,
                fitness_outcome,
                clade_neff,
                clade_profile: Some(primary.clade_profile),
                aligned_query_cols: primary.aligned_query_cols,
                domain_evo_cache,
                ..ChainEvolutionaryAnd3dExtras::default()
            },
            Some((
                primary.gating_mode,
                primary.epistasis_report,
                primary.hoisted,
            )),
        )
    } else {
        (
            ChainEvolutionaryAnd3dExtras {
                clade_outcome,
                fitness_outcome,
                domain_evo_cache,
                ..ChainEvolutionaryAnd3dExtras::default()
            },
            None,
        )
    }
}

impl PrimaryDomainEvoBundle {
    fn from_window(
        clade_profile: &CladeConservationProfile,
        hoisted: &HoistedClusterEpistasisTable,
        win_cols_opt: Option<Vec<Option<CentroidCol0>>>,
        residue_map: &DomainResidueMap,
        full_len: usize,
    ) -> Self {
        let aligned_query_cols =
            expand_window_cols_to_construct(win_cols_opt, residue_map, full_len);
        let epistasis_report =
            finalize_chain_epistasis_report(clade_profile, hoisted, aligned_query_cols.as_deref());
        Self {
            clade_profile: clade_profile.clone(),
            aligned_query_cols,
            gating_mode: hoisted.gating_mode,
            epistasis_report,
            hoisted: hoisted.clone(),
        }
    }
}

#[derive(Default)]
struct MultiDomainEvalState {
    merged_violations: Vec<ConstructColumnViolationDto>,
    acc_fitness: MultiDomainFitnessAccumulator,
    total_exact: usize,
    total_denom: usize,
    total_aligned_cols: usize,
    mature_fitness_aligned_cols: usize,
    fitness_scored_span: Option<ConstructSpan1>,
    parent_exact: usize,
    parent_denom: usize,
    parent_scored_cols: usize,
    parent_scored_span: Option<ConstructSpan1>,
    parent_m1_exempt: bool,
    parent_guard_flags: ParentWindowGuardFlags,
    fitness_contributing_windows: Vec<(DomainResidueMap, Vec<Option<CentroidCol0>>)>,
    scope_guards: DomainScopedFitnessGuards,
    any_evaluated: bool,
    any_unanchored_impossible_site: bool,
    max_domain_neff: f32,
    max_domain_cluster_seqs: usize,
    max_domain_matched_seqs: usize,
    primary_bundle: Option<PrimaryDomainEvoBundle>,
    domain_evo_cache: Vec<CachedDomainEvoEntry>,
}

struct MultidomainWindowEvalInput<'a> {
    chain: &'a ParsedFastaChain,
    mature_bounds: Option<(usize, usize)>,
    cluster_id: ClusterId,
    residue_map: &'a DomainResidueMap,
    is_primary: bool,
    domain_attribution: Option<DomainAttributionDto>,
    clade_profile: &'a CladeConservationProfile,
    hoisted: &'a HoistedClusterEpistasisTable,
    p3d_opt: Option<&'a PrecomputedCluster3d>,
    vetted_contacts: super::holo_propagate::VettedCofactorContacts<'a>,
    vetted_primary_atom_contacts: super::holo_propagate::VettedPrimaryAtomContacts<'a>,
    has_explicit_reference_parent: bool,
    explicit_parent: Option<&'a ResolvedParentChain>,
    include_epistasis: bool,
    mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
}

struct SingleChainFitnessInput<'a> {
    mature_view: Option<MatureCargoView<'a>>,
    mature_aligned_cols: usize,
    scored_span: Option<ConstructSpan1>,
    aligned_query_cols: Option<&'a [Option<CentroidCol0>]>,
    unaudited_segments: &'a [ConstructSpan1],
    has_well_covered_annotated_domain: bool,
    clade_profile: &'a CladeConservationProfile,
    hoisted: &'a HoistedClusterEpistasisTable,
    p3d_opt: Option<&'a PrecomputedCluster3d>,
    parent_match: &'a ClusterParentMatch,
    explicit_parent: Option<&'a ResolvedParentChain>,
    centroid_acc: Option<String>,
    violations: &'a [ConstructColumnViolationDto],
    unanchored_guard: FitnessUnanchoredGuard,
    include_epistasis: bool,
    mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
}

fn apply_fitness_effect_class_lockstep(
    fit: &mut ConstructFitnessSummary,
    guard: FitnessUnanchoredGuard,
    has_radical_buried_core: bool,
) {
    if guard.violation_cap == FitnessViolationSeverityCap::UltraconservedError
        || guard.has_unanchored_ultraconserved_deletion
        || guard.has_unanchored_impossible_site
    {
        fit.effect_class = Some(MutationalEffectClass::Destabilizing);
    } else if !guard.anchoring.is_explicit() {
        fit.effect_class = if fit.delta_e_total < -1.0 && has_radical_buried_core {
            Some(MutationalEffectClass::Destabilizing)
        } else {
            None
        };
    } else if guard.violation_cap == FitnessViolationSeverityCap::ConservedWarning
        && fit.effect_class == Some(MutationalEffectClass::Beneficial)
    {
        // Never label a construct carrying an active CONSERVED_COLUMN_VIOLATION Warning (e.g.
        // catalytic Cys->Ala where ProteinMPNN favors hydrophobic packing) as `Beneficial`.
        fit.effect_class = Some(MutationalEffectClass::NearlyNeutral);
    }
}

struct ResolvedParentFitnessRef<'a> {
    parent_residues: &'a [Residue],
    ref_acc: Option<String>,
    effective_pct_id: f32,
    use_parent_member: bool,
    anchor: ReferenceAnchor,
}

fn resolve_non_exact_parent_fitness_ref<'a>(
    parent_match: &'a ClusterParentMatch,
    centroid_residues: &'a [Residue],
    centroid_acc: Option<String>,
    explicit_cluster: bool,
) -> ResolvedParentFitnessRef<'a> {
    match parent_match {
        ClusterParentMatch::HighIdentityMember {
            accession,
            residues,
            pct_id,
        } => {
            let anchor = ReferenceAnchor::MatchedClusterMember {
                member_acc: accession.clone(),
                centroid_acc: centroid_acc.clone(),
                explicit_cluster,
            };
            ResolvedParentFitnessRef {
                parent_residues: residues.as_slice(),
                ref_acc: accession.clone().or(centroid_acc),
                effective_pct_id: *pct_id,
                use_parent_member: true,
                anchor,
            }
        }
        ClusterParentMatch::CentroidOnly { pct_id } => {
            let anchor = if explicit_cluster {
                ReferenceAnchor::ExplicitClusterCentroid {
                    centroid_acc: centroid_acc.clone(),
                }
            } else {
                ReferenceAnchor::AutoClusterCentroid {
                    centroid_acc: centroid_acc.clone(),
                }
            };
            ResolvedParentFitnessRef {
                parent_residues: centroid_residues,
                ref_acc: centroid_acc,
                effective_pct_id: *pct_id,
                use_parent_member: false,
                anchor,
            }
        }
        ClusterParentMatch::ExactMember { .. } => unreachable!("handled above"),
    }
}

fn maybe_apply_mpnn_single_fitness(
    inp: &SingleChainFitnessInput<'_>,
    msa_summary: &ConstructFitnessSummary,
    query_residues: &[Residue],
    ref_residues: &[Residue],
    mpnn_cache: &mut super::mpnn::ChainMpnnCache,
) -> Option<ConstructFitnessSummary> {
    if !inp.include_epistasis {
        return None;
    }
    let (Some(p3d), Some(models)) = (inp.p3d_opt, inp.mpnn_models) else {
        return None;
    };
    super::mpnn::try_apply_msa_plus_mpnn_single_fitness(
        &super::mpnn::MsaPlusMpnnSingleInput {
            table: inp.hoisted,
            msa_summary,
            query_residues,
            ref_residues,
            p3d,
            mpnn_models: models,
        },
        mpnn_cache,
    )
}

fn resolve_exact_member_fitness_outcome(
    inp: &SingleChainFitnessInput<'_>,
    accession: Option<&str>,
    mature: MatureCargoView<'_>,
    aligned_cov_pct: f32,
    explicit_cluster: bool,
    mpnn_cache: &mut super::mpnn::ChainMpnnCache,
) -> FitnessEvalOutcome {
    let anchor = ReferenceAnchor::ExactVaultMember {
        accession: accession.map(str::to_owned),
        centroid_acc: inp.centroid_acc.clone(),
        explicit_cluster,
    };
    if inp.clade_profile.neff <= 1.5 {
        return FitnessEvalOutcome::AbstainedShallowClade {
            neff: inp.clade_profile.neff,
            aligned_pct_id: 100.0,
            reason: ShallowCladeReason::SingletonOrLowNeff,
        };
    }
    let Some(fitness_scope) = resolve_fitness_scope(&FitnessScopeCandidate {
        aligned_cov_pct,
        mature_aligned_cols: inp.mature_aligned_cols,
        scored_span: inp.scored_span,
        unaudited_segments: inp.unaudited_segments,
        has_well_covered_annotated_domain: inp.has_well_covered_annotated_domain,
        excluded_globular_domain: false,
        has_sub_glocal_fitness_window: false,
    }) else {
        return FitnessEvalOutcome::AbstainedLowCoverage {
            aligned_cov_pct,
            reference: anchor,
        };
    };
    let mut summary = ConstructFitnessSummary {
        mutated_positions: 0,
        delta_e_indep: 0.0,
        delta_e_epistatic: 0.0,
        delta_e_total: 0.0,
        effect_class: Some(MutationalEffectClass::NearlyNeutral),
        reference_accession: accession
            .map(str::to_owned)
            .or_else(|| inp.centroid_acc.clone()),
        reference_pct_id: 100.0,
        mpnn_3d_delta_e: None,
        fitness_source: Some(pvault_core::epistasis::FitnessSource::MsaOnly),
        fitness_scope: Some(fitness_scope),
        unscored_out_of_domain_positions: Vec::new(),
    };
    if let Some(ens) = maybe_apply_mpnn_single_fitness(
        inp,
        &summary,
        mature.residues(),
        mature.residues(),
        mpnn_cache,
    ) {
        summary = ens;
        summary.fitness_scope = Some(fitness_scope);
        summary.unscored_out_of_domain_positions.clear();
    }
    let aligned_u16 = u16::try_from(inp.mature_aligned_cols).unwrap_or(u16::MAX);
    FitnessEvalOutcome::scored_with_aligned_cols(summary, anchor, aligned_u16)
}

/// Returns `true` when `construct` (or optional `parent`) may contain an insertion or deletion
/// relative to `centroid`, skipping `prepare_indel_3d_bundle` with `0 ULP` exact parity on
/// certified ungapped `1:1` substitution-only constructs.
fn needs_3d_indel_context(
    construct: &[Residue],
    parent: Option<&[Residue]>,
    centroid: &[Residue],
) -> bool {
    let is_ungapped_1to1 = |seq: &[Residue]| {
        seq.len() == centroid.len()
            && pvault_core::types::FrameProjection::<
                pvault_core::types::Construct,
                pvault_core::types::CentroidCol,
            >::build(seq, centroid)
            .is_one_to_one()
    };
    if !is_ungapped_1to1(construct) {
        return true;
    }
    parent.is_some_and(|p| !is_ungapped_1to1(p))
}

fn collect_scoped_unscored_positions(
    fitness_scope: FitnessScope,
    mature: MatureCargoView<'_>,
    parent_residues: &[Residue],
    m1_exempt: InitiatorMet1Exemption,
) -> Vec<ConstructPos1> {
    match fitness_scope {
        FitnessScope::DomainScoped { scored_span, .. } => {
            let mut unscored =
                collect_unscored_out_of_domain_positions(mature, parent_residues, scored_span);
            if m1_exempt.is_exempt() {
                unscored.retain(|p| p.get() != 1);
            }
            unscored
        }
        FitnessScope::WholeCargo => Vec::new(),
    }
}

fn evaluate_and_finalize_non_exact_single_fitness(
    inp: &SingleChainFitnessInput<'_>,
    mature: MatureCargoView<'_>,
    pref: ResolvedParentFitnessRef<'_>,
    fitness_scope: FitnessScope,
    mpnn_cache: &mut super::mpnn::ChainMpnnCache,
) -> FitnessEvalOutcome {
    let explicit_cluster = inp.unanchored_guard.anchoring.is_explicit();
    let mat_s0 = mature_bounds_0based(Some(mature)).map_or(0, |(s0, _)| s0);
    let m1_exempt =
        detect_synthetic_initiator_m1_vs_ref(mature.residues(), pref.parent_residues, mat_s0 == 0);
    let eval_mature: &[Residue] = if m1_exempt.is_exempt() {
        &mature.residues()[1..]
    } else {
        mature.residues()
    };
    let has_core_del =
        has_high_confidence_core_deletion(inp.violations, inp.unanchored_guard.anchoring);
    let violation_cap = FitnessViolationSeverityCap::from_violations(inp.violations);
    let has_ultra_err = violation_cap == FitnessViolationSeverityCap::UltraconservedError;
    let has_violation_escalation =
        has_ultra_err || has_core_del || inp.unanchored_guard.has_unanchored_impossible_site;
    let has_radical_core = if !explicit_cluster && !has_violation_escalation {
        let radical = inp.p3d_opt.is_some()
            && has_parent_relative_radical_buried_core_mutation(&RadicalBuriedCoreCheck {
                mature_residues: eval_mature,
                parent_residues: pref.parent_residues,
                clade_profile: inp.clade_profile,
                hoisted: inp.hoisted,
                p3d_opt: inp.p3d_opt,
            });
        if !radical {
            return FitnessEvalOutcome::AbstainedUnanchoredOrtholog {
                aligned_pct_id: pref.effective_pct_id,
                reference: pref.anchor,
            };
        }
        true
    } else {
        false
    };
    let needs_indel_3d = needs_3d_indel_context(
        eval_mature,
        pref.use_parent_member.then_some(pref.parent_residues),
        &inp.hoisted.centroid_residues,
    );
    let indel_3d_bundle = if needs_indel_3d {
        inp.p3d_opt.and_then(|p3d| {
            super::mpnn::prepare_indel_3d_bundle(
                inp.hoisted,
                pref.parent_residues,
                p3d,
                inp.mpnn_models,
                inp.include_epistasis,
                mpnn_cache,
            )
        })
    } else {
        None
    };
    let indel_3d_ctx = indel_3d_bundle
        .as_ref()
        .map(super::mpnn::PreparedIndel3dBundle::as_context);
    let mut fit = if pref.use_parent_member {
        inp.hoisted
            .evaluate_construct_relative_to_parent_glocal_with_3d(
                eval_mature,
                pref.parent_residues,
                indel_3d_ctx,
            )
    } else {
        inp.hoisted.evaluate_construct_residues_with_mode_and_3d(
            eval_mature,
            pvault_core::epistasis::AlignmentFrameMode::GlocalDomainOverhang,
            indel_3d_ctx,
        )
    };
    fit.reference_accession = pref.ref_acc;
    if let Some(ens) =
        maybe_apply_mpnn_single_fitness(inp, &fit, eval_mature, pref.parent_residues, mpnn_cache)
    {
        fit = ens;
    }
    fit.fitness_scope = Some(fitness_scope);
    fit.unscored_out_of_domain_positions =
        collect_scoped_unscored_positions(fitness_scope, mature, pref.parent_residues, m1_exempt);
    let effective_guard = FitnessUnanchoredGuard {
        has_unanchored_ultraconserved_deletion: has_core_del,
        violation_cap,
        ..inp.unanchored_guard
    };
    apply_fitness_effect_class_lockstep(&mut fit, effective_guard, has_radical_core);
    if !explicit_cluster && fit.effect_class != Some(MutationalEffectClass::Destabilizing) {
        return FitnessEvalOutcome::AbstainedUnanchoredOrtholog {
            aligned_pct_id: pref.effective_pct_id,
            reference: pref.anchor,
        };
    }
    let aligned_u16 = u16::try_from(inp.mature_aligned_cols).unwrap_or(u16::MAX);
    FitnessEvalOutcome::scored_with_aligned_cols(fit, pref.anchor, aligned_u16)
}

fn resolve_explicit_parent_single_chain_fitness_outcome(
    inp: &SingleChainFitnessInput<'_>,
    mature: MatureCargoView<'_>,
    parent: &ResolvedParentChain,
    mpnn_cache: &mut super::mpnn::ChainMpnnCache,
) -> FitnessEvalOutcome {
    let anchor = ReferenceAnchor::ExplicitParent {
        label: parent.label.clone(),
    };
    let mat_s0 = mature_bounds_0based(Some(mature)).map_or(0, |(s0, _)| s0);
    let Some(aln) = align_query_slice_to_explicit_parent(
        mature.residues(),
        &parent.residues,
        None,
        mat_s0 == 0,
    ) else {
        let pair_id =
            compute_pairwise_indel_consistent_identity(mature.residues(), &parent.residues);
        return FitnessEvalOutcome::AbstainedLowIdentity {
            aligned_pct_id: pair_id.pct_id(),
            reference: anchor,
        };
    };
    let mature_sub = &mature.residues()[aln.q_lo..=aln.q_hi];
    let parent_sub = &parent.residues[aln.p_lo..=aln.p_hi];
    let pair_id = compute_pairwise_indel_consistent_identity(mature_sub, parent_sub);
    let effective_pct_id = pair_id.pct_id();
    if effective_pct_id < MIN_PARENT_FITNESS_IDENTITY_PCT {
        return FitnessEvalOutcome::AbstainedLowIdentity {
            aligned_pct_id: effective_pct_id,
            reference: anchor,
        };
    }
    let clade_neff = inp.clade_profile.neff;
    if clade_neff <= 1.5 {
        return FitnessEvalOutcome::AbstainedShallowClade {
            neff: clade_neff,
            aligned_pct_id: effective_pct_id,
            reason: ShallowCladeReason::SingletonOrLowNeff,
        };
    }
    let parent_mat_s0 = mat_s0.saturating_add(aln.q_lo);
    let parent_mat_e0 = mat_s0.saturating_add(aln.q_hi).saturating_add(1);
    let (parent_scored_cols, parent_scored_span) = compute_mature_scored_span_and_count(
        inp.aligned_query_cols,
        0,
        (parent_mat_s0, parent_mat_e0),
    );
    let Some(fitness_scope) =
        resolve_explicit_parent_fitness_scope(mature.len(), parent_scored_cols, parent_scored_span)
    else {
        return FitnessEvalOutcome::AbstainedLowCoverage {
            aligned_cov_pct: aligned_coverage_pct(parent_scored_cols, mature.len()),
            reference: anchor,
        };
    };
    let needs_indel_3d =
        needs_3d_indel_context(mature_sub, Some(parent_sub), &inp.hoisted.centroid_residues);
    let indel_3d_bundle = if needs_indel_3d {
        inp.p3d_opt.and_then(|p3d| {
            super::mpnn::prepare_indel_3d_bundle(
                inp.hoisted,
                parent_sub,
                p3d,
                inp.mpnn_models,
                inp.include_epistasis,
                mpnn_cache,
            )
        })
    } else {
        None
    };
    let indel_3d_ctx = indel_3d_bundle
        .as_ref()
        .map(super::mpnn::PreparedIndel3dBundle::as_context);
    let mut fit = inp
        .hoisted
        .evaluate_construct_relative_to_parent_glocal_with_3d(mature_sub, parent_sub, indel_3d_ctx);
    fit.reference_accession = Some(parent.label.clone());
    if let Some(ens) =
        maybe_apply_mpnn_single_fitness(inp, &fit, mature_sub, parent_sub, mpnn_cache)
    {
        fit = ens;
        fit.reference_accession = Some(parent.label.clone());
    }
    fit.fitness_scope = Some(fitness_scope);
    fit.unscored_out_of_domain_positions = match fitness_scope {
        FitnessScope::DomainScoped { scored_span, .. } => {
            let mut unscored =
                collect_unscored_out_of_domain_positions(mature, &parent.residues, scored_span);
            if aln.initiator_m1_exemption.is_exempt() {
                unscored.retain(|p| p.get() != 1);
            }
            unscored
        }
        FitnessScope::WholeCargo => Vec::new(),
    };
    let scoped_guard = build_scoped_explicit_parent_guard(inp.violations, fitness_scope);
    apply_explicit_parent_fitness_lockstep(&mut fit, scoped_guard);
    let aligned_u16 = u16::try_from(parent_scored_cols).unwrap_or(u16::MAX);
    FitnessEvalOutcome::scored_with_aligned_cols(fit, anchor, aligned_u16)
}

fn build_scoped_explicit_parent_guard(
    violations: &[ConstructColumnViolationDto],
    fitness_scope: FitnessScope,
) -> FitnessUnanchoredGuard {
    let scoped_viols: Vec<ConstructColumnViolationDto> = match fitness_scope {
        FitnessScope::DomainScoped { scored_span, .. } => violations
            .iter()
            .filter(|v| {
                v.query_pos_1based.is_some_and(|p| {
                    p.get() >= scored_span.start_1based() && p.get() <= scored_span.end_1based()
                })
            })
            .cloned()
            .collect(),
        FitnessScope::WholeCargo => violations.to_vec(),
    };
    FitnessUnanchoredGuard {
        anchoring: FitnessAnchoringMode::ExplicitParent,
        has_unanchored_ultraconserved_deletion: has_high_confidence_core_deletion(
            &scoped_viols,
            FitnessAnchoringMode::ExplicitParent,
        ),
        violation_cap: FitnessViolationSeverityCap::from_violations(&scoped_viols),
        has_unanchored_impossible_site: false,
    }
}

fn resolve_single_chain_fitness_outcome(
    inp: &SingleChainFitnessInput<'_>,
    mpnn_cache: &mut super::mpnn::ChainMpnnCache,
) -> FitnessEvalOutcome {
    let Some(mature) = inp.mature_view else {
        return FitnessEvalOutcome::NotApplicable;
    };
    if let Some(parent) = inp.explicit_parent {
        return resolve_explicit_parent_single_chain_fitness_outcome(
            inp, mature, parent, mpnn_cache,
        );
    }
    let clade_neff = inp.clade_profile.neff;
    let aligned_cov_pct = aligned_coverage_pct(inp.mature_aligned_cols, mature.len());
    let explicit_cluster = inp.unanchored_guard.anchoring.is_explicit();

    // Fast path for exact WT cluster members (`INV-W4A-2`, `INV-W4A-3`).
    if let ClusterParentMatch::ExactMember { accession } = inp.parent_match {
        return resolve_exact_member_fitness_outcome(
            inp,
            accession.as_deref(),
            mature,
            aligned_cov_pct,
            explicit_cluster,
            mpnn_cache,
        );
    }

    let pref = resolve_non_exact_parent_fitness_ref(
        inp.parent_match,
        inp.hoisted.centroid_residues.as_slice(),
        inp.centroid_acc.clone(),
        explicit_cluster,
    );
    if pref.effective_pct_id < MIN_PARENT_FITNESS_IDENTITY_PCT {
        return FitnessEvalOutcome::AbstainedLowIdentity {
            aligned_pct_id: pref.effective_pct_id,
            reference: pref.anchor,
        };
    }
    if clade_neff <= 1.5 {
        return FitnessEvalOutcome::AbstainedShallowClade {
            neff: clade_neff,
            aligned_pct_id: pref.effective_pct_id,
            reason: ShallowCladeReason::SingletonOrLowNeff,
        };
    }
    let Some(fitness_scope) = resolve_fitness_scope(&FitnessScopeCandidate {
        aligned_cov_pct,
        mature_aligned_cols: inp.mature_aligned_cols,
        scored_span: inp.scored_span,
        unaudited_segments: inp.unaudited_segments,
        has_well_covered_annotated_domain: inp.has_well_covered_annotated_domain,
        excluded_globular_domain: false,
        has_sub_glocal_fitness_window: false,
    }) else {
        return FitnessEvalOutcome::AbstainedLowCoverage {
            aligned_cov_pct,
            reference: pref.anchor,
        };
    };
    evaluate_and_finalize_non_exact_single_fitness(inp, mature, pref, fitness_scope, mpnn_cache)
}

fn build_multidomain_clade_outcome(
    is_empty_where: bool,
    state: &mut MultiDomainEvalState,
    aligned_pct_id: f32,
    aligned_span_val: Option<ConstructSpan1>,
    unaudited_val: Vec<ConstructSpan1>,
) -> CladeEvalOutcome {
    let mut clade_outcome = if is_empty_where {
        CladeEvalOutcome::EmptyWhereFilter
    } else if !state.any_evaluated {
        CladeEvalOutcome::NoCluster
    } else {
        CladeEvalOutcome::from_alignment(
            CladeAlignmentStats {
                aligned_cols: state.total_aligned_cols,
                aligned_pct_id,
                cluster_homologs: state.max_domain_cluster_seqs,
                aligned_homologs: state.max_domain_matched_seqs,
                aligned_neff: state.max_domain_neff,
            },
            std::mem::take(&mut state.merged_violations),
        )
    };
    if let CladeEvalOutcome::Evaluated {
        ref mut aligned_span,
        ref mut unaudited_segments,
        ..
    } = clade_outcome
    {
        *aligned_span = aligned_span_val;
        *unaudited_segments = unaudited_val;
    }
    clade_outcome
}

fn accumulate_window_explicit_parent_fitness(
    state: &mut MultiDomainEvalState,
    args: &MultidomainWindowEvalInput<'_>,
    parent: &ResolvedParentChain,
    mature_dom_map: &DomainResidueMap,
    mature_win: &[Residue],
    win_cols_opt: Option<&[Option<CentroidCol0>]>,
    mpnn_cache: &mut super::mpnn::ChainMpnnCache,
) {
    let starts_at_expressed_pos0 = mature_dom_map.local_to_construct0(0) == Some(0);
    let Some(aln) = align_query_slice_to_explicit_parent(
        mature_win,
        &parent.residues,
        Some(50),
        starts_at_expressed_pos0,
    ) else {
        return;
    };
    state.parent_m1_exempt |= aln.initiator_m1_exemption.is_exempt();
    let mature_win_sub = &mature_win[aln.q_lo..=aln.q_hi];
    let parent_mature_win = &parent.residues[aln.p_lo..=aln.p_hi];
    let indel_3d_bundle = if needs_3d_indel_context(
        mature_win_sub,
        Some(parent_mature_win),
        &args.hoisted.centroid_residues,
    ) {
        args.p3d_opt.and_then(|p3d| {
            super::mpnn::prepare_indel_3d_bundle(
                args.hoisted,
                parent_mature_win,
                p3d,
                args.mpnn_models,
                args.include_epistasis,
                mpnn_cache,
            )
        })
    } else {
        None
    };
    let mut win_fit = args
        .hoisted
        .evaluate_construct_relative_to_parent_glocal_with_3d(
            mature_win_sub,
            parent_mature_win,
            indel_3d_bundle
                .as_ref()
                .map(super::mpnn::PreparedIndel3dBundle::as_context),
        );
    if args.include_epistasis
        && let (Some(p3d), Some(models)) = (args.p3d_opt, args.mpnn_models)
        && let Some(ens) = super::mpnn::try_apply_msa_plus_mpnn_single_fitness(
            &super::mpnn::MsaPlusMpnnSingleInput {
                table: args.hoisted,
                msa_summary: &win_fit,
                query_residues: mature_win_sub,
                ref_residues: parent_mature_win,
                p3d,
                mpnn_models: models,
            },
            mpnn_cache,
        )
    {
        win_fit = ens;
    }
    state.acc_fitness.push(&win_fit);
    let pair_id = compute_pairwise_indel_consistent_identity(mature_win_sub, parent_mature_win);
    state.parent_exact = state
        .parent_exact
        .saturating_add(usize::from(pair_id.exact_matches));
    state.parent_denom = state
        .parent_denom
        .saturating_add(usize::from(pair_id.alignment_denominator()));
    if let (Some(sub_s1), Some(sub_e1)) = (
        mature_dom_map.local_to_construct1(aln.q_lo),
        mature_dom_map.local_to_construct1(aln.q_hi),
    ) {
        let sub_bounds = (
            usize::from(sub_s1.get()).saturating_sub(1),
            usize::from(sub_e1.get()),
        );
        let (sub_cols, sub_span) = compute_mature_scored_span_and_count_with_map(
            win_cols_opt,
            args.residue_map,
            sub_bounds,
        );
        state.parent_scored_cols = state.parent_scored_cols.saturating_add(sub_cols);
        state.parent_scored_span = union_construct_spans(state.parent_scored_span, sub_span);
    }
}

/// Intersects a `neff > 1.5` multi-domain [`DomainResidueMap`] with `MatureCargoView` bounds and
/// records coverage/scope bookkeeping strictly without running fitness DP (`INV-PLMDCA-LAZY-GATE-1`).
fn record_window_mature_coverage_only(
    state: &mut MultiDomainEvalState,
    args: &MultidomainWindowEvalInput<'_>,
    win_cols_opt: Option<&[Option<CentroidCol0>]>,
) {
    let Some((mat_s0, mat_e0)) = args.mature_bounds else {
        return;
    };
    let clipped_segs: Vec<(usize, usize)> = args
        .residue_map
        .segments()
        .iter()
        .filter_map(|seg| {
            let s0 = seg.construct_start0.max(mat_s0);
            let e0 = seg.construct_end0().min(mat_e0);
            (e0 > s0).then_some((s0, e0))
        })
        .collect();
    let mature_dom_map =
        DomainResidueMap::from_segments_0based(&clipped_segs, args.chain.residues.len());
    let mat_ov_len = mature_dom_map.domain_len();
    if args.clade_profile.neff <= 1.5 {
        if mat_ov_len >= MIN_UNCOVERED_DOMAIN_SEGMENT_LEN {
            state.scope_guards.excluded_globular_domain = true;
        }
        return;
    }
    if mat_ov_len == 0 {
        return;
    }
    let (win_mat_cols, win_mat_span) = compute_mature_scored_span_and_count_with_map(
        win_cols_opt,
        args.residue_map,
        (mat_s0, mat_e0),
    );
    state.mature_fitness_aligned_cols += win_mat_cols;
    if win_mat_cols < MIN_DOMAIN_SCOPED_SPAN_AA {
        state.scope_guards.has_sub_glocal_fitness_window = true;
    } else {
        state.fitness_scored_span = union_construct_spans(state.fitness_scored_span, win_mat_span);
        if let Some(cols) = win_cols_opt {
            state
                .fitness_contributing_windows
                .push((args.residue_map.clone(), cols.to_vec()));
        }
    }
}

/// Clips a domain's [`DomainResidueMap`] onto mature-cargo bounds `[mat_s0, mat_e0)`.
fn clip_domain_map_to_mature(
    residue_map: &DomainResidueMap,
    mat_s0: usize,
    mat_e0: usize,
    chain_len: usize,
) -> DomainResidueMap {
    let clipped_segs: Vec<(usize, usize)> = residue_map
        .segments()
        .iter()
        .filter_map(|seg| {
            let s0 = seg.construct_start0.max(mat_s0);
            let e0 = seg.construct_end0().min(mat_e0);
            (e0 > s0).then_some((s0, e0))
        })
        .collect();
    DomainResidueMap::from_segments_0based(&clipped_segs, chain_len)
}

/// Intersects a `neff > 1.5` multi-domain [`DomainResidueMap`] with `MatureCargoView` bounds and
/// accumulates its MSA (or MSA+MPNN) fitness delta, aligned column count, and `DomainScoped`
/// invariants (`INV-W1C-1`, `INV-W1C-2`, `INV-PR4-FITNESS-SCOPE-1`, `INV-STAGE23-DOMAIN-MAP-TOTALITY`).
fn accumulate_window_mature_fitness(
    state: &mut MultiDomainEvalState,
    args: &MultidomainWindowEvalInput<'_>,
    win_cols_opt: Option<&[Option<CentroidCol0>]>,
    mpnn_cache: &mut super::mpnn::ChainMpnnCache,
) {
    let Some((mat_s0, mat_e0)) = args.mature_bounds else {
        return;
    };
    let mature_dom_map =
        clip_domain_map_to_mature(args.residue_map, mat_s0, mat_e0, args.chain.residues.len());
    let mat_ov_len = mature_dom_map.domain_len();
    if args.clade_profile.neff <= 1.5 {
        if mat_ov_len >= MIN_UNCOVERED_DOMAIN_SEGMENT_LEN {
            state.scope_guards.excluded_globular_domain = true;
        }
        return;
    }
    if mat_ov_len == 0 {
        return;
    }
    let mature_win = mature_dom_map.extract_residues(&args.chain.residues);
    if let Some(parent) = args.explicit_parent {
        accumulate_window_explicit_parent_fitness(
            state,
            args,
            parent,
            &mature_dom_map,
            &mature_win,
            win_cols_opt,
            mpnn_cache,
        );
        return;
    }
    let starts_at_expressed_pos0 = mature_dom_map.local_to_construct0(0) == Some(0);
    let m1_exempt = detect_synthetic_initiator_m1_vs_ref(
        &mature_win,
        &args.hoisted.centroid_residues,
        starts_at_expressed_pos0,
    );
    let eval_win: &[Residue] = if m1_exempt.is_exempt() {
        &mature_win[1..]
    } else {
        &mature_win
    };
    let indel_3d_bundle = if needs_3d_indel_context(eval_win, None, &args.hoisted.centroid_residues)
    {
        args.p3d_opt.and_then(|p3d| {
            super::mpnn::prepare_indel_3d_bundle(
                args.hoisted,
                &args.hoisted.centroid_residues,
                p3d,
                args.mpnn_models,
                args.include_epistasis,
                mpnn_cache,
            )
        })
    } else {
        None
    };
    let mut win_fit = args.hoisted.evaluate_construct_residues_with_mode_and_3d(
        eval_win,
        pvault_core::epistasis::AlignmentFrameMode::GlocalDomainOverhang,
        indel_3d_bundle
            .as_ref()
            .map(super::mpnn::PreparedIndel3dBundle::as_context),
    );
    if args.include_epistasis
        && let (Some(p3d), Some(models)) = (args.p3d_opt, args.mpnn_models)
        && let Some(ens) = super::mpnn::try_apply_msa_plus_mpnn_single_fitness(
            &super::mpnn::MsaPlusMpnnSingleInput {
                table: args.hoisted,
                msa_summary: &win_fit,
                query_residues: eval_win,
                ref_residues: &args.hoisted.centroid_residues,
                p3d,
                mpnn_models: models,
            },
            mpnn_cache,
        )
    {
        win_fit = ens;
    }
    state.acc_fitness.push(&win_fit);
    let (win_mat_cols, win_mat_span) = compute_mature_scored_span_and_count_with_map(
        win_cols_opt,
        args.residue_map,
        (mat_s0, mat_e0),
    );
    state.mature_fitness_aligned_cols += win_mat_cols;
    if win_mat_cols < MIN_DOMAIN_SCOPED_SPAN_AA {
        state.scope_guards.has_sub_glocal_fitness_window = true;
    } else {
        state.fitness_scored_span = union_construct_spans(state.fitness_scored_span, win_mat_span);
        if let Some(cols) = win_cols_opt {
            state
                .fitness_contributing_windows
                .push((args.residue_map.clone(), cols.to_vec()));
        }
    }
}

struct MultidomainPhaseBInput<'a> {
    eval_in: &'a CladeEpistasisEvalInput<'a>,
    arch: &'a ChainDomainArchitecture<'a>,
    mature_bounds: Option<(usize, usize)>,
    has_explicit_reference_parent: bool,
}

struct SingleChainLazyUpgradeCtx<'a> {
    eval_in: &'a CladeEpistasisEvalInput<'a>,
    explicit_cluster_selector: bool,
    mature_view: Option<MatureCargoView<'a>>,
    mature_starts_at_pos0: bool,
    parent_match: &'a ClusterParentMatch,
    clade_profile: &'a CladeConservationProfile,
    violations: &'a [ConstructColumnViolationDto],
    unanchored_guard: FitnessUnanchoredGuard,
    hoisted: &'a mut HoistedClusterEpistasisTable,
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn finalize_multidomain_windows_phase_b(
        self,
        phase_b: &MultidomainPhaseBInput<'_>,
        table_cache: &mut [CachedDomainTableEntry],
        pending_windows: Vec<PendingMultidomainWindow>,
        state: &mut MultiDomainEvalState,
        mpnn_cache: &mut super::mpnn::ChainMpnnCache,
    ) {
        let eval_in = phase_b.eval_in;
        let chain = eval_in.chain;
        let query = eval_in.query;
        let mpnn_models = self.mpnn_models();
        let segments = phase_b.arch.segments();
        let anchoring = FitnessAnchoringMode::from_explicit(phase_b.has_explicit_reference_parent);
        let will_score_fitness = eval_in.explicit_parent.is_some()
            || phase_b.has_explicit_reference_parent
            || state.any_unanchored_impossible_site
            || FitnessViolationSeverityCap::from_violations(&state.merged_violations)
                == FitnessViolationSeverityCap::UltraconservedError
            || has_high_confidence_core_deletion(&state.merged_violations, anchoring);

        if will_score_fitness {
            let top_k = query.top_k.clamp(1, 32);
            for entry in table_cache.iter_mut() {
                let entry_p3d = entry
                    .use_primary_3d
                    .then_some(eval_in.pre_resolved_3d)
                    .flatten();
                let _ = self.upgrade_hoisted_table_to_plmdca_with_3d(
                    &mut entry.hoisted,
                    top_k,
                    entry_p3d,
                );
            }
        }

        for pending in pending_windows {
            let seg = &segments[pending.seg_idx];
            let entry = &table_cache[pending.cache_idx];
            let p3d_opt = seg.is_primary.then_some(eval_in.pre_resolved_3d).flatten();
            let win_input = MultidomainWindowEvalInput {
                chain,
                mature_bounds: phase_b.mature_bounds,
                cluster_id: seg.hit.cluster_id,
                residue_map: &seg.residue_map,
                is_primary: seg.is_primary,
                domain_attribution: phase_b.arch.attribution_for_segment(seg),
                clade_profile: &entry.clade_profile,
                hoisted: &entry.hoisted,
                p3d_opt,
                vetted_contacts: eval_in.vetted_contacts,
                vetted_primary_atom_contacts: eval_in.vetted_primary_atom_contacts,
                has_explicit_reference_parent: phase_b.has_explicit_reference_parent,
                explicit_parent: eval_in.explicit_parent,
                include_epistasis: query.include_epistasis,
                mpnn_models,
            };
            if will_score_fitness {
                accumulate_window_mature_fitness(
                    state,
                    &win_input,
                    pending.win_cols_opt.as_deref(),
                    mpnn_cache,
                );
            } else {
                record_window_mature_coverage_only(
                    state,
                    &win_input,
                    pending.win_cols_opt.as_deref(),
                );
            }
            state.domain_evo_cache.push(CachedDomainEvoEntry {
                residue_map: seg.residue_map.clone(),
                cluster_id: seg.hit.cluster_id,
                clade_profile: entry.clade_profile.clone(),
                hoisted: entry.hoisted.clone(),
                aligned_win_cols: pending.win_cols_opt.clone(),
            });
            if seg.is_primary {
                state.primary_bundle = Some(PrimaryDomainEvoBundle::from_window(
                    &entry.clade_profile,
                    &entry.hoisted,
                    pending.win_cols_opt,
                    &seg.residue_map,
                    chain.residues.len(),
                ));
            }
        }
    }

    fn maybe_lazy_upgrade_single_chain_plmdca(self, ctx: &mut SingleChainLazyUpgradeCtx<'_>) {
        if ctx.hoisted.potts_regime() == PottsSolverRegime::AsymmetricPlmDca
            || ctx.hoisted.effective_neff < MIN_EPISTASIS_PAIRWISE_NEFF
            || ctx.eval_in.explicit_parent.is_some()
            || ctx.explicit_cluster_selector
            || ctx.parent_match.is_exact()
        {
            return;
        }
        let Some(mature) = ctx.mature_view else {
            return;
        };
        let has_violation_escalation = FitnessViolationSeverityCap::from_violations(ctx.violations)
            == FitnessViolationSeverityCap::UltraconservedError
            || has_high_confidence_core_deletion(ctx.violations, ctx.unanchored_guard.anchoring)
            || ctx.unanchored_guard.has_unanchored_impossible_site;
        let has_radical_core =
            !has_violation_escalation && ctx.eval_in.pre_resolved_3d.is_some() && {
                let parent_res = match ctx.parent_match {
                    ClusterParentMatch::HighIdentityMember { residues, .. } => residues.as_slice(),
                    ClusterParentMatch::CentroidOnly { .. }
                    | ClusterParentMatch::ExactMember { .. } => {
                        ctx.hoisted.centroid_residues.as_slice()
                    }
                };
                let eval_mature = if detect_synthetic_initiator_m1_vs_ref(
                    mature.residues(),
                    parent_res,
                    ctx.mature_starts_at_pos0,
                )
                .is_exempt()
                {
                    &mature.residues()[1..]
                } else {
                    mature.residues()
                };
                has_parent_relative_radical_buried_core_mutation(&RadicalBuriedCoreCheck {
                    mature_residues: eval_mature,
                    parent_residues: parent_res,
                    clade_profile: ctx.clade_profile,
                    hoisted: ctx.hoisted,
                    p3d_opt: ctx.eval_in.pre_resolved_3d,
                })
            };
        if has_violation_escalation || has_radical_core {
            let _ = self.upgrade_hoisted_table_to_plmdca_with_3d(
                ctx.hoisted,
                ctx.eval_in.query.top_k.clamp(1, 32),
                ctx.eval_in.pre_resolved_3d,
            );
        }
    }
}

pub(crate) struct CachedDomainTableEntry {
    pub(crate) cluster_id: ClusterId,
    pub(crate) clade_profile: CladeConservationProfile,
    pub(crate) hoisted: HoistedClusterEpistasisTable,
    pub(crate) use_primary_3d: bool,
    pub(crate) potts_policy: PottsSolvePolicy,
    pub(crate) pass2_policy: EpistasisPoolPass2Policy,
}

/// Cohesive request bundle for [`AuditSvc::ensure_domain_table_cached`].
pub(crate) struct DomainTableCacheRequest<'a> {
    pub(crate) cluster_id: ClusterId,
    pub(crate) query: &'a ConstructAuditQuery<'a>,
    pub(crate) pre_resolved_3d: Option<&'a PrecomputedCluster3d>,
    pub(crate) use_primary_3d: bool,
    pub(crate) potts_policy: PottsSolvePolicy,
    pub(crate) pass2_policy: EpistasisPoolPass2Policy,
}

struct PendingMultidomainWindow {
    seg_idx: usize,
    cache_idx: usize,
    win_cols_opt: Option<Vec<Option<CentroidCol0>>>,
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn collect_multidomain_window_violations(
        self,
        state: &mut MultiDomainEvalState,
        args: &MultidomainWindowEvalInput<'_>,
    ) -> Option<Vec<Option<CentroidCol0>>> {
        let win_residues = args.residue_map.extract_residues(&args.chain.residues);
        let win_slice: &[Residue] = &win_residues;
        let starts_at_expressed_pos0 = args.residue_map.local_to_construct0(0) == Some(0);
        state.max_domain_neff = state.max_domain_neff.max(args.clade_profile.neff);
        state.max_domain_cluster_seqs = state
            .max_domain_cluster_seqs
            .max(usize::try_from(args.clade_profile.total_cluster_seqs).unwrap_or(usize::MAX));
        state.max_domain_matched_seqs = state
            .max_domain_matched_seqs
            .max(usize::try_from(args.clade_profile.matched_seq_count).unwrap_or(usize::MAX));
        state.any_evaluated = true;

        let parent_match = self.resolve_cluster_parent_match(
            args.cluster_id,
            &args.hoisted.centroid_residues,
            win_slice,
            win_slice,
            None,
            starts_at_expressed_pos0,
        );
        let is_exact_member = parent_match.is_exact();
        let best_parent_member_residues = match &parent_match {
            ClusterParentMatch::HighIdentityMember { residues, .. } => Some(residues.as_slice()),
            ClusterParentMatch::ExactMember { .. } | ClusterParentMatch::CentroidOnly { .. } => {
                None
            }
        };
        let explicit_parent_aln = args.explicit_parent.and_then(|parent| {
            align_query_slice_to_explicit_parent(
                win_slice,
                &parent.residues,
                Some(50),
                starts_at_expressed_pos0,
            )
            .map(|aln| {
                (
                    &parent.residues[aln.padded_p_lo..=aln.padded_p_hi],
                    aln.initiator_m1_exemption,
                )
            })
        });
        let explicit_parent_slice = explicit_parent_aln.map(|(s, _)| s);
        let explicit_parent_m1_exemption = explicit_parent_aln.map(|(_, ex)| ex);
        let projected_contacts = project_vetted_cofactor_contacts_to_centroid_cols(
            win_slice,
            args.residue_map,
            &args.hoisted.centroid_residues,
            args.p3d_opt,
            args.vetted_contacts,
            if args.is_primary {
                args.vetted_primary_atom_contacts
            } else {
                super::holo_propagate::VettedPrimaryAtomContacts::empty()
            },
        );
        let (win_viols, win_cols_opt, win_impossible) =
            Self::collect_window_column_violations(&WindowViolationEvalArgs {
                centroid_res: &args.hoisted.centroid_residues,
                window_res: win_slice,
                full_chain_len: args.chain.residues.len(),
                residue_map: args.residue_map,
                clade_profile: args.clade_profile,
                contact_positions: &projected_contacts,
                p3d_opt: args.p3d_opt,
                is_exact_vault_member: is_exact_member,
                has_explicit_reference_parent: args.has_explicit_reference_parent,
                explicit_parent_residues: explicit_parent_slice,
                explicit_parent_m1_exemption,
                best_parent_member_residues,
                domain_attribution: args.domain_attribution.as_ref(),
            });
        if explicit_parent_slice.is_some() {
            state.parent_guard_flags.violation_cap = state
                .parent_guard_flags
                .violation_cap
                .max(FitnessViolationSeverityCap::from_violations(&win_viols));
            state.parent_guard_flags.has_ultraconserved_deletion |=
                has_high_confidence_core_deletion(&win_viols, FitnessAnchoringMode::ExplicitParent);
        }
        state.any_unanchored_impossible_site |= win_impossible;
        state.total_aligned_cols += win_cols_opt
            .as_deref()
            .map_or(0, |cols| cols.iter().filter(|c| c.is_some()).count());
        let (w_exact, w_denom) = compute_window_aligned_identity_counts(
            win_slice,
            &args.hoisted.centroid_residues,
            win_cols_opt.as_deref(),
        );
        state.total_exact += w_exact;
        state.total_denom += w_denom;
        merge_window_violations(&mut state.merged_violations, win_viols);
        win_cols_opt
    }

    /// Constructs the Stage 2 single-source-of-truth [`ChainDomainArchitecture`] once per chain
    /// immediately after cover + `.pdom` resolution (`INV-PR4-DOMAIN-ARCH-SSOT-4`).
    pub(super) fn build_chain_domain_architecture(
        self,
        primary_cluster_id: Option<ClusterId>,
        domain_cover: Vec<&TransitiveClusterHit>,
        pre_domak_pdom: PreDomakPdomResult,
        seq_len: usize,
    ) -> ChainDomainArchitecture<'_> {
        let topos_and_maps = compute_domain_cover_topologies(&domain_cover, seq_len);
        let segments = domain_cover
            .iter()
            .zip(topos_and_maps)
            .enumerate()
            .map(|(k, (&hit, (topology, residue_map)))| DomainCoverSegment {
                hit,
                topology,
                residue_map,
                is_primary: k == 0,
                label: self.resolve_cluster_domain_label(hit.cluster_id),
            })
            .collect();
        ChainDomainArchitecture {
            primary_cluster_id,
            domain_cover,
            segments,
            pre_domak_pdom,
        }
    }

    fn resolve_cluster_domain_label(self, cluster_id: ClusterId) -> String {
        if let Some((_, name)) = self.reader().family_for_cluster(cluster_id) {
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                return trimmed.to_owned();
            }
        }
        if let Some(acc) = self.lookup_cluster_centroid_accession(cluster_id) {
            let trimmed = acc.trim();
            if !trimmed.is_empty() {
                return trimmed.to_owned();
            }
        }
        format!("cluster_{}", cluster_id.get())
    }

    fn finalize_multidomain_state_outcome(
        self,
        eval_in: &CladeEpistasisEvalInput<'_>,
        arch: &ChainDomainArchitecture<'_>,
        mature_view: Option<MatureCargoView<'_>>,
        mature_bounds: Option<(usize, usize)>,
        mature_len: usize,
        mut state: MultiDomainEvalState,
    ) -> (
        ChainEvolutionaryAnd3dExtras,
        Option<(
            EpistasisGatingMode,
            ColumnEpistasisReport,
            HoistedClusterEpistasisTable,
        )>,
    ) {
        let (chain, query) = (eval_in.chain, eval_in.query);
        let is_empty_where = query
            .candidate_seqs
            .is_some_and(roaring::RoaringBitmap::is_empty);
        let has_explicit_reference_parent =
            query.cluster_selector.is_some() || eval_in.explicit_parent.is_some();
        let aligned_pct_id = aligned_identity_pct_from_counts(state.total_exact, state.total_denom);
        let covered_intervals: Vec<(usize, usize)> = state
            .domain_evo_cache
            .iter()
            .flat_map(|e| {
                aligned_intervals_from_cols_with_map(
                    e.aligned_win_cols.as_deref(),
                    &e.residue_map,
                    MIN_UNCOVERED_DOMAIN_SEGMENT_LEN,
                )
            })
            .collect();
        let (aligned_span_val, unaudited_val) = compute_aligned_span_and_unaudited_segments(
            &chain.residues,
            mature_bounds,
            &covered_intervals,
        );
        state.scope_guards.has_well_covered_annotated_domain =
            has_well_covered_annotated_domain_multidomain(
                arch,
                mature_bounds,
                &state.fitness_contributing_windows,
            );
        let primary_centroid_acc = arch
            .domain_cover()
            .first()
            .and_then(|hit| self.lookup_cluster_centroid_accession(hit.cluster_id));
        let fitness_guard = if eval_in.explicit_parent.is_some() {
            FitnessUnanchoredGuard {
                anchoring: FitnessAnchoringMode::ExplicitParent,
                violation_cap: state.parent_guard_flags.violation_cap,
                has_unanchored_impossible_site: false,
                has_unanchored_ultraconserved_deletion: state
                    .parent_guard_flags
                    .has_ultraconserved_deletion,
            }
        } else {
            FitnessUnanchoredGuard::from_violations(
                has_explicit_reference_parent,
                state.any_unanchored_impossible_site,
                &state.merged_violations,
            )
        };
        let raw_fitness_outcome = build_multidomain_fitness_outcome(MultiDomainFitnessInput {
            any_evaluated: state.any_evaluated,
            max_domain_neff: state.max_domain_neff,
            aligned_pct_id,
            mature_len,
            mature_fitness_aligned_cols: state.mature_fitness_aligned_cols,
            scored_span: state.fitness_scored_span,
            unaudited_segments: &unaudited_val,
            scope_guards: state.scope_guards,
            primary_centroid_acc,
            acc_fitness: std::mem::take(&mut state.acc_fitness),
            unanchored_guard: fitness_guard,
            explicit_parent: eval_in.explicit_parent,
            mature_view,
            parent_exact: state.parent_exact,
            parent_denom: state.parent_denom,
            parent_scored_cols: state.parent_scored_cols,
            parent_scored_span: state.parent_scored_span,
            parent_m1_exempt: state.parent_m1_exempt,
        });
        sort_construct_violations_by_priority(&mut state.merged_violations);
        state.merged_violations.truncate(16);
        let clade_outcome = build_multidomain_clade_outcome(
            is_empty_where,
            &mut state,
            aligned_pct_id,
            aligned_span_val,
            unaudited_val,
        );
        let fitness_outcome = clade_outcome.reconcile_msa_fitness(raw_fitness_outcome);
        finalize_multidomain_evo_extras(
            state.any_evaluated,
            clade_outcome,
            fitness_outcome,
            state.primary_bundle,
            state.domain_evo_cache,
        )
    }

    fn evaluate_multidomain_phase_a_windows(
        self,
        phase_b: &MultidomainPhaseBInput<'_>,
        table_cache: &mut Vec<CachedDomainTableEntry>,
        state: &mut MultiDomainEvalState,
    ) -> Vec<PendingMultidomainWindow> {
        let eval_in = phase_b.eval_in;
        let (chain, query) = (eval_in.chain, eval_in.query);
        let mpnn_models = self.mpnn_models();
        let segments = phase_b.arch.segments();
        let mut pending_windows: Vec<PendingMultidomainWindow> = Vec::with_capacity(segments.len());

        // Pre-reduce per-`ClusterId` 3-field policy supremum before Phase A so every `ClusterId`
        // is built once at its final supremum prior to any violation evaluation
        // (`INV-POOL-PASS2-PRE-REDUCE-5`, `INV-POOL-PASS2-LAZY-TOPO-2`).
        let cluster_plans = pre_reduce_multidomain_cluster_plans(
            &SegmentPass2PolicyCtx {
                chain_residues: &chain.residues,
                query,
                explicit_parent: eval_in.explicit_parent,
                mature_bounds: phase_b.mature_bounds,
            },
            eval_in.pre_resolved_3d.is_some(),
            segments,
        );

        for (seg_idx, seg) in segments.iter().enumerate() {
            if seg.residue_map.is_empty() {
                continue;
            }
            let p3d_opt = seg.is_primary.then_some(eval_in.pre_resolved_3d).flatten();
            let plan = cluster_plans
                .iter()
                .find(|p| p.cluster_id == seg.hit.cluster_id)
                .copied()
                .unwrap_or(PreReducedClusterBuildPlan {
                    cluster_id: seg.hit.cluster_id,
                    pass2_policy: initial_primary_pool_pass2_policy(query, eval_in.explicit_parent),
                    potts_policy: initial_potts_solve_policy(
                        query,
                        eval_in.explicit_parent,
                        seg.is_primary,
                    ),
                    use_primary_3d: p3d_opt.is_some(),
                });
            let Some(cache_idx) = self.ensure_domain_table_cached(
                table_cache,
                &DomainTableCacheRequest {
                    cluster_id: plan.cluster_id,
                    query,
                    pre_resolved_3d: eval_in.pre_resolved_3d,
                    use_primary_3d: plan.use_primary_3d,
                    potts_policy: plan.potts_policy,
                    pass2_policy: plan.pass2_policy,
                },
            ) else {
                if let Some(mb) = phase_b.mature_bounds
                    && mature_overlap_len(&seg.residue_map, mb) >= MIN_UNCOVERED_DOMAIN_SEGMENT_LEN
                {
                    state.scope_guards.excluded_globular_domain = true;
                }
                continue;
            };
            let entry = &table_cache[cache_idx];
            let win_cols_opt = self.collect_multidomain_window_violations(
                state,
                &MultidomainWindowEvalInput {
                    chain,
                    mature_bounds: phase_b.mature_bounds,
                    cluster_id: seg.hit.cluster_id,
                    residue_map: &seg.residue_map,
                    is_primary: seg.is_primary,
                    domain_attribution: phase_b.arch.attribution_for_segment(seg),
                    clade_profile: &entry.clade_profile,
                    hoisted: &entry.hoisted,
                    p3d_opt,
                    vetted_contacts: eval_in.vetted_contacts,
                    vetted_primary_atom_contacts: eval_in.vetted_primary_atom_contacts,
                    has_explicit_reference_parent: phase_b.has_explicit_reference_parent,
                    explicit_parent: eval_in.explicit_parent,
                    include_epistasis: query.include_epistasis,
                    mpnn_models,
                },
            );
            pending_windows.push(PendingMultidomainWindow {
                seg_idx,
                cache_idx,
                win_cols_opt,
            });
        }
        pending_windows
    }

    pub(super) fn resolve_multidomain_clade_and_epistasis(
        self,
        eval_in: &CladeEpistasisEvalInput<'_>,
        arch: &ChainDomainArchitecture<'_>,
        mpnn_cache: &mut super::mpnn::ChainMpnnCache,
    ) -> (
        ChainEvolutionaryAnd3dExtras,
        Option<(
            EpistasisGatingMode,
            ColumnEpistasisReport,
            HoistedClusterEpistasisTable,
        )>,
    ) {
        let chain = eval_in.chain;
        let query = eval_in.query;
        // INV-D1-DMS-PARENT-1 / INV-PR3-PARENT-EXACT-DIFF-5: only `--cluster-id`/`--family`
        // anchors globally across all windows; `explicit_parent` anchors strictly per-window when
        // the window satisfies the parent homology floor.
        let has_explicit_reference_parent = query.cluster_selector.is_some();
        let mature_view =
            resolve_mature_cargo_view_for_fitness(chain, query.intent, eval_in.cleavage_opts);
        let mature_bounds = mature_bounds_0based(mature_view);
        let mature_len = mature_view.map_or(0, MatureCargoView::len);
        let phase_ctx = MultidomainPhaseBInput {
            eval_in,
            arch,
            mature_bounds,
            has_explicit_reference_parent,
        };
        let mut table_cache: Vec<CachedDomainTableEntry> =
            Vec::with_capacity(arch.segments().len());
        let mut state = MultiDomainEvalState::default();

        // Phase A (`INV-PLMDCA-LAZY-GATE-1`, `INV-POOL-PASS2-POLICY-1`): pre-reduce per-cluster
        // build supremum, build per-domain clade profiles, and collect column violations.
        let pending_windows =
            self.evaluate_multidomain_phase_a_windows(&phase_ctx, &mut table_cache, &mut state);

        // Phase B (`INV-PLMDCA-LAZY-GATE-1`): upgrade participating domains to generative `plmDCA`
        // preserving each domain's original `precomputed_3d` scope strictly when multi-domain
        // mutational fitness will actually score (Conditions (a)-(d)).
        self.finalize_multidomain_windows_phase_b(
            &phase_ctx,
            &mut table_cache,
            pending_windows,
            &mut state,
            mpnn_cache,
        );

        self.finalize_multidomain_state_outcome(
            eval_in,
            arch,
            mature_view,
            mature_bounds,
            mature_len,
            state,
        )
    }

    fn lookup_cluster_centroid_accession(self, cluster_id: ClusterId) -> Option<String> {
        let meta = self.reader().cluster_meta(cluster_id)?;
        let centroid_sid = pvault_core::types::SeqId::new(meta.first_seq_id)?;
        self.reader().metadata().get_accession(centroid_sid).ok()
    }

    pub(crate) fn ensure_domain_table_cached(
        self,
        table_cache: &mut Vec<CachedDomainTableEntry>,
        req: &DomainTableCacheRequest<'_>,
    ) -> Option<usize> {
        let req_use_primary_3d = req.use_primary_3d && req.pre_resolved_3d.is_some();
        let existing_pos = table_cache
            .iter()
            .position(|e| e.cluster_id == req.cluster_id);
        let (target_pass2, target_potts, target_use_3d) = if let Some(pos) = existing_pos {
            let entry = &table_cache[pos];
            if entry.pass2_policy.satisfies(req.pass2_policy)
                && potts_policy_satisfies(entry.potts_policy, req.potts_policy)
                && (!req_use_primary_3d || entry.use_primary_3d)
            {
                return Some(pos);
            }
            (
                entry.pass2_policy.join(req.pass2_policy),
                join_potts_policy(entry.potts_policy, req.potts_policy),
                entry.use_primary_3d || req_use_primary_3d,
            )
        } else {
            (req.pass2_policy, req.potts_policy, req_use_primary_3d)
        };
        let effective_p3d = target_use_3d.then_some(req.pre_resolved_3d).flatten();
        let (prof, h) = self
            .build_hoisted_epistasis_table_with_options(
                req.cluster_id,
                HoistedEpistasisBuildOptions {
                    filtered_seqs: req.query.candidate_seqs,
                    max_active_cols: req.query.max_active_cols.clamp(2, 64),
                    top_k: req.query.top_k.clamp(1, 32),
                    precomputed_3d: effective_p3d,
                    potts_policy: target_potts,
                    pass2_policy: target_pass2,
                },
            )
            .ok()?;
        let new_entry = CachedDomainTableEntry {
            cluster_id: req.cluster_id,
            clade_profile: prof,
            hoisted: h,
            use_primary_3d: effective_p3d.is_some(),
            potts_policy: target_potts,
            pass2_policy: target_pass2,
        };
        if let Some(pos) = existing_pos {
            table_cache[pos] = new_entry;
            Some(pos)
        } else {
            table_cache.push(new_entry);
            Some(table_cache.len() - 1)
        }
    }
}

struct SingleChainCladeOutcomeInput<'a> {
    chain: &'a ParsedFastaChain,
    arch: &'a ChainDomainArchitecture<'a>,
    mature_view: Option<MatureCargoView<'a>>,
    hoisted: &'a HoistedClusterEpistasisTable,
    clade_profile: &'a CladeConservationProfile,
    p3d_opt: Option<&'a PrecomputedCluster3d>,
    parent_match: &'a ClusterParentMatch,
    explicit_parent: Option<&'a ResolvedParentChain>,
    aligned_query_cols: Option<&'a [Option<CentroidCol0>]>,
    centroid_acc: Option<String>,
    unanchored_guard: FitnessUnanchoredGuard,
    explicit_cluster_selector: bool,
    is_empty_where: bool,
    include_epistasis: bool,
    mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
}

struct Mpnn3dFallbackArgs<'a> {
    include_epistasis: bool,
    mature_view: Option<MatureCargoView<'a>>,
    p3d_opt: Option<&'a PrecomputedCluster3d>,
    mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
    explicit_cluster_selector: bool,
    explicit_parent: Option<&'a ResolvedParentChain>,
}

fn maybe_eval_mpnn_3d_only(
    args: &Mpnn3dFallbackArgs<'_>,
    mpnn_cache: &mut super::mpnn::ChainMpnnCache,
) -> Option<FitnessEvalOutcome> {
    if !args.include_epistasis {
        return None;
    }
    let (Some(mature), Some(p3d), Some(models)) =
        (args.mature_view, args.p3d_opt, args.mpnn_models)
    else {
        return None;
    };
    let mature_start_offset0 = mature_bounds_0based(Some(mature)).map_or(0, |(s0, _)| s0);
    super::mpnn::try_evaluate_mpnn_3d_only_fitness_outcome(
        &super::mpnn::Mpnn3dOnlyEvalInput {
            mature_residues: mature.residues(),
            mature_start_offset0,
            p3d,
            mpnn_models: models,
            explicit_cluster_selector: args.explicit_cluster_selector,
            explicit_parent: args.explicit_parent,
        },
        mpnn_cache,
    )
}

fn apply_clade_violation_cap_to_fitness_outcome(
    fitness: &mut FitnessEvalOutcome,
    violations: &[ConstructColumnViolationDto],
) {
    let FitnessEvalOutcome::Scored {
        summary, verdict, ..
    } = fitness
    else {
        return;
    };
    match FitnessViolationSeverityCap::from_violations(violations) {
        FitnessViolationSeverityCap::UltraconservedError => {
            summary.effect_class = Some(MutationalEffectClass::Destabilizing);
            *verdict = crate::chain_eval::FitnessVerdict::DeleteriousWarning;
        }
        FitnessViolationSeverityCap::ConservedWarning
            if summary.effect_class == Some(MutationalEffectClass::Beneficial) =>
        {
            summary.effect_class = Some(MutationalEffectClass::NearlyNeutral);
        }
        FitnessViolationSeverityCap::None | FitnessViolationSeverityCap::ConservedWarning => {}
    }
}

fn build_single_chain_clade_outcome(
    inp: &SingleChainCladeOutcomeInput<'_>,
    violations: Vec<ConstructColumnViolationDto>,
    mpnn_cache: &mut super::mpnn::ChainMpnnCache,
) -> (CladeEvalOutcome, FitnessEvalOutcome) {
    if inp.is_empty_where {
        return (
            CladeEvalOutcome::EmptyWhereFilter,
            FitnessEvalOutcome::NotApplicable,
        );
    }
    let aligned_clade_cols = inp
        .aligned_query_cols
        .map_or(0, |cols| cols.iter().filter(|c| c.is_some()).count());
    let (exact_cnt, denom_cnt) = compute_window_aligned_identity_counts(
        &inp.chain.residues,
        &inp.hoisted.centroid_residues,
        inp.aligned_query_cols,
    );
    let aligned_pct_id = aligned_identity_pct_from_counts(exact_cnt, denom_cnt);
    let mature_bounds = mature_bounds_0based(inp.mature_view);
    let (mature_aligned_cols, scored_span) = mature_bounds.map_or((0, None), |mb| {
        compute_mature_scored_span_and_count(inp.aligned_query_cols, 0, mb)
    });
    let covered_intervals =
        aligned_intervals_from_cols(inp.aligned_query_cols, 0, MIN_UNCOVERED_DOMAIN_SEGMENT_LEN);
    let (aligned_span_val, unaudited_val) = if covered_intervals.is_empty() {
        (None, Vec::new())
    } else {
        compute_aligned_span_and_unaudited_segments(
            &inp.chain.residues,
            mature_bounds,
            &covered_intervals,
        )
    };
    let has_well_covered_annotated_domain =
        has_well_covered_annotated_domain_single(inp.arch, mature_bounds, inp.aligned_query_cols);
    let raw_fitness_outcome = resolve_single_chain_fitness_outcome(
        &SingleChainFitnessInput {
            mature_view: inp.mature_view,
            mature_aligned_cols,
            scored_span,
            aligned_query_cols: inp.aligned_query_cols,
            unaudited_segments: &unaudited_val,
            has_well_covered_annotated_domain,
            clade_profile: inp.clade_profile,
            hoisted: inp.hoisted,
            p3d_opt: inp.p3d_opt,
            parent_match: inp.parent_match,
            explicit_parent: inp.explicit_parent,
            centroid_acc: inp.centroid_acc.clone(),
            violations: &violations,
            unanchored_guard: inp.unanchored_guard,
            include_epistasis: inp.include_epistasis,
            mpnn_models: inp.mpnn_models,
        },
        mpnn_cache,
    );
    let mut outcome = CladeEvalOutcome::from_alignment(
        CladeAlignmentStats {
            aligned_cols: aligned_clade_cols,
            aligned_pct_id,
            cluster_homologs: usize::try_from(inp.clade_profile.total_cluster_seqs)
                .unwrap_or(usize::MAX),
            aligned_homologs: usize::try_from(inp.clade_profile.matched_seq_count)
                .unwrap_or(usize::MAX),
            aligned_neff: inp.clade_profile.neff,
        },
        violations,
    );
    if let CladeEvalOutcome::Evaluated {
        ref mut aligned_span,
        ref mut unaudited_segments,
        ..
    } = outcome
    {
        *aligned_span = aligned_span_val;
        *unaudited_segments = unaudited_val;
    }
    let msa_fitness = outcome.reconcile_msa_fitness(raw_fitness_outcome);
    let need_mpnn_fallback = matches!(
        msa_fitness,
        FitnessEvalOutcome::AbstainedShallowClade { .. }
            | FitnessEvalOutcome::AbstainedLowIdentity { .. }
            | FitnessEvalOutcome::AbstainedLowCoverage { .. }
            | FitnessEvalOutcome::NotApplicable
    ) && !matches!(outcome, CladeEvalOutcome::EmptyWhereFilter);
    let mut final_fitness = if need_mpnn_fallback {
        maybe_eval_mpnn_3d_only(
            &Mpnn3dFallbackArgs {
                include_epistasis: inp.include_epistasis,
                mature_view: inp.mature_view,
                p3d_opt: inp.p3d_opt,
                mpnn_models: inp.mpnn_models,
                explicit_cluster_selector: inp.explicit_cluster_selector,
                explicit_parent: inp.explicit_parent,
            },
            mpnn_cache,
        )
        .unwrap_or(msa_fitness)
    } else {
        msa_fitness
    };
    apply_clade_violation_cap_to_fitness_outcome(&mut final_fitness, outcome.violations());
    (outcome, final_fitness)
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn no_cluster_extras(is_empty_where: bool) -> ChainEvolutionaryAnd3dExtras {
        ChainEvolutionaryAnd3dExtras {
            clade_outcome: if is_empty_where {
                CladeEvalOutcome::EmptyWhereFilter
            } else {
                CladeEvalOutcome::NoCluster
            },
            ..ChainEvolutionaryAnd3dExtras::default()
        }
    }

    fn scan_exact_length_parent_band(
        self,
        seq_range: std::ops::Range<u32>,
        mature_residues: &[Residue],
        scratch: &mut Vec<Residue>,
    ) -> ExactLengthBandScan {
        let reader = self.reader();
        let view = reader.index_view();
        let meta = reader.metadata();
        let mature_len = mature_residues.len();
        // P0-7: Partition exact-length candidates by `ReferenceAccessionTier` before applying the
        // `MAX_EXACT_LEN_PARENT_PROBES` decode cap so reviewed Swiss-Prot accessions (e.g.,
        // `UniRef100_P00720`) are never starved behind 64 `UniParc` (`UPI*`) entries.
        let mut exact_len_candidates: Vec<(ReferenceAccessionTier, SeqId)> = Vec::new();
        for raw_id in seq_range.skip(1) {
            let Some(sid) = SeqId::new(raw_id) else {
                continue;
            };
            if view
                .seq_entry(sid)
                .is_none_or(|e| usize::from(e.seq_len) != mature_len)
            {
                continue;
            }
            let tier = ReferenceAccessionTier::classify(meta.get_accession(sid).ok().as_deref());
            exact_len_candidates.push((tier, sid));
            if exact_len_candidates.len() >= MAX_EXACT_LEN_PARENT_PROBES * 8 {
                break;
            }
        }
        exact_len_candidates.sort_unstable();
        let mut cluster_cache = None;
        let mut best: Option<(usize, ReferenceAccessionTier, SeqId, Vec<Residue>)> = None;
        for (tier, sid) in exact_len_candidates
            .into_iter()
            .take(MAX_EXACT_LEN_PARENT_PROBES)
        {
            if reader
                .decode_sequence_with_cluster_cache(sid, &mut cluster_cache, scratch)
                .is_err()
                || scratch.len() != mature_len
            {
                continue;
            }
            if scratch.as_slice() == mature_residues {
                return ExactLengthBandScan::ExactMatch {
                    accession: meta.get_accession(sid).ok(),
                };
            }
            let exact = mature_residues
                .iter()
                .zip(scratch.iter())
                .filter(|&(a, b)| a == b)
                .count();
            if exact.saturating_mul(100) >= mature_len.saturating_mul(90)
                && best
                    .as_ref()
                    .is_none_or(|&(prev_ex, prev_tier, prev_sid, _)| {
                        exact > prev_ex
                            || (exact == prev_ex
                                && (tier < prev_tier || (tier == prev_tier && sid < prev_sid)))
                    })
            {
                best = Some((exact, tier, sid, scratch.clone()));
            }
        }
        ExactLengthBandScan::BestHighIdentity(best.map(|(ex, _, sid, seq)| (ex, sid, seq)))
    }

    fn scan_fuzzy_length_parent_band(
        self,
        seq_range: std::ops::Range<u32>,
        mature_residues: &[Residue],
        centroid_pair: PairwiseIndelIdentity,
        scratch: &mut Vec<Residue>,
    ) -> ClusterParentMatch {
        let reader = self.reader();
        let view = reader.index_view();
        let meta = reader.metadata();
        let mature_len = mature_residues.len();
        let centroid_pct = centroid_pair.pct_id();
        let max_len_diff = (mature_len / 20).max(6);
        let mut cluster_cache = None;
        let mut best_fuzzy: Option<(f32, u16, ReferenceAccessionTier, SeqId, Vec<Residue>)> = None;
        let mut checked = 0usize;
        for raw_id in seq_range.skip(1) {
            if checked >= MAX_FUZZY_LEN_PARENT_PROBES {
                break;
            }
            let Some(sid) = SeqId::new(raw_id) else {
                continue;
            };
            let Some(e_len) = view.seq_entry(sid).map(|e| usize::from(e.seq_len)) else {
                continue;
            };
            let diff = e_len.abs_diff(mature_len);
            if diff == 0 || diff > max_len_diff {
                continue;
            }
            checked += 1;
            if reader
                .decode_sequence_with_cluster_cache(sid, &mut cluster_cache, scratch)
                .is_err()
            {
                continue;
            }
            let pair = compute_pairwise_indel_consistent_identity(mature_residues, scratch);
            // Enforce symmetric `INV-W1C-2` (`>= 75%` pairwise aligned coverage) so a short
            // semi-global motif/substring overlap can never hijack parent anchoring.
            let max_len = mature_len.max(scratch.len());
            if usize::from(pair.aligned_positions).saturating_mul(4) < max_len.saturating_mul(3) {
                continue;
            }
            let pct = pair.pct_id();
            if pct >= MIN_PARENT_FITNESS_IDENTITY_PCT {
                let tier =
                    ReferenceAccessionTier::classify(meta.get_accession(sid).ok().as_deref());
                if best_fuzzy.as_ref().is_none_or(
                    |&(prev_pct, prev_indels, prev_tier, prev_sid, _)| {
                        pct.total_cmp(&prev_pct)
                            .then_with(|| prev_indels.cmp(&pair.internal_indel_positions))
                            .then_with(|| prev_tier.cmp(&tier))
                            .then_with(|| prev_sid.cmp(&sid))
                            .is_gt()
                    },
                ) {
                    best_fuzzy = Some((
                        pct,
                        pair.internal_indel_positions,
                        tier,
                        sid,
                        scratch.clone(),
                    ));
                }
            }
        }
        if let Some((best_pct, best_indels, _, best_sid, best_seq)) = best_fuzzy
            && (centroid_pct < MIN_PARENT_FITNESS_IDENTITY_PCT
                || best_pct > centroid_pct + 0.05
                || (best_indels < centroid_pair.internal_indel_positions
                    && best_pct >= centroid_pct - 0.05))
        {
            ClusterParentMatch::HighIdentityMember {
                accession: meta.get_accession(best_sid).ok(),
                residues: best_seq,
                pct_id: best_pct,
            }
        } else {
            ClusterParentMatch::CentroidOnly {
                pct_id: centroid_pct,
            }
        }
    }

    /// Prioritized exact-first bounded cluster parent lookup (`INV-W4A-2`):
    /// 1. $O(1)$ centroid exact check and pre-resolved `exact_member_anchor` check (`0` scans).
    /// 2. Band 1: exact-length members (`member_len == mature_len`, cap `64` decodes) with immediate
    ///    early exit on exact match while tracking highest `>= 90.0%`-id member.
    /// 3. Band 2: fuzzy-length members (`1 <= |member_len - mature_len| <= max(6, L/20)`, cap `32`
    ///    decodes) ONLY when Band 1 found neither an exact nor `>= 90.0%`-id member AND the
    ///    centroid has `< 90.0%` indel-consistent identity or internal indels.
    fn resolve_cluster_parent_match(
        self,
        cid: ClusterId,
        centroid: &[Residue],
        mature_residues: &[Residue],
        full_residues: &[Residue],
        exact_member_anchor: Option<crate::ExactMemberAnchor>,
        starts_at_expressed_pos0: bool,
    ) -> ClusterParentMatch {
        if mature_residues.is_empty() {
            return ClusterParentMatch::CentroidOnly { pct_id: 0.0 };
        }
        if mature_residues == centroid {
            return ClusterParentMatch::ExactMember {
                accession: self.lookup_cluster_centroid_accession(cid),
            };
        }
        let reader = self.reader();
        let Some(meta) = reader.index_view().cluster_meta(cid) else {
            let eval_res = if detect_synthetic_initiator_m1_vs_ref(
                mature_residues,
                centroid,
                starts_at_expressed_pos0,
            )
            .is_exempt()
            {
                &mature_residues[1..]
            } else {
                mature_residues
            };
            let pct_id = compute_pairwise_indel_consistent_identity(eval_res, centroid).pct_id();
            return ClusterParentMatch::CentroidOnly { pct_id };
        };
        let seq_range = meta.seq_id_range();
        let mut scratch = Vec::new();
        if let Some(anchor) = exact_member_anchor
            && seq_range.contains(&anchor.seq_id.get())
        {
            let full_verbatim = anchor.match_frame
                == crate::ExactMemberMatchFrame::FullLengthVerbatim
                && mature_residues.len() == full_residues.len();
            let mut anchor_cache = None;
            if full_verbatim
                || (reader
                    .decode_sequence_with_cluster_cache(
                        anchor.seq_id,
                        &mut anchor_cache,
                        &mut scratch,
                    )
                    .is_ok()
                    && scratch == mature_residues)
            {
                return ClusterParentMatch::ExactMember {
                    accession: reader.metadata().get_accession(anchor.seq_id).ok(),
                };
            }
        }

        // Run Band-1 exact-length scan BEFORE pairwise centroid DP so exact WT members found in
        // Band 1 pay zero Smith-Waterman alignment overhead.
        let band1 =
            self.scan_exact_length_parent_band(seq_range.clone(), mature_residues, &mut scratch);
        if let ExactLengthBandScan::ExactMatch { accession } = band1 {
            return ClusterParentMatch::ExactMember { accession };
        }

        let eval_centroid_res = if detect_synthetic_initiator_m1_vs_ref(
            mature_residues,
            centroid,
            starts_at_expressed_pos0,
        )
        .is_exempt()
        {
            &mature_residues[1..]
        } else {
            mature_residues
        };
        let centroid_pair = compute_pairwise_indel_consistent_identity(eval_centroid_res, centroid);
        let centroid_pct = centroid_pair.pct_id();
        if let ExactLengthBandScan::BestHighIdentity(Some((best_ex, best_sid, best_seq))) = band1 {
            #[expect(
                clippy::cast_precision_loss,
                reason = "construct mature length <= 16,384 fits losslessly in f32 mantissa"
            )]
            let best_pct = (best_ex as f32) * 100.0 / (mature_residues.len() as f32);
            if centroid_pct < MIN_PARENT_FITNESS_IDENTITY_PCT
                || best_pct > centroid_pct + 0.05
                || (centroid_pair.internal_indel_positions > 0 && best_pct >= centroid_pct - 0.05)
            {
                return ClusterParentMatch::HighIdentityMember {
                    accession: reader.metadata().get_accession(best_sid).ok(),
                    residues: best_seq,
                    pct_id: best_pct,
                };
            }
            return ClusterParentMatch::CentroidOnly {
                pct_id: centroid_pct,
            };
        }

        if centroid_pct >= MIN_PARENT_FITNESS_IDENTITY_PCT
            && centroid_pair.internal_indel_positions == 0
        {
            return ClusterParentMatch::CentroidOnly {
                pct_id: centroid_pct,
            };
        }
        self.scan_fuzzy_length_parent_band(seq_range, mature_residues, centroid_pair, &mut scratch)
    }

    fn build_no_cluster_clade_extras(
        is_empty_where: bool,
        fallback: &Mpnn3dFallbackArgs<'_>,
        mpnn_cache: &mut super::mpnn::ChainMpnnCache,
    ) -> (
        ChainEvolutionaryAnd3dExtras,
        Option<(
            EpistasisGatingMode,
            ColumnEpistasisReport,
            HoistedClusterEpistasisTable,
        )>,
    ) {
        let mut extras = Self::no_cluster_extras(is_empty_where);
        if !is_empty_where && let Some(mpnn_fit) = maybe_eval_mpnn_3d_only(fallback, mpnn_cache) {
            extras.fitness_outcome = mpnn_fit;
        }
        (extras, None)
    }

    pub(super) fn resolve_chain_clade_and_epistasis(
        self,
        eval_in: &CladeEpistasisEvalInput<'_>,
        arch: &ChainDomainArchitecture<'_>,
        mpnn_cache: &mut super::mpnn::ChainMpnnCache,
    ) -> (
        ChainEvolutionaryAnd3dExtras,
        Option<(
            EpistasisGatingMode,
            ColumnEpistasisReport,
            HoistedClusterEpistasisTable,
        )>,
    ) {
        let (chain, query, pre_resolved_3d) =
            (eval_in.chain, eval_in.query, eval_in.pre_resolved_3d);
        let mpnn_models = self.mpnn_models();
        let is_empty_where = query
            .candidate_seqs
            .is_some_and(roaring::RoaringBitmap::is_empty);
        let mature_view =
            resolve_mature_cargo_view_for_fitness(chain, query.intent, eval_in.cleavage_opts);
        let potts_policy = initial_potts_solve_policy(query, eval_in.explicit_parent, true);
        let pass2_policy = initial_primary_pool_pass2_policy(query, eval_in.explicit_parent);
        let loaded = arch.primary_cluster_id().and_then(|cid| {
            self.build_hoisted_epistasis_table_with_options(
                cid,
                HoistedEpistasisBuildOptions {
                    filtered_seqs: query.candidate_seqs,
                    max_active_cols: query.max_active_cols.clamp(2, 64),
                    top_k: query.top_k.clamp(1, 32),
                    precomputed_3d: pre_resolved_3d,
                    potts_policy,
                    pass2_policy,
                },
            )
            .ok()
            .map(|(clade_profile, hoisted)| (cid, clade_profile, hoisted))
        });
        let Some((cid, clade_profile, hoisted)) = loaded else {
            return Self::build_no_cluster_clade_extras(
                is_empty_where,
                &Mpnn3dFallbackArgs {
                    include_epistasis: query.include_epistasis,
                    mature_view,
                    p3d_opt: pre_resolved_3d,
                    mpnn_models,
                    explicit_cluster_selector: query.cluster_selector.is_some(),
                    explicit_parent: eval_in.explicit_parent,
                },
                mpnn_cache,
            );
        };
        self.finalize_clustered_clade_and_epistasis(
            eval_in,
            arch,
            ResolvedClusterEpistasis {
                cid,
                clade_profile,
                hoisted,
                mature_view,
                is_empty_where,
            },
            mpnn_cache,
        )
    }

    fn finalize_clustered_clade_and_epistasis(
        self,
        eval_in: &CladeEpistasisEvalInput<'_>,
        arch: &ChainDomainArchitecture<'_>,
        resolved: ResolvedClusterEpistasis<'_>,
        mpnn_cache: &mut super::mpnn::ChainMpnnCache,
    ) -> (
        ChainEvolutionaryAnd3dExtras,
        Option<(
            EpistasisGatingMode,
            ColumnEpistasisReport,
            HoistedClusterEpistasisTable,
        )>,
    ) {
        let ResolvedClusterEpistasis {
            cid,
            clade_profile,
            mut hoisted,
            mature_view,
            is_empty_where,
        } = resolved;
        let (chain, query, pre_resolved_3d) =
            (eval_in.chain, eval_in.query, eval_in.pre_resolved_3d);
        let mature_slice = mature_view.map_or(chain.residues.as_slice(), MatureCargoView::residues);
        let mature_starts_at_pos0 = mature_bounds_0based(mature_view).is_none_or(|(s0, _)| s0 == 0);
        let parent_match = self.resolve_cluster_parent_match(
            cid,
            &hoisted.centroid_residues,
            mature_slice,
            &chain.residues,
            eval_in.exact_member_anchor,
            mature_starts_at_pos0,
        );
        let is_exact_vault_member = parent_match.is_exact()
            || (mature_slice.len() != chain.residues.len()
                && self.reader().is_exact_cluster_member(
                    cid,
                    &hoisted.centroid_residues,
                    &chain.residues,
                ));
        let explicit_cluster_selector = query.cluster_selector.is_some();
        let (violations, aligned_query_cols, has_unanchored_impossible_site) =
            Self::collect_clustered_single_chain_violations(
                eval_in,
                &hoisted.centroid_residues,
                &clade_profile,
                &parent_match,
                is_exact_vault_member,
                explicit_cluster_selector,
            );
        let unanchored_guard = FitnessUnanchoredGuard::from_violations(
            explicit_cluster_selector || eval_in.explicit_parent.is_some(),
            has_unanchored_impossible_site,
            &violations,
        );
        // Condition (c)/(d) lazy `plmDCA` upgrade (`INV-PLMDCA-LAZY-GATE-1`): strictly mirrors
        // `resolve_single_chain_fitness_outcome`'s non-exact execution gate so unanchored active-site
        // / buried-core knockouts upgrade to full generative `plmDCA` before fitness scoring.
        self.maybe_lazy_upgrade_single_chain_plmdca(&mut SingleChainLazyUpgradeCtx {
            eval_in,
            explicit_cluster_selector,
            mature_view,
            mature_starts_at_pos0,
            parent_match: &parent_match,
            clade_profile: &clade_profile,
            violations: &violations,
            unanchored_guard,
            hoisted: &mut hoisted,
        });
        let (clade_outcome, fitness_outcome) = build_single_chain_clade_outcome(
            &SingleChainCladeOutcomeInput {
                chain,
                arch,
                mature_view,
                hoisted: &hoisted,
                clade_profile: &clade_profile,
                p3d_opt: pre_resolved_3d,
                parent_match: &parent_match,
                explicit_parent: eval_in.explicit_parent,
                aligned_query_cols: aligned_query_cols.as_deref(),
                centroid_acc: self.lookup_cluster_centroid_accession(cid),
                unanchored_guard,
                explicit_cluster_selector,
                is_empty_where,
                include_epistasis: query.include_epistasis,
                mpnn_models: self.mpnn_models(),
            },
            violations,
            mpnn_cache,
        );
        let gating = hoisted.gating_mode;
        let ep_rep = finalize_chain_epistasis_report(
            &clade_profile,
            &hoisted,
            aligned_query_cols.as_deref(),
        );
        let clade_neff = Some(clade_profile.neff);
        (
            ChainEvolutionaryAnd3dExtras {
                clade_outcome,
                fitness_outcome,
                clade_neff,
                clade_profile: Some(clade_profile),
                aligned_query_cols,
                ..ChainEvolutionaryAnd3dExtras::default()
            },
            Some((gating, ep_rep, hoisted)),
        )
    }

    fn collect_clustered_single_chain_violations(
        eval_in: &CladeEpistasisEvalInput<'_>,
        centroid_residues: &[Residue],
        clade_profile: &CladeConservationProfile,
        parent_match: &ClusterParentMatch,
        is_exact_vault_member: bool,
        explicit_cluster_selector: bool,
    ) -> (
        Vec<ConstructColumnViolationDto>,
        Option<Vec<Option<CentroidCol0>>>,
        bool,
    ) {
        let chain = eval_in.chain;
        let explicit_parent_aln = eval_in.explicit_parent.and_then(|parent| {
            align_query_slice_to_explicit_parent(&chain.residues, &parent.residues, None, true).map(
                |aln| {
                    (
                        &parent.residues[aln.padded_p_lo..=aln.padded_p_hi],
                        aln.initiator_m1_exemption,
                    )
                },
            )
        });
        let explicit_parent_slice = explicit_parent_aln.map(|(s, _)| s);
        let explicit_parent_m1_exemption = explicit_parent_aln.map(|(_, ex)| ex);
        let best_parent_member_residues = match parent_match {
            ClusterParentMatch::HighIdentityMember { residues, .. } => Some(residues.as_slice()),
            ClusterParentMatch::ExactMember { .. } | ClusterParentMatch::CentroidOnly { .. } => {
                None
            }
        };
        let full_map = DomainResidueMap::identity(chain.residues.len());
        let projected_contacts = project_vetted_cofactor_contacts_to_centroid_cols(
            &chain.residues,
            &full_map,
            centroid_residues,
            eval_in.pre_resolved_3d,
            eval_in.vetted_contacts,
            eval_in.vetted_primary_atom_contacts,
        );
        let (mut violations, aligned_query_cols, has_unanchored_impossible_site) =
            Self::collect_window_column_violations(&WindowViolationEvalArgs {
                centroid_res: centroid_residues,
                window_res: &chain.residues,
                full_chain_len: chain.residues.len(),
                residue_map: &full_map,
                clade_profile,
                contact_positions: &projected_contacts,
                p3d_opt: eval_in.pre_resolved_3d,
                is_exact_vault_member,
                has_explicit_reference_parent: explicit_cluster_selector,
                explicit_parent_residues: explicit_parent_slice,
                explicit_parent_m1_exemption,
                best_parent_member_residues,
                domain_attribution: None,
            });
        sort_construct_violations_by_priority(&mut violations);
        (
            violations,
            aligned_query_cols,
            has_unanchored_impossible_site,
        )
    }

    fn collect_window_column_violations(
        args: &WindowViolationEvalArgs<'_>,
    ) -> (
        Vec<ConstructColumnViolationDto>,
        Option<Vec<Option<CentroidCol0>>>,
        bool,
    ) {
        // Strict reference-anchor precedence (`INV-AUDIT-SYNTHETIC-M1-EXEMPT-4`): when an
        // explicit `--parent` aligned, exemption is determined exclusively against full
        // `parent.residues`; otherwise against `best_parent_member_residues.unwrap_or(centroid)`.
        let starts_at_expressed_pos0 = args.residue_map.local_to_construct0(0) == Some(0);
        let m1_exempt = args.explicit_parent_m1_exemption.unwrap_or_else(|| {
            detect_synthetic_initiator_m1_vs_ref(
                args.window_res,
                args.best_parent_member_residues
                    .unwrap_or(args.centroid_res),
                starts_at_expressed_pos0,
            )
        });
        let shifted_map = m1_exempt
            .is_exempt()
            .then(|| drop_leading_residue_from_map(args.residue_map, args.full_chain_len));
        let eval_query: &[Residue] = if m1_exempt.is_exempt() {
            &args.window_res[1..]
        } else {
            args.window_res
        };
        let active_map = shifted_map.as_ref().unwrap_or(args.residue_map);
        let Some(eval) = evaluate_construct_domain_violations_with_3d_core(
            &ConstructViolationEvalSpec {
                query: eval_query,
                centroid: args.centroid_res,
                clade_profile: Some(args.clade_profile),
                contact_positions: args.contact_positions,
                is_exact_vault_member: args.is_exact_vault_member,
                has_explicit_reference_parent: args.has_explicit_reference_parent,
                explicit_parent_residues: args.explicit_parent_residues,
                best_parent_member_residues: args.best_parent_member_residues,
                reference_3d_residues: args.p3d_opt.map(PrecomputedCluster3d::active_3d_residues),
            },
            || {
                args.p3d_opt.map_or_else(Vec::new, |p3d| {
                    build_buried_structured_core_centroid_states(p3d, args.centroid_res)
                })
            },
        ) else {
            return (Vec::new(), None, false);
        };
        let has_unanchored_impossible_site = eval.has_unanchored_impossible_site;
        // Derive `boundary_anchor` strictly from the UNSHIFTED `args.residue_map` so exempting
        // leading `Met1` never distorts single-chain `boundary_anchor` from `None` to `Some(2)`.
        let boundary_anchor = args
            .residue_map
            .local_to_construct1(0)
            .filter(|&p| p.get() > 1);
        let first_aligned_c = eval.envelope.anchored_centroid_span.map(|(fc, _)| fc);
        let dtos = eval
            .violations
            .into_iter()
            .filter(|v| {
                // Preserve `viewport.rs`'s `query.first() == Some(&Residue::M)` N-terminal deletion
                // guard when `window_res[1..]` shifts `eval_query.first()` off `Met` on `first_c < 25`.
                !(m1_exempt.is_exempt()
                    && matches!(v.defect, ConstructDefect::Deleted { .. })
                    && first_aligned_c.is_some_and(|fc| v.centroid_col.as_usize() < fc))
            })
            .take(16)
            .map(|v| {
                let (defect_kind, query_pos_1based, actual_residue) = match v.defect {
                    ConstructDefect::Deleted { junction_query_pos } => (
                        ConstructDefectKind::Deleted,
                        junction_query_pos
                            .and_then(|qp| active_map.local_to_construct1(qp.as_usize()))
                            .or(boundary_anchor),
                        None,
                    ),
                    ConstructDefect::Substituted { query_pos, actual } => (
                        ConstructDefectKind::Substituted,
                        active_map.local_to_construct1(query_pos.as_usize()),
                        Some(char::from(actual.to_ascii_upper()).to_string()),
                    ),
                };
                ConstructColumnViolationDto {
                    centroid_col_1based: v.centroid_col.to_1based(),
                    conserved_residue: char::from(v.conserved_residue.to_ascii_upper()).to_string(),
                    shannon_entropy_bits: v.shannon_entropy_bits,
                    clade_occupancy: v.clade_occupancy,
                    in_cofactor_contact: args.contact_positions.contains(&v.centroid_col),
                    defect_kind,
                    query_pos_1based,
                    actual_residue,
                    severity_tier: v.severity_tier,
                    domain_attribution: args.domain_attribution.cloned(),
                }
            })
            .collect();
        let aligned_query_cols = if m1_exempt.is_exempt() {
            let mut full_cols = Vec::with_capacity(eval.query_to_centroid_col.len() + 1);
            full_cols.push(None);
            full_cols.extend(eval.query_to_centroid_col);
            full_cols
        } else {
            eval.query_to_centroid_col
        };
        (
            dtos,
            Some(aligned_query_cols),
            has_unanchored_impossible_site,
        )
    }
}
