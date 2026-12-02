//! Non-Overlapping Multi-Domain Cover Selection, Window Clamping, and Clade/Epistasis Evaluation.

use super::clade_violations::{
    FitnessAnchoringMode, FitnessUnanchoredGuard, FitnessViolationSeverityCap,
    apply_clade_violation_cap_to_fitness_outcome, build_buried_structured_core_centroid_states,
    has_high_confidence_core_deletion, sort_construct_violations_by_priority,
};
use super::frames::{ExpressedPolypeptide, TargetCoreView};
use super::outcomes::{
    CladeAlignmentStats, CladeEvalOutcome, DeepCladeEvidence, FitnessEvalOutcome, ReferenceAnchor,
    ResolvedClusterAnchor, ResolvedClusterAnchorSpec, ShallowCladeReason,
};
use super::{
    ChainBiologyStage1, ChainHomologyStage2, SingleChainAuditInput, Stage1ClusterMetadata,
};
use crate::dto::{
    ConstructAuditQuery, ConstructColumnViolationDto, DomainAttributionDto, ResolvedParentChain,
};
use crate::linkers_orthologs::PreDomakPdomResult;
use crate::structural_model::{DomainResidueMap, DomainTopologySpan};
use crate::surface_and_rescue::CLADE_MIN_NEFF;
use pvault_core::biophysics::TopologySpanDto;
use pvault_core::epistasis::{
    ColumnEpistasisReport, ConstructFitnessSummary, EpistasisGatingMode, FitnessScope,
    GLOCAL_MIN_DOMAIN_LEN, MutationalEffectClass, PairwiseIndelIdentity, PottsSolvePolicy,
    compute_pairwise_indel_consistent_identity,
};
use pvault_core::types::{
    CentroidCol0, ClusterId, Construct, ConstructPos1, ConstructSpan1, DeltaOp, FrameProjection,
    ReferenceAccessionTier, Residue, SeqId,
};
use pvault_query::colabfold::ParsedFastaChain;
use pvault_query::reader::search::TransitiveClusterHit;
use pvault_query::reader::{
    Centroid3dCoreState, CladeConservationProfile, HoistedClusterEpistasisTable, VaultViewportExt,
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
pub(crate) struct ChainDomainArchitecture<'a> {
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
    pub(crate) fn segments(&self) -> &[DomainCoverSegment<'a>] {
        &self.segments
    }

    #[inline]
    pub(super) const fn pre_domak_pdom(&self) -> &PreDomakPdomResult {
        &self.pre_domak_pdom
    }

    /// Yields 0-based half-open `[s0, e0)` annotated globular `.pdom` spans with width
    /// `>= MIN_DOMAIN_SCOPED_SPAN_AA` (`50 aa`) for `RW-12` domain-scoped fitness admission.
    pub(super) fn annotated_globular_pdom_spans(
        &self,
    ) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.pre_domak_pdom.spans.iter().filter_map(|dom| {
            let s0 = usize::from(dom.span.start_1based().saturating_sub(1));
            let e0 = usize::from(dom.span.end_1based());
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

/// Result of prioritized exact-first bounded cluster parent lookup (`INV-W4A-2`,
/// `INV-W3B-SINGLE-CLUSTER-MULTIDOMAIN-3`, `INV-W3B-STARVATION-FREE-BAND1-4`).
pub(super) enum ClusterParentMatch {
    ExactMember {
        seq_id: Option<SeqId>,
        accession: Option<String>,
        in_cluster: bool,
    },
    HighIdentityMember {
        seq_id: SeqId,
        accession: Option<String>,
        residues: Vec<Residue>,
        pct_id: f32,
        uncovered_mature_residues: usize,
    },
    CentroidOnly {
        pct_id: f32,
    },
}

enum ExactLengthBandScan {
    ExactMatch {
        seq_id: SeqId,
        accession: Option<String>,
    },
    BestHighIdentity(Option<(usize, SeqId, Vec<Residue>)>),
}

impl ClusterParentMatch {
    #[inline]
    pub(super) const fn is_exact(&self) -> bool {
        matches!(self, Self::ExactMember { .. })
    }

    /// Returns `Some(seq_id)` when this parent match resolved a concrete member residing inside
    /// `primary_cid` suitable for deterministic MSA row pinning (`INV-W3B-MSA-PINNED-SEQID-5`).
    #[inline]
    pub(super) const fn pinned_seq_id_in_cluster(&self) -> Option<SeqId> {
        match *self {
            Self::ExactMember {
                seq_id,
                in_cluster: true,
                ..
            } => seq_id,
            Self::HighIdentityMember { seq_id, .. } => Some(seq_id),
            Self::ExactMember {
                in_cluster: false, ..
            }
            | Self::CentroidOnly { .. } => None,
        }
    }

    /// Returns `true` iff this match proves a full-length single-cluster parent inside
    /// `primary_cid` whose centroid MSA frame covers `>= 75%` of `mature_len` (`INV-W3B-SINGLE-CLUSTER-MULTIDOMAIN-3`).
    ///
    /// Strictly rejects cross-cluster chimeras, synthetic tandem repeats, asymmetric short-centroid
    /// clusters, and cross-cluster fragment-guarded exact anchors (`in_cluster == false`).
    #[inline]
    pub(super) const fn is_full_length_single_cluster_anchor(
        &self,
        centroid_len: usize,
        mature_len: usize,
    ) -> bool {
        if mature_len == 0 || centroid_len.saturating_mul(4) < mature_len.saturating_mul(3) {
            return false;
        }
        match *self {
            Self::ExactMember {
                in_cluster: true, ..
            } => true,
            Self::HighIdentityMember {
                uncovered_mature_residues,
                ..
            } => uncovered_mature_residues < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN,
            Self::ExactMember {
                in_cluster: false, ..
            }
            | Self::CentroidOnly { .. } => false,
        }
    }
}

/// Deterministic, bounded `O(cap)` strided-thinning candidate pool for Band-1 exact-length scans
/// (`INV-W3B-STARVATION-FREE-BAND1-4`). Holds `<= 2 * cap` `SeqId`s (`<= 512 B` at `cap = 64`),
/// compacting in-place by retaining every second element and doubling its stride whenever full,
/// eliminating raw disk-order bias across giant clusters without RNG or unbounded heap growth.
struct BoundedStridedSeqPool {
    cap: usize,
    step: usize,
    seen: usize,
    items: Vec<SeqId>,
}

impl BoundedStridedSeqPool {
    #[inline]
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            step: 1,
            seen: 0,
            items: Vec::with_capacity(cap.min(64)),
        }
    }

    #[inline]
    fn push(&mut self, sid: SeqId) {
        let idx = self.seen;
        self.seen = self.seen.saturating_add(1);
        if !idx.is_multiple_of(self.step) {
            return;
        }
        self.items.push(sid);
        if self.items.len() >= self.cap.saturating_mul(2) {
            let mut write = 0usize;
            let len = self.items.len();
            let mut read = 0usize;
            while read < len {
                self.items[write] = self.items[read];
                write += 1;
                read += 2;
            }
            self.items.truncate(write);
            self.step = self.step.saturating_mul(2).max(1);
        }
    }

    fn into_strided(mut self, max_items: usize) -> Vec<SeqId> {
        let limit = max_items.min(self.cap);
        if self.items.len() <= limit {
            return self.items;
        }
        let n = self.items.len();
        let mut out = Vec::with_capacity(limit);
        for s in 0..limit {
            out.push(self.items[(s * n) / limit]);
        }
        self.items.clear();
        out
    }
}

/// Cohesive input specification for [`AuditSvc::resolve_cluster_parent_match`]
/// (`INV-W4A-2`, `INV-W3B-STARVATION-FREE-BAND1-4`).
#[derive(Copy, Clone)]
pub(super) struct ClusterParentMatchSpec<'a> {
    pub(super) cid: ClusterId,
    pub(super) centroid: &'a [Residue],
    pub(super) mature_residues: &'a [Residue],
    pub(super) full_residues: &'a [Residue],
    pub(super) exact_member_anchor: Option<crate::ExactMemberAnchor>,
    pub(super) hinted_member_sid: Option<SeqId>,
    pub(super) filtered_seqs: Option<&'a roaring::RoaringBitmap>,
    pub(super) starts_at_expressed_pos0: bool,
    pub(super) is_user_explicit_pin: bool,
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

#[inline]
fn target_core_bounds_0based(target_core: Option<TargetCoreView<'_>>) -> Option<(usize, usize)> {
    let view = target_core?;
    let (s0, e0) = view.bounds_0based();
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
pub(super) fn drop_leading_residue_from_map(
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

/// Resolves the [`PottsSolvePolicy`] for a chain or domain (`INV-PLMDCA-LAZY-GATE-1`).
///
/// Only primary domains requesting direct-contact co-evolution (`include_epistasis`) or windowed
/// DMS (`dms_span`) solve fast closed-form `ContactMfDcaOnly`; all fitness-only, rescue, batch,
/// and non-primary domain paths use `Skip`.
#[inline]
pub(crate) const fn initial_potts_solve_policy(
    query: &ConstructAuditQuery<'_>,
    is_primary_domain: bool,
) -> PottsSolvePolicy {
    if is_primary_domain && (query.include_epistasis || query.dms_span.is_some()) {
        PottsSolvePolicy::ContactMfDcaOnly
    } else {
        PottsSolvePolicy::Skip
    }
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
    pub(crate) stage1_topology_spans: Option<&'a [TopologySpanDto]>,
}

/// Resolves the [`EpistasisPoolPass2Policy`] for a multi-domain cover segment, reusing Stage 1
/// `topology_spans` when provided (and lazily computing them at most once per chain in standalone
/// test callers; `INV-POOL-PASS2-POLICY-1`, `INV-POOL-PASS2-LAZY-TOPO-2`).
pub(crate) fn resolve_segment_pool_pass2_policy(
    ctx: &SegmentPass2PolicyCtx<'_>,
    residue_map: &DomainResidueMap,
    is_primary: bool,
    lazy_topo_spans: &mut Option<Vec<TopologySpanDto>>,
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
    let topo_spans: &[TopologySpanDto] = if let Some(precomputed) = ctx.stage1_topology_spans {
        precomputed
    } else {
        lazy_topo_spans.get_or_insert_with(|| {
            pvault_core::biophysics::compute_soluble_core_crop(
                pvault_core::types::PolypeptideSlice::full_length(ctx.chain_residues),
            )
            .topology_spans
        })
    };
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
        let potts_policy = initial_potts_solve_policy(ctx.query, seg.is_primary);
        let use_primary_3d = seg.is_primary && has_primary_3d;
        if let Some(existing) = plans
            .iter_mut()
            .find(|p| p.cluster_id == seg.hit.cluster_id)
        {
            existing.pass2_policy = existing.pass2_policy.join(pass2_policy);
            existing.potts_policy = existing.potts_policy.join(potts_policy);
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
pub(super) struct AlignedExplicitParentSlice {
    pub(super) q_lo: usize,
    pub(super) q_hi: usize,
    pub(super) p_lo: usize,
    pub(super) p_hi: usize,
    pub(super) padded_p_lo: usize,
    pub(super) padded_p_hi: usize,
    pub(super) initiator_m1_exemption: InitiatorMet1Exemption,
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Protein chain lengths <= 16,384 fit losslessly in f32 mantissa"
)]
pub(super) fn align_query_slice_to_explicit_parent(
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

/// Single-pass partition of query-vs-parent mutations (substitutions and internal indels)
/// relative to an actual aligned `scored_span` (`INV-1`).
#[derive(Clone, Debug, Default)]
pub(super) struct ParentDomainMutationPartition {
    pub(super) unscored_positions: Vec<ConstructPos1>,
    pub(super) in_domain_mutations: u16,
    pub(super) total_unscored_mutations: u16,
}

/// Closed outcome of unifying parent-domain mutation coverage across Mode-1 (`domain_cover.rs`)
/// and Mode-2 (`mpnn.rs`) (`INV-1`).
#[derive(Clone, Debug)]
pub(super) enum ParentDomainMutationScope {
    Scored {
        effective_scope: FitnessScope,
        unscored_positions: Vec<ConstructPos1>,
        min_total_mutated_positions: u16,
    },
    AllMutationsOutsideScoredDomain {
        unscored_positions: Vec<ConstructPos1>,
    },
}

/// Cohesive inputs for [`finalize_parent_domain_mutation_scope`].
pub(super) struct ParentDomainScopeInput<'a> {
    pub(super) mature_residues: &'a [Residue],
    pub(super) mature_start_offset0: usize,
    pub(super) parent_residues: &'a [Residue],
    pub(super) fitness_scope: FitnessScope,
    pub(super) actual_scored_span: Option<ConstructSpan1>,
    pub(super) scored_cols: usize,
    pub(super) m1_exempt: InitiatorMet1Exemption,
    pub(super) summary_mutated_positions: u16,
    pub(super) summary_delta_e_total: f32,
}

fn push_unscored_pos(out: &mut Vec<ConstructPos1>, pos1: ConstructPos1) {
    if out.len() < MAX_UNSCORED_OUT_OF_DOMAIN_POSITIONS {
        out.push(pos1);
    }
}

pub(super) fn partition_parent_mutations_by_scored_span(
    mature_res: &[Residue],
    mat_s0: usize,
    parent_residues: &[Residue],
    scored_span: ConstructSpan1,
    m1_exempt: InitiatorMet1Exemption,
) -> ParentDomainMutationPartition {
    if mature_res.is_empty() || parent_residues.is_empty() || mature_res == parent_residues {
        return ParentDomainMutationPartition::default();
    }
    let sc_start = scored_span.start_1based();
    let sc_end = scored_span.end_1based();
    let proj = FrameProjection::<Construct, pvault_core::types::CentroidCol>::build(
        mature_res,
        parent_residues,
    );
    let mut unscored_positions = Vec::new();
    let mut in_domain_mutations = 0u16;
    let mut total_unscored_mutations = 0u16;

    if mature_res.len() == parent_residues.len() && proj.is_one_to_one() {
        for (m_idx, (&q_aa, &p_aa)) in mature_res.iter().zip(parent_residues.iter()).enumerate() {
            if q_aa == p_aa || !q_aa.is_canonical() || !p_aa.is_canonical() {
                continue;
            }
            let Some(pos1) =
                ConstructPos1::try_from_usize(mat_s0.saturating_add(m_idx).saturating_add(1))
            else {
                continue;
            };
            if m1_exempt.is_exempt() && pos1.get() == 1 {
                continue;
            }
            if pos1.get() >= sc_start && pos1.get() <= sc_end {
                in_domain_mutations = in_domain_mutations.saturating_add(1);
            } else {
                total_unscored_mutations = total_unscored_mutations.saturating_add(1);
                push_unscored_pos(&mut unscored_positions, pos1);
            }
        }
    } else {
        let mut prev_mapped: Option<(u16, usize)> = None;
        for (m_idx, &q_aa) in mature_res.iter().enumerate() {
            let Some(pos1) =
                ConstructPos1::try_from_usize(mat_s0.saturating_add(m_idx).saturating_add(1))
            else {
                continue;
            };
            if m1_exempt.is_exempt() && pos1.get() == 1 {
                continue;
            }
            let pos_raw = pos1.get();
            let Some(p_idx) = proj
                .project_raw_0based(m_idx)
                .map(pvault_core::types::Pos0::as_usize)
            else {
                if pos_raw >= sc_start && pos_raw <= sc_end {
                    in_domain_mutations = in_domain_mutations.saturating_add(1);
                }
                continue;
            };
            if let Some((prev_pos_raw, prev_p)) = prev_mapped
                && p_idx > prev_p + 1
                && prev_pos_raw <= sc_end
                && pos_raw >= sc_start
            {
                let del_len = u16::try_from(p_idx - prev_p - 1).unwrap_or(u16::MAX);
                in_domain_mutations = in_domain_mutations.saturating_add(del_len);
            }
            prev_mapped = Some((pos_raw, p_idx));
            let Some(&p_aa) = parent_residues.get(p_idx) else {
                continue;
            };
            if q_aa == p_aa || !q_aa.is_canonical() || !p_aa.is_canonical() {
                continue;
            }
            if pos_raw >= sc_start && pos_raw <= sc_end {
                in_domain_mutations = in_domain_mutations.saturating_add(1);
            } else {
                total_unscored_mutations = total_unscored_mutations.saturating_add(1);
                push_unscored_pos(&mut unscored_positions, pos1);
            }
        }
    }
    unscored_positions.sort_unstable();
    unscored_positions.dedup();
    ParentDomainMutationPartition {
        unscored_positions,
        in_domain_mutations,
        total_unscored_mutations,
    }
}

/// Canonical unified Mode-1 / Mode-2 parent-anchored mutation finalizer (`INV-1`).
///
/// Evaluates query-vs-parent mutations against the actual aligned `scored_span` across both
/// `WholeCargo` and `DomainScoped` candidate scopes, abstaining cleanly when 100% of parent
/// mutations fall outside `scored_span` and harmonizing `FitnessScope` + `mutated_positions`
/// when both in-domain and out-of-domain mutations coexist (satisfying Rules 23 and 35).
pub(super) fn finalize_parent_domain_mutation_scope(
    inp: &ParentDomainScopeInput<'_>,
) -> ParentDomainMutationScope {
    let span_opt = match inp.fitness_scope {
        FitnessScope::DomainScoped { scored_span, .. } => Some(scored_span),
        FitnessScope::WholeCargo => inp.actual_scored_span,
    };
    let Some(scored_span) = span_opt else {
        return ParentDomainMutationScope::Scored {
            effective_scope: inp.fitness_scope,
            unscored_positions: Vec::new(),
            min_total_mutated_positions: inp.summary_mutated_positions,
        };
    };
    let part = partition_parent_mutations_by_scored_span(
        inp.mature_residues,
        inp.mature_start_offset0,
        inp.parent_residues,
        scored_span,
        inp.m1_exempt,
    );
    if part.unscored_positions.is_empty() {
        return ParentDomainMutationScope::Scored {
            effective_scope: inp.fitness_scope,
            unscored_positions: Vec::new(),
            min_total_mutated_positions: inp.summary_mutated_positions,
        };
    }
    let has_in_domain_signal = part.in_domain_mutations > 0
        || (inp.summary_delta_e_total.is_finite() && inp.summary_delta_e_total.abs() > 1e-5);
    if !has_in_domain_signal {
        return ParentDomainMutationScope::AllMutationsOutsideScoredDomain {
            unscored_positions: part.unscored_positions,
        };
    }
    let effective_scope = match inp.fitness_scope {
        FitnessScope::DomainScoped { .. } => inp.fitness_scope,
        FitnessScope::WholeCargo => {
            let cov = ((aligned_coverage_pct(inp.scored_cols, inp.mature_residues.len())
                .clamp(0.1, 100.0))
                * 10.0)
                .round()
                / 10.0;
            FitnessScope::DomainScoped {
                scored_span,
                cargo_coverage_pct: cov,
            }
        }
    };
    let unscored_floor = u16::try_from(part.unscored_positions.len())
        .unwrap_or(u16::MAX)
        .saturating_add(1);
    let min_total_mutated_positions = inp
        .summary_mutated_positions
        .max(
            part.in_domain_mutations
                .saturating_add(part.total_unscored_mutations),
        )
        .max(unscored_floor);
    ParentDomainMutationScope::Scored {
        effective_scope,
        unscored_positions: part.unscored_positions,
        min_total_mutated_positions,
    }
}

fn apply_parent_domain_scope_to_summary(
    summary: &mut ConstructFitnessSummary,
    inp: &ParentDomainScopeInput<'_>,
    anchor: &ReferenceAnchor,
) -> Result<FitnessScope, FitnessEvalOutcome> {
    match finalize_parent_domain_mutation_scope(inp) {
        ParentDomainMutationScope::AllMutationsOutsideScoredDomain { unscored_positions } => {
            Err(FitnessEvalOutcome::AbstainedParentMutationsOutsideDomain {
                unscored_positions,
                reference: anchor.clone(),
            })
        }
        ParentDomainMutationScope::Scored {
            effective_scope,
            unscored_positions,
            min_total_mutated_positions,
        } => {
            summary.fitness_scope = Some(effective_scope);
            summary.unscored_out_of_domain_positions = unscored_positions;
            summary.mutated_positions = summary.mutated_positions.max(min_total_mutated_positions);
            Ok(effective_scope)
        }
    }
}

/// Computes sorted, deduplicated 1-based eval-frame residue positions where `mature` differs from
/// `parent_residues` strictly outside `scored_span`, capped at `MAX_UNSCORED_OUT_OF_DOMAIN_POSITIONS`
/// (`INV-PR4-FITNESS-SCOPE-1`).
#[cfg(test)]
pub(crate) fn collect_unscored_out_of_domain_positions(
    mature: TargetCoreView<'_>,
    parent_residues: &[Residue],
    scored_span: ConstructSpan1,
) -> Vec<ConstructPos1> {
    partition_parent_mutations_by_scored_span(
        mature.residues(),
        mature.bounds_0based().0,
        parent_residues,
        scored_span,
        InitiatorMet1Exemption::None,
    )
    .unscored_positions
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

/// Exact necessary non-match query-position floor (`ceil(0.75 * 45) = 34`) required for any
/// `>= 45 aa` terminal overhang to fall strictly below the `25%` Rost (1999) sub-twilight identity
/// ceiling (`INV-W3-RW2-BIMODAL-TRIM-3`). Guarantees a lossless scale-invariant fast-skip up to
/// `MAX_SEQ_LEN = 16,384`.
const BIMODAL_OVEREXT_MIN_NON_MATCH_AA: usize = 34;

/// Builds a flat query-indexed exact-match indicator (`true` = `DeltaOp::Match`, `false` =
/// `DeltaOp::Substitute` or `DeltaOp::Delete`; `DeltaOp::Insert` consumes 0 query residues)
/// covering `[0..seq_len)` for bimodal sub-twilight over-extension trimming.
fn build_query_match_flags(ops: &[DeltaOp], start_pos: u16, seq_len: usize) -> Vec<bool> {
    let mut flags = vec![false; seq_len];
    let mut q_cursor = usize::from(start_pos);
    for op in ops {
        match op {
            DeltaOp::Match { len } => {
                let n = usize::from(len.get());
                let s0 = q_cursor.min(seq_len);
                let e0 = q_cursor.saturating_add(n).min(seq_len);
                flags[s0..e0].fill(true);
                q_cursor = q_cursor.saturating_add(n);
            }
            DeltaOp::Substitute { ranks } => {
                q_cursor = q_cursor.saturating_add(ranks.len());
            }
            DeltaOp::Delete { len } => {
                q_cursor = q_cursor.saturating_add(usize::from(len.get()));
            }
            DeltaOp::Insert { .. } => {}
        }
    }
    flags
}

/// Mirror-symmetric per-segment Karlin-Altschul / Rost (1999) bimodal sub-twilight over-extension
/// trimmer (`INV-W3-RW2-BIMODAL-TRIM-3`): scores query-advancing positions (`+3` exact match,
/// `-1` mismatch or intra-segment `< 45 aa` query insertion, `0` centroid insertion) and trims a
/// terminal prefix or suffix of length `>= 45 aa` with `< 25%` exact identity strictly when the
/// retained core has length `>= 45 aa` and `>= 50%` exact identity.
///
/// Exact N/C mirror symmetry under `rev(ops)` is guaranteed by taking the convex hull of all
/// shortest-width subarrays attaining the global maximum excess-identity gain `M`.
fn trim_bimodal_sub_twilight_segment(
    seg_s0: usize,
    seg_e0: usize,
    match_flags: &[bool],
) -> (usize, usize) {
    let seg_len = seg_e0.saturating_sub(seg_s0);
    if seg_len < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN * 2 {
        return (seg_s0, seg_e0);
    }
    let slice = &match_flags[seg_s0..seg_e0];
    let mut prefix_score: Vec<i32> = Vec::with_capacity(seg_len + 1);
    let mut prefix_matches: Vec<usize> = Vec::with_capacity(seg_len + 1);
    prefix_score.push(0);
    prefix_matches.push(0);
    let mut running_score = 0i32;
    let mut running_matches = 0usize;
    for &is_match in slice {
        if is_match {
            running_score = running_score.saturating_add(3);
            running_matches += 1;
        } else {
            running_score = running_score.saturating_sub(1);
        }
        prefix_score.push(running_score);
        prefix_matches.push(running_matches);
    }

    // Pass 1: exact global maximum excess-identity gain M = max_{0 <= s <= e <= L} (P[e] - P[s]).
    let mut min_p = 0i32;
    let mut max_gain = 0i32;
    for &p in &prefix_score {
        if p < min_p {
            min_p = p;
        }
        let gain = p.saturating_sub(min_p);
        if gain > max_gain {
            max_gain = gain;
        }
    }
    if max_gain <= 0 {
        return (seg_s0, seg_e0);
    }

    // Pass 2: convex hull of all shortest-width (s, e) attaining P[e] - P[s] == max_gain.
    // Updating `min_p_idx` on `p <= min_p` picks the rightmost minimum `s` for every `e`, and
    // selecting minimal width `e - s` picks the leftmost maximum `e`, guaranteeing strict
    // invariance under sequence reversal `rev(ops)`.
    let mut cur_min_p = 0i32;
    let mut cur_min_idx = 0usize;
    let mut best_width = usize::MAX;
    let mut hull_s = 0usize;
    let mut hull_e = seg_len;
    for (e, &p) in prefix_score.iter().enumerate() {
        if p <= cur_min_p {
            cur_min_p = p;
            cur_min_idx = e;
        }
        if p.saturating_sub(cur_min_p) == max_gain {
            let width = e.saturating_sub(cur_min_idx);
            if width < best_width {
                best_width = width;
                hull_s = cur_min_idx;
                hull_e = e;
            } else if width == best_width {
                hull_s = hull_s.min(cur_min_idx);
                hull_e = hull_e.max(e);
            }
        }
    }
    if best_width == usize::MAX || hull_e <= hull_s {
        return (seg_s0, seg_e0);
    }

    let core_len = hull_e - hull_s;
    let core_exact = prefix_matches[hull_e] - prefix_matches[hull_s];
    if core_len < SW_CORE_BLOCK_MIN_LEN
        || core_exact.saturating_mul(100) < core_len.saturating_mul(SW_CORE_BLOCK_MIN_ID_PCT)
    {
        return (seg_s0, seg_e0);
    }

    let left_len = hull_s;
    let left_exact = prefix_matches[hull_s];
    let trim_left = left_len >= MIN_UNCOVERED_DOMAIN_SEGMENT_LEN
        && left_exact.saturating_mul(100)
            < left_len.saturating_mul(SW_OVEREXTENSION_SUB_TWILIGHT_ID_PCT);

    let right_len = seg_len - hull_e;
    let right_exact = prefix_matches[seg_len] - prefix_matches[hull_e];
    let trim_right = right_len >= MIN_UNCOVERED_DOMAIN_SEGMENT_LEN
        && right_exact.saturating_mul(100)
            < right_len.saturating_mul(SW_OVEREXTENSION_SUB_TWILIGHT_ID_PCT);

    let new_s0 = if trim_left { seg_s0 + hull_s } else { seg_s0 };
    let new_e0 = if trim_right { seg_s0 + hull_e } else { seg_e0 };
    (new_s0, new_e0)
}

/// Extracts the effective [`DomainTopologySpan`] for `hit` inside a construct of length `seq_len`
/// (`RW-2`, `RW-4`, `INV-W3-RW2-BIMODAL-TRIM-3`), separating `>= 45 aa` internal query insertions
/// (e.g., `ADRB2-T4L` ICL3 insertion chimeras), collapsing spurious Smith-Waterman micro-islands,
/// and trimming contiguous bimodal sub-twilight-zone (`< 25%` ID, `>= 45 aa`) over-extensions off
/// `>= 50%`-ID cores (e.g., `UniRef30` `GFP+HaloTag` / `CKAP5+GFP` centroids on `eGFP-(GGGGS)2-CAH2`
/// and `CAH2-(GGGGS)2-eGFP`).
///
/// Uses a lossless zero-allocation fast-skip whenever `total_query_insertions < 45` AND
/// (`query_span.len() < 90` OR `total_non_match_query_positions < 34`).
#[must_use]
pub(crate) fn extract_effective_domain_topology(
    hit: &TransitiveClusterHit,
    seq_len: usize,
) -> DomainTopologySpan {
    let fallback = clamp_span_to_seq_len(hit.query_span, seq_len);
    if seq_len == 0 || hit.query_to_centroid.ops.is_empty() {
        return DomainTopologySpan::Contiguous(fallback);
    }
    let mut total_query_insertions = 0usize;
    let mut total_non_match_query_positions = 0usize;
    for op in &hit.query_to_centroid.ops {
        match op {
            DeltaOp::Delete { len } => {
                let n = usize::from(len.get());
                total_query_insertions = total_query_insertions.saturating_add(n);
                total_non_match_query_positions = total_non_match_query_positions.saturating_add(n);
            }
            DeltaOp::Substitute { ranks } => {
                total_non_match_query_positions =
                    total_non_match_query_positions.saturating_add(ranks.len());
            }
            DeltaOp::Match { .. } | DeltaOp::Insert { .. } => {}
        }
    }
    if total_query_insertions < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN
        && (fallback.len() < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN * 2
            || total_non_match_query_positions < BIMODAL_OVEREXT_MIN_NON_MATCH_AA)
    {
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
    if total_non_match_query_positions >= BIMODAL_OVEREXT_MIN_NON_MATCH_AA
        && merged
            .iter()
            .any(|&(s0, e0)| e0.saturating_sub(s0) >= MIN_UNCOVERED_DOMAIN_SEGMENT_LEN * 2)
    {
        let match_flags = build_query_match_flags(
            &hit.query_to_centroid.ops,
            hit.query_to_centroid.start_pos,
            seq_len,
        );
        for seg in &mut merged {
            *seg = trim_bimodal_sub_twilight_segment(seg.0, seg.1, &match_flags);
        }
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
/// globular flanks as the exact set-difference `mature_bounds \ ⋃ covered_intervals` (`RW-2`,
/// `P0-4`), reusing Stage 1 `topology_spans` when provided to avoid redundant 1D crop scans.
pub(crate) fn compute_aligned_span_and_unaudited_segments_with_topology(
    residues: &[Residue],
    mature_bounds: Option<(usize, usize)>,
    covered_intervals: &[(usize, usize)],
    stage1_topology_spans: Option<&[TopologySpanDto]>,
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
    let owned_topo;
    let topo: &[TopologySpanDto] = if let Some(pre) = stage1_topology_spans {
        pre
    } else {
        owned_topo = pvault_core::biophysics::compute_soluble_core_crop(
            pvault_core::types::PolypeptideSlice::full_length(residues),
        )
        .topology_spans;
        &owned_topo
    };
    let mut unaudited: Vec<pvault_core::types::ConstructSpan1> = raw_gaps
        .into_iter()
        .filter(|&(gs0, ge0)| !is_flank_idr_or_sp_tm_overhang(residues, gs0, ge0, topo))
        .filter_map(|(gs0, ge0)| {
            pvault_core::types::ConstructSpan1::from_raw_1based(
                u16::try_from(gs0.saturating_add(1)).unwrap_or(u16::MAX),
                u16::try_from(ge0).unwrap_or(u16::MAX),
            )
        })
        .collect();
    // Merge any overlapping or adjacent spans and deduplicate so tandem repeats never emit
    // duplicate `UNAUDITED_UNALIGNED_SEGMENT` entries.
    if unaudited.len() > 1 {
        unaudited.sort_unstable_by_key(|s| (s.start_1based(), s.end_1based()));
        let mut merged: Vec<pvault_core::types::ConstructSpan1> =
            Vec::with_capacity(unaudited.len());
        for span in unaudited {
            if let Some(last) = merged.last_mut()
                && span.start_1based() <= last.end_1based().saturating_add(1)
            {
                let new_end = last.end_1based().max(span.end_1based());
                if let Some(u) = pvault_core::types::ConstructSpan1::from_raw_1based(
                    last.start_1based(),
                    new_end,
                ) {
                    *last = u;
                }
            } else {
                merged.push(span);
            }
        }
        unaudited = merged;
    }
    (aligned_span, unaudited)
}

#[cfg(test)]
pub(crate) fn compute_aligned_span_and_unaudited_segments(
    residues: &[Residue],
    mature_bounds: Option<(usize, usize)>,
    covered_intervals: &[(usize, usize)],
) -> (
    Option<pvault_core::types::ConstructSpan1>,
    Vec<pvault_core::types::ConstructSpan1>,
) {
    compute_aligned_span_and_unaudited_segments_with_topology(
        residues,
        mature_bounds,
        covered_intervals,
        None,
    )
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
            || win_fit
                .effect_class
                .is_some_and(MutationalEffectClass::is_deleterious))
            && let Some(ec) = win_fit.effect_class
        {
            self.worst_mutated_tier = Some(self.worst_mutated_tier.map_or(ec, |prev| prev.min(ec)));
        }
        let is_mpnn_only =
            self.summary.fitness_source == Some(pvault_core::epistasis::FitnessSource::Mpnn3dOnly);
        let global_tier = MutationalEffectClass::from_delta_e_and_mpnn(
            self.summary.delta_e_total,
            self.summary.mpnn_3d_delta_e,
            is_mpnn_only,
        );
        self.summary.effect_class = Some(
            self.worst_mutated_tier
                .map_or(global_tier, |worst| global_tier.min(worst)),
        );
    }
}

struct PrimaryDomainEvoBundle {
    clade_profile: CladeConservationProfile,
    aligned_query_cols: Option<Vec<Option<CentroidCol0>>>,
    gating_mode: EpistasisGatingMode,
    epistasis_report: ColumnEpistasisReport,
    hoisted: HoistedClusterEpistasisTable,
}

pub(super) fn expand_window_cols_to_construct(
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

pub(super) fn compute_window_aligned_identity_counts(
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
    pub(crate) mature_view: Option<TargetCoreView<'a>>,
    pub(crate) parent_exact: usize,
    pub(crate) parent_denom: usize,
    pub(crate) parent_scored_cols: usize,
    pub(crate) parent_scored_span: Option<ConstructSpan1>,
    pub(crate) parent_m1_exempt: bool,
}

#[derive(Copy, Clone, Default)]
pub(super) struct ParentWindowGuardFlags {
    pub(super) violation_cap: FitnessViolationSeverityCap,
    pub(super) has_ultraconserved_deletion: bool,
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
    if let Some(mature) = inp.mature_view {
        let m1_exempt = if inp.parent_m1_exempt {
            InitiatorMet1Exemption::ExemptLeadingMet1
        } else {
            InitiatorMet1Exemption::None
        };
        let scope_inp = ParentDomainScopeInput {
            mature_residues: mature.residues(),
            mature_start_offset0: mature.bounds_0based().0,
            parent_residues: &parent.residues,
            fitness_scope,
            actual_scored_span: inp.parent_scored_span,
            scored_cols: inp.parent_scored_cols,
            m1_exempt,
            summary_mutated_positions: summary.mutated_positions,
            summary_delta_e_total: summary.delta_e_total,
        };
        if let Err(abstained) =
            apply_parent_domain_scope_to_summary(&mut summary, &scope_inp, &anchor)
        {
            return abstained;
        }
    } else {
        summary.fitness_scope = Some(fitness_scope);
        summary.unscored_out_of_domain_positions.clear();
    }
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
        && !summary
            .effect_class
            .is_some_and(MutationalEffectClass::is_deleterious)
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

#[inline]
fn is_explicitly_anchored_input(input: &SingleChainAuditInput<'_>) -> bool {
    input.cluster_pin.is_pinned()
        || input.exact_member_anchor.is_some()
        || input.seeded_unique_member_sid.is_some()
}

fn finalize_multidomain_stage2(
    input: &SingleChainAuditInput<'_>,
    stage1_meta: Stage1ClusterMetadata,
    any_evaluated: bool,
    clade_outcome: CladeEvalOutcome,
    fitness_outcome: FitnessEvalOutcome,
    primary_bundle: Option<PrimaryDomainEvoBundle>,
    domain_evo_cache: Vec<CachedDomainEvoEntry>,
) -> ChainHomologyStage2 {
    let (clade_profile, aligned_query_cols, hoisted_tuple) = match (any_evaluated, primary_bundle) {
        (true, Some(primary)) => (
            Some(primary.clade_profile),
            primary.aligned_query_cols,
            Some((
                primary.gating_mode,
                primary.epistasis_report,
                primary.hoisted,
            )),
        ),
        _ => (None, None, None),
    };
    let anchor = ResolvedClusterAnchor::resolve(ResolvedClusterAnchorSpec {
        annotations: stage1_meta.annotations,
        raw_cofactor_hints: stage1_meta.raw_cofactor_hints,
        clade_outcome,
        clade_profile,
        aligned_query_cols,
        hoisted_tuple,
        is_explicitly_anchored: is_explicitly_anchored_input(input),
    });
    let domain_evo_cache = if any_evaluated && anchor.is_matched_cluster() {
        domain_evo_cache
    } else {
        Vec::new()
    };
    ChainHomologyStage2 {
        anchor,
        fitness_outcome,
        domain_evo_cache,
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
pub(super) struct MultiDomainEvalState {
    pub(super) merged_violations: Vec<ConstructColumnViolationDto>,
    pub(super) acc_fitness: MultiDomainFitnessAccumulator,
    pub(super) total_exact: usize,
    pub(super) total_denom: usize,
    pub(super) total_aligned_cols: usize,
    pub(super) mature_fitness_aligned_cols: usize,
    pub(super) fitness_scored_span: Option<ConstructSpan1>,
    pub(super) parent_exact: usize,
    pub(super) parent_denom: usize,
    pub(super) parent_scored_cols: usize,
    pub(super) parent_scored_span: Option<ConstructSpan1>,
    pub(super) parent_m1_exempt: bool,
    pub(super) parent_guard_flags: ParentWindowGuardFlags,
    pub(super) fitness_contributing_windows: Vec<(DomainResidueMap, Vec<Option<CentroidCol0>>)>,
    pub(super) scope_guards: DomainScopedFitnessGuards,
    pub(super) any_evaluated: bool,
    pub(super) any_unanchored_impossible_site: bool,
    pub(super) max_domain_neff: f32,
    pub(super) max_domain_cluster_seqs: usize,
    pub(super) max_domain_matched_seqs: usize,
    primary_bundle: Option<PrimaryDomainEvoBundle>,
    domain_evo_cache: Vec<CachedDomainEvoEntry>,
}

pub(super) struct MultidomainWindowEvalInput<'a> {
    pub(super) chain: &'a ParsedFastaChain,
    pub(super) mature_bounds: Option<(usize, usize)>,
    pub(super) cluster_id: ClusterId,
    pub(super) residue_map: &'a DomainResidueMap,
    pub(super) is_primary: bool,
    pub(super) domain_attribution: Option<DomainAttributionDto>,
    pub(super) clade_profile: &'a CladeConservationProfile,
    pub(super) hoisted: &'a HoistedClusterEpistasisTable,
    pub(super) filtered_seqs: Option<&'a roaring::RoaringBitmap>,
    pub(super) p3d_opt: Option<&'a PrecomputedCluster3d>,
    pub(super) vetted_contacts: super::holo_propagate::VettedCofactorContacts<'a>,
    pub(super) vetted_primary_atom_contacts: super::holo_propagate::VettedPrimaryAtomContacts<'a>,
    pub(super) has_explicit_reference_parent: bool,
    pub(super) explicit_parent: Option<&'a ResolvedParentChain>,
    pub(super) include_epistasis: bool,
    pub(super) mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
}

struct SingleChainFitnessInput<'a> {
    mature_view: Option<TargetCoreView<'a>>,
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
    let is_mpnn_only =
        fit.fitness_source == Some(pvault_core::epistasis::FitnessSource::Mpnn3dOnly);
    let deleterious =
        MutationalEffectClass::deleterious_for_mpnn(fit.mpnn_3d_delta_e, is_mpnn_only);
    if guard.violation_cap == FitnessViolationSeverityCap::UltraconservedError
        || guard.has_unanchored_ultraconserved_deletion
        || guard.has_unanchored_impossible_site
    {
        fit.effect_class = Some(deleterious);
    } else if !guard.anchoring.is_explicit() {
        fit.effect_class = if fit.delta_e_total < -1.0 && has_radical_buried_core {
            Some(deleterious)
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
            ..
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
    mature: TargetCoreView<'_>,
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

fn maybe_prepare_single_indel_3d_bundle(
    inp: &SingleChainFitnessInput<'_>,
    query_sub: &[Residue],
    parent_opt: Option<&[Residue]>,
    parent_for_bundle: &[Residue],
    mpnn_cache: &mut super::mpnn::ChainMpnnCache,
) -> Option<super::mpnn::PreparedIndel3dBundle> {
    if !needs_3d_indel_context(query_sub, parent_opt, &inp.hoisted.centroid_residues) {
        return None;
    }
    inp.p3d_opt.and_then(|p3d| {
        super::mpnn::prepare_indel_3d_bundle(
            inp.hoisted,
            parent_for_bundle,
            p3d,
            inp.mpnn_models,
            inp.include_epistasis,
            mpnn_cache,
        )
    })
}

fn evaluate_and_finalize_non_exact_single_fitness(
    inp: &SingleChainFitnessInput<'_>,
    mature: TargetCoreView<'_>,
    pref: ResolvedParentFitnessRef<'_>,
    fitness_scope: FitnessScope,
    mpnn_cache: &mut super::mpnn::ChainMpnnCache,
) -> FitnessEvalOutcome {
    let explicit_cluster = inp.unanchored_guard.anchoring.is_explicit();
    let m1_exempt = detect_synthetic_initiator_m1_vs_ref(
        mature.residues(),
        pref.parent_residues,
        mature.starts_at_origin(),
    );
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
    let indel_3d_bundle = maybe_prepare_single_indel_3d_bundle(
        inp,
        eval_mature,
        pref.use_parent_member.then_some(pref.parent_residues),
        pref.parent_residues,
        mpnn_cache,
    );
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
    let scope_inp = ParentDomainScopeInput {
        mature_residues: mature.residues(),
        mature_start_offset0: mature.bounds_0based().0,
        parent_residues: pref.parent_residues,
        fitness_scope,
        actual_scored_span: inp.scored_span,
        scored_cols: inp.mature_aligned_cols,
        m1_exempt,
        summary_mutated_positions: fit.mutated_positions,
        summary_delta_e_total: fit.delta_e_total,
    };
    if let Err(abstained) = apply_parent_domain_scope_to_summary(&mut fit, &scope_inp, &pref.anchor)
    {
        return abstained;
    }
    let effective_guard = FitnessUnanchoredGuard {
        has_unanchored_ultraconserved_deletion: has_core_del,
        violation_cap,
        ..inp.unanchored_guard
    };
    apply_fitness_effect_class_lockstep(&mut fit, effective_guard, has_radical_core);
    if !explicit_cluster
        && !fit
            .effect_class
            .is_some_and(MutationalEffectClass::is_deleterious)
    {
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
    mature: TargetCoreView<'_>,
    parent: &ResolvedParentChain,
    mpnn_cache: &mut super::mpnn::ChainMpnnCache,
) -> FitnessEvalOutcome {
    let anchor = ReferenceAnchor::ExplicitParent {
        label: parent.label.clone(),
    };
    let mat_s0 = mature.bounds_0based().0;
    let Some(aln) = align_query_slice_to_explicit_parent(
        mature.residues(),
        &parent.residues,
        None,
        mature.starts_at_origin(),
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
    let indel_3d_bundle = maybe_prepare_single_indel_3d_bundle(
        inp,
        mature_sub,
        Some(parent_sub),
        parent_sub,
        mpnn_cache,
    );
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
    let scope_inp = ParentDomainScopeInput {
        mature_residues: mature.residues(),
        mature_start_offset0: mat_s0,
        parent_residues: &parent.residues,
        fitness_scope,
        actual_scored_span: parent_scored_span,
        scored_cols: parent_scored_cols,
        m1_exempt: aln.initiator_m1_exemption,
        summary_mutated_positions: fit.mutated_positions,
        summary_delta_e_total: fit.delta_e_total,
    };
    let effective_scope = match apply_parent_domain_scope_to_summary(&mut fit, &scope_inp, &anchor)
    {
        Ok(scope) => scope,
        Err(abstained) => return abstained,
    };
    let scoped_guard = build_scoped_explicit_parent_guard(inp.violations, effective_scope);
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
    if let ClusterParentMatch::ExactMember { accession, .. } = inp.parent_match {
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
    if let CladeEvalOutcome::Audited {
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

fn target_core_view_from_stage1<'a>(
    chain: &'a ParsedFastaChain,
    stage1: &ChainBiologyStage1<'_>,
) -> Option<TargetCoreView<'a>> {
    let expressed = ExpressedPolypeptide::from_parsed_chain(chain);
    TargetCoreView::from_cleavage_profile(expressed, &stage1.cargo_cleavage_profile)
        .or_else(|| TargetCoreView::full_expressed(expressed))
}

struct Stage2WindowCtx<'a> {
    input: &'a SingleChainAuditInput<'a>,
    stage1: &'a ChainBiologyStage1<'a>,
    target_core: Option<TargetCoreView<'a>>,
    mature_bounds: Option<(usize, usize)>,
    has_explicit_reference_parent: bool,
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn finalize_multidomain_windows_phase_b(
        self,
        ctx: &Stage2WindowCtx<'_>,
        table_cache: &[CachedDomainTableEntry],
        pending_windows: Vec<PendingMultidomainWindow>,
        state: &mut MultiDomainEvalState,
        mpnn_cache: &mut super::mpnn::ChainMpnnCache,
    ) {
        let input = ctx.input;
        let chain = input.chain;
        let query = input.query;
        let mpnn_models = self.mpnn_models();
        let segments = ctx.stage1.domain_arch.segments();
        let anchoring = FitnessAnchoringMode::from_explicit(ctx.has_explicit_reference_parent);
        let will_score_fitness = input.explicit_parent.is_some()
            || ctx.has_explicit_reference_parent
            || state.any_unanchored_impossible_site
            || FitnessViolationSeverityCap::from_violations(&state.merged_violations)
                == FitnessViolationSeverityCap::UltraconservedError
            || has_high_confidence_core_deletion(&state.merged_violations, anchoring);

        for pending in pending_windows {
            let seg = &segments[pending.seg_idx];
            let entry = &table_cache[pending.cache_idx];
            let p3d_opt = seg
                .is_primary
                .then_some(input.spine.pre_resolved_3d.as_deref())
                .flatten();
            if let Some(ref cols) = pending.win_cols_opt {
                debug_assert_eq!(cols.len(), pending.residue_map.domain_len());
            }
            let win_input = MultidomainWindowEvalInput {
                chain,
                mature_bounds: ctx.mature_bounds,
                cluster_id: seg.hit.cluster_id,
                residue_map: &pending.residue_map,
                is_primary: seg.is_primary,
                domain_attribution: ctx.stage1.domain_arch.attribution_for_segment(seg),
                clade_profile: &entry.clade_profile,
                hoisted: &entry.hoisted,
                filtered_seqs: query.candidate_seqs,
                p3d_opt,
                vetted_contacts: input.spine.vetted_cofactor_contacts.as_ref(),
                vetted_primary_atom_contacts: input.spine.vetted_primary_atom_contacts.as_ref(),
                has_explicit_reference_parent: ctx.has_explicit_reference_parent,
                explicit_parent: input.explicit_parent,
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
            // INV-SEAM-TARGET-CORE-5: preserve exact `e.residue_map == seg.residue_map` structural
            // cache-key equality and local-frame bijection in Stage 3 by projecting
            // `pending.win_cols_opt` from clamped `pending.residue_map` into `seg.residue_map` via
            // `construct0` (`None` outside `target_core_span`).
            let projected_cache_cols = pending.win_cols_opt.as_deref().map(|cols| {
                pending
                    .residue_map
                    .project_cols_into(cols, &seg.residue_map)
            });
            state.domain_evo_cache.push(CachedDomainEvoEntry {
                residue_map: seg.residue_map.clone(),
                cluster_id: seg.hit.cluster_id,
                clade_profile: entry.clade_profile.clone(),
                hoisted: entry.hoisted.clone(),
                aligned_win_cols: projected_cache_cols,
            });
            if seg.is_primary {
                state.primary_bundle = Some(PrimaryDomainEvoBundle::from_window(
                    &entry.clade_profile,
                    &entry.hoisted,
                    pending.win_cols_opt,
                    &pending.residue_map,
                    chain.residues.len(),
                ));
            }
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
    pub(crate) pinned_seq_id: Option<SeqId>,
}

/// Cohesive request bundle for [`AuditSvc::ensure_domain_table_cached`].
pub(crate) struct DomainTableCacheRequest<'a> {
    pub(crate) cluster_id: ClusterId,
    pub(crate) query: &'a ConstructAuditQuery<'a>,
    pub(crate) pre_resolved_3d: Option<&'a PrecomputedCluster3d>,
    pub(crate) use_primary_3d: bool,
    pub(crate) potts_policy: PottsSolvePolicy,
    pub(crate) pass2_policy: EpistasisPoolPass2Policy,
    pub(crate) pinned_seq_id: Option<SeqId>,
}

struct PendingMultidomainWindow {
    seg_idx: usize,
    cache_idx: usize,
    residue_map: DomainResidueMap,
    win_cols_opt: Option<Vec<Option<CentroidCol0>>>,
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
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

    fn build_multidomain_fitness_guard(
        ctx: &Stage2WindowCtx<'_>,
        state: &MultiDomainEvalState,
    ) -> FitnessUnanchoredGuard {
        if ctx.input.explicit_parent.is_some() {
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
                ctx.has_explicit_reference_parent,
                state.any_unanchored_impossible_site,
                &state.merged_violations,
            )
        }
    }

    fn maybe_backfill_multidomain_primary_annotations(
        self,
        state: &MultiDomainEvalState,
        arch: &ChainDomainArchitecture<'_>,
        clade_outcome: &CladeEvalOutcome,
        filtered_seqs: Option<&roaring::RoaringBitmap>,
        annotations: &mut crate::linkers_orthologs::ChainVaultAnnotations,
    ) {
        if !state.any_evaluated
            || annotations.cluster_id.is_some()
            || !matches!(
                clade_outcome,
                CladeEvalOutcome::Audited { .. } | CladeEvalOutcome::ShallowClade { .. }
            )
        {
            return;
        }
        let Some(primary_cid) = state
            .domain_evo_cache
            .first()
            .map(|e| e.cluster_id)
            .or_else(|| arch.domain_cover().first().map(|h| h.cluster_id))
        else {
            return;
        };
        annotations.cluster_id = Some(primary_cid.get());
        if annotations.family_name.is_none() {
            annotations.family_name = self
                .reader()
                .family_for_cluster(primary_cid)
                .map(|(_, name)| name.into_owned())
                .filter(|name| !name.is_empty());
        }
        if annotations.matched_accession.is_none() {
            annotations.matched_accession =
                self.lookup_allowed_cluster_centroid_accession(primary_cid, filtered_seqs);
        }
        if annotations.matched_seq_id.is_none() {
            annotations.matched_seq_id = self
                .reader()
                .cluster_meta(primary_cid)
                .map(|meta| meta.first_seq_id)
                .filter(|&sid| filtered_seqs.is_none_or(|bm| bm.contains(sid)));
        }
    }

    fn finalize_multidomain_state_outcome(
        self,
        ctx: &Stage2WindowCtx<'_>,
        mut stage1_meta: Stage1ClusterMetadata,
        mature_len: usize,
        mut state: MultiDomainEvalState,
        mpnn_cache: &mut super::mpnn::ChainMpnnCache,
    ) -> ChainHomologyStage2 {
        let (input, arch, target_core, mature_bounds) = (
            ctx.input,
            &ctx.stage1.domain_arch,
            ctx.target_core,
            ctx.mature_bounds,
        );
        let (chain, query) = (input.chain, input.query);
        let is_empty_where = query
            .candidate_seqs
            .is_some_and(roaring::RoaringBitmap::is_empty);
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
        let (aligned_span_val, unaudited_val) =
            compute_aligned_span_and_unaudited_segments_with_topology(
                &chain.residues,
                mature_bounds,
                &covered_intervals,
                Some(&ctx.stage1.base_crop.topology_spans),
            );
        state.scope_guards.has_well_covered_annotated_domain =
            has_well_covered_annotated_domain_multidomain(
                arch,
                mature_bounds,
                &state.fitness_contributing_windows,
            );
        let primary_centroid_acc = arch.domain_cover().first().and_then(|hit| {
            self.lookup_allowed_cluster_centroid_accession(hit.cluster_id, query.candidate_seqs)
        });
        let fitness_guard = Self::build_multidomain_fitness_guard(ctx, &state);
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
            explicit_parent: input.explicit_parent,
            mature_view: target_core,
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
        let msa_fitness = clade_outcome.reconcile_msa_fitness(raw_fitness_outcome);
        let fitness_outcome = apply_mpnn_3d_fallback(
            msa_fitness,
            is_empty_where,
            true,
            &Mpnn3dFallbackArgs {
                include_epistasis: query.include_epistasis,
                target_core,
                p3d_opt: input.spine.pre_resolved_3d.as_deref(),
                mpnn_models: self.mpnn_models(),
                explicit_parent: input.explicit_parent,
            },
            mpnn_cache,
        );
        self.maybe_backfill_multidomain_primary_annotations(
            &state,
            arch,
            &clade_outcome,
            query.candidate_seqs,
            &mut stage1_meta.annotations,
        );
        finalize_multidomain_stage2(
            input,
            stage1_meta,
            state.any_evaluated,
            clade_outcome,
            fitness_outcome,
            state.primary_bundle,
            state.domain_evo_cache,
        )
    }

    fn resolve_primary_segment_pinned_seq_id(
        self,
        input: &SingleChainAuditInput<'_>,
        cluster_id: ClusterId,
    ) -> Option<SeqId> {
        let view = self.reader().index_view();
        input
            .exact_member_anchor
            .and_then(|a| {
                (view.cluster_id_for_seq(a.seq_id) == Some(cluster_id)).then_some(a.seq_id)
            })
            .or_else(|| {
                input
                    .seeded_unique_member_sid
                    .filter(|&sid| view.cluster_id_for_seq(sid) == Some(cluster_id))
            })
    }

    fn evaluate_multidomain_phase_a_windows(
        self,
        ctx: &Stage2WindowCtx<'_>,
        table_cache: &mut Vec<CachedDomainTableEntry>,
        state: &mut MultiDomainEvalState,
    ) -> Vec<PendingMultidomainWindow> {
        let input = ctx.input;
        let (chain, query) = (input.chain, input.query);
        let pre_resolved_3d = input.spine.pre_resolved_3d.as_deref();
        let mpnn_models = self.mpnn_models();
        let segments = ctx.stage1.domain_arch.segments();
        let mut pending_windows: Vec<PendingMultidomainWindow> = Vec::with_capacity(segments.len());

        // Pre-reduce per-`ClusterId` 3-field policy supremum before Phase A so every `ClusterId`
        // is built once at its final supremum prior to any violation evaluation
        // (`INV-POOL-PASS2-PRE-REDUCE-5`, `INV-POOL-PASS2-LAZY-TOPO-2`).
        let cluster_plans = pre_reduce_multidomain_cluster_plans(
            &SegmentPass2PolicyCtx {
                chain_residues: &chain.residues,
                query,
                explicit_parent: input.explicit_parent,
                mature_bounds: ctx.mature_bounds,
                stage1_topology_spans: Some(&ctx.stage1.base_crop.topology_spans),
            },
            pre_resolved_3d.is_some(),
            segments,
        );

        for (seg_idx, seg) in segments.iter().enumerate() {
            let clamped_map = match ctx.target_core {
                Some(tc) => tc.clamp_domain_map(&seg.residue_map, chain.residues.len()),
                None => seg.residue_map.clone(),
            };
            if clamped_map.is_empty() {
                continue;
            }
            let p3d_opt = seg.is_primary.then_some(pre_resolved_3d).flatten();
            let plan = cluster_plans
                .iter()
                .find(|p| p.cluster_id == seg.hit.cluster_id)
                .copied()
                .unwrap_or(PreReducedClusterBuildPlan {
                    cluster_id: seg.hit.cluster_id,
                    pass2_policy: initial_primary_pool_pass2_policy(query, input.explicit_parent),
                    potts_policy: initial_potts_solve_policy(query, seg.is_primary),
                    use_primary_3d: p3d_opt.is_some(),
                });
            let pinned_seq_id = seg
                .is_primary
                .then(|| self.resolve_primary_segment_pinned_seq_id(input, plan.cluster_id))
                .flatten();
            let Some(cache_idx) = self.ensure_domain_table_cached(
                table_cache,
                &DomainTableCacheRequest {
                    cluster_id: plan.cluster_id,
                    query,
                    pre_resolved_3d,
                    use_primary_3d: plan.use_primary_3d,
                    potts_policy: plan.potts_policy,
                    pass2_policy: plan.pass2_policy,
                    pinned_seq_id,
                },
            ) else {
                if let Some(mb) = ctx.mature_bounds
                    && mature_overlap_len(&seg.residue_map, mb) >= MIN_UNCOVERED_DOMAIN_SEGMENT_LEN
                {
                    state.scope_guards.excluded_globular_domain = true;
                }
                continue;
            };
            let entry = &table_cache[cache_idx];
            let effective_core = ctx.target_core.or_else(|| {
                TargetCoreView::full_expressed(ExpressedPolypeptide::from_parsed_chain(chain))
            });
            let win_cols_opt = effective_core.and_then(|tc| {
                self.collect_multidomain_window_violations(
                    state,
                    tc,
                    &MultidomainWindowEvalInput {
                        chain,
                        mature_bounds: ctx.mature_bounds,
                        cluster_id: seg.hit.cluster_id,
                        residue_map: &clamped_map,
                        is_primary: seg.is_primary,
                        domain_attribution: ctx.stage1.domain_arch.attribution_for_segment(seg),
                        clade_profile: &entry.clade_profile,
                        hoisted: &entry.hoisted,
                        filtered_seqs: query.candidate_seqs,
                        p3d_opt,
                        vetted_contacts: input.spine.vetted_cofactor_contacts.as_ref(),
                        vetted_primary_atom_contacts: input
                            .spine
                            .vetted_primary_atom_contacts
                            .as_ref(),
                        has_explicit_reference_parent: ctx.has_explicit_reference_parent,
                        explicit_parent: input.explicit_parent,
                        include_epistasis: query.include_epistasis,
                        mpnn_models,
                    },
                )
            });
            pending_windows.push(PendingMultidomainWindow {
                seg_idx,
                cache_idx,
                residue_map: clamped_map,
                win_cols_opt,
            });
        }
        pending_windows
    }

    /// Unified Stage 2 homology, clade conservation, and mutational fitness evaluator over
    /// `0..=N` domain segments (`INV-W3-UNIFIED-N1-NGE2-5`, `INV-W3-FORWARD-DAG-1`).
    ///
    /// - `N >= 2` (`domain_arch.segments().len() >= 2 && query.cluster_selector.is_none()`):
    ///   executes the Phase-A/Phase-B per-segment loop over each segment's [`DomainResidueMap`].
    /// - `N <= 1` (or explicit `--cluster-id`/`--family` pin): preserves full-construct
    ///   `DomainResidueMap::identity(L)` parent matching, radical buried-core gating, violation
    ///   severity capping, and `outside_domain_only = false` MPNN 3D fallback (`N = 0` or `N = 1`).
    pub(super) fn evaluate_chain_homology_stage2(
        self,
        input: &SingleChainAuditInput<'_>,
        stage1: &ChainBiologyStage1<'_>,
        stage1_meta: Stage1ClusterMetadata,
        mpnn_cache: &mut super::mpnn::ChainMpnnCache,
    ) -> ChainHomologyStage2 {
        if let Some(mismatch) = input.explicit_pin_mismatch {
            return ChainHomologyStage2 {
                anchor: ResolvedClusterAnchor::resolve(ResolvedClusterAnchorSpec {
                    annotations: stage1_meta.annotations,
                    raw_cofactor_hints: stage1_meta.raw_cofactor_hints,
                    clade_outcome: CladeEvalOutcome::UnrelatedExplicitPin(mismatch.clone()),
                    clade_profile: None,
                    aligned_query_cols: None,
                    hoisted_tuple: None,
                    is_explicitly_anchored: is_explicitly_anchored_input(input),
                }),
                fitness_outcome: FitnessEvalOutcome::NotApplicable,
                domain_evo_cache: Vec::new(),
            };
        }
        let target_core = target_core_view_from_stage1(input.chain, stage1);
        let mature_bounds = target_core_bounds_0based(target_core);
        let ctx = Stage2WindowCtx {
            input,
            stage1,
            target_core,
            mature_bounds,
            has_explicit_reference_parent: input.query.cluster_selector.is_some(),
        };
        if stage1.domain_arch.segments().len() >= 2 && input.query.cluster_selector.is_none() {
            let mature_len = target_core.map_or(0, TargetCoreView::len);
            // `INV-W3B-SINGLE-CLUSTER-MULTIDOMAIN-3`: natural multi-domain proteins whose full
            // sequence matches an in-cluster parent inside a `>= 75%`-covering centroid cluster
            // (e.g., `TPS11_ARATH` inside UniRef30 cluster `8,369,538`) route to single-cluster
            // parent-anchored evaluation while cross-cluster chimeras & tandem repeats remain on
            // multi-domain cover.
            if let Some(primary_cid) = stage1.domain_arch.primary_cluster_id()
                && let Some((parent_match, centroid_len)) =
                    self.resolve_primary_cluster_parent_match(&ctx, &stage1_meta, primary_cid)
                && parent_match.is_full_length_single_cluster_anchor(centroid_len, mature_len)
            {
                return self.evaluate_single_or_orphan_homology_stage2(
                    &ctx,
                    stage1_meta,
                    Some(parent_match),
                    mpnn_cache,
                );
            }
            let mut table_cache: Vec<CachedDomainTableEntry> =
                Vec::with_capacity(stage1.domain_arch.segments().len());
            let mut state = MultiDomainEvalState::default();
            let pending_windows =
                self.evaluate_multidomain_phase_a_windows(&ctx, &mut table_cache, &mut state);
            self.finalize_multidomain_windows_phase_b(
                &ctx,
                &table_cache,
                pending_windows,
                &mut state,
                mpnn_cache,
            );
            return self.finalize_multidomain_state_outcome(
                &ctx,
                stage1_meta,
                mature_len,
                state,
                mpnn_cache,
            );
        }
        self.evaluate_single_or_orphan_homology_stage2(&ctx, stage1_meta, None, mpnn_cache)
    }

    fn lookup_cluster_centroid_accession(self, cluster_id: ClusterId) -> Option<String> {
        self.lookup_allowed_cluster_centroid_accession(cluster_id, None)
    }

    fn lookup_allowed_cluster_centroid_accession(
        self,
        cluster_id: ClusterId,
        filtered_seqs: Option<&roaring::RoaringBitmap>,
    ) -> Option<String> {
        let meta = self.reader().cluster_meta(cluster_id)?;
        if filtered_seqs.is_some_and(|bm| !bm.contains(meta.first_seq_id)) {
            return None;
        }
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
        let (target_pass2, target_potts, target_use_3d, target_pin) =
            if let Some(pos) = existing_pos {
                let entry = &table_cache[pos];
                let pin_satisfied =
                    req.pinned_seq_id.is_none() || entry.pinned_seq_id == req.pinned_seq_id;
                if entry.pass2_policy.satisfies(req.pass2_policy)
                    && entry.potts_policy.satisfies(req.potts_policy)
                    && (!req_use_primary_3d || entry.use_primary_3d)
                    && pin_satisfied
                {
                    return Some(pos);
                }
                (
                    entry.pass2_policy.join(req.pass2_policy),
                    entry.potts_policy.join(req.potts_policy),
                    entry.use_primary_3d || req_use_primary_3d,
                    req.pinned_seq_id.or(entry.pinned_seq_id),
                )
            } else {
                (
                    req.pass2_policy,
                    req.potts_policy,
                    req_use_primary_3d,
                    req.pinned_seq_id,
                )
            };
        let effective_p3d = target_use_3d.then_some(req.pre_resolved_3d).flatten();
        let (prof, h) = self
            .build_hoisted_epistasis_table_with_options(
                req.cluster_id,
                HoistedEpistasisBuildOptions {
                    filtered_seqs: req.query.candidate_seqs,
                    pinned_seq_id: target_pin,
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
            pinned_seq_id: target_pin,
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

struct Mpnn3dFallbackArgs<'a> {
    include_epistasis: bool,
    target_core: Option<TargetCoreView<'a>>,
    p3d_opt: Option<&'a PrecomputedCluster3d>,
    mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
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
        (args.target_core, args.p3d_opt, args.mpnn_models)
    else {
        return None;
    };
    let mature_start_offset0 = mature.bounds_0based().0;
    super::mpnn::try_evaluate_mpnn_3d_only_fitness_outcome(
        &super::mpnn::Mpnn3dOnlyEvalInput {
            mature_residues: mature.residues(),
            mature_start_offset0,
            p3d,
            mpnn_models: models,
            explicit_parent: args.explicit_parent,
        },
        mpnn_cache,
    )
}

fn apply_mpnn_3d_fallback(
    msa_fitness: FitnessEvalOutcome,
    is_empty_where: bool,
    outside_domain_only: bool,
    fallback: &Mpnn3dFallbackArgs<'_>,
    mpnn_cache: &mut super::mpnn::ChainMpnnCache,
) -> FitnessEvalOutcome {
    if is_empty_where {
        return msa_fitness;
    }
    let is_parent_outside = matches!(
        msa_fitness,
        FitnessEvalOutcome::AbstainedParentMutationsOutsideDomain { .. }
    );
    let eligible = if outside_domain_only {
        is_parent_outside
    } else {
        is_parent_outside
            || matches!(
                msa_fitness,
                FitnessEvalOutcome::AbstainedShallowClade { .. }
                    | FitnessEvalOutcome::AbstainedLowIdentity { .. }
                    | FitnessEvalOutcome::AbstainedLowCoverage { .. }
                    | FitnessEvalOutcome::NotApplicable
            )
    };
    if !eligible {
        return msa_fitness;
    }
    let mpnn_candidate = maybe_eval_mpnn_3d_only(fallback, mpnn_cache);
    if is_parent_outside {
        // Mode-scoped acceptance: accept 3D fallback over `AbstainedParentMutationsOutsideDomain`
        // strictly when 3D actually scored; otherwise retain the specific outside-domain abstention.
        mpnn_candidate
            .filter(|out| out.scored().is_some())
            .unwrap_or(msa_fitness)
    } else {
        // Preserve existing propagation of non-Scored 3D abstentions (`INV-PR3-WT-MPNN-ZERO-FPR-2`).
        mpnn_candidate.unwrap_or(msa_fitness)
    }
}

struct SingleChainCladeResolved<'a> {
    clade_profile: &'a CladeConservationProfile,
    hoisted: &'a HoistedClusterEpistasisTable,
    parent_match: &'a ClusterParentMatch,
    aligned_query_cols: Option<&'a [Option<CentroidCol0>]>,
    centroid_acc: Option<String>,
    unanchored_guard: FitnessUnanchoredGuard,
    is_empty_where: bool,
    mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
}

fn build_single_chain_clade_outcome(
    ctx: &Stage2WindowCtx<'_>,
    resolved: &SingleChainCladeResolved<'_>,
    violations: Vec<ConstructColumnViolationDto>,
    mpnn_cache: &mut super::mpnn::ChainMpnnCache,
) -> (CladeEvalOutcome, FitnessEvalOutcome) {
    if resolved.is_empty_where {
        return (
            CladeEvalOutcome::EmptyWhereFilter,
            FitnessEvalOutcome::NotApplicable,
        );
    }
    let input = ctx.input;
    let p3d_opt = input.spine.pre_resolved_3d.as_deref();
    let aligned_clade_cols = resolved
        .aligned_query_cols
        .map_or(0, |cols| cols.iter().filter(|c| c.is_some()).count());
    let (exact_cnt, denom_cnt) = compute_window_aligned_identity_counts(
        &input.chain.residues,
        &resolved.hoisted.centroid_residues,
        resolved.aligned_query_cols,
    );
    let aligned_pct_id = aligned_identity_pct_from_counts(exact_cnt, denom_cnt);
    let (mature_aligned_cols, scored_span) = ctx.mature_bounds.map_or((0, None), |mb| {
        compute_mature_scored_span_and_count(resolved.aligned_query_cols, 0, mb)
    });
    let covered_intervals = aligned_intervals_from_cols(
        resolved.aligned_query_cols,
        0,
        MIN_UNCOVERED_DOMAIN_SEGMENT_LEN,
    );
    let (aligned_span_val, unaudited_val) = if covered_intervals.is_empty() {
        (None, Vec::new())
    } else {
        compute_aligned_span_and_unaudited_segments_with_topology(
            &input.chain.residues,
            ctx.mature_bounds,
            &covered_intervals,
            Some(&ctx.stage1.base_crop.topology_spans),
        )
    };
    let has_well_covered_annotated_domain = has_well_covered_annotated_domain_single(
        &ctx.stage1.domain_arch,
        ctx.mature_bounds,
        resolved.aligned_query_cols,
    );
    let raw_fitness_outcome = resolve_single_chain_fitness_outcome(
        &SingleChainFitnessInput {
            mature_view: ctx.target_core,
            mature_aligned_cols,
            scored_span,
            aligned_query_cols: resolved.aligned_query_cols,
            unaudited_segments: &unaudited_val,
            has_well_covered_annotated_domain,
            clade_profile: resolved.clade_profile,
            hoisted: resolved.hoisted,
            p3d_opt,
            parent_match: resolved.parent_match,
            explicit_parent: input.explicit_parent,
            centroid_acc: resolved.centroid_acc.clone(),
            violations: &violations,
            unanchored_guard: resolved.unanchored_guard,
            include_epistasis: input.query.include_epistasis,
            mpnn_models: resolved.mpnn_models,
        },
        mpnn_cache,
    );
    let mut outcome = CladeEvalOutcome::from_alignment(
        CladeAlignmentStats {
            aligned_cols: aligned_clade_cols,
            aligned_pct_id,
            cluster_homologs: usize::try_from(resolved.clade_profile.total_cluster_seqs)
                .unwrap_or(usize::MAX),
            aligned_homologs: usize::try_from(resolved.clade_profile.matched_seq_count)
                .unwrap_or(usize::MAX),
            aligned_neff: resolved.clade_profile.neff,
        },
        violations,
    );
    if let CladeEvalOutcome::Audited {
        ref mut aligned_span,
        ref mut unaudited_segments,
        ..
    } = outcome
    {
        *aligned_span = aligned_span_val;
        *unaudited_segments = unaudited_val;
    }
    let msa_fitness = outcome.reconcile_msa_fitness(raw_fitness_outcome);
    let mut final_fitness = apply_mpnn_3d_fallback(
        msa_fitness,
        matches!(outcome, CladeEvalOutcome::EmptyWhereFilter),
        false,
        &Mpnn3dFallbackArgs {
            include_epistasis: input.query.include_epistasis,
            target_core: ctx.target_core,
            p3d_opt,
            mpnn_models: resolved.mpnn_models,
            explicit_parent: input.explicit_parent,
        },
        mpnn_cache,
    );
    apply_clade_violation_cap_to_fitness_outcome(&mut final_fitness, outcome.violations());
    (outcome, final_fitness)
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    /// Collects up to `MAX_EXACT_LEN_PARENT_PROBES` exact-length candidates across the ENTIRE
    /// `seq_range.skip(1)` without raw-offset starvation, prioritizing all `ReviewedSwissProt`
    /// members ahead of `UnreviewedTrEMBL` and `UniParcOrOther`, honoring `filtered_seqs` tenant
    /// isolation and reusing a single `acc_buf` (`0` per-member heap allocations,
    /// `INV-W3B-STARVATION-FREE-BAND1-4`).
    fn collect_starvation_free_exact_len_candidates(
        self,
        seq_range: std::ops::Range<u32>,
        mature_len: usize,
        filtered_seqs: Option<&roaring::RoaringBitmap>,
        skip_sid: Option<SeqId>,
        max_probes: usize,
    ) -> Vec<(ReferenceAccessionTier, SeqId)> {
        if max_probes == 0 {
            return Vec::new();
        }
        let reader = self.reader();
        let view = reader.index_view();
        let meta = reader.metadata();
        let mut reviewed = BoundedStridedSeqPool::new(max_probes);
        let mut unreviewed = BoundedStridedSeqPool::new(max_probes);
        let mut uniparc = BoundedStridedSeqPool::new(max_probes);
        let mut acc_buf = String::with_capacity(32);

        for raw_id in seq_range.skip(1) {
            if filtered_seqs.is_some_and(|bm| !bm.contains(raw_id)) {
                continue;
            }
            let Some(sid) = SeqId::new(raw_id) else {
                continue;
            };
            if skip_sid == Some(sid) {
                continue;
            }
            if view
                .seq_entry(sid)
                .is_none_or(|e| usize::from(e.seq_len) != mature_len)
            {
                continue;
            }
            let acc_opt = meta
                .get_accession_into(sid, &mut acc_buf)
                .then_some(acc_buf.as_str());
            match ReferenceAccessionTier::classify(acc_opt) {
                ReferenceAccessionTier::ReviewedSwissProt => reviewed.push(sid),
                ReferenceAccessionTier::TrEmbl => unreviewed.push(sid),
                ReferenceAccessionTier::UniParcUpi => uniparc.push(sid),
            }
        }

        let mut out = Vec::with_capacity(max_probes);
        for (tier, pool) in [
            (ReferenceAccessionTier::ReviewedSwissProt, reviewed),
            (ReferenceAccessionTier::TrEmbl, unreviewed),
            (ReferenceAccessionTier::UniParcUpi, uniparc),
        ] {
            let rem = max_probes.saturating_sub(out.len());
            if rem == 0 {
                break;
            }
            for sid in pool.into_strided(rem) {
                out.push((tier, sid));
            }
        }
        out
    }

    fn scan_exact_length_parent_band(
        self,
        spec: &ClusterParentMatchSpec<'_>,
        seq_range: std::ops::Range<u32>,
        scratch: &mut Vec<Residue>,
    ) -> ExactLengthBandScan {
        let reader = self.reader();
        let view = reader.index_view();
        let meta = reader.metadata();
        let mature_residues = spec.mature_residues;
        let mature_len = mature_residues.len();
        let mut cluster_cache = None;
        let mut best: Option<(usize, ReferenceAccessionTier, SeqId, Vec<Residue>)> = None;
        let mut decoded_hint: Option<SeqId> = None;
        let mut acc_buf = String::with_capacity(32);

        // Step 0: O(1) hinted member fast-path (header/seeded member inside cluster & filter).
        if let Some(hint_sid) = spec.hinted_member_sid
            && seq_range.contains(&hint_sid.get())
            && hint_sid.get() != seq_range.start
            && spec
                .filtered_seqs
                .is_none_or(|bm| bm.contains(hint_sid.get()))
            && view
                .seq_entry(hint_sid)
                .is_some_and(|e| usize::from(e.seq_len) == mature_len)
        {
            decoded_hint = Some(hint_sid);
            if reader
                .decode_sequence_with_cluster_cache(hint_sid, &mut cluster_cache, scratch)
                .is_ok()
                && scratch.len() == mature_len
            {
                if scratch.as_slice() == mature_residues {
                    return ExactLengthBandScan::ExactMatch {
                        seq_id: hint_sid,
                        accession: meta.get_accession(hint_sid).ok(),
                    };
                }
                let exact = mature_residues
                    .iter()
                    .zip(scratch.iter())
                    .filter(|&(a, b)| a == b)
                    .count();
                if exact.saturating_mul(100) >= mature_len.saturating_mul(90) {
                    let tier = ReferenceAccessionTier::classify(
                        meta.get_accession_into(hint_sid, &mut acc_buf)
                            .then_some(acc_buf.as_str()),
                    );
                    best = Some((exact, tier, hint_sid, scratch.clone()));
                }
            }
        }

        let remaining_budget =
            MAX_EXACT_LEN_PARENT_PROBES.saturating_sub(usize::from(decoded_hint.is_some()));
        let candidates = self.collect_starvation_free_exact_len_candidates(
            seq_range,
            mature_len,
            spec.filtered_seqs,
            decoded_hint,
            remaining_budget,
        );
        for (tier, sid) in candidates {
            if reader
                .decode_sequence_with_cluster_cache(sid, &mut cluster_cache, scratch)
                .is_err()
                || scratch.len() != mature_len
            {
                continue;
            }
            if scratch.as_slice() == mature_residues {
                return ExactLengthBandScan::ExactMatch {
                    seq_id: sid,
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
        spec: &ClusterParentMatchSpec<'_>,
        seq_range: std::ops::Range<u32>,
        centroid_pair: Option<PairwiseIndelIdentity>,
        scratch: &mut Vec<Residue>,
    ) -> ClusterParentMatch {
        let reader = self.reader();
        let view = reader.index_view();
        let meta = reader.metadata();
        let mature_residues = spec.mature_residues;
        let mature_len = mature_residues.len();
        let max_len_diff = (mature_len / 20).max(6);
        let mut cluster_cache = None;
        let mut acc_buf = String::with_capacity(32);
        let mut best_fuzzy: Option<(f32, u16, usize, ReferenceAccessionTier, SeqId, Vec<Residue>)> =
            None;
        let mut checked = 0usize;
        for raw_id in seq_range.skip(1) {
            if checked >= MAX_FUZZY_LEN_PARENT_PROBES {
                break;
            }
            if spec.filtered_seqs.is_some_and(|bm| !bm.contains(raw_id)) {
                continue;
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
                let uncovered = mature_len.saturating_sub(usize::from(pair.aligned_positions));
                let tier = ReferenceAccessionTier::classify(
                    meta.get_accession_into(sid, &mut acc_buf)
                        .then_some(acc_buf.as_str()),
                );
                if best_fuzzy.as_ref().is_none_or(
                    |&(prev_pct, prev_indels, _, prev_tier, prev_sid, _)| {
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
                        uncovered,
                        tier,
                        sid,
                        scratch.clone(),
                    ));
                }
            }
        }
        if let Some((best_pct, best_indels, uncovered, _, best_sid, best_seq)) = best_fuzzy
            && centroid_pair.is_none_or(|cp| {
                let centroid_pct = cp.pct_id();
                centroid_pct < MIN_PARENT_FITNESS_IDENTITY_PCT
                    || best_pct > centroid_pct + 0.05
                    || (best_indels < cp.internal_indel_positions
                        && best_pct >= centroid_pct - 0.05)
            })
        {
            ClusterParentMatch::HighIdentityMember {
                seq_id: best_sid,
                accession: meta.get_accession(best_sid).ok(),
                residues: best_seq,
                pct_id: best_pct,
                uncovered_mature_residues: uncovered,
            }
        } else {
            ClusterParentMatch::CentroidOnly {
                pct_id: centroid_pair.map_or(0.0, PairwiseIndelIdentity::pct_id),
            }
        }
    }

    fn try_resolve_exact_member_anchor(
        self,
        spec: &ClusterParentMatchSpec<'_>,
        seq_range: &std::ops::Range<u32>,
        scratch: &mut Vec<Residue>,
    ) -> Option<ClusterParentMatch> {
        let anchor = spec.exact_member_anchor?;
        if spec
            .filtered_seqs
            .is_some_and(|bm| !bm.contains(anchor.seq_id.get()))
        {
            return None;
        }
        let anchor_in_cluster = seq_range.contains(&anchor.seq_id.get());
        let cross_cluster_wt = anchor.scope
            == crate::ExactAnchorClusterScope::CrossClusterFragmentGuarded
            && !spec.is_user_explicit_pin;
        if !anchor_in_cluster && !cross_cluster_wt {
            return None;
        }
        let mature_subslice_of_full = !spec.mature_residues.is_empty()
            && spec.mature_residues.len() <= spec.full_residues.len()
            && (spec.mature_residues.len() == spec.full_residues.len()
                || spec
                    .full_residues
                    .windows(spec.mature_residues.len())
                    .any(|w| w == spec.mature_residues));
        let full_verbatim = anchor.match_frame == crate::ExactMemberMatchFrame::FullLengthVerbatim
            && mature_subslice_of_full;
        let reader = self.reader();
        let mut anchor_cache = None;
        if full_verbatim
            || (reader
                .decode_sequence_with_cluster_cache(anchor.seq_id, &mut anchor_cache, scratch)
                .is_ok()
                && (scratch.as_slice() == spec.mature_residues
                    || (mature_subslice_of_full && scratch.as_slice() == spec.full_residues)))
        {
            return Some(ClusterParentMatch::ExactMember {
                seq_id: Some(anchor.seq_id),
                accession: reader.metadata().get_accession(anchor.seq_id).ok(),
                in_cluster: anchor_in_cluster,
            });
        }
        None
    }

    /// Prioritized exact-first, tenant-isolated bounded cluster parent lookup (`INV-W4A-2`,
    /// `INV-W3B-STARVATION-FREE-BAND1-4`):
    /// 1. Instant empty-filter short-circuit (`0` decodes).
    /// 2. $O(1)$ centroid exact check and pre-resolved `exact_member_anchor` check (honoring
    ///    `filtered_seqs`).
    /// 3. Band 1: header-hinted $O(1)$ fast-path + starvation-free exact-length scan across the
    ///    entire `seq_range` prioritizing all `ReviewedSwissProt` members (`<= 64` decodes).
    /// 4. Band 2: fuzzy-length members (`1 <= |member_len - mature_len| <= max(6, L/20)`, `<= 32`
    ///    decodes) ONLY when Band 1 found neither an exact nor `>= 90.0%`-id member AND the
    ///    centroid has `< 90.0%` indel-consistent identity or internal indels.
    #[inline]
    fn eval_mature_against_centroid<'a>(
        mature_residues: &'a [Residue],
        centroid: &[Residue],
        starts_at_expressed_pos0: bool,
    ) -> &'a [Residue] {
        if detect_synthetic_initiator_m1_vs_ref(mature_residues, centroid, starts_at_expressed_pos0)
            .is_exempt()
        {
            &mature_residues[1..]
        } else {
            mature_residues
        }
    }

    fn resolve_band1_or_band2_parent_match(
        self,
        spec: &ClusterParentMatchSpec<'_>,
        seq_range: std::ops::Range<u32>,
        centroid_pair: Option<PairwiseIndelIdentity>,
        band1: ExactLengthBandScan,
        scratch: &mut Vec<Residue>,
    ) -> ClusterParentMatch {
        if let ExactLengthBandScan::BestHighIdentity(Some((best_ex, best_sid, best_seq))) = band1 {
            #[expect(
                clippy::cast_precision_loss,
                reason = "construct mature length <= 16,384 fits losslessly in f32 mantissa"
            )]
            let best_pct = (best_ex as f32) * 100.0 / (spec.mature_residues.len() as f32);
            let beats_centroid = centroid_pair.is_none_or(|cp| {
                let centroid_pct = cp.pct_id();
                centroid_pct < MIN_PARENT_FITNESS_IDENTITY_PCT
                    || best_pct > centroid_pct + 0.05
                    || (cp.internal_indel_positions > 0 && best_pct >= centroid_pct - 0.05)
            });
            if beats_centroid {
                return ClusterParentMatch::HighIdentityMember {
                    seq_id: best_sid,
                    accession: self.reader().metadata().get_accession(best_sid).ok(),
                    residues: best_seq,
                    pct_id: best_pct,
                    uncovered_mature_residues: 0,
                };
            }
            return ClusterParentMatch::CentroidOnly {
                pct_id: centroid_pair.map_or(0.0, PairwiseIndelIdentity::pct_id),
            };
        }

        if let Some(cp) = centroid_pair
            && cp.pct_id() >= MIN_PARENT_FITNESS_IDENTITY_PCT
            && cp.internal_indel_positions == 0
        {
            return ClusterParentMatch::CentroidOnly {
                pct_id: cp.pct_id(),
            };
        }
        self.scan_fuzzy_length_parent_band(spec, seq_range, centroid_pair, scratch)
    }

    pub(super) fn resolve_cluster_parent_match(
        self,
        spec: &ClusterParentMatchSpec<'_>,
    ) -> ClusterParentMatch {
        let ClusterParentMatchSpec {
            cid,
            centroid,
            mature_residues,
            starts_at_expressed_pos0,
            ..
        } = *spec;
        if mature_residues.is_empty()
            || spec
                .filtered_seqs
                .is_some_and(roaring::RoaringBitmap::is_empty)
        {
            return ClusterParentMatch::CentroidOnly { pct_id: 0.0 };
        }
        let reader = self.reader();
        let meta_opt = reader.index_view().cluster_meta(cid);
        let centroid_allowed = meta_opt.is_none_or(|meta| {
            spec.filtered_seqs
                .is_none_or(|bm| bm.contains(meta.first_seq_id))
        });
        let mature_subslice_of_full = mature_residues.len() <= spec.full_residues.len()
            && (mature_residues.len() == spec.full_residues.len()
                || spec
                    .full_residues
                    .windows(mature_residues.len())
                    .any(|w| w == mature_residues));
        if centroid_allowed
            && (mature_residues == centroid
                || (spec.full_residues == centroid && mature_subslice_of_full))
        {
            return ClusterParentMatch::ExactMember {
                seq_id: meta_opt.and_then(|m| SeqId::new(m.first_seq_id)),
                accession: self.lookup_cluster_centroid_accession(cid),
                in_cluster: true,
            };
        }
        let Some(meta) = meta_opt else {
            let eval_res = Self::eval_mature_against_centroid(
                mature_residues,
                centroid,
                starts_at_expressed_pos0,
            );
            return ClusterParentMatch::CentroidOnly {
                pct_id: compute_pairwise_indel_consistent_identity(eval_res, centroid).pct_id(),
            };
        };
        let seq_range = meta.seq_id_range();
        let mut scratch = Vec::new();
        if let Some(exact) = self.try_resolve_exact_member_anchor(spec, &seq_range, &mut scratch) {
            return exact;
        }

        // Run Band-1 exact-length scan BEFORE pairwise centroid DP so exact WT members found in
        // Band 1 pay zero Smith-Waterman alignment overhead.
        let band1 = self.scan_exact_length_parent_band(spec, seq_range.clone(), &mut scratch);
        if let ExactLengthBandScan::ExactMatch { seq_id, accession } = band1 {
            return ClusterParentMatch::ExactMember {
                seq_id: Some(seq_id),
                accession,
                in_cluster: true,
            };
        }

        // Only evaluate the cluster centroid as a competing baseline when `filtered_seqs` admits
        // it (`INV-W3B-STARVATION-FREE-BAND1-4`); an excluded centroid must never preempt allowed
        // Band-1/Band-2 members or supply a `>= 90%` ΔE baseline.
        let centroid_pair = centroid_allowed.then(|| {
            let eval_centroid_res = Self::eval_mature_against_centroid(
                mature_residues,
                centroid,
                starts_at_expressed_pos0,
            );
            compute_pairwise_indel_consistent_identity(eval_centroid_res, centroid)
        });
        self.resolve_band1_or_band2_parent_match(
            spec,
            seq_range,
            centroid_pair,
            band1,
            &mut scratch,
        )
    }

    fn resolve_primary_cluster_parent_match(
        self,
        ctx: &Stage2WindowCtx<'_>,
        stage1_meta: &Stage1ClusterMetadata,
        cid: ClusterId,
    ) -> Option<(ClusterParentMatch, usize)> {
        let input = ctx.input;
        if input
            .query
            .candidate_seqs
            .is_some_and(roaring::RoaringBitmap::is_empty)
        {
            return None;
        }
        let centroid = self.reader().unpack_centroid_profile(cid).ok()?;
        let mature_slice = ctx
            .target_core
            .map_or(input.chain.residues.as_slice(), TargetCoreView::residues);
        let mature_starts_at_pos0 = ctx.target_core.is_none_or(TargetCoreView::starts_at_origin);
        let hinted_member_sid = input
            .seeded_unique_member_sid
            .or_else(|| stage1_meta.annotations.matched_seq_id.and_then(SeqId::new));
        let parent_match = self.resolve_cluster_parent_match(&ClusterParentMatchSpec {
            cid,
            centroid: &centroid.residues,
            mature_residues: mature_slice,
            full_residues: &input.chain.residues,
            exact_member_anchor: input.exact_member_anchor,
            hinted_member_sid,
            filtered_seqs: input.query.candidate_seqs,
            starts_at_expressed_pos0: mature_starts_at_pos0,
            is_user_explicit_pin: input.cluster_pin.is_user_explicit(),
        });
        Some((parent_match, centroid.residues.len()))
    }

    fn collect_single_chain_violations_for_parent(
        self,
        ctx: &Stage2WindowCtx<'_>,
        cid: ClusterId,
        centroid_residues: &[Residue],
        clade_profile: &CladeConservationProfile,
        parent_match: &ClusterParentMatch,
    ) -> (
        Vec<ConstructColumnViolationDto>,
        Option<Vec<Option<CentroidCol0>>>,
        bool,
    ) {
        let input = ctx.input;
        let chain = input.chain;
        let mature_slice = ctx
            .target_core
            .map_or(chain.residues.as_slice(), TargetCoreView::residues);
        let is_exact_vault_member = parent_match.is_exact()
            || (input.query.candidate_seqs.is_none()
                && mature_slice.len() != chain.residues.len()
                && self
                    .reader()
                    .is_exact_cluster_member(cid, centroid_residues, &chain.residues));
        let eff_target_core = ctx.target_core.or_else(|| {
            TargetCoreView::full_expressed(ExpressedPolypeptide::from_parsed_chain(chain))
        });
        eff_target_core.map_or_else(
            || (Vec::new(), None, false),
            |tc| {
                Self::collect_clustered_single_chain_violations(
                    input,
                    tc,
                    centroid_residues,
                    clade_profile,
                    parent_match,
                    is_exact_vault_member,
                    ctx.has_explicit_reference_parent,
                )
            },
        )
    }

    fn resolve_single_cluster_pinned_seq_id(
        self,
        input: &SingleChainAuditInput<'_>,
        stage1_meta: &Stage1ClusterMetadata,
        cid: ClusterId,
        parent_match: Option<&ClusterParentMatch>,
    ) -> Option<SeqId> {
        let view = self.reader().index_view();
        let allowed = |sid: SeqId| {
            input
                .query
                .candidate_seqs
                .is_none_or(|bm| bm.contains(sid.get()))
        };
        parent_match
            .and_then(ClusterParentMatch::pinned_seq_id_in_cluster)
            .filter(|&sid| allowed(sid))
            .or_else(|| {
                input.exact_member_anchor.and_then(|a| {
                    (allowed(a.seq_id) && view.cluster_id_for_seq(a.seq_id) == Some(cid))
                        .then_some(a.seq_id)
                })
            })
            .or_else(|| {
                stage1_meta
                    .annotations
                    .matched_seq_id
                    .and_then(SeqId::new)
                    .filter(|&sid| allowed(sid) && view.cluster_id_for_seq(sid) == Some(cid))
            })
    }

    fn build_no_cluster_stage2(
        ctx: &Stage2WindowCtx<'_>,
        stage1_meta: Stage1ClusterMetadata,
        is_empty_where: bool,
        mpnn_models: Option<&pvault_query::service::MpnnModelSet>,
        mpnn_cache: &mut super::mpnn::ChainMpnnCache,
    ) -> ChainHomologyStage2 {
        let input = ctx.input;
        let fitness_outcome = if is_empty_where {
            FitnessEvalOutcome::NotApplicable
        } else {
            maybe_eval_mpnn_3d_only(
                &Mpnn3dFallbackArgs {
                    include_epistasis: input.query.include_epistasis,
                    target_core: ctx.target_core,
                    p3d_opt: input.spine.pre_resolved_3d.as_deref(),
                    mpnn_models,
                    explicit_parent: input.explicit_parent,
                },
                mpnn_cache,
            )
            .unwrap_or(FitnessEvalOutcome::NotApplicable)
        };
        let clade_outcome = if is_empty_where {
            CladeEvalOutcome::EmptyWhereFilter
        } else {
            CladeEvalOutcome::NoCluster
        };
        ChainHomologyStage2 {
            anchor: ResolvedClusterAnchor::resolve(ResolvedClusterAnchorSpec {
                annotations: stage1_meta.annotations,
                raw_cofactor_hints: stage1_meta.raw_cofactor_hints,
                clade_outcome,
                clade_profile: None,
                aligned_query_cols: None,
                hoisted_tuple: None,
                is_explicitly_anchored: is_explicitly_anchored_input(input),
            }),
            fitness_outcome,
            domain_evo_cache: Vec::new(),
        }
    }

    fn evaluate_single_or_orphan_homology_stage2(
        self,
        ctx: &Stage2WindowCtx<'_>,
        stage1_meta: Stage1ClusterMetadata,
        pre_resolved_parent: Option<ClusterParentMatch>,
        mpnn_cache: &mut super::mpnn::ChainMpnnCache,
    ) -> ChainHomologyStage2 {
        let input = ctx.input;
        let query = input.query;
        let pre_resolved_3d = input.spine.pre_resolved_3d.as_deref();
        let mpnn_models = self.mpnn_models();
        let is_empty_where = query
            .candidate_seqs
            .is_some_and(roaring::RoaringBitmap::is_empty);
        let potts_policy = initial_potts_solve_policy(query, true);
        let pass2_policy = initial_primary_pool_pass2_policy(query, input.explicit_parent);
        let loaded = ctx.stage1.domain_arch.primary_cluster_id().and_then(|cid| {
            // Resolve parent BEFORE building the hoisted MSA table (`INV-W3B-MSA-PINNED-SEQID-5`)
            // so blind-header mutants deterministically pin their resolved parent `SeqId` inside
            // the 1,024-row `SampledRowBitmask`/Potts/GEMME slice without duplicate parent scans.
            let parent_match = pre_resolved_parent.or_else(|| {
                self.resolve_primary_cluster_parent_match(ctx, &stage1_meta, cid)
                    .map(|(pm, _)| pm)
            });
            let pinned_seq_id = self.resolve_single_cluster_pinned_seq_id(
                input,
                &stage1_meta,
                cid,
                parent_match.as_ref(),
            );
            self.build_hoisted_epistasis_table_with_options(
                cid,
                HoistedEpistasisBuildOptions {
                    filtered_seqs: query.candidate_seqs,
                    pinned_seq_id,
                    max_active_cols: query.max_active_cols.clamp(2, 64),
                    top_k: query.top_k.clamp(1, 32),
                    precomputed_3d: pre_resolved_3d,
                    potts_policy,
                    pass2_policy,
                },
            )
            .ok()
            .map(|(clade_profile, hoisted)| (cid, clade_profile, hoisted, parent_match))
        });
        let Some((cid, clade_profile, hoisted, parent_opt)) = loaded else {
            return Self::build_no_cluster_stage2(
                ctx,
                stage1_meta,
                is_empty_where,
                mpnn_models,
                mpnn_cache,
            );
        };
        let parent_match = parent_opt.unwrap_or(ClusterParentMatch::CentroidOnly { pct_id: 0.0 });
        let (violations, aligned_query_cols, has_unanchored_impossible_site) = self
            .collect_single_chain_violations_for_parent(
                ctx,
                cid,
                &hoisted.centroid_residues,
                &clade_profile,
                &parent_match,
            );
        let unanchored_guard = FitnessUnanchoredGuard::from_violations(
            ctx.has_explicit_reference_parent || input.explicit_parent.is_some(),
            has_unanchored_impossible_site,
            &violations,
        );
        let (clade_outcome, fitness_outcome) = build_single_chain_clade_outcome(
            ctx,
            &SingleChainCladeResolved {
                clade_profile: &clade_profile,
                hoisted: &hoisted,
                parent_match: &parent_match,
                aligned_query_cols: aligned_query_cols.as_deref(),
                centroid_acc: self
                    .lookup_allowed_cluster_centroid_accession(cid, input.query.candidate_seqs),
                unanchored_guard,
                is_empty_where,
                mpnn_models,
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
        ChainHomologyStage2 {
            anchor: ResolvedClusterAnchor::resolve(ResolvedClusterAnchorSpec {
                annotations: stage1_meta.annotations,
                raw_cofactor_hints: stage1_meta.raw_cofactor_hints,
                clade_outcome,
                clade_profile: Some(clade_profile),
                aligned_query_cols,
                hoisted_tuple: Some((gating, ep_rep, hoisted)),
                is_explicitly_anchored: is_explicitly_anchored_input(input),
            }),
            fitness_outcome,
            domain_evo_cache: Vec::new(),
        }
    }
}
