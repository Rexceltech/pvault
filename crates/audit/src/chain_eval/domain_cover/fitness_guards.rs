//! Internal-Only Evolutionary Fitness Conservation Guardrails
//! (`pvault_audit::chain_eval::domain_cover::fitness_guards`).
//!
//! Evaluates `pvault_query::reader::ConstructViolation` strictly in-memory inside Stage 2
//! (`construct_fitness`) — NEVER serialized on wire, NEVER stored on `ChainViabilityDto`, and
//! NEVER emitting `CONSERVED_COLUMN_VIOLATION`, `ULTRACONSERVED_VIOLATION`,
//! `CONSERVED_CLADE_DIVERGENCE_INFO`, `CLADE_CONSERVATION_PASS`, or
//! `CLADE_CONSERVATION_SKIPPED` — exclusively to preserve three evolutionary fitness invariants:
//! 1. `has_high_confidence_core_deletion` (`INV-W3B-BURIED-CORE-DELETION-3`),
//! 2. `FitnessViolationSeverityCap` (preventing apo-backbone `ProteinMPNN` ΔΔG from labeling
//!    catalytic/ultraconserved-site knockouts as `Beneficial`), and
//! 3. `TradeoffConservationSignal` (`INV-A3-TRADEOFF-DIAG-2`, `INV-DIAG-OFFENDING-SPAN-1`).

use super::intervals::{
    ClusterParentMatch, ClusterParentMatchSpec, compute_window_aligned_identity_counts,
    expand_window_cols_to_construct,
};
use super::parent_scope::{
    AlignedExplicitParentSlice, InitiatorMet1Exemption, align_query_slice_to_explicit_parent,
    detect_synthetic_initiator_m1_vs_ref, drop_leading_residue_from_map,
};
use super::stage2_eval::{MultiDomainEvalState, MultidomainWindowEvalInput};
use crate::chain_eval::SingleChainAuditInput;
use crate::chain_eval::frames::TargetCoreView;
use crate::chain_eval::outcomes::{
    AnchorAuthority, ExpressedLeaderContext, ExpressedLeaderRetention, FitnessEvalOutcome,
    ResolvedExpressedLeader, slices_match_at_least_80_pct,
};
use crate::structural_model::DomainResidueMap;
use pvault_core::biophysics::{SignalPeptideOverride, resolve_signal_peptide_residues};
use pvault_core::epistasis::MutationalEffectClass;
use pvault_core::types::{
    CentroidCol0, ClusterId, ConstructDefect, ConstructPos1, PolypeptideSlice, Residue,
};
use pvault_query::reader::{
    Centroid3dCoreState, CladeConservationProfile, ConstructViolationEvalSpec,
    ViolationSeverityTier, evaluate_construct_domain_violations_with_3d_core,
    project_model_atom_contacts_to_centroid_cols, project_model_atom_core_states_to_centroid_cols,
};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;

/// Compact internal-only conservation defect kind (never serialized on wire).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum InternalDefectKind {
    Deleted = 1,
    Substituted = 2,
}

/// Strictly internal Stage 2 conservation defect record used solely for fitness severity capping,
/// buried-core deletion guards, and `StabilityFunctionTradeoff` offending-site attribution.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct InternalConservationDefect {
    pub(crate) centroid_col_1based: u16,
    pub(crate) shannon_entropy_bits: f32,
    pub(crate) in_cofactor_contact: bool,
    pub(crate) defect_kind: InternalDefectKind,
    pub(crate) query_pos_1based: Option<ConstructPos1>,
    pub(crate) severity_tier: ViolationSeverityTier,
    pub(crate) domain_cluster_id: Option<ClusterId>,
}

/// Compact `Copy` Stage 2 summary powering `STABILITY_FUNCTION_TRADEOFF` (`INV-A3-TRADEOFF-DIAG-2`,
/// `INV-DIAG-OFFENDING-SPAN-1`) without exposing wire `violations[]`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum TradeoffConservationSignal {
    #[default]
    None,
    /// At least one escalated (`UltraconservedError` or `ConservativeWarning`) conservation defect
    /// was observed during Stage 2 fitness evaluation, carrying the highest-priority offending
    /// 1-based construct site (`None` for unmapped deletions lacking a construct anchor).
    EscalatedDefect {
        top_site_1based: Option<ConstructPos1>,
    },
}

impl TradeoffConservationSignal {
    #[inline]
    #[must_use]
    pub(crate) fn from_sorted_defects(defects: &[InternalConservationDefect]) -> Self {
        let Some(top) = defects.iter().find(|d| {
            matches!(
                d.severity_tier,
                ViolationSeverityTier::UltraconservedError
                    | ViolationSeverityTier::ConservativeWarning
            )
        }) else {
            return Self::None;
        };
        Self::EscalatedDefect {
            top_site_1based: top.query_pos_1based,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_escalated_defect(self) -> bool {
        matches!(self, Self::EscalatedDefect { .. })
    }

    #[inline]
    #[must_use]
    pub(crate) const fn top_site_1based(self) -> Option<ConstructPos1> {
        match self {
            Self::None => None,
            Self::EscalatedDefect { top_site_1based } => top_site_1based,
        }
    }

    /// Shifts `top_site_1based` forward by `offset0` clamped to `1..=max_len` during
    /// `CargoToExpressedFrame::rebase_stage2_and_stage3`.
    #[inline]
    #[must_use]
    pub(crate) fn shift_by(self, offset0: usize, max_len: usize) -> Self {
        match self {
            Self::None => Self::None,
            Self::EscalatedDefect { top_site_1based } => {
                let rebased = top_site_1based.and_then(|pos| {
                    let shifted = usize::from(pos.get()).saturating_add(offset0);
                    (shifted <= max_len)
                        .then(|| ConstructPos1::try_from_usize(shifted))
                        .flatten()
                });
                Self::EscalatedDefect {
                    top_site_1based: rebased,
                }
            }
        }
    }
}

/// Physically cleaved N-/C-terminal query segments relative to `TargetCoreView`, populated
/// (`Some`) strictly when the evaluated window touches that mature terminus (`INV-5`).
#[derive(Copy, Clone, Debug, Default)]
struct CleavedTerminalContext<'a> {
    /// `Some(query_n_cleaved)` (possibly empty `&[]` for mature-only submissions) iff this
    /// window touches the mature N-terminus; `None` for internal multi-domain windows.
    n_terminus: Option<&'a [Residue]>,
    /// `Some(query_c_cleaved)` iff this window touches the mature C-terminus; `None` for
    /// internal multi-domain windows.
    c_terminus: Option<&'a [Residue]>,
    /// Stage-2 cytosolic exempted parent leader end (`0` when absent or non-cytosolic;
    /// covers all 5 `PVTOPO01` `AuditPredictedLeaderKind` variants per
    /// `INV-AUDIT-INTENT-LEADER-OVERHANG-1`).
    cytosolic_exempt_leader_end0: usize,
    /// Stage-2 explicit-parent predicted sorting-leader end (`Some(le)`) when `aln.p_lo` falls
    /// within the parent's leader window, used by [`ResolvedExpressedLeader`] SSOT resolution.
    excised_parent_leader_end0: Option<usize>,
    /// Stage-1 canonical-leader & cleavage context backing [`ExpressedLeaderRetention`] (`RCA-1`).
    leader_ctx: ExpressedLeaderContext<'a>,
}

#[inline]
#[must_use]
fn predicted_sp_end0(residues: &[Residue]) -> Option<usize> {
    if residues.is_empty() {
        return None;
    }
    let sp = resolve_signal_peptide_residues(
        PolypeptideSlice::full_length(residues),
        SignalPeptideOverride::Predicted,
    );
    sp.has_signal_peptide
        .then(|| usize::from(sp.cleavage_end))
        .filter(|&end0| end0 > 0 && end0 < residues.len())
}

/// Clamps the padded explicit-parent viewport strictly in the explicit-parent coordinate frame
/// (`0..parent_residues.len()`) so physically cleaved signal peptides or terminal tags on a WT
/// construct are never pulled back into the parent viewport as phantom deletions (`INV-5`,
/// `RCA-1`).
#[must_use]
fn clamp_explicit_parent_viewport_slice<'a>(
    parent_residues: &'a [Residue],
    aln: &AlignedExplicitParentSlice,
    cleaved: CleavedTerminalContext<'_>,
) -> &'a [Residue] {
    let mut parent_n_bound = 0usize;
    if let Some(q_n) = cleaved.n_terminus {
        let n_ctx = ExpressedLeaderContext {
            n_cleaved: q_n,
            ..cleaved.leader_ctx
        };
        let resolved_leader = ResolvedExpressedLeader::resolve(
            n_ctx,
            parent_residues,
            aln.p_lo,
            cleaved.excised_parent_leader_end0,
        );
        match resolved_leader.retention {
            ExpressedLeaderRetention::RetainedNative => {
                parent_n_bound =
                    parent_n_bound.max(resolved_leader.native_parent_cleaved_end0.min(aln.p_lo));
            }
            ExpressedLeaderRetention::RetainedCompatibleCanonical => {
                if let Some(le) = cleaved.excised_parent_leader_end0 {
                    parent_n_bound = parent_n_bound.max(le.min(aln.p_lo));
                }
            }
            ExpressedLeaderRetention::Absent => {}
        }
        if aln.p_lo > 0 {
            if cleaved.cytosolic_exempt_leader_end0 > 0 {
                parent_n_bound =
                    parent_n_bound.max(cleaved.cytosolic_exempt_leader_end0.min(aln.p_lo));
            }
            if let Some(sp_end0) = predicted_sp_end0(parent_residues) {
                // Monotonic min avoids any boundary cliff under +1..+2 aa SignalP cleavage jitter.
                parent_n_bound = parent_n_bound.max(sp_end0.min(aln.p_lo));
            }
        }
    }
    let slice_p_lo = aln.padded_p_lo.max(parent_n_bound).min(aln.p_lo);

    let mut parent_c_bound = parent_residues.len().saturating_sub(1);
    if let Some(q_c) = cleaved.c_terminus
        && !q_c.is_empty()
        && q_c.len() < parent_residues.len()
    {
        let suffix_start = parent_residues.len() - q_c.len();
        if slices_match_at_least_80_pct(q_c, &parent_residues[suffix_start..]) {
            parent_c_bound = parent_c_bound.min(suffix_start.saturating_sub(1));
        }
    }
    let slice_p_hi = aln.padded_p_hi.min(parent_c_bound).max(aln.p_hi);
    &parent_residues[slice_p_lo..=slice_p_hi]
}

struct WindowGuardEvalArgs<'a> {
    pub(super) centroid_res: &'a [Residue],
    pub(super) window_res: &'a [Residue],
    pub(super) full_chain_len: usize,
    pub(super) residue_map: &'a DomainResidueMap,
    pub(super) starts_at_bio_nterm: bool,
    pub(super) cleaved: CleavedTerminalContext<'a>,
    pub(super) clade_profile: &'a CladeConservationProfile,
    pub(super) contact_positions: &'a [CentroidCol0],
    pub(super) p3d_opt: Option<&'a PrecomputedCluster3d>,
    pub(super) is_exact_vault_member: bool,
    pub(super) has_explicit_reference_parent: bool,
    pub(super) explicit_parent_residues: Option<&'a [Residue]>,
    pub(super) explicit_parent_m1_exemption: Option<InitiatorMet1Exemption>,
    pub(super) best_parent_member_residues: Option<&'a [Residue]>,
    pub(super) domain_cluster_id: Option<ClusterId>,
}

fn project_vetted_cofactor_contacts_to_centroid_cols(
    window_res: &[Residue],
    residue_map: &DomainResidueMap,
    centroid_residues: &[Residue],
    p3d_opt: Option<&PrecomputedCluster3d>,
    vetted_contacts: crate::chain_eval::holo_propagate::VettedCofactorContacts<'_>,
    vetted_primary_metal_atom_contacts: crate::chain_eval::holo_propagate::VettedPrimaryMetalAtomContacts<'_>,
) -> Vec<CentroidCol0> {
    if vetted_contacts.is_empty() && vetted_primary_metal_atom_contacts.is_empty() {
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
        && !vetted_primary_metal_atom_contacts.is_empty()
    {
        let p3d_res = p3d.active_3d_residues();
        let p3d_contacts = vetted_primary_metal_atom_contacts.to_merged_vec();
        if p3d_res != window_res || p3d_contacts.as_slice() != local_contacts.as_slice() {
            projected.extend(project_model_atom_contacts_to_centroid_cols(
                p3d_res,
                centroid_residues,
                &p3d_contacts,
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
    let dssp = p3d.dssp();
    let (hotspots, _) = pvault_3d::compute_spatial_conservation_and_hse(atoms0, None);
    let quality = p3d.quality_track();
    let exp_z = quality.exp_bfactor_z_scores(atoms0.len());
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

fn merge_window_defects(
    acc: &mut Vec<InternalConservationDefect>,
    incoming: Vec<InternalConservationDefect>,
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

/// Closed 1-byte severity cap summarizing internal conservation defects for fitness lockstep
/// (`size_of::<FitnessViolationSeverityCap>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum FitnessViolationSeverityCap {
    #[default]
    None = 0,
    /// Active conserved-column defect: caps `Beneficial` down to `NearlyNeutral`.
    ConservedWarning = 1,
    /// Blocking ultraconserved defect: promotes `effect_class` to `Destabilizing`.
    UltraconservedError = 2,
}

const _: () = assert!(core::mem::size_of::<FitnessViolationSeverityCap>() == 1);

impl FitnessViolationSeverityCap {
    #[inline]
    pub(crate) fn from_defects(defects: &[InternalConservationDefect]) -> Self {
        let mut cap = Self::None;
        for d in defects {
            let tier_cap = match d.severity_tier {
                ViolationSeverityTier::UltraconservedError => Self::UltraconservedError,
                ViolationSeverityTier::ConservativeWarning => Self::ConservedWarning,
                ViolationSeverityTier::CladeDivergenceInfo => Self::None,
            };
            cap = cap.max(tier_cap);
        }
        cap
    }
}

/// Canonical deterministic priority comparator for [`InternalConservationDefect`].
#[must_use]
pub(crate) fn cmp_defect_priority(
    a: &InternalConservationDefect,
    b: &InternalConservationDefect,
) -> std::cmp::Ordering {
    pvault_core::epistasis::cmp_violation_priority_key(
        (
            a.severity_tier,
            a.shannon_entropy_bits,
            a.in_cofactor_contact,
        ),
        (
            b.severity_tier,
            b.shannon_entropy_bits,
            b.in_cofactor_contact,
        ),
    )
    .then_with(|| {
        a.query_pos_1based
            .map_or(u16::MAX, ConstructPos1::get)
            .cmp(&b.query_pos_1based.map_or(u16::MAX, ConstructPos1::get))
    })
    .then_with(|| a.centroid_col_1based.cmp(&b.centroid_col_1based))
    .then_with(|| {
        a.domain_cluster_id
            .map(ClusterId::get)
            .cmp(&b.domain_cluster_id.map(ClusterId::get))
    })
}

pub(super) fn sort_defects_by_priority(defects: &mut [InternalConservationDefect]) {
    defects.sort_by(cmp_defect_priority);
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum FitnessAnchoringMode {
    ExplicitParent,
    Unanchored,
}

impl FitnessAnchoringMode {
    #[inline]
    pub(super) const fn from_explicit(is_explicit: bool) -> Self {
        if is_explicit {
            Self::ExplicitParent
        } else {
            Self::Unanchored
        }
    }

    #[inline]
    pub(super) const fn is_explicit(self) -> bool {
        matches!(self, Self::ExplicitParent)
    }
}

/// Cohesive explicit-anchor fitness severity guard (`INV-W15A-EXPLICIT-ANCHOR-VEP-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct ExplicitFitnessGuard {
    pub(crate) anchoring: FitnessAnchoringMode,
    pub(crate) has_ultraconserved_deletion: bool,
    pub(crate) violation_cap: FitnessViolationSeverityCap,
}

impl ExplicitFitnessGuard {
    #[inline]
    pub(super) fn from_defects(
        has_explicit_reference_parent: bool,
        defects: &[InternalConservationDefect],
    ) -> Self {
        let anchoring = FitnessAnchoringMode::from_explicit(has_explicit_reference_parent);
        let has_ultraconserved_deletion = has_high_confidence_core_deletion(defects, anchoring);
        Self {
            anchoring,
            has_ultraconserved_deletion,
            violation_cap: FitnessViolationSeverityCap::from_defects(defects),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn with_core_deletion_and_cap(
        self,
        has_ultraconserved_deletion: bool,
        violation_cap: FitnessViolationSeverityCap,
    ) -> Self {
        Self {
            anchoring: self.anchoring,
            has_ultraconserved_deletion,
            violation_cap,
        }
    }
}

/// Anchor-scoped high-confidence internal core deletion predicate (`INV-W3B-BURIED-CORE-DELETION-3`,
/// `INV-W15A-EXPLICIT-ANCHOR-VEP-2`). Active strictly for explicitly anchored queries.
#[inline]
pub(crate) fn has_high_confidence_core_deletion(
    defects: &[InternalConservationDefect],
    anchoring: FitnessAnchoringMode,
) -> bool {
    if !anchoring.is_explicit() {
        return false;
    }
    defects.iter().any(|v| {
        v.defect_kind == InternalDefectKind::Deleted
            && v.severity_tier == ViolationSeverityTier::UltraconservedError
    })
}

pub(crate) fn apply_clade_violation_cap_to_fitness_outcome(
    fitness: &mut FitnessEvalOutcome,
    defects: &[InternalConservationDefect],
) {
    let FitnessEvalOutcome::Scored {
        summary,
        verdict,
        reference,
        ..
    } = fitness
    else {
        return;
    };
    let anchoring = FitnessAnchoringMode::from_explicit(!matches!(
        reference.authority(),
        AnchorAuthority::Unanchored
    ));
    if summary.mutated_positions == 0
        && summary.delta_e_total >= -0.05
        && !has_high_confidence_core_deletion(defects, anchoring)
    {
        return;
    }
    match FitnessViolationSeverityCap::from_defects(defects) {
        FitnessViolationSeverityCap::UltraconservedError => {
            let is_3d_only =
                summary.fitness_source == Some(pvault_core::epistasis::FitnessSource::Pvvep3dOnly);
            summary.effect_class = Some(MutationalEffectClass::deleterious_for_struct3d(
                summary.struct3d_delta_e,
                is_3d_only,
            ));
            *verdict = crate::chain_eval::FitnessVerdict::DeleteriousWarning;
        }
        FitnessViolationSeverityCap::ConservedWarning
            if matches!(
                summary.effect_class,
                Some(
                    MutationalEffectClass::FavoredConsensus3d
                        | MutationalEffectClass::MsaFavoredUnmodeled3d
                )
            ) =>
        {
            summary.effect_class = Some(MutationalEffectClass::NearlyNeutral);
        }
        FitnessViolationSeverityCap::None | FitnessViolationSeverityCap::ConservedWarning => {}
    }
}

fn record_multidomain_clade_stats(
    state: &mut MultiDomainEvalState,
    clade_profile: &CladeConservationProfile,
) {
    state.max_domain_neff = state.max_domain_neff.max(clade_profile.neff);
    state.max_domain_cluster_seqs = state
        .max_domain_cluster_seqs
        .max(usize::try_from(clade_profile.total_cluster_seqs).unwrap_or(usize::MAX));
    state.max_domain_matched_seqs = state
        .max_domain_matched_seqs
        .max(usize::try_from(clade_profile.matched_seq_count).unwrap_or(usize::MAX));
    state.any_evaluated = true;
}

fn accumulate_multidomain_window_outcome(
    state: &mut MultiDomainEvalState,
    win_slice: &[Residue],
    centroid_residues: &[Residue],
    has_explicit_parent_slice: bool,
    win_cols_opt: Option<&[Option<CentroidCol0>]>,
    win_defects: Vec<InternalConservationDefect>,
) {
    if has_explicit_parent_slice {
        state.parent_guard_flags.violation_cap = state
            .parent_guard_flags
            .violation_cap
            .max(FitnessViolationSeverityCap::from_defects(&win_defects));
        state.parent_guard_flags.has_ultraconserved_deletion |=
            has_high_confidence_core_deletion(&win_defects, FitnessAnchoringMode::ExplicitParent);
    }
    state.total_aligned_cols +=
        win_cols_opt.map_or(0, |cols| cols.iter().filter(|c| c.is_some()).count());
    let (w_exact, w_denom) =
        compute_window_aligned_identity_counts(win_slice, centroid_residues, win_cols_opt);
    state.total_exact += w_exact;
    state.total_denom += w_denom;
    merge_window_defects(&mut state.merged_defects, win_defects);
}

#[cfg(test)]
pub(crate) fn multidomain_cleaved_exempt_n_cols_for_test(
    target_core: TargetCoreView<'_>,
    residue_map: &DomainResidueMap,
    chain_residues: &[Residue],
    centroid_res: &[Residue],
    cytosolic_exempt_leader_end0: usize,
    first_aligned_c: usize,
) -> usize {
    let scope = resolve_window_terminal_scope(
        target_core,
        residue_map,
        chain_residues,
        cytosolic_exempt_leader_end0,
        None,
        ExpressedLeaderContext::default(),
    );
    compute_centroid_cleaved_exempt_bounds(
        centroid_res,
        scope.cleaved,
        Some(first_aligned_c),
        Some(centroid_res.len().saturating_sub(1)),
    )
    .n_exempt_cols
}

#[inline]
fn resolve_multidomain_excised_parent_leader_end0(
    window_touches_mature_nterm: bool,
    args: &MultidomainWindowEvalInput<'_>,
    explicit_parent_raw_aln: Option<(
        &crate::dto::ResolvedParentChain,
        &super::parent_scope::AlignedExplicitParentSlice,
    )>,
) -> (usize, Option<usize>) {
    if !window_touches_mature_nterm {
        return (0, None);
    }
    let excised = explicit_parent_raw_aln.and_then(|(_, aln)| {
        crate::chain_eval::pvvep::stage2_excised_leader_end0(
            aln.p_lo,
            args.parent_layer2_ctx.and_then(|c| c.predicted_leader),
        )
    });
    let cyto = if args.intent == pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic {
        excised.unwrap_or(0)
    } else {
        0
    };
    (cyto, excised)
}

#[derive(Clone, Copy, Debug)]
struct WindowTerminalScope<'a> {
    starts_at_bio_nterm: bool,
    cleaved: CleavedTerminalContext<'a>,
}

fn resolve_window_terminal_scope<'a>(
    target_core: TargetCoreView<'_>,
    residue_map: &DomainResidueMap,
    chain_residues: &'a [Residue],
    cytosolic_exempt_leader_end0: usize,
    excised_parent_leader_end0: Option<usize>,
    leader_ctx: ExpressedLeaderContext<'a>,
) -> WindowTerminalScope<'a> {
    let (core_s0, core_e0) = target_core.bounds_0based();
    let window_touches_mature_nterm = residue_map.local_to_construct0(0) == Some(core_s0);
    let window_touches_mature_cterm = residue_map
        .domain_len()
        .checked_sub(1)
        .and_then(|last| residue_map.local_to_construct0(last))
        .is_some_and(|c| c + 1 == core_e0);
    let chain_len = chain_residues.len();
    WindowTerminalScope {
        starts_at_bio_nterm: core_s0 == 0 && window_touches_mature_nterm,
        cleaved: CleavedTerminalContext {
            n_terminus: window_touches_mature_nterm
                .then_some(&chain_residues[..core_s0.min(chain_len)]),
            c_terminus: window_touches_mature_cterm
                .then_some(&chain_residues[core_e0.min(chain_len)..]),
            cytosolic_exempt_leader_end0: if window_touches_mature_nterm {
                cytosolic_exempt_leader_end0
            } else {
                0
            },
            excised_parent_leader_end0: window_touches_mature_nterm
                .then_some(excised_parent_leader_end0)
                .flatten(),
            leader_ctx: if window_touches_mature_nterm {
                leader_ctx
            } else {
                ExpressedLeaderContext::default()
            },
        },
    }
}

#[derive(Clone, Copy, Debug)]
struct CentroidCleavedExemptBounds {
    n_exempt_cols: usize,
    c_exempt_cols: usize,
}

fn compute_centroid_cleaved_exempt_bounds(
    centroid_res: &[Residue],
    cleaved: CleavedTerminalContext<'_>,
    first_aligned_c: Option<usize>,
    last_aligned_c: Option<usize>,
) -> CentroidCleavedExemptBounds {
    let centroid_len = centroid_res.len();
    let n_exempt_cols = match (cleaved.n_terminus, first_aligned_c) {
        (Some(q_n), Some(fc)) if fc > 0 => {
            let mut exempt = 0usize;
            if !q_n.is_empty()
                && q_n.len() <= centroid_len
                && slices_match_at_least_80_pct(q_n, &centroid_res[..q_n.len()])
            {
                exempt = exempt.max(q_n.len().min(fc));
            }
            if cleaved.cytosolic_exempt_leader_end0 > 0 {
                exempt = exempt.max(cleaved.cytosolic_exempt_leader_end0.min(fc));
            }
            if let Some(cent_sp_end0) = predicted_sp_end0(centroid_res) {
                exempt = exempt.max(cent_sp_end0.min(fc));
            }
            exempt
        }
        _ => 0,
    };
    let c_exempt_cols = match (cleaved.c_terminus, last_aligned_c) {
        (Some(q_c), Some(lc))
            if !q_c.is_empty()
                && q_c.len() < centroid_len
                && lc + 1 < centroid_len
                && slices_match_at_least_80_pct(q_c, &centroid_res[centroid_len - q_c.len()..]) =>
        {
            q_c.len().min(centroid_len - 1 - lc)
        }
        _ => 0,
    };
    CentroidCleavedExemptBounds {
        n_exempt_cols,
        c_exempt_cols,
    }
}

struct WindowFitnessGuardOutcome {
    defects: Vec<InternalConservationDefect>,
    aligned_cols: Option<Vec<Option<CentroidCol0>>>,
}

impl CentroidCleavedExemptBounds {
    fn is_exempt_deletion(
        self,
        col: usize,
        centroid_len: usize,
        m1_exempt: InitiatorMet1Exemption,
        first_aligned_c: Option<usize>,
        last_aligned_c: Option<usize>,
    ) -> bool {
        let exempt_m1 = m1_exempt.is_exempt() && first_aligned_c.is_some_and(|fc| col < fc);
        let exempt_cleaved_n = self.n_exempt_cols > 0
            && first_aligned_c.is_some_and(|fc| col < fc && col < self.n_exempt_cols);
        let exempt_cleaved_c = self.c_exempt_cols > 0
            && last_aligned_c.is_some_and(|lc| {
                col > lc && col >= centroid_len.saturating_sub(self.c_exempt_cols)
            });
        exempt_m1 || exempt_cleaved_n || exempt_cleaved_c
    }
}

fn map_violation_to_internal_defect(
    v: &pvault_query::reader::ConstructViolation,
    active_map: &DomainResidueMap,
    boundary_anchor: Option<ConstructPos1>,
    args: &WindowGuardEvalArgs<'_>,
) -> InternalConservationDefect {
    let (defect_kind, query_pos_1based) = match v.defect {
        ConstructDefect::Deleted { junction_query_pos } => (
            InternalDefectKind::Deleted,
            junction_query_pos
                .and_then(|qp| active_map.local_to_construct1(qp.as_usize()))
                .or(boundary_anchor),
        ),
        ConstructDefect::Substituted { query_pos, .. } => (
            InternalDefectKind::Substituted,
            active_map.local_to_construct1(query_pos.as_usize()),
        ),
    };
    InternalConservationDefect {
        centroid_col_1based: v.centroid_col.to_1based().get(),
        shannon_entropy_bits: v.shannon_entropy_bits,
        in_cofactor_contact: args.contact_positions.contains(&v.centroid_col),
        defect_kind,
        query_pos_1based,
        severity_tier: v.severity_tier,
        domain_cluster_id: args.domain_cluster_id,
    }
}

fn detect_window_initiator_m1_exemption(args: &WindowGuardEvalArgs<'_>) -> InitiatorMet1Exemption {
    // INV-W12-UNANCHORED-AND-VEP-HONESTY-6: probe synthetic initiator `Met1` exemption
    // against `best_parent_member_residues` AND fall back to `centroid_res` when the matched
    // member is an N-terminally truncated / SP-stripped fragment (e.g., `UPI0002A13999` vs.
    // full-length OmpF centroid `P02931`).
    args.explicit_parent_m1_exemption.unwrap_or_else(|| {
        let member_check =
            args.best_parent_member_residues
                .map_or(InitiatorMet1Exemption::None, |member| {
                    detect_synthetic_initiator_m1_vs_ref(
                        args.window_res,
                        member,
                        args.starts_at_bio_nterm,
                    )
                });
        if member_check.is_exempt() {
            member_check
        } else {
            detect_synthetic_initiator_m1_vs_ref(
                args.window_res,
                args.centroid_res,
                args.starts_at_bio_nterm,
            )
        }
    })
}

/// Cohesive inputs for [`AuditSvc::collect_clustered_single_chain_fitness_guards`].
pub(super) struct ClusteredSingleChainGuardInput<'a> {
    pub(super) input: &'a SingleChainAuditInput<'a>,
    pub(super) target_core: TargetCoreView<'a>,
    pub(super) centroid_residues: &'a [Residue],
    pub(super) clade_profile: &'a CladeConservationProfile,
    pub(super) parent_match: &'a ClusterParentMatch,
    pub(super) is_exact_vault_member: bool,
    pub(super) explicit_cluster_selector: bool,
    pub(super) cytosolic_exempt_leader_end0: usize,
    pub(super) excised_parent_leader_end0: Option<usize>,
    pub(super) expressed_leader_ctx: ExpressedLeaderContext<'a>,
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    /// Evaluates internal single-chain conservation guardrails strictly inside the scar-stripped
    /// [`TargetCoreView`], returning internal defects (for fitness capping & tradeoff signaling)
    /// and full-frame `aligned_query_cols`.
    pub(super) fn collect_clustered_single_chain_fitness_guards(
        spec: &ClusteredSingleChainGuardInput<'_>,
    ) -> (
        Vec<InternalConservationDefect>,
        Option<Vec<Option<CentroidCol0>>>,
    ) {
        let input = spec.input;
        let target_core = spec.target_core;
        let centroid_residues = spec.centroid_residues;
        let clade_profile = spec.clade_profile;
        let parent_match = spec.parent_match;
        let is_exact_vault_member = spec.is_exact_vault_member;
        let explicit_cluster_selector = spec.explicit_cluster_selector;
        let cytosolic_exempt_leader_end0 = spec.cytosolic_exempt_leader_end0;
        let chain = input.chain;
        let spine = input.spine;
        let pre_resolved_3d = spine.pre_resolved_3d.as_deref();
        let (core_s0, core_e0) = target_core.bounds_0based();
        let starts_at_bio_nterm = core_s0 == 0;
        let cleaved = CleavedTerminalContext {
            n_terminus: Some(&chain.residues[..core_s0.min(chain.residues.len())]),
            c_terminus: Some(&chain.residues[core_e0.min(chain.residues.len())..]),
            cytosolic_exempt_leader_end0,
            excised_parent_leader_end0: spec.excised_parent_leader_end0,
            leader_ctx: spec.expressed_leader_ctx,
        };
        let core_res = target_core.residues();
        let core_map = target_core.to_residue_map();
        let explicit_parent_aln = input.explicit_parent.and_then(|parent| {
            align_query_slice_to_explicit_parent(
                core_res,
                &parent.residues,
                None,
                starts_at_bio_nterm,
            )
            .map(|aln| {
                (
                    clamp_explicit_parent_viewport_slice(&parent.residues, &aln, cleaved),
                    aln.initiator_m1_exemption,
                )
            })
        });
        let explicit_parent_slice = explicit_parent_aln.map(|(s, _)| s);
        let explicit_parent_m1_exemption = explicit_parent_aln.map(|(_, ex)| ex);
        let best_parent_member_residues = match parent_match {
            ClusterParentMatch::HighIdentityMember { residues, .. } => Some(residues.as_slice()),
            ClusterParentMatch::ExactMember { .. } | ClusterParentMatch::CentroidOnly { .. } => {
                None
            }
        };
        let projected_contacts = project_vetted_cofactor_contacts_to_centroid_cols(
            core_res,
            &core_map,
            centroid_residues,
            pre_resolved_3d,
            spine.vetted_cofactor_contacts.as_ref(),
            spine.vetted_primary_metal_atom_contacts.as_ref(),
        );
        let mut outcome = Self::collect_window_fitness_guards(&WindowGuardEvalArgs {
            centroid_res: centroid_residues,
            window_res: core_res,
            full_chain_len: chain.residues.len(),
            residue_map: &core_map,
            starts_at_bio_nterm,
            cleaved,
            clade_profile,
            contact_positions: &projected_contacts,
            p3d_opt: pre_resolved_3d,
            is_exact_vault_member,
            has_explicit_reference_parent: explicit_cluster_selector,
            explicit_parent_residues: explicit_parent_slice,
            explicit_parent_m1_exemption,
            best_parent_member_residues,
            domain_cluster_id: None,
        });
        sort_defects_by_priority(&mut outcome.defects);
        let aligned_query_cols =
            expand_window_cols_to_construct(outcome.aligned_cols, &core_map, chain.residues.len());
        (outcome.defects, aligned_query_cols)
    }

    fn resolve_multidomain_window_parent_and_scope<'a>(
        target_core: TargetCoreView<'a>,
        win_slice: &[Residue],
        args: &MultidomainWindowEvalInput<'a>,
    ) -> (
        WindowTerminalScope<'a>,
        Option<(&'a [Residue], InitiatorMet1Exemption)>,
    ) {
        let (core_s0, _) = target_core.bounds_0based();
        let window_touches_mature_nterm = args.residue_map.local_to_construct0(0) == Some(core_s0);
        let starts_at_bio_nterm = core_s0 == 0 && window_touches_mature_nterm;
        let explicit_parent_raw_aln = args.explicit_parent.and_then(|parent| {
            align_query_slice_to_explicit_parent(
                win_slice,
                &parent.residues,
                Some(50),
                starts_at_bio_nterm,
            )
            .map(|aln| (parent, aln))
        });
        let (cytosolic_exempt_leader_end0, excised_parent_leader_end0) =
            resolve_multidomain_excised_parent_leader_end0(
                window_touches_mature_nterm,
                args,
                explicit_parent_raw_aln.as_ref().map(|(p, a)| (*p, a)),
            );
        let term_scope = resolve_window_terminal_scope(
            target_core,
            args.residue_map,
            &args.chain.residues,
            cytosolic_exempt_leader_end0,
            excised_parent_leader_end0,
            args.expressed_leader_ctx,
        );
        let explicit_parent_aln = explicit_parent_raw_aln.map(|(parent, aln)| {
            (
                clamp_explicit_parent_viewport_slice(&parent.residues, &aln, term_scope.cleaved),
                aln.initiator_m1_exemption,
            )
        });
        (term_scope, explicit_parent_aln)
    }

    /// Evaluates a multi-domain cover window strictly within the `TargetCoreView`-clamped
    /// `args.residue_map` (`INV-SEAM-TARGET-CORE-5`), returning aligned columns indexed in
    /// `args.residue_map`'s local coordinate frame.
    pub(super) fn collect_multidomain_window_fitness_guards(
        self,
        state: &mut MultiDomainEvalState,
        target_core: TargetCoreView<'_>,
        args: &MultidomainWindowEvalInput<'_>,
    ) -> Option<Vec<Option<CentroidCol0>>> {
        let (core_s0, core_e0) = target_core.bounds_0based();
        debug_assert!(
            args.residue_map
                .segments()
                .iter()
                .all(|seg| seg.construct_start0 >= core_s0 && seg.construct_end0() <= core_e0),
            "INV-SEAM-TARGET-CORE-5: multidomain fitness-guard map must be clamped inside TargetCoreView"
        );
        let win_residues = args.residue_map.extract_residues(&args.chain.residues);
        let win_slice: &[Residue] = &win_residues;
        let (term_scope, explicit_parent_aln) =
            Self::resolve_multidomain_window_parent_and_scope(target_core, win_slice, args);
        record_multidomain_clade_stats(state, args.clade_profile);
        let parent_match = self.resolve_cluster_parent_match(&ClusterParentMatchSpec {
            cid: args.cluster_id,
            centroid: &args.hoisted.centroid_residues,
            mature_residues: win_slice,
            full_residues: win_slice,
            exact_member_anchor: None,
            hinted_member_sid: None,
            filtered_seqs: args.filtered_seqs,
            starts_at_expressed_pos0: term_scope.starts_at_bio_nterm,
            is_user_explicit_pin: false,
            n_p1_prime_scar: pvault_core::biophysics::NProteaseP1PrimeScar::None,
        });
        let best_parent_member_residues = match &parent_match {
            ClusterParentMatch::HighIdentityMember { residues, .. } => Some(residues.as_slice()),
            ClusterParentMatch::ExactMember { .. } | ClusterParentMatch::CentroidOnly { .. } => {
                None
            }
        };
        let projected_contacts = project_vetted_cofactor_contacts_to_centroid_cols(
            win_slice,
            args.residue_map,
            &args.hoisted.centroid_residues,
            args.p3d_opt,
            args.vetted_contacts,
            if args.is_primary {
                args.vetted_primary_metal_atom_contacts
            } else {
                crate::chain_eval::holo_propagate::VettedPrimaryMetalAtomContacts::empty()
            },
        );
        let outcome = Self::collect_window_fitness_guards(&WindowGuardEvalArgs {
            centroid_res: &args.hoisted.centroid_residues,
            window_res: win_slice,
            full_chain_len: args.chain.residues.len(),
            residue_map: args.residue_map,
            starts_at_bio_nterm: term_scope.starts_at_bio_nterm,
            cleaved: term_scope.cleaved,
            clade_profile: args.clade_profile,
            contact_positions: &projected_contacts,
            p3d_opt: args.p3d_opt,
            is_exact_vault_member: parent_match.is_exact(),
            has_explicit_reference_parent: args.has_explicit_reference_parent,
            explicit_parent_residues: explicit_parent_aln.map(|(s, _)| s),
            explicit_parent_m1_exemption: explicit_parent_aln.map(|(_, ex)| ex),
            best_parent_member_residues,
            domain_cluster_id: (!args.is_primary).then_some(args.cluster_id),
        });
        if let Some(ref cols) = outcome.aligned_cols {
            debug_assert_eq!(cols.len(), args.residue_map.domain_len());
        }
        accumulate_multidomain_window_outcome(
            state,
            win_slice,
            &args.hoisted.centroid_residues,
            explicit_parent_aln.is_some(),
            outcome.aligned_cols.as_deref(),
            outcome.defects,
        );
        outcome.aligned_cols
    }

    fn collect_window_fitness_guards(args: &WindowGuardEvalArgs<'_>) -> WindowFitnessGuardOutcome {
        let m1_exempt = detect_window_initiator_m1_exemption(args);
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
            return WindowFitnessGuardOutcome {
                defects: Vec::new(),
                aligned_cols: None,
            };
        };
        let boundary_anchor = args
            .residue_map
            .local_to_construct1(0)
            .filter(|&p| p.get() > 1);
        let first_aligned_c = eval
            .envelope
            .anchored_centroid_span
            .map(pvault_core::types::CentroidColSpan0::start_usize);
        let last_aligned_c = eval
            .envelope
            .anchored_centroid_span
            .map(|span| span.end_usize() - 1);
        let centroid_len = args.centroid_res.len();
        let exempt_bounds = compute_centroid_cleaved_exempt_bounds(
            args.centroid_res,
            args.cleaved,
            first_aligned_c,
            last_aligned_c,
        );
        let defects = eval
            .violations
            .into_iter()
            .filter(|v| {
                !matches!(v.defect, ConstructDefect::Deleted { .. })
                    || !exempt_bounds.is_exempt_deletion(
                        v.centroid_col.as_usize(),
                        centroid_len,
                        m1_exempt,
                        first_aligned_c,
                        last_aligned_c,
                    )
            })
            .take(16)
            .map(|v| map_violation_to_internal_defect(&v, active_map, boundary_anchor, args))
            .collect();
        let aligned_query_cols = if m1_exempt.is_exempt() {
            let mut full_cols = Vec::with_capacity(eval.query_to_centroid_col.len() + 1);
            full_cols.push(None);
            full_cols.extend(eval.query_to_centroid_col);
            full_cols
        } else {
            eval.query_to_centroid_col
        };
        WindowFitnessGuardOutcome {
            defects,
            aligned_cols: Some(aligned_query_cols),
        }
    }
}
