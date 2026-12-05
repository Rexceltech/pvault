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
    InitiatorMet1Exemption, align_query_slice_to_explicit_parent,
    detect_synthetic_initiator_m1_vs_ref, drop_leading_residue_from_map,
};
use super::stage2_eval::{MultiDomainEvalState, MultidomainWindowEvalInput};
use crate::chain_eval::SingleChainAuditInput;
use crate::chain_eval::frames::TargetCoreView;
use crate::chain_eval::outcomes::FitnessEvalOutcome;
use crate::structural_model::DomainResidueMap;
use pvault_core::epistasis::MutationalEffectClass;
use pvault_core::types::{CentroidCol0, ClusterId, ConstructDefect, ConstructPos1, Residue};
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

struct WindowGuardEvalArgs<'a> {
    pub(super) centroid_res: &'a [Residue],
    pub(super) window_res: &'a [Residue],
    pub(super) full_chain_len: usize,
    pub(super) residue_map: &'a DomainResidueMap,
    pub(super) starts_at_bio_nterm: bool,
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
        let p3d_contacts = vetted_primary_metal_atom_contacts.as_slice();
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

#[derive(Copy, Clone)]
pub(crate) struct FitnessUnanchoredGuard {
    pub(crate) anchoring: FitnessAnchoringMode,
    pub(crate) has_unanchored_impossible_site: bool,
    pub(crate) has_unanchored_ultraconserved_deletion: bool,
    pub(crate) violation_cap: FitnessViolationSeverityCap,
}

impl FitnessUnanchoredGuard {
    #[inline]
    pub(super) fn from_defects(
        has_explicit_reference_parent: bool,
        has_unanchored_impossible_site: bool,
        defects: &[InternalConservationDefect],
    ) -> Self {
        let anchoring = FitnessAnchoringMode::from_explicit(has_explicit_reference_parent);
        Self {
            anchoring,
            has_unanchored_impossible_site,
            has_unanchored_ultraconserved_deletion: has_high_confidence_core_deletion(
                defects, anchoring,
            ),
            violation_cap: FitnessViolationSeverityCap::from_defects(defects),
        }
    }
}

/// Anchor-scoped high-confidence internal core deletion predicate (`INV-W3B-BURIED-CORE-DELETION-3`,
/// `INV-COF-SSOT-UNANCHORED-2`).
#[inline]
pub(crate) fn has_high_confidence_core_deletion(
    defects: &[InternalConservationDefect],
    anchoring: FitnessAnchoringMode,
) -> bool {
    defects.iter().any(|v| {
        v.defect_kind == InternalDefectKind::Deleted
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

pub(crate) fn apply_clade_violation_cap_to_fitness_outcome(
    fitness: &mut FitnessEvalOutcome,
    defects: &[InternalConservationDefect],
) {
    let FitnessEvalOutcome::Scored {
        summary, verdict, ..
    } = fitness
    else {
        return;
    };
    match FitnessViolationSeverityCap::from_defects(defects) {
        FitnessViolationSeverityCap::UltraconservedError => {
            let is_mpnn_only =
                summary.fitness_source == Some(pvault_core::epistasis::FitnessSource::Mpnn3dOnly);
            summary.effect_class = Some(MutationalEffectClass::deleterious_for_mpnn(
                summary.mpnn_3d_delta_e,
                is_mpnn_only,
            ));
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
    win_impossible: bool,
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
    state.any_unanchored_impossible_site |= win_impossible;
    state.total_aligned_cols +=
        win_cols_opt.map_or(0, |cols| cols.iter().filter(|c| c.is_some()).count());
    let (w_exact, w_denom) =
        compute_window_aligned_identity_counts(win_slice, centroid_residues, win_cols_opt);
    state.total_exact += w_exact;
    state.total_denom += w_denom;
    merge_window_defects(&mut state.merged_defects, win_defects);
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    /// Evaluates internal single-chain conservation guardrails strictly inside the scar-stripped
    /// [`TargetCoreView`], returning internal defects (for fitness capping & tradeoff signaling),
    /// full-frame `aligned_query_cols`, and `has_unanchored_impossible_site`.
    pub(super) fn collect_clustered_single_chain_fitness_guards(
        input: &SingleChainAuditInput<'_>,
        target_core: TargetCoreView<'_>,
        centroid_residues: &[Residue],
        clade_profile: &CladeConservationProfile,
        parent_match: &ClusterParentMatch,
        is_exact_vault_member: bool,
        explicit_cluster_selector: bool,
    ) -> (
        Vec<InternalConservationDefect>,
        Option<Vec<Option<CentroidCol0>>>,
        bool,
    ) {
        let chain = input.chain;
        let spine = input.spine;
        let pre_resolved_3d = spine.pre_resolved_3d.as_deref();
        let core_res = target_core.residues();
        let core_map = target_core.to_residue_map();
        let explicit_parent_aln = input.explicit_parent.and_then(|parent| {
            align_query_slice_to_explicit_parent(core_res, &parent.residues, None, true).map(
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
        let projected_contacts = project_vetted_cofactor_contacts_to_centroid_cols(
            core_res,
            &core_map,
            centroid_residues,
            pre_resolved_3d,
            spine.vetted_cofactor_contacts.as_ref(),
            spine.vetted_primary_metal_atom_contacts.as_ref(),
        );
        let (mut defects, core_cols_opt, has_unanchored_impossible_site) =
            Self::collect_window_fitness_guards(&WindowGuardEvalArgs {
                centroid_res: centroid_residues,
                window_res: core_res,
                full_chain_len: chain.residues.len(),
                residue_map: &core_map,
                starts_at_bio_nterm: true,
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
        sort_defects_by_priority(&mut defects);
        let aligned_query_cols =
            expand_window_cols_to_construct(core_cols_opt, &core_map, chain.residues.len());
        (defects, aligned_query_cols, has_unanchored_impossible_site)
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
        let starts_at_bio_nterm = args.residue_map.local_to_construct0(0) == Some(core_s0);
        record_multidomain_clade_stats(state, args.clade_profile);

        let parent_match = self.resolve_cluster_parent_match(&ClusterParentMatchSpec {
            cid: args.cluster_id,
            centroid: &args.hoisted.centroid_residues,
            mature_residues: win_slice,
            full_residues: win_slice,
            exact_member_anchor: None,
            hinted_member_sid: None,
            filtered_seqs: args.filtered_seqs,
            starts_at_expressed_pos0: starts_at_bio_nterm,
            is_user_explicit_pin: false,
            n_p1_prime_scar: pvault_core::biophysics::NProteaseP1PrimeScar::None,
        });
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
                starts_at_bio_nterm,
            )
            .map(|aln| {
                (
                    &parent.residues[aln.padded_p_lo..=aln.padded_p_hi],
                    aln.initiator_m1_exemption,
                )
            })
        });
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
        let (win_defects, win_cols_opt, win_impossible) =
            Self::collect_window_fitness_guards(&WindowGuardEvalArgs {
                centroid_res: &args.hoisted.centroid_residues,
                window_res: win_slice,
                full_chain_len: args.chain.residues.len(),
                residue_map: args.residue_map,
                starts_at_bio_nterm,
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
        if let Some(ref cols) = win_cols_opt {
            debug_assert_eq!(cols.len(), args.residue_map.domain_len());
        }
        accumulate_multidomain_window_outcome(
            state,
            win_slice,
            &args.hoisted.centroid_residues,
            explicit_parent_aln.is_some(),
            win_impossible,
            win_cols_opt.as_deref(),
            win_defects,
        );
        win_cols_opt
    }

    fn collect_window_fitness_guards(
        args: &WindowGuardEvalArgs<'_>,
    ) -> (
        Vec<InternalConservationDefect>,
        Option<Vec<Option<CentroidCol0>>>,
        bool,
    ) {
        let m1_exempt = args.explicit_parent_m1_exemption.unwrap_or_else(|| {
            detect_synthetic_initiator_m1_vs_ref(
                args.window_res,
                args.best_parent_member_residues
                    .unwrap_or(args.centroid_res),
                args.starts_at_bio_nterm,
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
        let boundary_anchor = args
            .residue_map
            .local_to_construct1(0)
            .filter(|&p| p.get() > 1);
        let first_aligned_c = eval.envelope.anchored_centroid_span.map(|(fc, _)| fc);
        let defects = eval
            .violations
            .into_iter()
            .filter(|v| {
                !(m1_exempt.is_exempt()
                    && matches!(v.defect, ConstructDefect::Deleted { .. })
                    && first_aligned_c.is_some_and(|fc| v.centroid_col.as_usize() < fc))
            })
            .take(16)
            .map(|v| {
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
            defects,
            Some(aligned_query_cols),
            has_unanchored_impossible_site,
        )
    }
}
