//! Scar-Free Clade Conservation & Column Violation Scanning (`pvault_audit::chain_eval::clade_violations`).
//!
//! Extracted from `domain_cover.rs` (`INV-SEAM-TARGET-CORE-5`, `INV-SEAM-MODULAR-HYGIENE-6`) so
//! both single-chain and multi-domain clade conservation / column-violation scanners strictly
//! accept [`TargetCoreView`] (post-cleavage, scar-stripped biological core), making pre-cleavage
//! affinity tag or protease scar leakage (`DDDDK`, `IEGR`, `TEV`, `HRV-3C`, `Thrombin`, `SUMO`)
//! into `violations[]` unrepresentable by construction.

use super::SingleChainAuditInput;
use super::domain_cover::{
    ClusterParentMatch, ClusterParentMatchSpec, InitiatorMet1Exemption, MultiDomainEvalState,
    MultidomainWindowEvalInput, align_query_slice_to_explicit_parent,
    compute_window_aligned_identity_counts, detect_synthetic_initiator_m1_vs_ref,
    drop_leading_residue_from_map, expand_window_cols_to_construct,
};
use super::frames::TargetCoreView;
use crate::chain_eval::outcomes::FitnessEvalOutcome;
use crate::dto::{ConstructColumnViolationDto, ConstructDefectKind, DomainAttributionDto};
use crate::structural_model::DomainResidueMap;
use pvault_core::epistasis::MutationalEffectClass;
use pvault_core::types::{CentroidCol0, ConstructDefect, ConstructPos1, Residue};
use pvault_query::reader::{
    Centroid3dCoreState, CladeConservationProfile, ConstructViolationEvalSpec,
    ViolationSeverityTier, evaluate_construct_domain_violations_with_3d_core,
    project_model_atom_contacts_to_centroid_cols, project_model_atom_core_states_to_centroid_cols,
};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;

pub(super) struct WindowViolationEvalArgs<'a> {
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
    pub(super) domain_attribution: Option<&'a DomainAttributionDto>,
}

/// Projects vetted holo cofactor contacts onto `0-based` centroid columns by unioning
/// construct-frame `vetted_contacts` (mapped into domain-local space via `residue_map`) with
/// direct-primary model-atom `vetted_primary_atom_contacts` (preserving indel fidelity on deleted
/// direct-primary pocket residues, `INV-COF-SSOT-1`, `INV-STAGE23-DOMAIN-MAP-TOTALITY`).
pub(super) fn project_vetted_cofactor_contacts_to_centroid_cols(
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

pub(super) fn merge_window_violations(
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
    pub(super) fn from_violations(violations: &[ConstructColumnViolationDto]) -> Self {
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

pub(super) fn sort_construct_violations_by_priority(
    violations: &mut [ConstructColumnViolationDto],
) {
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
    pub(super) fn from_violations(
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

pub(super) fn apply_clade_violation_cap_to_fitness_outcome(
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
    win_viols: Vec<ConstructColumnViolationDto>,
) {
    if has_explicit_parent_slice {
        state.parent_guard_flags.violation_cap = state
            .parent_guard_flags
            .violation_cap
            .max(FitnessViolationSeverityCap::from_violations(&win_viols));
        state.parent_guard_flags.has_ultraconserved_deletion |=
            has_high_confidence_core_deletion(&win_viols, FitnessAnchoringMode::ExplicitParent);
    }
    state.any_unanchored_impossible_site |= win_impossible;
    state.total_aligned_cols +=
        win_cols_opt.map_or(0, |cols| cols.iter().filter(|c| c.is_some()).count());
    let (w_exact, w_denom) =
        compute_window_aligned_identity_counts(win_slice, centroid_residues, win_cols_opt);
    state.total_exact += w_exact;
    state.total_denom += w_denom;
    merge_window_violations(&mut state.merged_violations, win_viols);
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    /// Evaluates single-chain clade conservation and column violations strictly inside the
    /// scar-stripped [`TargetCoreView`], expanding `aligned_query_cols` back to full eval-frame
    /// length (`eval_in.chain.residues.len()`) so downstream alignment/fitness indexing stays
    /// invariant while pre-cleavage affinity tags and protease scars (`DDDDK`, `IEGR`, `TEV`,
    /// `HRV-3C`, `Thrombin`, `SUMO`) can never leak into `violations[]` (`INV-SEAM-TARGET-CORE-5`).
    pub(super) fn collect_clustered_single_chain_violations(
        input: &SingleChainAuditInput<'_>,
        target_core: TargetCoreView<'_>,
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
            spine.vetted_primary_atom_contacts.as_ref(),
        );
        let (mut violations, core_cols_opt, has_unanchored_impossible_site) =
            Self::collect_window_column_violations(&WindowViolationEvalArgs {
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
                domain_attribution: None,
            });
        sort_construct_violations_by_priority(&mut violations);
        let aligned_query_cols =
            expand_window_cols_to_construct(core_cols_opt, &core_map, chain.residues.len());
        (
            violations,
            aligned_query_cols,
            has_unanchored_impossible_site,
        )
    }

    /// Evaluates a multi-domain cover window strictly within the `TargetCoreView`-clamped
    /// `args.residue_map` (`INV-SEAM-TARGET-CORE-5`), returning aligned columns indexed in
    /// `args.residue_map`'s local coordinate frame (`len == args.residue_map.domain_len()`).
    pub(super) fn collect_multidomain_window_violations(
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
            "INV-SEAM-TARGET-CORE-5: multidomain violation map must be clamped inside TargetCoreView"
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
                starts_at_bio_nterm,
                clade_profile: args.clade_profile,
                contact_positions: &projected_contacts,
                p3d_opt: args.p3d_opt,
                is_exact_vault_member: parent_match.is_exact(),
                has_explicit_reference_parent: args.has_explicit_reference_parent,
                explicit_parent_residues: explicit_parent_aln.map(|(s, _)| s),
                explicit_parent_m1_exemption: explicit_parent_aln.map(|(_, ex)| ex),
                best_parent_member_residues,
                domain_attribution: args.domain_attribution.as_ref(),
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
            win_viols,
        );
        win_cols_opt
    }

    pub(super) fn collect_window_column_violations(
        args: &WindowViolationEvalArgs<'_>,
    ) -> (
        Vec<ConstructColumnViolationDto>,
        Option<Vec<Option<CentroidCol0>>>,
        bool,
    ) {
        // Strict reference-anchor precedence (`INV-AUDIT-SYNTHETIC-M1-EXEMPT-4`): when an
        // explicit `--parent` aligned, exemption is determined exclusively against full
        // `parent.residues`; otherwise against `best_parent_member_residues.unwrap_or(centroid)`.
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
                        Some(actual),
                    ),
                };
                ConstructColumnViolationDto {
                    centroid_col_1based: v.centroid_col.to_1based(),
                    conserved_residue: v.conserved_residue,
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
