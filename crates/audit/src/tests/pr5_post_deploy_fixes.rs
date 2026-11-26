//! Regression tests for PR 5 post-deploy Construct Audit fixes:
//! 1. `CladeEvalOutcome::has_confirmed_active_site_defect` strictly requires escalated
//!    `UltraconservedError` or cofactor `ConservativeWarning` (never `CladeDivergenceInfo`).
//! 2. `apply_fitness_effect_class_lockstep` caps `Beneficial` to `NearlyNeutral` under active
//!    `CONSERVED_COLUMN_VIOLATION` warnings (`Mpro C145A` `ProteinMPNN` sign-inversion safety).
//! 3. `domak_3d::evaluate_domain_completeness_domak_3d` catches strictly interior buried
//!    secondary-structure core deletions (`>= 8 aa`, `>= 18` severed native Cα contacts) while
//!    leaving intact folds as `Complete`.

use crate::chain_eval::{
    CladeAlignmentStats, CladeEvalOutcome, DomainCompleteness, DomainScopedFitnessGuards,
    FitnessAnchoringMode, FitnessUnanchoredGuard, FitnessViolationSeverityCap,
    MultiDomainFitnessAccumulator, MultiDomainFitnessInput, build_multidomain_fitness_outcome,
};
use crate::domak_3d::{Domak3dInput, evaluate_domain_completeness_domak_3d};
use crate::dto::{ConstructColumnViolationDto, ConstructDefectKind};
use pvault_3d::PerResidue3dQuality;
use pvault_3d::nerf::{BackboneResidueAtoms, synthesize_ideal_backbone};
use pvault_core::epistasis::{ConstructFitnessSummary, FitnessSource, MutationalEffectClass};
use pvault_core::types::{CentroidCol1, ConstructPos0, ConstructPos1, Residue};
use pvault_query::reader::ViolationSeverityTier;

fn mk_cofactor_violation(tier: ViolationSeverityTier) -> ConstructColumnViolationDto {
    ConstructColumnViolationDto {
        centroid_col_1based: CentroidCol1::new(151).expect("col 151"),
        query_pos_1based: ConstructPos1::new(150),
        conserved_residue: "C".to_owned(),
        actual_residue: Some("S".to_owned()),
        defect_kind: ConstructDefectKind::Substituted,
        shannon_entropy_bits: 0.32,
        clade_occupancy: 0.857,
        severity_tier: tier,
        in_cofactor_contact: true,
        domain_attribution: None,
    }
}

#[test]
fn pr5_has_confirmed_active_site_defect_excludes_clade_divergence_info() {
    let stats = CladeAlignmentStats {
        aligned_cols: 190,
        aligned_pct_id: 96.0,
        cluster_homologs: 1559,
        aligned_homologs: 1559,
        aligned_neff: 181.9,
    };

    let info_only = CladeEvalOutcome::from_alignment(
        stats,
        vec![mk_cofactor_violation(
            ViolationSeverityTier::CladeDivergenceInfo,
        )],
    );
    assert!(
        !info_only.has_confirmed_active_site_defect(),
        "CladeDivergenceInfo at a cofactor site must NEVER trigger 'confirmed violation above' skip prose"
    );

    let warn_cof = CladeEvalOutcome::from_alignment(
        stats,
        vec![mk_cofactor_violation(
            ViolationSeverityTier::ConservativeWarning,
        )],
    );
    assert!(warn_cof.has_confirmed_active_site_defect());

    let err_cof = CladeEvalOutcome::from_alignment(
        stats,
        vec![mk_cofactor_violation(
            ViolationSeverityTier::UltraconservedError,
        )],
    );
    assert!(err_cof.has_confirmed_active_site_defect());
}

#[test]
fn pr5_conserved_warning_caps_beneficial_effect_class_to_nearly_neutral() {
    let make_acc = || {
        let mut acc = MultiDomainFitnessAccumulator::default();
        acc.push(&ConstructFitnessSummary {
            mutated_positions: 1,
            delta_e_indep: 0.20,
            delta_e_epistatic: 0.40,
            delta_e_total: 0.60,
            effect_class: Some(MutationalEffectClass::Beneficial),
            reference_accession: Some("6LU7_A".to_owned()),
            reference_pct_id: 99.7,
            mpnn_3d_delta_e: Some(1.57),
            fitness_source: Some(FitnessSource::MsaPlusMpnn3d),
            fitness_scope: None,
            unscored_out_of_domain_positions: Vec::new(),
        });
        acc
    };
    let mk_input = |has_conserved_warning: bool| MultiDomainFitnessInput {
        any_evaluated: true,
        max_domain_neff: 45.0,
        aligned_pct_id: 99.7,
        mature_len: 306,
        mature_fitness_aligned_cols: 306,
        scored_span: pvault_core::types::ConstructSpan1::from_raw_1based(1, 306),
        unaudited_segments: &[],
        scope_guards: DomainScopedFitnessGuards::default(),
        primary_centroid_acc: Some("6LU7_A".to_owned()),
        acc_fitness: make_acc(),
        unanchored_guard: FitnessUnanchoredGuard {
            anchoring: FitnessAnchoringMode::ExplicitParent,
            violation_cap: if has_conserved_warning {
                FitnessViolationSeverityCap::ConservedWarning
            } else {
                FitnessViolationSeverityCap::None
            },
            has_unanchored_impossible_site: false,
            has_unanchored_ultraconserved_deletion: false,
        },
        explicit_parent: None,
        mature_view: None,
        parent_exact: 0,
        parent_denom: 0,
        parent_scored_cols: 0,
        parent_scored_span: None,
    };

    let capped = build_multidomain_fitness_outcome(mk_input(true));
    assert_eq!(
        capped.scored().and_then(|f| f.effect_class),
        Some(MutationalEffectClass::NearlyNeutral),
        "Active CONSERVED_COLUMN_VIOLATION warning must cap Beneficial down to NearlyNeutral"
    );

    let uncapped = build_multidomain_fitness_outcome(mk_input(false));
    assert_eq!(
        uncapped.scored().and_then(|f| f.effect_class),
        Some(MutationalEffectClass::Beneficial),
        "Without conserved warning, positive ΔE preserves Beneficial"
    );
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Synthetic helix bundle coordinates (n <= 100) fit losslessly in f32 mantissa"
)]
fn build_compact_helix_bundle(n: usize) -> (Vec<Residue>, Vec<BackboneResidueAtoms>) {
    use core::f32::consts::PI;
    let seq = vec![Residue::A; n];
    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); n];
    let mut atoms = synthesize_ideal_backbone(&seq, &angles);
    let seg = 25usize;
    for s in 0..(n / seg) {
        let lo = s * seg;
        let hi = (lo + seg).min(n);
        let ox = ((s % 2) as f32) * 5.2;
        let oy = ((s / 2) as f32) * 5.2;
        let base = atoms[lo].ca;
        let dx = ox - base[0];
        let dy = oy - base[1];
        let dz = -base[2];
        let shift = |p: [f32; 3]| [p[0] + dx, p[1] + dy, p[2] + dz];
        for atom in &mut atoms[lo..hi] {
            atom.n = shift(atom.n);
            atom.ca = shift(atom.ca);
            atom.c = shift(atom.c);
            atom.o = shift(atom.o);
            atom.cb = shift(atom.cb);
        }
    }
    (seq, atoms)
}

#[test]
fn pr5_internal_buried_ss_core_deletion_triggers_truncated_fold_while_intact_passes() {
    let n = 100usize;
    let (seq, atoms) = build_compact_helix_bundle(n);
    let plddts = vec![92u8; n];
    let quality = PerResidue3dQuality::PredictedPlddt(&plddts);

    let intact_map: Vec<Option<ConstructPos0>> =
        (0..n).map(ConstructPos0::try_from_usize).collect();
    assert_eq!(
        evaluate_domain_completeness_domak_3d(&Domak3dInput {
            atoms: &atoms,
            residues: Some(&seq),
            quality,
            gap_runs: &[],
            atom_to_construct: &intact_map,
            construct_len: n,
            construct_residues: Some(&seq),
        }),
        DomainCompleteness::Complete
    );

    let mut del_map: Vec<Option<ConstructPos0>> = Vec::with_capacity(n);
    let mut del_seq: Vec<Residue> = Vec::with_capacity(n - 10);
    let mut q = 0usize;
    for (i, &res) in seq.iter().enumerate() {
        if (30..40).contains(&i) {
            del_map.push(None);
        } else {
            del_map.push(ConstructPos0::try_from_usize(q));
            del_seq.push(res);
            q += 1;
        }
    }
    let comp = evaluate_domain_completeness_domak_3d(&Domak3dInput {
        atoms: &atoms,
        residues: Some(&seq),
        quality,
        gap_runs: &[],
        atom_to_construct: &del_map,
        construct_len: del_seq.len(),
        construct_residues: Some(&del_seq),
    });
    assert!(
        matches!(comp, DomainCompleteness::TruncatedFold { .. }),
        "Internal 10-aa buried core helix deletion must trigger TruncatedFold even at 90% domain coverage, got {comp:?}"
    );

    // Same-length divergent segment (0 net residues deleted, atoms 30..40 unmapped but q advances
    // across 30..40) MUST stay Complete (zero FP on divergent paralog helices / CDRs).
    let mut divergent_map: Vec<Option<ConstructPos0>> = Vec::with_capacity(n);
    for i in 0..n {
        if (30..40).contains(&i) {
            divergent_map.push(None);
        } else {
            divergent_map.push(ConstructPos0::try_from_usize(i));
        }
    }
    assert_eq!(
        evaluate_domain_completeness_domak_3d(&Domak3dInput {
            atoms: &atoms,
            residues: Some(&seq),
            quality,
            gap_runs: &[],
            atom_to_construct: &divergent_map,
            construct_len: n,
            construct_residues: Some(&seq),
        }),
        DomainCompleteness::Complete,
        "Same-length unaligned divergent segment must NOT trigger TruncatedFold"
    );

    // Distant homolog template (< 85% identity on mapped atoms) MUST stay Complete on a 10-aa indel.
    let low_id_seq = vec![Residue::L; del_seq.len()];
    assert_eq!(
        evaluate_domain_completeness_domak_3d(&Domak3dInput {
            atoms: &atoms,
            residues: Some(&seq),
            quality,
            gap_runs: &[],
            atom_to_construct: &del_map,
            construct_len: low_id_seq.len(),
            construct_residues: Some(&low_id_seq),
        }),
        DomainCompleteness::Complete,
        "Distant <85%-ID homolog template must NOT trigger internal single-element TruncatedFold"
    );
}
