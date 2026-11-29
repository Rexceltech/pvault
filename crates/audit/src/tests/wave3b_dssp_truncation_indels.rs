//! Wave 3B Unit & End-to-End Audit Tests:
//! 1. 3D Kabsch-Sander (1983) DSSP Terminal Boundary Cut & Severed-Fold Detection
//! 2. 3D DSSP + Hamelryck (2005) HSE-up + Clade Occupancy Buried Core Deletion Detection
//! 3. Vault-Aware `'uniref30_2601'` Retry Hint Cleanup (`INV-W3B-VAULT-AWARE-HINT-4`)

use super::super::chain_eval::{
    ChainAuditExecutionMode, CladeEvalOutcome, LinkerEvalOutcome, RescueTrackOutcome,
    SurfaceCysEval,
};
use super::super::diagnostics::{AuditedSlice, OrthologComplexContext, emit_slice_diagnostics};
use super::super::surface_and_rescue::{ProssRescueAbstention, SerpRescueAbstention};
use super::super::*;
use super::fixtures::{derive_test_biology_class, make_minimal_chain_dto};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticSeverity, DsspTerminalCutEvidence,
    DsspTerminusCut, MembraneNTermTopology,
};
use pvault_core::types::{Residue, SecondaryStructure};

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn run_diag_input(
    chain: &ChainViabilityDto,
    vault_name: Option<&str>,
    clade_outcome: &CladeEvalOutcome,
    pross_abstention: Option<ProssRescueAbstention>,
    include_rescue: bool,
) -> Vec<ConstructDiagnosticItemDto> {
    let pross_outcome = if !include_rescue {
        RescueTrackOutcome::NotRequested
    } else if let Some(abs) = pross_abstention {
        RescueTrackOutcome::Skipped(abs)
    } else if chain.surface_audit.is_none() {
        RescueTrackOutcome::Skipped(ProssRescueAbstention::NoLinked3d)
    } else {
        RescueTrackOutcome::NoneNeeded
    };
    let serp_outcome = if !include_rescue {
        RescueTrackOutcome::NotRequested
    } else if chain.surface_audit.is_none() {
        RescueTrackOutcome::Skipped(SerpRescueAbstention::NoLinked3d)
    } else {
        RescueTrackOutcome::NoneNeeded
    };
    let surface_cys_eval = SurfaceCysEval::from_surface_audit(
        chain.surface_audit.as_ref(),
        ConstructCompartmentIntent::Cytosolic,
        &chain.cofactors,
    );
    let linker_eval = LinkerEvalOutcome::from_domains_and_linkers(
        &chain.domains,
        chain.inter_domain_linkers.clone(),
    );
    emit_slice_diagnostics(&AuditedSlice {
        chain,
        vault_name,
        execution_mode: ChainAuditExecutionMode::FullProtein,
        policy: crate::AuditPolicyContext::new(
            ConstructCompartmentIntent::Cytosolic,
            pvault_core::biophysics::ExpressionHost::Auto,
            false,
            false,
        ),
        stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
        ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
        biology: derive_test_biology_class(chain),
        liability_motifs: &[],
        nglyc_sites: &[],
        selenocysteine_positions: &[],
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        post_sp_cys_count: chain.cys_count,
        clade_outcome,
        fitness_outcome: &crate::chain_eval::FitnessEvalOutcome::NotApplicable,
        pross_outcome: &pross_outcome,
        serp_outcome: &serp_outcome,
        surface_cys_eval: &surface_cys_eval,
        domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
        linker_eval: &linker_eval,
        crop_decision: &crate::CropDecision::NotNeeded,
        suite_flags: crate::diagnostics::AuditSuiteRequestFlags::default(),
        slice_kind: crate::diagnostics::SliceKind::FullConstruct,
        pyrrolysine_positions: &[],
        bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
        organelle_outcome: crate::chain_eval::OrganelleTargetingOutcome::NotApplicable,
        one_d_ctx: crate::diagnostics::OneDDiagnosticsContext::default(),
    })
}

#[test]
fn wave3b_vault_aware_retry_hints_omit_uniref30_when_active_vault_is_uniref30() {
    let residues = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let mut chain = make_minimal_chain_dto(&residues);
    chain.surface_audit = Some(ChainSurfaceAuditDto::default());

    let shallow_status = CladeEvalOutcome::ShallowClade {
        cluster_homologs: 1,
        aligned_homologs: 1,
        neff: 1.0,
        aligned_pct_id: 95.0,
        reason: crate::chain_eval::ShallowCladeReason::SingletonOrLowNeff,
    };
    let shallow_pross = Some(ProssRescueAbstention::ShallowClade {
        clade_neff: 2.1,
        sampled_rows: 3,
    });
    let orphan_pross = Some(ProssRescueAbstention::OrphanNoCluster);

    // 1. Active vault is `uniref30_2601` (bare, uppercase, or full path with `.pvault`):
    //    MUST NEVER emit self-contradictory "retry against a deeper vault such as 'uniref30_2601'".
    for vault in [
        Some("uniref30_2601"),
        Some("UNIREF30_2601"),
        Some("/data/uniref30_2601.pvault"),
    ] {
        let diags_shallow = run_diag_input(&chain, vault, &shallow_status, shallow_pross, true);
        let clade_msg = &diags_shallow
            .iter()
            .find(|d| d.code.as_str() == "CLADE_CONSERVATION_SKIPPED")
            .expect("CLADE_CONSERVATION_SKIPPED")
            .message;
        assert!(
            !clade_msg.contains("uniref30_2601"),
            "vault={vault:?} must omit uniref30_2601 retry hint: {clade_msg}"
        );
        let pross_shallow_msg = &diags_shallow
            .iter()
            .find(|d| d.code.as_str() == "PROSS_RESCUE_SKIPPED")
            .expect("PROSS_RESCUE_SKIPPED")
            .message;
        assert!(
            !pross_shallow_msg.contains("uniref30_2601"),
            "vault={vault:?} shallow PROSS must omit uniref30_2601 retry hint: {pross_shallow_msg}"
        );

        let diags_orphan = run_diag_input(
            &chain,
            vault,
            &CladeEvalOutcome::NoCluster,
            orphan_pross,
            true,
        );
        let pross_orphan_msg = &diags_orphan
            .iter()
            .find(|d| d.code.as_str() == "PROSS_RESCUE_SKIPPED")
            .expect("PROSS_RESCUE_SKIPPED orphan")
            .message;
        assert!(
            !pross_orphan_msg.contains("uniref30_2601"),
            "vault={vault:?} orphan PROSS must omit uniref30_2601 retry hint: {pross_orphan_msg}"
        );
    }

    // 2. Active vault is `sprot2503` or `None`: preserve the `'uniref30_2601'` retry suggestion.
    for vault in [Some("sprot2503"), None] {
        let diags = run_diag_input(&chain, vault, &shallow_status, shallow_pross, true);
        assert!(
            diags
                .iter()
                .find(|d| d.code.as_str() == "CLADE_CONSERVATION_SKIPPED")
                .is_some_and(|d| d.message.contains("uniref30_2601")),
            "vault={vault:?} must retain uniref30_2601 clade retry hint"
        );
        assert!(
            diags
                .iter()
                .find(|d| d.code.as_str() == "PROSS_RESCUE_SKIPPED")
                .is_some_and(|d| d.message.contains("uniref30_2601")),
            "vault={vault:?} must retain uniref30_2601 PROSS retry hint"
        );
    }
}

#[test]
fn wave3b_dssp_severed_fold_emits_warning_with_outward_extension_remediation_and_no_crop_action() {
    let residues = parse_res("STDNKERQSTDNKERQSTDNKERQSTDNKERQSTDNKERQSTDNKERQ");
    let mut chain = make_minimal_chain_dto(&residues);
    chain
        .boundary_cap_audit
        .as_mut()
        .expect("cap")
        .apply_dssp_3d_terminal_cuts(DsspTerminalCutEvidence {
            n_cut: Some(DsspTerminusCut {
                element: SecondaryStructure::Sheet,
                construct_pos_1based: 1,
                inward_loop_snap_1based: None,
            }),
            c_cut: Some(DsspTerminusCut {
                element: SecondaryStructure::Sheet,
                construct_pos_1based: 48,
                inward_loop_snap_1based: None,
            }),
            eval_start_1based: 1,
            eval_end_1based: 48,
            full_seq_len: 48,
        });
    let diags = run_diag_input(
        &chain,
        Some("sprot2503"),
        &CladeEvalOutcome::NoCluster,
        None,
        false,
    );
    let cap_diag = diags
        .iter()
        .find(|d| d.code.as_str() == "TERMINAL_BOUNDARY_CAP")
        .expect("TERMINAL_BOUNDARY_CAP Warning must fire");
    assert_eq!(cap_diag.severity, ConstructDiagnosticSeverity::Warning);
    assert!(cap_diag.message.contains("β-strand"));
    assert!(
        cap_diag.action_kind.is_none(),
        "severed fold must not emit destructive inward CropCore action"
    );
    assert!(
        cap_diag
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("Extend construct boundaries outward")),
        "expected outward-extension remediation, got {:?}",
        cap_diag.remediation
    );
    assert!(
        !diags
            .iter()
            .any(|d| d.code.as_str() == "TERMINAL_BOUNDARY_CAP_PASS"),
        "severed fold must never emit TERMINAL_BOUNDARY_CAP_PASS"
    );

    // CroppedCore slice with severed 3D DSSP element must also NEVER emit a false
    // TERMINAL_BOUNDARY_CAP_PASS (`INV-D1-CLI-CASSETTE-8`).
    let cropped_diags = emit_slice_diagnostics(&AuditedSlice {
        chain: &chain,
        vault_name: Some("sprot2503"),
        execution_mode: ChainAuditExecutionMode::FullProtein,
        policy: crate::AuditPolicyContext::for_intent(ConstructCompartmentIntent::Cytosolic),
        stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
        ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
        biology: derive_test_biology_class(&chain),
        liability_motifs: &[],
        nglyc_sites: &[],
        selenocysteine_positions: &[],
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        post_sp_cys_count: chain.cys_count,
        clade_outcome: &CladeEvalOutcome::NoCluster,
        fitness_outcome: &crate::chain_eval::FitnessEvalOutcome::NotApplicable,
        pross_outcome: &RescueTrackOutcome::NotRequested,
        serp_outcome: &RescueTrackOutcome::NotRequested,
        surface_cys_eval: &SurfaceCysEval::Skipped,
        domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
        linker_eval: &LinkerEvalOutcome::Unannotated,
        crop_decision: &crate::CropDecision::NotNeeded,
        suite_flags: crate::diagnostics::AuditSuiteRequestFlags::default(),
        slice_kind: crate::diagnostics::SliceKind::CroppedCore {
            crop_span: ConstructSpan1::from_raw_1based(
                1,
                u16::try_from(chain.seq_len.max(1)).expect("u16"),
            )
            .expect("span"),
            raw_has_native_leading_sp: false,
        },
        pyrrolysine_positions: &[],
        bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
        organelle_outcome: crate::chain_eval::OrganelleTargetingOutcome::NotApplicable,
        one_d_ctx: crate::diagnostics::OneDDiagnosticsContext::default(),
    });
    assert!(
        !cropped_diags
            .iter()
            .any(|d| d.code.as_str() == "TERMINAL_BOUNDARY_CAP_PASS"),
        "CroppedCore with cuts_structured_element == true must never emit TERMINAL_BOUNDARY_CAP_PASS"
    );
}
