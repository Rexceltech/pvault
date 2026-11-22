//! Wave 3B Unit & End-to-End Audit Tests:
//! 1. 3D Kabsch-Sander (1983) DSSP Terminal Boundary Cut & Severed-Fold Detection
//! 2. 3D DSSP + Hamelryck (2005) HSE-up + Clade Occupancy Buried Core Deletion Detection
//! 3. Vault-Aware `'uniref30_2601'` Retry Hint Cleanup (`INV-W3B-VAULT-AWARE-HINT-4`)

use super::super::chain_eval::{ChainAuditExecutionMode, CladeConservationStatus};
use super::super::diagnostics::{
    ChainDiagnosticsInput, CytoplasmicNTermAlignment, OrthologComplexContext,
    build_single_chain_diagnostics,
};
use super::super::surface_and_rescue::ProssRescueAbstention;
use super::super::*;
use super::fixtures::make_minimal_chain_dto;
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticSeverity, DsspTerminalCutEvidence,
    DsspTerminusCut, MembraneNTermTopology,
};
use pvault_core::types::{Residue, SecondaryStructure};

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn make_diag_input<'a>(
    chain: &'a ChainViabilityDto,
    vault_name: Option<&'a str>,
    clade_status: CladeConservationStatus,
    pross_abstention: Option<ProssRescueAbstention>,
    include_rescue: bool,
) -> ChainDiagnosticsInput<'a> {
    ChainDiagnosticsInput {
        chain,
        vault_name,
        execution_mode: ChainAuditExecutionMode::FullProtein,
        intent: ConstructCompartmentIntent::Cytosolic,
        is_multimer: false,
        include_rescue,
        ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
        liability_motifs: &[],
        nglyc_spans: &[],
        selenocysteine_positions: &[],
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        cytoplasmic_nterm_alignment: CytoplasmicNTermAlignment::UnverifiedOrExogenous,
        quaternary_interface_mask: &[],
        post_sp_cys_count: chain.cys_count,
        clade_conservation_status: clade_status,
        pross_abstention,
        serp_abstention: None,
        fitness_abstained_pct_id: None,
        fitness_abstained_centroid: None,
        fitness_abstained_shallow_neff: None,
        crop_abstention_reason: None,
        is_cropped_slice: false,
    }
}

#[test]
fn wave3b_vault_aware_retry_hints_omit_uniref30_when_active_vault_is_uniref30() {
    let residues = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let mut chain = make_minimal_chain_dto(&residues);
    chain.surface_audit = Some(ChainSurfaceAuditDto::default());

    let shallow_status = CladeConservationStatus::SingletonOrShallow {
        homolog_count: 1,
        neff: 1.0,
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
        let diags_shallow = build_single_chain_diagnostics(&make_diag_input(
            &chain,
            vault,
            shallow_status,
            shallow_pross,
            true,
        ));
        let clade_msg = &diags_shallow
            .iter()
            .find(|d| d.code == "CLADE_CONSERVATION_SKIPPED")
            .expect("CLADE_CONSERVATION_SKIPPED")
            .message;
        assert!(
            !clade_msg.contains("uniref30_2601"),
            "vault={vault:?} must omit uniref30_2601 retry hint: {clade_msg}"
        );
        let pross_shallow_msg = &diags_shallow
            .iter()
            .find(|d| d.code == "PROSS_RESCUE_SKIPPED")
            .expect("PROSS_RESCUE_SKIPPED")
            .message;
        assert!(
            !pross_shallow_msg.contains("uniref30_2601"),
            "vault={vault:?} shallow PROSS must omit uniref30_2601 retry hint: {pross_shallow_msg}"
        );

        let diags_orphan = build_single_chain_diagnostics(&make_diag_input(
            &chain,
            vault,
            CladeConservationStatus::NoCluster,
            orphan_pross,
            true,
        ));
        let pross_orphan_msg = &diags_orphan
            .iter()
            .find(|d| d.code == "PROSS_RESCUE_SKIPPED")
            .expect("PROSS_RESCUE_SKIPPED orphan")
            .message;
        assert!(
            !pross_orphan_msg.contains("uniref30_2601"),
            "vault={vault:?} orphan PROSS must omit uniref30_2601 retry hint: {pross_orphan_msg}"
        );
    }

    // 2. Active vault is `sprot2503` or `None`: preserve the `'uniref30_2601'` retry suggestion.
    for vault in [Some("sprot2503"), None] {
        let diags = build_single_chain_diagnostics(&make_diag_input(
            &chain,
            vault,
            shallow_status,
            shallow_pross,
            true,
        ));
        assert!(
            diags
                .iter()
                .find(|d| d.code == "CLADE_CONSERVATION_SKIPPED")
                .is_some_and(|d| d.message.contains("uniref30_2601")),
            "vault={vault:?} must retain uniref30_2601 clade retry hint"
        );
        assert!(
            diags
                .iter()
                .find(|d| d.code == "PROSS_RESCUE_SKIPPED")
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
    let diags = build_single_chain_diagnostics(&make_diag_input(
        &chain,
        Some("sprot2503"),
        CladeConservationStatus::NoCluster,
        None,
        false,
    ));
    let cap_diag = diags
        .iter()
        .find(|d| d.code == "TERMINAL_BOUNDARY_CAP")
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
        !diags.iter().any(|d| d.code == "TERMINAL_BOUNDARY_CAP_PASS"),
        "severed fold must never emit TERMINAL_BOUNDARY_CAP_PASS"
    );

    // CroppedCore slice (`is_cropped_slice = true`) with severed 3D DSSP element must also
    // NEVER emit a false TERMINAL_BOUNDARY_CAP_PASS (`INV-D1-CLI-CASSETTE-8`).
    let mut cropped_inp = make_diag_input(
        &chain,
        Some("sprot2503"),
        CladeConservationStatus::NoCluster,
        None,
        false,
    );
    cropped_inp.is_cropped_slice = true;
    let cropped_diags = build_single_chain_diagnostics(&cropped_inp);
    assert!(
        !cropped_diags
            .iter()
            .any(|d| d.code == "TERMINAL_BOUNDARY_CAP_PASS"),
        "CroppedCore with cuts_structured_element == true must never emit TERMINAL_BOUNDARY_CAP_PASS"
    );
}
