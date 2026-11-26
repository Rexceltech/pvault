//! PR 3 Regression Tests (`SYN-1`, `SYN-2`, `SYN-5`, `RW-7`, `RW-9`, `RW-11`, `RW-15`, `RW-16`,
//! `RW-19`, `SAP-8Å`, and Coherence Rules 18–19).

use super::fixtures::make_minimal_chain_dto;
use crate::chain_eval::{
    ChainAuditExecutionMode, ChainBiologyClass, ChainTopologyClass, ComplexStoichiometryKind,
    CropDecision, ResolvedSignalPeptide,
};
use crate::coherence::{CoherenceViolationKind, check_report_coherence};
use crate::diagnostics::complex_buffer::{
    ComplexBufferDirective, evaluate_complex_colysis_ph_diagnostics,
    reconcile_chain_isoelectric_cross_refs,
};
use crate::diagnostics::{
    AuditDiagnosticCode, AuditSuiteRequestFlags, ChainDiagnosticsInput, OneDDiagnosticsContext,
    OrthologComplexContext, build_single_chain_diagnostics_with_pyrrolysine,
    dedup_post_crop_against_raw,
};
use crate::dto::{
    AuditIssueDto, AuditIssueSeverity, ChainSurfaceAuditDto, ConstructAuditReportDto,
    ConstructDiagnosticItemDto, OrthologBackupDto, PostCropDeltaDto,
};
use crate::fasta_input::parse_audit_chains_tolerant;
use crate::linkers_orthologs::{
    TemplateMutationReference, evaluate_template_mutations_against_reference,
};
use crate::multimer::{ChainConflictCompartment, classify_chain_conflict_compartment};
use crate::terminal_arch::TerminalArchitecture;
use pvault_core::biophysics::{
    CleavageMatureProfileDto, ConstructCompartmentIntent, ConstructDiagnosticCategory,
    ConstructDiagnosticSeverity, MembraneNTermTopology, SignalPeptideProvenance,
    evaluate_isoelectric_buffer_audit_with_masked_cys, evaluate_n_degron_audit,
};
use pvault_core::types::{ConstructPos1, ConstructSpan1, Residue};

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn cpos(p: u16) -> ConstructPos1 {
    ConstructPos1::new(p).expect("non-zero pos")
}

fn cspan(s: u16, e: u16) -> ConstructSpan1 {
    ConstructSpan1::from_raw_1based(s, e).expect("valid span")
}

#[test]
fn syn1_comment_stripping_and_accession_or_prose_rejection() {
    // 1. Comment-only input fails closed as EmptySequence (never parses JUSTACOMMENT)
    let comment_only = parse_audit_chains_tolerant("# just a comment\n   \n# another");
    assert!(comment_only.chains.is_empty());
    assert!(
        comment_only
            .issues
            .iter()
            .any(|i| i.code == AuditDiagnosticCode::EmptySequence
                && i.severity == AuditIssueSeverity::Error)
    );

    // 2. Comment before FASTA header enters FASTA mode cleanly
    let comment_before_fasta = parse_audit_chains_tolerant(
        "# header note\n>chainA\nMKTAYIAKQR\n# mid comment\nQISFVKSHFS",
    );
    assert_eq!(comment_before_fasta.chains.len(), 1);
    assert_eq!(comment_before_fasta.chains[0].header, "chainA");
    assert_eq!(comment_before_fasta.chains[0].residues.len(), 20);

    // 3. Pasted accessions fail closed with InvalidSequenceInput advising pvault_lookup_accession
    for acc in [
        "sp|P00533|EGFR_HUMAN",
        "tr|A0A024RBG1|NUDT4B_HUMAN",
        "UniRef100_P00533",
        "P00533",
        "1GFL_A",
        "6LU7",
        "AF-P00533-F1",
        "AF-P00533-F1-model_v4",
        "af-p00533-f1",
        "PF00062",
        "UPI0000123456",
        "EGFR_HUMAN",
        ">query\nsp|P00533|EGFR_HUMAN",
    ] {
        let parsed = parse_audit_chains_tolerant(acc);
        assert!(
            parsed.chains.is_empty(),
            "Accession '{acc}' must produce 0 chains"
        );
        let err = parsed
            .issues
            .iter()
            .find(|i| i.code == AuditDiagnosticCode::InvalidSequenceInput)
            .unwrap_or_else(|| panic!("Accession '{acc}' must emit INVALID_SEQUENCE_INPUT"));
        assert_eq!(err.severity, AuditIssueSeverity::Error);
        assert!(
            err.remediation
                .as_deref()
                .is_some_and(|r| r.contains("pvault_lookup_accession")),
            "Remediation for '{acc}' must advise pvault_lookup_accession: {:?}",
            err.remediation
        );
    }

    // 4. Non-sequence English prose & punctuation garbage fail closed
    for prose in [
        "Please audit human EGFR",
        "hello world this is not a protein",
        "{\"seq\": \"MKTAY\"}",
    ] {
        let parsed = parse_audit_chains_tolerant(prose);
        assert!(parsed.chains.is_empty(), "Prose '{prose}' must be rejected");
        assert!(
            parsed
                .issues
                .iter()
                .any(|i| i.code == AuditDiagnosticCode::InvalidSequenceInput)
        );
    }

    // 5. Valid clean short peptides, lowercase sequences, numbered UniProt blocks, and raw `:` pairs pass
    assert_eq!(parse_audit_chains_tolerant("M").chains.len(), 1);
    assert_eq!(
        parse_audit_chains_tolerant("acdefghiklmnpqrstvwy")
            .chains
            .len(),
        1
    );
    let numbered = parse_audit_chains_tolerant("10 MKTAYIAKQR 20 QISFVKSHFS");
    assert_eq!(numbered.chains.len(), 1);
    assert_eq!(numbered.chains[0].residues.len(), 20);
    let lower_blocks = parse_audit_chains_tolerant("1 mktayiakqr 11 qisfvkshfs");
    assert_eq!(lower_blocks.chains.len(), 1);
    assert_eq!(lower_blocks.chains[0].residues.len(), 20);
    let raw_pair = parse_audit_chains_tolerant("MKTAYIAKQR:QISFVKSHFS");
    assert_eq!(raw_pair.chains.len(), 2);
}

#[test]
fn syn1_gapped_fasta_starting_with_af_and_dash_f_parses_cleanly() {
    let gapped_af =
        parse_audit_chains_tolerant(">aln\nAF-MKTAYIAKQRQISFVK-FHSRQLEERLGLIEVQAPILSRVGDGTQ");
    assert_eq!(gapped_af.chains.len(), 1);
    assert!(
        gapped_af
            .issues
            .iter()
            .any(|i| i.code == AuditDiagnosticCode::AlignmentGapsStripped)
            && !gapped_af
                .issues
                .iter()
                .any(|i| i.code == AuditDiagnosticCode::InvalidSequenceInput),
        "Gapped FASTA starting with AF- and containing -F must parse with ALIGNMENT_GAPS_STRIPPED: {:?}",
        gapped_af.issues
    );
}

#[test]
fn syn2_pyrrolysine_emits_single_dedicated_warning_without_ambiguous_duplicate() {
    let seq_o = "MKTAYIAKQRQISFVOKSHFSRQLEERLGLIEVQAPILSRV";
    let parsed_o = parse_audit_chains_tolerant(seq_o);
    assert_eq!(parsed_o.chains.len(), 1);
    assert!(
        !parsed_o
            .issues
            .iter()
            .any(|i| i.code == AuditDiagnosticCode::AmbiguousResidueDetected),
        "Pyrrolysine 'O' must NOT emit AMBIGUOUS_RESIDUE_DETECTED in fasta_input: {:?}",
        parsed_o.issues
    );

    // Mixed O + X emits AMBIGUOUS_RESIDUE_DETECTED citing X only (never O)
    let parsed_ox = parse_audit_chains_tolerant("MKTAYIAKQRXISFVOKSHFSRQLEERLGLIEVQAPILSRV");
    let ambig = parsed_ox
        .issues
        .iter()
        .find(|i| i.code == AuditDiagnosticCode::AmbiguousResidueDetected)
        .expect("X must emit AMBIGUOUS_RESIDUE_DETECTED");
    assert!(ambig.message.contains("(X)"));
    assert!(!ambig.message.contains('O'));

    // Single-chain diagnostics emits dedicated PYRROLYSINE_UAG_RECODING_RISK
    let res = parse_res(seq_o);
    let ch = make_minimal_chain_dto(&res);
    let pross = crate::chain_eval::RescueTrackOutcome::Skipped(
        crate::surface_and_rescue::ProssRescueAbstention::NoLinked3d,
    );
    let serp = crate::chain_eval::RescueTrackOutcome::Skipped(
        crate::surface_and_rescue::SerpRescueAbstention::NoLinked3d,
    );
    let surface_cys = crate::chain_eval::SurfaceCysEval::Skipped;
    let linker_eval = crate::chain_eval::LinkerEvalOutcome::SingleDomain {
        span: cspan(1, 41),
        label: String::new(),
    };
    let diags = build_single_chain_diagnostics_with_pyrrolysine(
        &ChainDiagnosticsInput {
            chain: &ch,
            vault_name: None,
            execution_mode: ChainAuditExecutionMode::FullProtein,
            policy: crate::AuditPolicyContext::new(
                ConstructCompartmentIntent::Cytosolic,
                pvault_core::biophysics::ExpressionHost::Auto,
                false,
                false,
            ),
            stoichiometry: ComplexStoichiometryKind::Monomer,
            ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
            biology: ChainBiologyClass::default(),
            liability_motifs: &[],
            nglyc_sites: &[],
            selenocysteine_positions: &[],
            raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
            quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
            post_sp_cys_count: 0,
            clade_outcome: &crate::chain_eval::CladeEvalOutcome::NoCluster,
            mpnn_3d_fitness_outcome: None,
            pross_outcome: &pross,
            serp_outcome: &serp,
            surface_cys_eval: &surface_cys,
            domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
            linker_eval: &linker_eval,
            crop_decision: &CropDecision::NotNeeded,
            one_d_ctx: OneDDiagnosticsContext::default(),
            is_cropped_slice: false,
            raw_has_native_leading_sp: false,
            suite_flags: AuditSuiteRequestFlags::default(),
        },
        &[cpos(16)],
    );
    let pyl_rows: Vec<_> = diags
        .iter()
        .filter(|d| d.code == AuditDiagnosticCode::PyrrolysineUagRecodingRisk)
        .collect();
    assert_eq!(pyl_rows.len(), 1);
    assert_eq!(pyl_rows[0].severity, ConstructDiagnosticSeverity::Warning);
    assert_eq!(pyl_rows[0].span, Some(cspan(16, 16)));
    assert!(
        !diags
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::AmbiguousResidueDetected)
    );
}

#[test]
fn rw7_peripheral_inner_leaflet_cell_membrane_classifies_intracellular() {
    let seq = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV");
    // KRAS-like: cell_membrane + cytoplasm, 0 TM, 0 SP -> PureIntracellular
    let mut kras = make_minimal_chain_dto(&seq);
    kras.compartment_hints = vec!["cell_membrane".to_owned(), "cytoplasm".to_owned()];
    kras.tm_helices = 0;
    kras.has_signal_peptide = false;
    assert_eq!(
        classify_chain_conflict_compartment(&kras),
        ChainConflictCompartment::PureIntracellular
    );

    // Same hints with 1 TM helix -> Abstain
    kras.tm_helices = 1;
    assert_eq!(
        classify_chain_conflict_compartment(&kras),
        ChainConflictCompartment::Abstain
    );
    kras.tm_helices = 0;

    // Same hints with SP -> Abstain
    kras.has_signal_peptide = true;
    assert_eq!(
        classify_chain_conflict_compartment(&kras),
        ChainConflictCompartment::Abstain
    );
    kras.has_signal_peptide = false;

    // cell_membrane alone (no intracellular hint) -> Abstain
    kras.compartment_hints = vec!["cell_membrane".to_owned()];
    assert_eq!(
        classify_chain_conflict_compartment(&kras),
        ChainConflictCompartment::Abstain
    );

    // ER + cytoplasm -> Abstain
    kras.compartment_hints = vec!["endoplasmic_reticulum".to_owned(), "cytoplasm".to_owned()];
    assert_eq!(
        classify_chain_conflict_compartment(&kras),
        ChainConflictCompartment::Abstain
    );
}

#[test]
fn rw9_and_rw19_inline_colysis_ph_and_post_crop_phase_ordering() {
    // 1. Reconciling ISOELECTRIC_CRASH_PH74 with AllSafeAtPh74 inlines safe pH 7.40 text and
    //    never emits dangling COMPLEX_BUFFER_PH_PASS.
    let seq_crash = parse_res(&format!("{}{}", "ADK".repeat(25), "AEK".repeat(25)));
    let mut ch1 = make_minimal_chain_dto(&seq_crash);
    ch1.chain_id = 1;
    ch1.buffer_audit = Some(evaluate_isoelectric_buffer_audit_with_masked_cys(
        &seq_crash, 0,
    ));
    let mut raw_diags = vec![
        ConstructDiagnosticItemDto::for_chain(
            &ch1,
            ConstructDiagnosticSeverity::Info,
            ConstructDiagnosticCategory::BufferAndIsoelectric,
            None,
            AuditDiagnosticCode::IsoelectricCrashPh74,
            "Isoelectric precipitation zone at pH 7.40".to_owned(),
        )
        .with_remediation(
            "Superseded by complex co-lysis pH directive (no joint >= 0.40 pH safe window in pH 6.00..=8.50; see COMPLEX_BUFFER_PH_CONFLICT). Monomer note: Shift buffer pH.",
        ),
    ];
    let mut full_post_crop = raw_diags.clone();

    reconcile_chain_isoelectric_cross_refs(
        &mut raw_diags,
        ComplexBufferDirective::JointSafeWindow {
            ph_min: 6.00,
            ph_max: 6.50,
            optimal_ph: 6.25,
            recommended_buffer: "MES",
        },
    );
    reconcile_chain_isoelectric_cross_refs(
        &mut full_post_crop,
        ComplexBufferDirective::AllSafeAtPh74,
    );

    let post_rem = full_post_crop[0].remediation.as_deref().unwrap_or("");
    assert!(
        post_rem.contains("pH 7.40") && !post_rem.contains("COMPLEX_BUFFER_PH_PASS"),
        "AllSafeAtPh74 must inline pH 7.40 without COMPLEX_BUFFER_PH_PASS: {post_rem}"
    );

    // Phase ordering check: dedup AFTER reconciliation preserves the updated cropped directive!
    let deduped = dedup_post_crop_against_raw(&raw_diags, full_post_crop);
    assert_eq!(deduped.diagnostics.len(), 1);
    assert_eq!(
        deduped.diagnostics[0].code,
        AuditDiagnosticCode::IsoelectricCrashPh74
    );
    assert!(
        deduped.diagnostics[0]
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("HEPES pH 7.40"))
    );
}

#[test]
fn rw9_covalent_safe_multimer_omits_complex_buffer_ph_pass() {
    // Verify live evaluate_complex_colysis_ph_diagnostics on covalent heterodimer
    let hc_seq = parse_res(&format!("{}C{}", "AKR".repeat(30), "AG".repeat(15)));
    let lc_seq = parse_res(&format!("{}C{}", "ADK".repeat(25), "AEK".repeat(25)));
    let mut hc = make_minimal_chain_dto(&hc_seq);
    hc.chain_id = 1;
    hc.buffer_audit = Some(evaluate_isoelectric_buffer_audit_with_masked_cys(
        &hc_seq, 1,
    ));
    hc.surface_audit = Some(ChainSurfaceAuditDto {
        interchain_disulfide_cysteines_count: 1,
        ..ChainSurfaceAuditDto::default()
    });
    let mut lc = make_minimal_chain_dto(&lc_seq);
    lc.chain_id = 2;
    lc.buffer_audit = Some(evaluate_isoelectric_buffer_audit_with_masked_cys(
        &lc_seq, 1,
    ));
    lc.surface_audit = Some(ChainSurfaceAuditDto {
        interchain_disulfide_cysteines_count: 1,
        ..ChainSurfaceAuditDto::default()
    });
    let mut complex_diags = vec![
        ConstructDiagnosticItemDto::for_chain(
            &lc,
            ConstructDiagnosticSeverity::Info,
            ConstructDiagnosticCategory::BufferAndIsoelectric,
            None,
            AuditDiagnosticCode::IsoelectricCrashPh74,
            "Isoelectric zone".to_owned(),
        )
        .with_remediation(
            "Superseded by complex co-lysis pH directive (no joint >= 0.40 pH safe window in pH 6.00..=8.50; see COMPLEX_BUFFER_PH_CONFLICT). Monomer note: Shift buffer pH.",
        ),
    ];
    let mut pc_diags = Vec::new();
    evaluate_complex_colysis_ph_diagnostics(
        &[hc, lc],
        ComplexStoichiometryKind::Heteromer,
        &mut complex_diags,
        &mut pc_diags,
    );
    let lc_crash = complex_diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::IsoelectricCrashPh74)
        .expect("lc crash row");
    assert!(
        !lc_crash
            .remediation
            .as_deref()
            .unwrap_or("")
            .contains("COMPLEX_BUFFER_PH_PASS"),
        "Covalent safe multimer must never emit dangling COMPLEX_BUFFER_PH_PASS: {:?}",
        lc_crash.remediation
    );
}

#[test]
fn rw15_cytosolic_omp_skips_protein_sol_and_reconciles_sp_remediation_to_membrane() {
    let seq = parse_res(
        "MKKTAIAIAVALAGFATVAQAAPKDNTWYTGAKLGWSQYHDTGFINNNGPTHENQLGAGAFGGYQVNPYVGFEMGYDWLGRMPYKGSVENGAYKAQGVQLTAKLGYPITDDLDIYTRLGGMVWRADTKSNVYGKNHDTGVSPVFAGGVEYAITPEIATRLEYQWTNNIGDAHTIGTRPDNGMLSLGVSYRFGQGEAAPVVAPAPAPAPEVQTKHFTLKSDVLFNFNKATLKPEGQAALDQLYSQLSNLDPKDGSVVVLGYTDRIGSDAYNQGLSERRAQSVVDYLISKGIPADKISARGMGESNPVTGNTCDNVKQRAALIDCLAPDRRVEIEVKGIKDVVTQPQA",
    );
    let mut ch = make_minimal_chain_dto(&seq);
    ch.has_signal_peptide = true;
    ch.signal_peptide_cleavage_pos = Some(cpos(21));
    ch.protein_sol_score = None;

    let biology = ChainBiologyClass {
        topology: ChainTopologyClass::OuterMembraneBetaBarrel,
        signal_peptide: ResolvedSignalPeptide::Active {
            cleavage_pos: cpos(21),
            provenance: SignalPeptideProvenance::Predicted,
        },
        antibody_ig_v: false,
    };
    let term_arch = TerminalArchitecture::from_chain(
        &ch,
        crate::AuditPolicyContext::new(
            ConstructCompartmentIntent::Cytosolic,
            pvault_core::biophysics::ExpressionHost::Auto,
            false,
            false,
        ),
        ChainAuditExecutionMode::FullProtein,
        biology.topology,
        biology.signal_peptide,
        false,
        true,
    );
    let mut sp_diags = Vec::new();
    term_arch.append_signal_peptide_diagnostics(&ch, &CropDecision::NotNeeded, &mut sp_diags);
    let sp_warn = sp_diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::SignalPeptideInCytosolic)
        .expect("SIGNAL_PEPTIDE_IN_CYTOSOLIC");
    let rem = sp_warn.remediation.as_deref().unwrap_or("");
    assert!(
        rem.contains("Membrane") && !rem.contains("Secreted"),
        "OMP β-barrel SP remediation must advise Membrane, never Secreted: {rem}"
    );

    let pross = crate::chain_eval::RescueTrackOutcome::Skipped(
        crate::surface_and_rescue::ProssRescueAbstention::NoLinked3d,
    );
    let serp = crate::chain_eval::RescueTrackOutcome::Skipped(
        crate::surface_and_rescue::SerpRescueAbstention::NoLinked3d,
    );
    let surface_cys = crate::chain_eval::SurfaceCysEval::Skipped;
    let linker_eval = crate::chain_eval::LinkerEvalOutcome::SingleDomain {
        span: cspan(1, 346),
        label: String::new(),
    };
    let diags = build_single_chain_diagnostics_with_pyrrolysine(
        &ChainDiagnosticsInput {
            chain: &ch,
            vault_name: None,
            execution_mode: ChainAuditExecutionMode::FullProtein,
            policy: crate::AuditPolicyContext::new(
                ConstructCompartmentIntent::Cytosolic,
                pvault_core::biophysics::ExpressionHost::Auto,
                false,
                false,
            ),
            stoichiometry: ComplexStoichiometryKind::Monomer,
            ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
            biology,
            liability_motifs: &[],
            nglyc_sites: &[],
            selenocysteine_positions: &[],
            raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
            quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
            post_sp_cys_count: 0,
            clade_outcome: &crate::chain_eval::CladeEvalOutcome::NoCluster,
            mpnn_3d_fitness_outcome: None,
            pross_outcome: &pross,
            serp_outcome: &serp,
            surface_cys_eval: &surface_cys,
            domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
            linker_eval: &linker_eval,
            crop_decision: &CropDecision::NotNeeded,
            one_d_ctx: OneDDiagnosticsContext::default(),
            is_cropped_slice: false,
            raw_has_native_leading_sp: true,
            suite_flags: AuditSuiteRequestFlags::default(),
        },
        &[],
    );
    assert!(
        diags
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::CytosolicExpressionSolubilitySkipped),
        "Cytosolic OMP β-barrel must skip Protein-Sol"
    );
    assert!(!diags.iter().any(|d| matches!(
        d.code,
        AuditDiagnosticCode::CytosolicExpressionSolubilityPass
            | AuditDiagnosticCode::CytosolicExpressionSolubilityModerate
            | AuditDiagnosticCode::CytosolicExpressionSolubilityLow
    )));
}

#[test]
fn rw16_secreted_emits_n_degron_skipped_even_when_dto_n_degron_cleared() {
    let seq = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV");
    let mut ch = make_minimal_chain_dto(&seq);
    ch.cleavage_profile = Some(CleavageMatureProfileDto {
        mature_span: Some(cspan(1, 40)),
        mature_n_degron: None,
        n_degron_summary: None,
        neo_n_terminus: 'R',
        ..CleavageMatureProfileDto::default()
    });
    let pross = crate::chain_eval::RescueTrackOutcome::Skipped(
        crate::surface_and_rescue::ProssRescueAbstention::NoLinked3d,
    );
    let serp = crate::chain_eval::RescueTrackOutcome::Skipped(
        crate::surface_and_rescue::SerpRescueAbstention::NoLinked3d,
    );
    let surface_cys = crate::chain_eval::SurfaceCysEval::Skipped;
    let linker_eval = crate::chain_eval::LinkerEvalOutcome::SingleDomain {
        span: cspan(1, 40),
        label: String::new(),
    };
    let diags = build_single_chain_diagnostics_with_pyrrolysine(
        &ChainDiagnosticsInput {
            chain: &ch,
            vault_name: None,
            execution_mode: ChainAuditExecutionMode::FullProtein,
            policy: crate::AuditPolicyContext::new(
                ConstructCompartmentIntent::Secreted,
                pvault_core::biophysics::ExpressionHost::Auto,
                false,
                false,
            ),
            stoichiometry: ComplexStoichiometryKind::Monomer,
            ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
            biology: ChainBiologyClass::default(),
            liability_motifs: &[],
            nglyc_sites: &[],
            selenocysteine_positions: &[],
            raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
            quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
            post_sp_cys_count: 0,
            clade_outcome: &crate::chain_eval::CladeEvalOutcome::NoCluster,
            mpnn_3d_fitness_outcome: None,
            pross_outcome: &pross,
            serp_outcome: &serp,
            surface_cys_eval: &surface_cys,
            domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
            linker_eval: &linker_eval,
            crop_decision: &CropDecision::NotNeeded,
            one_d_ctx: OneDDiagnosticsContext::default(),
            is_cropped_slice: false,
            raw_has_native_leading_sp: false,
            suite_flags: AuditSuiteRequestFlags::default(),
        },
        &[],
    );
    assert!(
        diags
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::NDegronSkipped),
        "Secreted chain with cleared mature_n_degron == None must still emit N_DEGRON_SKIPPED"
    );
}

#[test]
fn rw11_template_mutations_85pct_gate_and_sap8a_cytosolic_gating() {
    // 1. RW-11: 85% identity gate (>=85% emits mutations, <85% returns empty)
    let wt = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV"); // 40 aa
    let mut mut_85 = wt.clone();
    // 6 substitutions out of 40 = 85.0% exact identity (<= 8 subs) -> emitted!
    for idx in [2, 6, 10, 14, 18, 22] {
        mut_85[idx] = if mut_85[idx] == Residue::A {
            Residue::G
        } else {
            Residue::A
        };
    }
    let res_85 = evaluate_template_mutations_against_reference(
        &mut_85,
        TemplateMutationReference::ExperimentalPdbTemplate(&wt),
    );
    assert_eq!(res_85.len(), 6);

    // 7 substitutions out of 40 = 82.5% < 85% -> empty!
    let mut mut_82 = mut_85;
    mut_82[26] = if mut_82[26] == Residue::A {
        Residue::G
    } else {
        Residue::A
    };
    assert!(
        evaluate_template_mutations_against_reference(
            &mut_82,
            TemplateMutationReference::ExperimentalPdbTemplate(&wt),
        )
        .is_empty()
    );

    // 2. SAP-8Å gating: cytosolic non-Ig chain with high max_sap_8a does NOT trigger ortholog rescue
    let mut ch = make_minimal_chain_dto(&wt);
    ch.gravy = Some(-0.5);
    ch.surface_audit = Some(ChainSurfaceAuditDto {
        max_sap_8a: 0.95,
        ..ChainSurfaceAuditDto::default()
    });
    ch.backup_orthologs = vec![OrthologBackupDto {
        seq_id: 2,
        accession: "ORTH_01".to_owned(),
        taxon_label: "Thermus".to_owned(),
        seq_len: 40,
        pct_id_to_centroid: 70,
        pct_id_to_query: Some(68),
        tm_helices: 0,
        gravy: -0.6,
        cys_count: 0,
        aliphatic_index: 80.0,
        sequence: None,
    }];
    let pross = crate::chain_eval::RescueTrackOutcome::Skipped(
        crate::surface_and_rescue::ProssRescueAbstention::NoLinked3d,
    );
    let serp = crate::chain_eval::RescueTrackOutcome::Skipped(
        crate::surface_and_rescue::SerpRescueAbstention::NoLinked3d,
    );
    let surface_cys = crate::chain_eval::SurfaceCysEval::Skipped;
    let linker_eval = crate::chain_eval::LinkerEvalOutcome::SingleDomain {
        span: cspan(1, 40),
        label: String::new(),
    };
    let diags = build_single_chain_diagnostics_with_pyrrolysine(
        &ChainDiagnosticsInput {
            chain: &ch,
            vault_name: None,
            execution_mode: ChainAuditExecutionMode::FullProtein,
            policy: crate::AuditPolicyContext::new(
                ConstructCompartmentIntent::Cytosolic,
                pvault_core::biophysics::ExpressionHost::Auto,
                false,
                false,
            ),
            stoichiometry: ComplexStoichiometryKind::Monomer,
            ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
            biology: ChainBiologyClass::default(),
            liability_motifs: &[],
            nglyc_sites: &[],
            selenocysteine_positions: &[],
            raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
            quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
            post_sp_cys_count: 0,
            clade_outcome: &crate::chain_eval::CladeEvalOutcome::NoCluster,
            mpnn_3d_fitness_outcome: None,
            pross_outcome: &pross,
            serp_outcome: &serp,
            surface_cys_eval: &surface_cys,
            domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
            linker_eval: &linker_eval,
            crop_decision: &CropDecision::NotNeeded,
            one_d_ctx: OneDDiagnosticsContext::default(),
            is_cropped_slice: false,
            raw_has_native_leading_sp: false,
            suite_flags: AuditSuiteRequestFlags::default(),
        },
        &[],
    );
    assert!(
        !diags
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::SolubleOrthologRescueAvailable),
        "Cytosolic non-Ig chain must not trigger ortholog rescue from max_sap_8a alone"
    );
}

#[test]
fn rw19_dedup_omits_unchanged_issues_records_resolved_and_keeps_whole_code_anchor() {
    let seq = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV");
    let ch = make_minimal_chain_dto(&seq);
    let unchanged_warn = ConstructDiagnosticItemDto::for_chain(
        &ch,
        ConstructDiagnosticSeverity::Warning,
        ConstructDiagnosticCategory::SurfaceAndDisulfide,
        Some(cspan(12, 12)),
        AuditDiagnosticCode::ExposedFreeCysteine3d,
        "1 exposed free Cys".to_owned(),
    );
    let resolved_warn = ConstructDiagnosticItemDto::for_chain(
        &ch,
        ConstructDiagnosticSeverity::Warning,
        ConstructDiagnosticCategory::TopologyAndIntent,
        Some(cspan(1, 20)),
        AuditDiagnosticCode::SignalPeptideInCytosolic,
        "Signal peptide retained".to_owned(),
    );
    let modified_raw = ConstructDiagnosticItemDto::for_chain(
        &ch,
        ConstructDiagnosticSeverity::Warning,
        ConstructDiagnosticCategory::CleavageAndTermini,
        Some(cspan(5, 10)),
        AuditDiagnosticCode::EndogenousProteaseCleavageSite,
        "2 internal TEV sites".to_owned(),
    );
    let modified_post = ConstructDiagnosticItemDto::for_chain(
        &ch,
        ConstructDiagnosticSeverity::Warning,
        ConstructDiagnosticCategory::CleavageAndTermini,
        Some(cspan(25, 31)),
        AuditDiagnosticCode::EndogenousProteaseCleavageSite,
        "1 internal TEV site".to_owned(),
    );

    let res = dedup_post_crop_against_raw(
        &[unchanged_warn.clone(), resolved_warn, modified_raw],
        vec![unchanged_warn, modified_post.clone()],
    );
    assert_eq!(res.diagnostics, vec![modified_post]);
    assert_eq!(
        res.resolved_codes,
        vec![AuditDiagnosticCode::SignalPeptideInCytosolic]
    );

    // Whole-code completeness when fallback anchor hits a multi-row unchanged issue code
    let multi_a = ConstructDiagnosticItemDto::for_chain(
        &ch,
        ConstructDiagnosticSeverity::Warning,
        ConstructDiagnosticCategory::CleavageAndTermini,
        Some(cspan(10, 15)),
        AuditDiagnosticCode::BlockedProteaseCleavageSite,
        "Site A".to_owned(),
    );
    let multi_b = ConstructDiagnosticItemDto::for_chain(
        &ch,
        ConstructDiagnosticSeverity::Warning,
        ConstructDiagnosticCategory::CleavageAndTermini,
        Some(cspan(30, 35)),
        AuditDiagnosticCode::BlockedProteaseCleavageSite,
        "Site B".to_owned(),
    );
    let anchor_res = dedup_post_crop_against_raw(
        &[multi_a.clone(), multi_b.clone()],
        vec![multi_a.clone(), multi_b.clone()],
    );
    assert_eq!(
        anchor_res.diagnostics.len(),
        2,
        "Fallback anchor must preserve ALL active rows for a multi-row code"
    );
}

#[test]
fn coherence_rules_18_and_19_catch_secreted_ndegron_leak_and_dangling_pass_refs() {
    let seq = parse_res("RKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV");
    let mut ch = make_minimal_chain_dto(&seq);
    ch.cleavage_profile = Some(CleavageMatureProfileDto {
        mature_n_degron: Some(evaluate_n_degron_audit(&seq)),
        ..CleavageMatureProfileDto::default()
    });
    let mut rep = ConstructAuditReportDto {
        intent: ConstructCompartmentIntent::Secreted,
        chains: vec![ch],
        issues: vec![
            AuditIssueDto::for_chain(
                1,
                AuditIssueSeverity::Info,
                ConstructDiagnosticCategory::BufferAndIsoelectric,
                None,
                AuditDiagnosticCode::IsoelectricCrashPh74,
                "Isoelectric zone".to_owned(),
            )
            .with_remediation(
                "Superseded by complex co-lysis pH directive (see COMPLEX_BUFFER_PH_PASS).",
            ),
        ],
        post_crop: Some(PostCropDeltaDto {
            issues: vec![
                AuditIssueDto::for_chain(
                    1,
                    AuditIssueSeverity::Info,
                    ConstructDiagnosticCategory::BufferAndIsoelectric,
                    None,
                    AuditDiagnosticCode::LowNetChargePh74,
                    "Low net charge (bypass check is fine)".to_owned(),
                )
                .with_remediation("See BUFFER_SOLUBILITY_PH74_PASS for details."),
            ],
            ..PostCropDeltaDto::default()
        }),
        ..ConstructAuditReportDto::default()
    };

    let viols = check_report_coherence(&rep);
    assert!(
        viols
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::SecretedOrMembraneNDegronLeaked),
        "Rule 18 must catch leaked Secreted mature_n_degron: {viols:?}"
    );
    let pass_ref_viols: Vec<_> = viols
        .iter()
        .filter(|v| v.kind == CoherenceViolationKind::DanglingPassCodeReference)
        .collect();
    assert_eq!(
        pass_ref_viols.len(),
        2,
        "Rule 19 must catch both raw COMPLEX_BUFFER_PH_PASS and post_crop BUFFER_SOLUBILITY_PH74_PASS (ignoring natural word 'bypass'): {viols:?}"
    );

    // Clearing N-degron and removing dangling *_PASS references clears both rules
    if let Some(ref mut cp) = rep.chains[0].cleavage_profile {
        cp.mature_n_degron = None;
        cp.n_degron_summary = None;
    }
    rep.issues[0].remediation = Some(
        "Superseded by complex co-lysis pH evaluation: full assembly clears pH 7.40.".to_owned(),
    );
    if let Some(ref mut pc) = rep.post_crop {
        pc.issues[0].remediation = Some("Maintain >= 150 mM NaCl.".to_owned());
    }
    let clean_viols = check_report_coherence(&rep);
    assert!(
        clean_viols.is_empty(),
        "Cleaned report must pass Rules 18 & 19 cleanly: {clean_viols:?}"
    );
}

#[test]
fn rw19_complex_phase_pdb_native_homooligomer_info_never_leaks_into_resolved_codes() {
    use super::fixtures::build_wave6_p3d_vault_chain;
    use crate::{ConstructAuditQuery, VaultAuditExt};
    use pvault_core::types::{
        CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1, P3D_NO_ASSEMBLY_ENTRY,
        RawChainAssemblyMeta, StructureSource, TopologyMode,
    };
    use pvault_query::reader::VaultReader;
    use pvault_query::service::VaultService;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader, StructureVaultWriter};
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;
    use std::sync::Arc;

    // Croppable monomer: 24-aa Albumin signal peptide (triggers Cytosolic SP crop +
    // `SIGNAL_PEPTIDE_IN_CYTOSOLIC` resolution) + 200-aa folded globular core modeled in
    // experimental native homodimer template `9HOM_A` (200/224 = 89.3% >= 80% PDB coverage,
    // Assembly 1 copies = 2 -> `PDB_NATIVE_HOMOOLIGOMER_INFO`).
    let tail = "MKWVTFISLLFLFSSAYSRGVFRR";
    let core = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHMAKVYDAELKKVGLTVEEAKAKYDVVLVDGKTIEKGFQGLKELVAKYGAEVVLLKDTKEAFEKAGVNVTVADGKTIEKGFQGLKELVAKYGAEVVLLKDTKEAFEKAGVNVTVA";
    let full = format!("{tail}{core}");
    let core_len_u16 = u16::try_from(core.len()).expect("core len");
    let (_, mut p3d_a) =
        build_wave6_p3d_vault_chain("9HOM_A", core, 1..=core.len(), (0, core_len_u16));
    p3d_a.source = StructureSource::WwPdb;

    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID Homodimer_Core\n9HOM_A {core}\n//\n");
    let pv_path = tmp.path().join("homodimer.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c)).expect("sto");
    vw.finish(&pv_path).expect("finish pv");
    let reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path).expect("mmap")).expect("open"));

    let p3d_path = tmp.path().join("homodimer.p3d");
    let mut pw = StructureVaultWriter::new();
    let meta = RawChainAssemblyMeta {
        assembly1_homomer_copies: 2,
        assembly1_total_chains: 2,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };
    let prep = StructureVaultWriter::prepare_chain_input(p3d_a)
        .expect("prepare")
        .with_assembly_entry(meta, P3D_NO_ASSEMBLY_ENTRY);
    pw.add_prepared_chain(prep).expect("add prepared");
    pw.finish(&p3d_path).expect("finish p3d");
    let p3d = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("p3d open"),
    );
    let svc = VaultService::new(reader).with_structure_vault(p3d);

    let report = svc
        .audit_construct(&ConstructAuditQuery::new(&full))
        .expect("audit croppable homooligomer monomer");
    assert!(
        report.issues.iter().any(|i| {
            i.code == AuditDiagnosticCode::PdbNativeHomooligomerInfo && i.chain_id == Some(1)
        }),
        "Expected PDB_NATIVE_HOMOOLIGOMER_INFO on chain 1 in raw issues: {:?}",
        report.issues
    );
    let pc = report
        .post_crop
        .as_ref()
        .expect("Croppable SP-bearing monomer must populate post_crop");
    let resolved_all: Vec<AuditDiagnosticCode> = pc
        .resolved_codes
        .iter()
        .flat_map(|c| c.codes.iter().copied())
        .collect();
    assert!(
        resolved_all.contains(&AuditDiagnosticCode::SignalPeptideInCytosolic),
        "Non-vacuity check: SIGNAL_PEPTIDE_IN_CYTOSOLIC must be recorded in post_crop.resolved_codes: {resolved_all:?}"
    );
    assert!(
        !resolved_all.contains(&AuditDiagnosticCode::PdbNativeHomooligomerInfo),
        "Complex-phase PDB_NATIVE_HOMOOLIGOMER_INFO must NEVER be marked resolved on crop: {resolved_all:?}"
    );
    assert!(
        check_report_coherence(&report).is_empty(),
        "Report must remain coherent: {:?}",
        check_report_coherence(&report)
    );
}
