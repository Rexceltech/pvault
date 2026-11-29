use super::super::chain_eval::{ContextualMotifContext, partition_chain_motifs};
use super::super::*;
use super::fixtures::*;
use crate::linkers_orthologs::extract_chain_header_annotations;
use crate::variants::synthesize_chain_variant_panel;
use pvault_core::biophysics::{
    BiophysicsSummaryDto, ConstructCompartmentIntent, ConstructDiagnosticCategory,
    ConstructDiagnosticSeverity, ConstructPreFlightStatus, compute_soluble_core_crop,
    evaluate_cleavage_and_mature_profile, evaluate_isoelectric_buffer_audit,
    evaluate_terminal_boundary_caps, signal_peptide_cleavage_pos,
};
use pvault_core::types::{ClusterId, ConstructPos1, ConstructSpan1, ModelAtomSpan1, Residue};
use pvault_query::reader::ClusterSelector;
use pvault_storage::p3d::P3dStructuralSearchHitDto;
use roaring::RoaringBitmap;

#[test]
fn parse_audit_chains_tolerant_flags_empty_and_nucleotide_input() {
    let empty_rep = parse_audit_chains_tolerant("   ");
    assert!(empty_rep.chains.is_empty());
    assert_eq!(empty_rep.issues.len(), 1);
    assert_eq!(empty_rep.issues[0].code.as_str(), "EMPTY_SEQUENCE");
    assert_eq!(
        empty_rep.issues[0].severity,
        crate::AuditIssueSeverity::Error
    );

    let dna_rep = parse_audit_chains_tolerant(">cds_seq\nATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG");
    assert_eq!(dna_rep.chains.len(), 1);
    assert!(
        dna_rep
            .issues
            .iter()
            .any(|d| d.code.as_str() == "NUCLEOTIDE_LIKE_SEQUENCE"
                && d.severity == crate::AuditIssueSeverity::Error)
    );
}

#[test]
fn preflight_status_rolls_up_error_warning_pass() {
    assert_eq!(
        ConstructPreFlightStatus::from_counts(0, 0),
        ConstructPreFlightStatus::Pass
    );
    assert_eq!(
        ConstructPreFlightStatus::from_counts(0, 2),
        ConstructPreFlightStatus::Warning
    );
    assert_eq!(
        ConstructPreFlightStatus::from_counts(1, 3),
        ConstructPreFlightStatus::Error
    );
}

fn build_skipped_diagnostics_test_chain(residues: &[Residue]) -> ChainViabilityDto {
    let poly = pvault_core::types::PolypeptideSlice::full_length(residues);
    let bio = BiophysicsSummaryDto::from_polypeptide(poly);
    let mut chain_dto = ChainViabilityDto {
        chain_id: 1,
        identical_to_chain_id: None,
        header: "test_chain".to_owned(),
        seq_len: residues.len(),
        matched_accession: None,
        matched_seq_id: None,
        cluster_id: None,
        family_name: None,
        primary_template: None,
        neff: Some(1.0),
        homolog_count: 0,
        has_signal_peptide: bio.has_signal_peptide,
        signal_peptide_provenance: bio.signal_peptide_provenance,
        signal_peptide_cleavage_pos: signal_peptide_cleavage_pos(poly).and_then(ConstructPos1::new),
        tm_helices: bio.tm_helices,
        coiled_coils: bio.coiled_coils,
        longest_idr: bio.longest_idr,
        max_hydro_19: Some(bio.max_hydro_19),
        gravy: Some(bio.gravy),
        cys_count: bio.cys_count,
        aliphatic_index: Some(bio.aliphatic_index),
        net_charge_ph74: Some(bio.net_charge_ph74),
        protein_sol_score: None,
        status: ConstructPreFlightStatus::Pass,
        liability_motifs: Vec::new(),
        compartment_hints: Vec::new(),
        cofactors: Vec::new(),
        backup_orthologs: Vec::new(),
        cleavage_profile: Some(evaluate_cleavage_and_mature_profile(
            poly,
            ConstructCompartmentIntent::Cytosolic,
        )),
        buffer_audit: Some(evaluate_isoelectric_buffer_audit(residues)),
        cropped_buffer_audit: None,
        boundary_cap_audit: Some(evaluate_terminal_boundary_caps(
            poly,
            1,
            u16::try_from(residues.len()).unwrap_or(1),
        )),
        soluble_core_crop: Some(compute_soluble_core_crop(poly)),
        domains: Vec::new(),
        template_mutations: Vec::new(),
        putative_nglyc_positions: Vec::new(),
        inter_domain_linkers: Vec::new(),
        recommended_variants: Vec::new(),
        violations: Vec::new(),
        construct_fitness: None,
        surface_audit: Some(ChainSurfaceAuditDto {
            max_sap_8a: 1.6,
            exposed_free_cysteines: vec![pvault_3d::ExposedFreeCysDto {
                residue_1based: cpos(34),
                hse_up: 3,
                coord_8a: 2,
            }],
            exposed_free_cysteines_total_count: 1,
            protected_interface_residues_count: 2,
            ..ChainSurfaceAuditDto::default()
        }),
        construct_rescue: None,
        epistasis_gating_mode: None,
        epistasis: None,
    };
    chain_dto.recommended_variants = synthesize_chain_variant_panel(residues, &chain_dto);
    chain_dto
}

#[test]
fn skipped_diagnostics_and_rm116_variant_panel_synthesized_correctly() {
    let seq_str = "MKTIIALSYIFCLVFADYKDDDDKLEVLFQGPACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let residues: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
    let chain_dto = build_skipped_diagnostics_test_chain(&residues);
    // Without clade mutability evidence (clade_profile == None), cys_scrubbed must be omitted (INV-WAVE3-MUTABILITY-GATE-2).
    assert!(
        !chain_dto
            .recommended_variants
            .iter()
            .any(|v| v.variant_id == "cys_scrubbed")
    );

    let diags = build_test_chain_diagnostics(
        &chain_dto,
        ConstructCompartmentIntent::Cytosolic,
        false,
        &[],
        &[],
    );
    assert!(
        diags
            .iter()
            .any(|d| d.code.as_str() == "INTER_DOMAIN_LINKER_SKIPPED"
                && d.severity == ConstructDiagnosticSeverity::Skipped)
    );
    assert!(
        diags
            .iter()
            .any(|d| d.code.as_str() == "SECRETED_NGLYC_SKIPPED"
                && d.severity == ConstructDiagnosticSeverity::Skipped)
    );
    assert!(
        diags
            .iter()
            .any(|d| d.code.as_str() == "CLADE_CONSERVATION_SKIPPED"
                && d.severity == ConstructDiagnosticSeverity::Skipped)
    );
    assert!(
        diags
            .iter()
            .any(|d| d.code.as_str() == "PROSS_RESCUE_SKIPPED"
                && d.severity == ConstructDiagnosticSeverity::Skipped)
    );
    assert!(!diags.iter().any(|d| matches!(
        d.code.as_str(),
        "ELECTROSTATIC_DIPOLE_VISCOSITY_RISK"
            | "ELECTROSTATIC_SURFACE_PATCH"
            | "ISOELECTRIC_3D_SHIFT_CRASH"
            | "SURFACE_HYDROPHOBIC_PATCH_SAP"
            | "APO_NO_COFACTOR_PASS"
    )));
}

#[test]
fn fasta_header_preserves_short_id_and_extracts_subcell_cofactor_ec_annotations() {
    let fasta = ">chain_A [SUBCELL=Cytoplasm] [COFACTOR=Zn(2+)] EC=3.2.1.17\nACDEFGHIKLMNPQRSTVWY";
    let parsed = parse_audit_chains_tolerant(fasta);
    assert!(parsed.issues.is_empty());
    assert_eq!(parsed.chains.len(), 1);
    let chain = &parsed.chains[0];
    assert_eq!(chain.header, "chain_A");
    assert_eq!(
        chain.raw_header,
        "chain_A [SUBCELL=Cytoplasm] [COFACTOR=Zn(2+)] EC=3.2.1.17"
    );

    let mut compartments = Vec::new();
    let mut cofactors = Vec::new();
    let ec_class = extract_chain_header_annotations(chain, &mut compartments, &mut cofactors);
    assert_eq!(compartments, vec!["Cytoplasm".to_owned()]);
    assert_eq!(ec_class, Some(3));
    assert!(cofactors.contains(&"Zn(2+)".to_owned()));
    assert!(cofactors.contains(&"EC 3.2.1.17".to_owned()));

    let colabfold_chains =
        pvault_query::colabfold::parse_colabfold_fasta(fasta).expect("parse colabfold fasta");
    assert_eq!(colabfold_chains.len(), 1);
    assert_eq!(colabfold_chains[0].header, "chain_A");
    assert_eq!(
        colabfold_chains[0].raw_header,
        "chain_A [SUBCELL=Cytoplasm] [COFACTOR=Zn(2+)] EC=3.2.1.17"
    );
}

#[test]
fn construct_audit_domain_adts_preserve_snake_case_wire_representation() {
    for (status, expected) in [
        (ConstructNoveltyStatus::AlreadySolved, "already_solved"),
        (
            ConstructNoveltyStatus::HomologComplexKnown,
            "homolog_complex_known",
        ),
        (ConstructNoveltyStatus::NovelComplex, "novel_complex"),
        (ConstructNoveltyStatus::NovelMonomer, "novel_monomer"),
        (ConstructNoveltyStatus::None, "none"),
    ] {
        assert_eq!(status.as_str(), expected);
        assert_eq!(status.to_string(), expected);
        assert_eq!(&*status, expected);
        assert_eq!(status, expected);
    }

    for (defect, expected) in [
        (ConstructDefectKind::Deleted, "deleted"),
        (ConstructDefectKind::Substituted, "substituted"),
    ] {
        assert_eq!(defect.as_str(), expected);
        assert_eq!(defect.to_string(), expected);
        assert_eq!(&*defect, expected);
        assert_eq!(defect, expected);
    }

    for (action, expected) in [
        (DiagnosticActionKind::CropCore, "crop_core"),
        (DiagnosticActionKind::StripSignal, "strip_signal"),
        (DiagnosticActionKind::SwitchIntent, "switch_intent"),
        (DiagnosticActionKind::ApplyPross, "apply_pross"),
        (DiagnosticActionKind::SwapOrtholog, "swap_ortholog"),
        (DiagnosticActionKind::OpenPdb, "open_pdb"),
    ] {
        assert_eq!(action.as_str(), expected);
        assert_eq!(action.to_string(), expected);
        assert_eq!(&*action, expected);
        assert_eq!(action, expected);
        assert_eq!(DiagnosticActionKind::from_str_token(expected), Some(action));
        let diag = ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Warning,
            category: ConstructDiagnosticCategory::TopologyAndIntent,
            chain_id: Some(1),
            chain_ids: Vec::new(),
            chain_header: Some("chain_A".to_owned()),
            span: None,
            code: crate::AuditDiagnosticCode::SignalPeptideDetected,
            message: "test".to_owned(),
            remediation: None,
            action_kind: Some(action),
            action_payload: None,
            posterior_probability: None,
            evidence_terms: Vec::new(),
        };
        assert_eq!(
            diag.action_kind.map(DiagnosticActionKind::as_str),
            Some(expected)
        );
        assert_eq!(diag.action_kind, Some(action));
    }
}

fn eval_single_hit_novelty(
    hit: P3dStructuralSearchHitDto,
) -> crate::multimer::PdbNoveltyEvaluation {
    let mut csr = pvault_query::service::colabfold::ChainStructuralHitCsr::with_chain_capacity(1);
    csr.push_chain_hits(vec![hit]);
    crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::evaluate_stage5_pdb_novelty(
        &[],
        &csr,
        None,
    )
}

#[test]
fn wave1_pdb_novelty_coverage_gate_and_cofactor_helix_filter() {
    // 1. PDB novelty coverage gate: 9C3C_A at 93% identity but 44% query coverage must NOT report AlreadySolved
    let hit_partial = P3dStructuralSearchHitDto {
        chain_id: 0,
        accession: "9C3C_A".to_owned(),
        secondary_accession: Some("9C3C_A".to_owned()),
        description: "Rabbit dystroglycan partial ectodomain".to_owned(),
        tax_id: None,
        span_len: 393,
        mean_plddt: None,
        mean_b_factor: Some(22.0),
        resolution_angstroms: Some(1.9),
        source: "wwpdb".to_owned(),
        license: String::new(),
        alignment_score: 900,
        bit_score: 400.0,
        e_value: 1e-80,
        pct_id_1d: 93,
        pct_id_3di: 90,
        cov_query: 44,
        cov_target: 100,
        query_span: cspan(30, 422),
        target_span: ModelAtomSpan1::from_raw_1based(1, 393).expect("1..=393"),
        aln_len: 393,
        matches_1d: 365,
        mismatches_1d: 28,
        gap_opens: 0,
        cigar: "393M".to_owned(),
        tm_score: 0.94,
        superposed_rmsd_angstroms: Some(1.1),
        lddt: Some(0.91),
        fold_similarity_class: "same_fold".to_owned(),
    };
    let novelty_partial = eval_single_hit_novelty(hit_partial.clone());
    assert_eq!(
        novelty_partial.novelty_status,
        ConstructNoveltyStatus::HomologComplexKnown
    );
    assert_eq!(novelty_partial.shared_pdb_assemblies[0].max_cov_query, 44);
    assert!(novelty_partial.novelty_note.contains("44% query coverage"));

    let mut hit_full = hit_partial;
    hit_full.cov_query = 88;
    let novelty_full = eval_single_hit_novelty(hit_full);
    assert_eq!(
        novelty_full.novelty_status,
        ConstructNoveltyStatus::AlreadySolved
    );

    // 2. Motif partitioning: beta-sheet HVGKH (his_metal_hx3h) is rejected without 3D 3-ligand corroboration, while canonical 5-mer SEA GSIVV is flagged
    let sheet_seq: Vec<Residue> = "LGSIVVHVGKHA"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let rad = std::f32::consts::PI / 180.0;
    let sheet_angles = vec![(-120.0 * rad, 120.0 * rad, std::f32::consts::PI); sheet_seq.len()];
    let sheet_atoms = pvault_3d::nerf::synthesize_ideal_backbone(&sheet_seq, &sheet_angles);
    let slice = pvault_core::types::PolypeptideSlice::full_length(&sheet_seq);
    let raw_motifs = pvault_query::prosite::scan_sequence_motifs(slice, None, false);
    let full_span =
        ConstructSpan1::from_raw_1based(1, u16::try_from(sheet_seq.len()).unwrap_or(u16::MAX));
    let partitioned = partition_chain_motifs(
        &raw_motifs,
        &ContextualMotifContext {
            construct_slice: slice,
            intent: ConstructCompartmentIntent::Secreted,
            has_signal_peptide: false,
            sp_cleavage_pos: None,
            tm_helices: 0,
            target_core_bounds: full_span,
            mature_span: full_span,
            topology_spans: &[],
            atoms0: Some(&sheet_atoms),
            gap_runs: &[],
            projection: None,
            states_3di: None,
            refuted_3d_metal_spans: &[],
            metal_coordinated_residues: &[],
            disulfide_bonded_residues: &[],
            redox_occupied_cys_1based: &[],
            has_full_cov_exp_pdb: false,
            verified_3d_cofactors: &[],
            pdom_sea_spans: &[full_span.expect("valid span")],
            pdom_cofactors: &[],
            has_cytochrome_c_pdom: false,
            raw_membrane_n_term_topology:
                pvault_core::biophysics::MembraneNTermTopology::Indeterminate,
        },
    );
    assert!(
        partitioned.cofactors.is_empty(),
        "Non-helical beta-strand H-x(3)-H must be filtered out when 3D coordinates are present"
    );
    assert!(
        partitioned
            .liability_motifs
            .iter()
            .any(|m| m.display.starts_with("@sea_autoproteolysis")),
        "SEA-like GSI autoproteolysis motif must be recorded under Secreted context"
    );
}

#[test]
fn audit_construct_explicit_invalid_input_does_not_substitute_centroid_while_empty_does() {
    let (_tmp, svc, seqs) = build_polymorphic_audit_test_service();

    for invalid_raw in ["12345", "---"] {
        let mut q_invalid = ConstructAuditQuery::new(invalid_raw);
        q_invalid.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
        let rep = svc
            .audit_construct(&q_invalid)
            .expect("invalid sequence without batch/dms returns structured error report");
        assert_eq!(rep.status, ConstructPreFlightStatus::Error);
        assert!(
            rep.chains.is_empty(),
            "must not substitute cluster centroid for {invalid_raw:?}"
        );
        assert!(
            rep.all_diagnostics()
                .iter()
                .any(|d| d.code.as_str() == "EMPTY_SEQUENCE")
        );

        let mut q_invalid_dms = ConstructAuditQuery::new(invalid_raw);
        q_invalid_dms.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
        q_invalid_dms.dms_span = Some(cspan(1, 4));
        assert!(
            svc.audit_construct(&q_invalid_dms).is_err(),
            "non-empty invalid input with dms_span must fail closed"
        );
    }

    let mut q_empty = ConstructAuditQuery::new("   ");
    q_empty.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let centroid_rep = svc
        .audit_construct(&q_empty)
        .expect("empty sequence with explicit cluster_selector audits cluster centroid");
    assert_eq!(centroid_rep.chains.len(), 1);
    assert_eq!(centroid_rep.chains[0].header, "cluster_0_centroid");
    assert_eq!(centroid_rep.chains[0].seq_len, seqs[0].len());
}

#[test]
fn audit_construct_propagates_max_active_cols_into_hoisted_epistasis() {
    let (_tmp, svc, seqs) = build_polymorphic_audit_test_service();

    let mut q_small = ConstructAuditQuery::new(&seqs[0]);
    q_small.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    q_small.include_epistasis = true;
    q_small.max_active_cols = 4;
    let rep_small = svc
        .audit_construct(&q_small)
        .expect("audit max_active_cols=4");
    let ep_small = rep_small.chains[0]
        .epistasis
        .as_ref()
        .expect("epistasis present");
    assert_eq!(ep_small.active_columns, 4);

    let mut q_large = ConstructAuditQuery::new(&seqs[0]);
    q_large.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    q_large.include_epistasis = true;
    q_large.max_active_cols = 10;
    let rep_large = svc
        .audit_construct(&q_large)
        .expect("audit max_active_cols=10");
    let ep_large = rep_large.chains[0]
        .epistasis
        .as_ref()
        .expect("epistasis present");
    assert_eq!(ep_large.active_columns, 10);
    assert!(ep_large.active_columns > ep_small.active_columns);
}

#[test]
fn audit_construct_decouples_dms_top_k_from_epistasis_top_k() {
    let (_tmp, svc, seqs) = build_polymorphic_audit_test_service();

    let mut q = ConstructAuditQuery::new(&seqs[0]);
    q.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    q.include_epistasis = true;
    q.top_k = 3;
    q.dms_top_k = Some(45);
    q.dms_span = Some(cspan(1, 5));

    let rep = svc
        .audit_construct(&q)
        .expect("audit with decoupled dms_top_k");
    let ep = rep.chains[0].epistasis.as_ref().expect("epistasis report");
    assert!(ep.top_couplings.len() <= 3);
    let dms = rep.dms_window.expect("dms window report");
    assert_eq!(dms.top_single_mutants.len(), 45);
    assert!(dms.top_single_mutants.len() > ep.top_couplings.len());
}

#[test]
fn audit_construct_fails_closed_on_missing_or_empty_clade_and_discovers_batch_seed_cluster() {
    let (_tmp, svc, seqs) = build_polymorphic_audit_test_service();

    // 1. Malformed batch / DMS bounds fail closed before any early return
    let empty_batch: &[String] = &[];
    let mut q_empty_batch = ConstructAuditQuery::new("");
    q_empty_batch.batch_construct_seqs = Some(empty_batch);
    assert!(svc.audit_construct(&q_empty_batch).is_err());

    assert!(
        ConstructSpan1::from_raw_1based(0, 4).is_none()
            && ConstructSpan1::from_raw_1based(5, 4).is_none()
    );

    let mut q_wide_dms = ConstructAuditQuery::new("");
    q_wide_dms.dms_span = Some(cspan(1, 66));
    assert!(svc.audit_construct(&q_wide_dms).is_err());

    // 2. Empty sequence + no cluster + DMS fails closed
    let mut q_orphan_dms = ConstructAuditQuery::new("");
    q_orphan_dms.dms_span = Some(cspan(1, 4));
    assert!(svc.audit_construct(&q_orphan_dms).is_err());

    // 3. Unmatched orphan construct + batch degrades gracefully with BATCH_RANKING_SKIPPED
    //    while preserving the full 1D construct audit (`INV-W3A-4`).
    let orphan_seq = "WWWWWWWWWWWWWWWWWWWWWWWW";
    let orphan_batch = [orphan_seq.to_owned()];
    let mut q_orphan_batch = ConstructAuditQuery::new(orphan_seq);
    q_orphan_batch.batch_construct_seqs = Some(&orphan_batch);
    let rep_orphan_batch = svc
        .audit_construct(&q_orphan_batch)
        .expect("orphan construct + batch degrades gracefully");
    assert!(rep_orphan_batch.batch_leaderboard.is_none());
    assert!(
        rep_orphan_batch
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "BATCH_RANKING_SKIPPED"
                && d.severity == ConstructDiagnosticSeverity::Skipped)
    );

    // 4. Explicit cluster + empty WHERE bitmap + DMS degrades gracefully with DMS_SKIPPED (`INV-W3A-4`).
    let empty_bm = RoaringBitmap::new();
    let mut q_empty_clade = ConstructAuditQuery::new(&seqs[0]);
    q_empty_clade.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    q_empty_clade.candidate_seqs = Some(&empty_bm);
    q_empty_clade.dms_span = Some(cspan(1, 4));
    let rep_empty_clade = svc
        .audit_construct(&q_empty_clade)
        .expect("empty WHERE clade + DMS degrades gracefully");
    assert!(rep_empty_clade.dms_window.is_none());
    assert!(
        rep_empty_clade
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "DMS_SKIPPED"
                && d.severity == ConstructDiagnosticSeverity::Skipped)
    );

    // 5. Empty fasta_or_seq + no explicit cluster + homologous batch_construct_seqs[0] auto-discovers cluster 0!
    let batch_candidates = [
        format!(">cand_wt\n{}", seqs[0]),
        format!(">cand_var\n{}", seqs[1]),
    ];
    let mut q_batch_only = ConstructAuditQuery::new("");
    q_batch_only.batch_construct_seqs = Some(&batch_candidates);
    let batch_rep = svc
        .audit_construct(&q_batch_only)
        .expect("batch_construct_seqs[0] auto-discovers cluster 0");
    assert_eq!(batch_rep.chains.len(), 1);
    assert_eq!(batch_rep.chains[0].cluster_id, Some(0));
    let lb = batch_rep
        .batch_leaderboard
        .expect("batch leaderboard present");
    assert_eq!(lb.len(), 2);
}

#[test]
fn req5_inter_domain_linker_3_branches_and_json_wire_cleanup() {
    use crate::dto::{ConstructDomainSource, ConstructDomainSpanDto};

    let seq: Vec<Residue> = "A"
        .repeat(80)
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let mut ch = super::fixtures::make_minimal_chain_dto(&seq);

    // Branch 1: 0 domains -> unannotated abstention
    let d0 = super::fixtures::build_test_chain_diagnostics(
        &ch,
        ConstructCompartmentIntent::Cytosolic,
        false,
        &[],
        &[],
    );
    let m0 = &d0
        .iter()
        .find(|d| d.code.as_str() == "INTER_DOMAIN_LINKER_SKIPPED")
        .expect("branch 0")
        .message;
    assert!(
        m0.contains("Domain boundaries unannotated — abstaining"),
        "got: {m0}"
    );

    // Branch 2: 1 domain -> single-domain architecture
    ch.domains = vec![ConstructDomainSpanDto {
        span: cspan(5, 75),
        source: ConstructDomainSource::PfamPdom,
        label: "PF00069 (Pkinase)".to_owned(),
    }];
    let d1 = super::fixtures::build_test_chain_diagnostics(
        &ch,
        ConstructCompartmentIntent::Cytosolic,
        false,
        &[],
        &[],
    );
    let m1 = &d1
        .iter()
        .find(|d| d.code.as_str() == "INTER_DOMAIN_LINKER_SKIPPED")
        .expect("branch 1")
        .message;
    assert!(
        m1.contains("Single-domain architecture (PF00069 (Pkinase) [5..=75])"),
        "got: {m1}"
    );

    // Branch 3: >= 2 adjacent domains with no >= 4 aa gap
    ch.domains.push(ConstructDomainSpanDto {
        span: cspan(76, 80),
        source: ConstructDomainSource::Domak3d,
        label: "3D-Dom2".to_owned(),
    });
    let d2 = super::fixtures::build_test_chain_diagnostics(
        &ch,
        ConstructCompartmentIntent::Cytosolic,
        false,
        &[],
        &[],
    );
    let m2 = &d2
        .iter()
        .find(|d| d.code.as_str() == "INTER_DOMAIN_LINKER_SKIPPED")
        .expect("branch 2")
        .message;
    assert!(
        m2.contains("2 domains resolved with no inter-domain linker gap >= 4 aa"),
        "got: {m2}"
    );
}

#[test]
fn req5_pdb_already_solved_omits_ge_at_100_pct_and_keeps_ge_below_100() {
    use pvault_core::types::ModelAtomSpan1;
    use pvault_query::colabfold::ParsedFastaChain;
    use pvault_query::service::colabfold::ChainStructuralHitCsr;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::p3d::P3dStructuralSearchHitDto;

    let seq_a: Vec<Residue> = "MKELQAVWSTHLDPCKKCGYVQNAERLKTGDFIYMKELQA"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let seq_b: Vec<Residue> = "MTRSTUVWXYACDEFGHIKLMNPQRSTVWYACDEFGHIKL"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let parsed = vec![
        ParsedFastaChain {
            chain_id: 0,
            header: "C1".to_owned(),
            raw_header: "C1".to_owned(),
            residues: seq_a,
            termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
        },
        ParsedFastaChain {
            chain_id: 1,
            header: "C2".to_owned(),
            raw_header: "C2".to_owned(),
            residues: seq_b,
            termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
        },
    ];
    let mk_hit = |cid: u32, acc: &str, pct_id: u8, cov: u8| P3dStructuralSearchHitDto {
        chain_id: cid,
        accession: acc.to_owned(),
        secondary_accession: Some(acc.to_owned()),
        description: "desc".to_owned(),
        tax_id: None,
        span_len: 40,
        mean_plddt: None,
        mean_b_factor: Some(18.0),
        resolution_angstroms: Some(1.8),
        source: "wwpdb".to_owned(),
        license: String::new(),
        alignment_score: 400,
        bit_score: 200.0,
        e_value: 1e-40,
        pct_id_1d: pct_id,
        pct_id_3di: 95,
        cov_query: cov,
        cov_target: cov,
        query_span: cspan(1, 40),
        target_span: ModelAtomSpan1::from_raw_1based(1, 40).expect("1..=40"),
        aln_len: 40,
        matches_1d: u16::from(pct_id) * 40 / 100,
        mismatches_1d: 40 - u16::from(pct_id) * 40 / 100,
        gap_opens: 0,
        cigar: "40M".to_owned(),
        tm_score: 0.98,
        superposed_rmsd_angstroms: Some(0.5),
        lddt: Some(0.95),
        fold_similarity_class: "same_fold".to_owned(),
    };

    let mut hits_100 = ChainStructuralHitCsr::with_chain_capacity(2);
    hits_100.push_chain_hits(vec![
        mk_hit(1, "1UQU_A", 100, 100),
        mk_hit(2, "1UQU_B", 100, 100),
    ]);
    hits_100.push_chain_hits(vec![
        mk_hit(1, "1UQU_A", 100, 100),
        mk_hit(2, "1UQU_B", 100, 100),
    ]);
    let ev_100 =
        crate::AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&parsed, &hits_100, None);
    assert!(
        ev_100
            .novelty_note
            .contains("at 100% sequence identity (100% query coverage)"),
        "100% must omit '>= ': {}",
        ev_100.novelty_note
    );

    let mut hits_95 = ChainStructuralHitCsr::with_chain_capacity(2);
    hits_95.push_chain_hits(vec![
        mk_hit(1, "1UQU_A", 95, 92),
        mk_hit(2, "1UQU_B", 98, 96),
    ]);
    hits_95.push_chain_hits(vec![
        mk_hit(1, "1UQU_A", 95, 92),
        mk_hit(2, "1UQU_B", 98, 96),
    ]);
    let ev_95 =
        crate::AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&parsed, &hits_95, None);
    assert!(
        ev_95
            .novelty_note
            .contains("at >= 95% sequence identity (>= 92% query coverage)"),
        "<100% must retain '>= ': {}",
        ev_95.novelty_note
    );
}

#[test]
fn test_escaped_whitespace_bare_cr_and_fasta_colon_separator_diagnostics() {
    // 1. Escaped whitespace (`\n`, `\t`, `\r`) must yield EMPTY_SEQUENCE, never 1-aa `T`/`R`.
    for raw in ["   \\n\\t  ", "\\r\\n\\t\\r", "  \\r  "] {
        let rep = parse_audit_chains_tolerant(raw);
        assert!(rep.chains.is_empty(), "raw={raw:?} must yield 0 chains");
        assert_eq!(rep.issues.len(), 1);
        assert_eq!(rep.issues[0].code.as_str(), "EMPTY_SEQUENCE");
    }

    // 2. Bare literal `\r` FASTA separator normalizes to `\n` without losing the sequence body.
    let cr_fasta = parse_audit_chains_tolerant(">hdr_cr\\rACDEFGHIKLMNPQRSTVWY");
    assert_eq!(cr_fasta.chains.len(), 1);
    assert_eq!(cr_fasta.chains[0].header, "hdr_cr");
    assert_eq!(cr_fasta.chains[0].residues.len(), 20);
    assert!(cr_fasta.issues.is_empty());

    // 3. `:` inside FASTA sequence body emits specific FASTA_COLON_SEPARATOR_IGNORED warning
    //    without double-counting `:` in NON_IUPAC_CHARACTERS_STRIPPED.
    let mixed = parse_audit_chains_tolerant(">chainA\nACDEFGHIKLMNPQRSTVWY:MKTAYIAKQRQISFVKSHFS");
    assert_eq!(mixed.chains.len(), 1);
    assert_eq!(mixed.chains[0].residues.len(), 40);
    assert!(
        mixed.issues.iter().any(|d| {
            d.code.as_str() == "FASTA_COLON_SEPARATOR_IGNORED"
                && d.severity == crate::AuditIssueSeverity::Warning
                && d.category == ConstructDiagnosticCategory::InputValidation
                && d.message.contains("raw non-FASTA mode")
        }),
        "expected FASTA_COLON_SEPARATOR_IGNORED warning, got {:?}",
        mixed.issues
    );
    assert!(
        !mixed
            .issues
            .iter()
            .any(|d| d.code.as_str() == "NON_IUPAC_CHARACTERS_STRIPPED"),
        "colon must not be double-counted as generic NON_IUPAC_CHARACTERS_STRIPPED"
    );

    // 4. Raw non-FASTA `:` still splits cleanly into 2 chains with zero warnings.
    let raw_pair = parse_audit_chains_tolerant("ACDEFGHIKLMNPQRSTVWY:MKTAYIAKQRQISFVKSHFS");
    assert_eq!(raw_pair.chains.len(), 2);
    assert!(raw_pair.issues.is_empty());
}

#[test]
fn test_nucleotide_like_chain_short_circuits_monomer_and_preserves_multimer_siblings()
-> anyhow::Result<()> {
    use pvault_core::types::TopologyMode;
    use pvault_query::service::VaultService;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;
    use std::sync::Arc;

    let prot_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG";
    let prot_b = "HPHWFRKCLVNDYTWQSMPCVGHKLMNPQRTWYCFGHIKLMNPQRSTVWY";
    let dna = "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAGCCATTGTAATGGGCCGCTGAA";

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID FamA\n#=GF AC PF81001.1\n\
         #=GS PA_0/1-50 DE TaxID=9606\n\
         #=GS PA_1/1-50 DE TaxID=10090\n\
         PA_0/1-50 {prot_a}\n\
         PA_1/1-50 {prot_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamB\n#=GF AC PF81002.1\n\
         #=GS PB_0/1-50 DE TaxID=9606\n\
         #=GS PB_1/1-50 DE TaxID=10090\n\
         PB_0/1-50 {prot_b}\n\
         PB_1/1-50 {prot_b}\n//\n"
    );
    let tmp = tempfile::tempdir()?;
    let v_path = tmp.path().join("nuc_short_circuit.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&v_path)?;
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&v_path)?)?);
    let svc = VaultService::new(reader);

    // 1. Monomer DNA: ONLY InputValidation diagnostics (zero PASS/INFO/SKIPPED, zero cofactors, novelty None).
    let mono_dna = svc.audit_construct(&ConstructAuditQuery::new(&format!(">cds\n{dna}")))?;
    assert_eq!(mono_dna.status, ConstructPreFlightStatus::Error);
    assert_eq!(mono_dna.novelty_status, ConstructNoveltyStatus::None);
    assert_eq!(mono_dna.pass_count, 0);
    assert_eq!(mono_dna.info_count, 0);
    assert_eq!(mono_dna.skipped_count, 0);
    assert!(mono_dna.cofactors.is_empty());
    assert!(mono_dna.chains[0].cofactors.is_empty());
    assert_eq!(mono_dna.chains[0].status, ConstructPreFlightStatus::Error);
    assert!(
        mono_dna
            .all_diagnostics()
            .iter()
            .all(|d| d.category == ConstructDiagnosticCategory::InputValidation),
        "monomer DNA must emit ONLY InputValidation diagnostics: {:?}",
        mono_dna.all_diagnostics()
    );

    // 2. [DNA (chain 1), ProteinA (chain 2)]: ProteinA audits cleanly as Monomer while DNA short-circuits.
    let dna_plus_one = svc.audit_construct(&ConstructAuditQuery::new(&format!(
        ">cds\n{dna}\n>protA\n{prot_a}"
    )))?;
    assert_eq!(dna_plus_one.chains.len(), 2);
    assert_eq!(
        dna_plus_one.chains[0].status,
        ConstructPreFlightStatus::Error
    );
    assert_eq!(dna_plus_one.chains[1].cluster_id, Some(0));
    assert!(
        dna_plus_one
            .all_diagnostics()
            .into_iter()
            .filter(|d| d.chain_id == Some(1))
            .all(|d| d.category == ConstructDiagnosticCategory::InputValidation)
    );
    assert!(
        !dna_plus_one
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "MULTIMER_ZERO_PAIRED_SPECIES"
                || d.code.as_str() == "COMPLEX_BUFFER_PH_PASS"),
        "single valid protein + DNA must not emit multimer pairing/colysis diagnostics: {:?}",
        dna_plus_one.all_diagnostics()
    );

    // 3. [DNA (chain 1), ProteinA (chain 2), ProteinA (chain 3)]: valid subset is Homomer!
    let dna_plus_homo = svc.audit_construct(&ConstructAuditQuery::new(&format!(
        ">cds\n{dna}\n>protA1\n{prot_a}\n>protA2\n{prot_a}"
    )))?;
    assert!(
        dna_plus_homo
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "HOMOMER_COEVOLUTION_SKIPPED"),
        "DNA + homodimer must classify valid protein subset as Homomer: {:?}",
        dna_plus_homo.all_diagnostics()
    );

    // 4. [DNA (chain 1), ProteinA (chain 2), ProteinB (chain 3)]: valid subset pairs ProteinA+ProteinB!
    let dna_plus_hetero = svc.audit_construct(&ConstructAuditQuery::new(&format!(
        ">cds\n{dna}\n>protA\n{prot_a}\n>protB\n{prot_b}"
    )))?;
    assert_eq!(
        dna_plus_hetero.paired_species_count, 2,
        "DNA chain must not collapse paired_species_count of valid heteromer siblings"
    );

    // 5. Stage-5 PDB novelty preserves original 1-based chain_id (`2`, `3`) when chain 1 is DNA!
    assert_mixed_dna_stage5_pdb_novelty_preserves_chain_ids(dna, prot_a, prot_b);
    Ok(())
}

fn assert_mixed_dna_stage5_pdb_novelty_preserves_chain_ids(dna: &str, prot_a: &str, prot_b: &str) {
    use pvault_query::service::colabfold::ChainStructuralHitCsr;
    use pvault_storage::backend::LocalMmapStorage;

    let mk_pdb_hit = |cid: u32, acc: &str| P3dStructuralSearchHitDto {
        chain_id: cid,
        accession: acc.to_owned(),
        secondary_accession: Some(acc.to_owned()),
        description: "desc".to_owned(),
        tax_id: None,
        span_len: 50,
        mean_plddt: None,
        mean_b_factor: Some(18.0),
        resolution_angstroms: Some(2.0),
        source: "wwpdb".to_owned(),
        license: String::new(),
        alignment_score: 500,
        bit_score: 240.0,
        e_value: 1e-40,
        pct_id_1d: 100,
        pct_id_3di: 95,
        cov_query: 100,
        cov_target: 100,
        query_span: ConstructSpan1::from_raw_1based(1, 50).expect("span"),
        target_span: ModelAtomSpan1::from_raw_1based(1, 50).expect("span"),
        aln_len: 50,
        matches_1d: 50,
        mismatches_1d: 0,
        gap_opens: 0,
        cigar: "50M".to_owned(),
        tm_score: 0.95,
        superposed_rmsd_angstroms: Some(0.5),
        lddt: Some(0.95),
        fold_similarity_class: "same_fold".to_owned(),
    };
    let parsed_mix =
        parse_audit_chains_tolerant(&format!(">cds\n{dna}\n>protA\n{prot_a}\n>protB\n{prot_b}"));
    let mut csr = ChainStructuralHitCsr::with_chain_capacity(3);
    csr.push_chain_hits(Vec::new());
    csr.push_chain_hits(vec![mk_pdb_hit(1, "9XYZ_A")]);
    csr.push_chain_hits(vec![mk_pdb_hit(2, "9XYZ_B")]);
    let modes = [
        crate::chain_eval::ChainAuditExecutionMode::NucleotideLikeShortCircuit,
        crate::chain_eval::ChainAuditExecutionMode::FullProtein,
        crate::chain_eval::ChainAuditExecutionMode::FullProtein,
    ];
    let nov = crate::AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty_for_valid_chains(
        &parsed_mix.chains,
        &csr,
        None,
        &modes,
    );
    assert_eq!(nov.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    let mapped_cids: Vec<u32> = nov.shared_pdb_assemblies[0]
        .subunit_mappings
        .iter()
        .map(|m| m.query_chain_id)
        .collect();
    assert_eq!(mapped_cids, vec![2, 3]);

    // Paralogous subunit competition on [DNA (#1), protA (#2), protB (#3)] competing for the same
    // single PDB chain `9XYZ_A` must report `Chain #2 ('protA')` and `Chain #3 ('protB')`, never `Chain #1`.
    let mut csr_paralog = ChainStructuralHitCsr::with_chain_capacity(3);
    csr_paralog.push_chain_hits(Vec::new());
    csr_paralog.push_chain_hits(vec![mk_pdb_hit(1, "9XYZ_A")]);
    csr_paralog.push_chain_hits(vec![mk_pdb_hit(1, "9XYZ_A")]);
    let nov_paralog =
        crate::AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty_for_valid_chains(
            &parsed_mix.chains,
            &csr_paralog,
            None,
            &modes,
        );
    let paralog_diag = nov_paralog
        .paralog_competition_diagnostics
        .iter()
        .find(|d| d.code.as_str() == "PARALOGOUS_SUBUNIT_COMPETITION")
        .expect(
            "competing non-identical paralogs on 9XYZ_A must emit PARALOGOUS_SUBUNIT_COMPETITION",
        );
    assert!(
        paralog_diag.message.contains("Chain #2 ('protA')")
            && paralog_diag.message.contains("Chain #3 ('protB')")
            && !paralog_diag.message.contains("Chain #1"),
        "PARALOGOUS_SUBUNIT_COMPETITION must preserve original 1-based chain IDs: {}",
        paralog_diag.message
    );
}

#[test]
fn test_short_peptide_skips_homology_on_large_unfiltered_vault_preserving_1d_and_siblings()
-> anyhow::Result<()> {
    use pvault_core::types::TopologyMode;
    use pvault_query::service::VaultService;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::syncmer_index::SYNCMER_SHORTLIST_GATE;
    use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
    use std::sync::Arc;

    const NUM_CLUSTERS: usize = SYNCMER_SHORTLIST_GATE + 32;
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let long_homolog = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG";
    let short_pep = "MKTAYIAKQR"; // 10 aa < 16

    let tmp = tempfile::tempdir()?;
    let v_path = tmp.path().join("large_short_pep.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    for cid in 0..NUM_CLUSTERS {
        let centroid: Vec<Residue> = if cid == 0 {
            long_homolog
                .bytes()
                .map(|b| Residue::from_ascii(b).expect("aa"))
                .collect()
        } else if cid == 1 {
            short_pep
                .bytes()
                .map(|b| Residue::from_ascii(b).expect("aa"))
                .collect()
        } else {
            let mut seq = Vec::with_capacity(24);
            let mut x = (cid as u64)
                .wrapping_mul(2_862_933_555_777_941_757)
                .wrapping_add(3);
            for _ in 0..24 {
                x = x.wrapping_mul(2_862_933_555_777_941_757).wrapping_add(3);
                let idx = usize::try_from((x >> 33) % 20).expect("mod 20");
                seq.push(Residue::from_ascii(alphabet[idx]).expect("aa"));
            }
            seq
        };
        let c_len = u16::try_from(centroid.len()).expect("len");
        writer.add_cluster(IngestCluster {
            family_accession: format!("PF{cid:05}"),
            family_id_name: format!("C{cid:05}"),
            col_entropy_bins: vec![pvault_core::types::EntropyBin::Low; centroid.len()],
            centroid,
            members: vec![IngestMember::centroid(
                format!("SEQ{cid:05}"),
                String::new(),
                None,
                c_len,
            )],
        })?;
    }
    writer.finish(&v_path)?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&v_path)?)?);
    let svc = VaultService::new(reader);

    // 1. Multimer [10-aa short peptide, 50-aa vault homolog]: chain 1 skips homology with
    //    SHORT_PEPTIDE_HOMOLOGY_SKIPPED while preserving 1D biophysics/cleavage/buffer/N-degron,
    //    and chain 2 resolves its homolog cluster (0) normally!
    let mix = svc.audit_construct(&ConstructAuditQuery::new(&format!(
        ">pep10\n{short_pep}\n>long50\n{long_homolog}"
    )))?;
    assert_eq!(mix.chains.len(), 2);
    assert!(mix.chains[0].cluster_id.is_none());
    assert_eq!(mix.chains[0].cp().expressed_len, 10);
    assert_eq!(mix.chains[0].cp().neo_n_terminus, 'M');
    assert!(mix.chains[0].buf().active_pi > 0.0);
    assert!(
        mix.all_diagnostics().iter().any(|d| {
            d.chain_id == Some(1)
                && d.code.as_str() == "SHORT_PEPTIDE_HOMOLOGY_SKIPPED"
                && d.severity == ConstructDiagnosticSeverity::Skipped
                && d.category == ConstructDiagnosticCategory::EvolutionaryEpistasis
        }),
        "short peptide on large unfiltered vault must emit SHORT_PEPTIDE_HOMOLOGY_SKIPPED: {:?}",
        mix.all_diagnostics()
    );
    assert_eq!(
        mix.chains[1].cluster_id,
        Some(0),
        "longer sibling chain in multimer must remain unaffected"
    );

    // 2. Singleton-WHERE seeded 10-aa vault member (`seq_id = 1`, cluster 1) still resolves its
    //    own cluster in O(1) without being downgraded to ShortPeptide1dOnly!
    let mut singleton_bm = RoaringBitmap::new();
    singleton_bm.insert(1);
    let mut q_singleton = ConstructAuditQuery::new("");
    q_singleton.candidate_seqs = Some(&singleton_bm);
    let seeded_rep = svc.audit_construct(&q_singleton)?;
    assert_eq!(seeded_rep.chains[0].cluster_id, Some(1));
    assert!(
        !seeded_rep
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "SHORT_PEPTIDE_HOMOLOGY_SKIPPED")
    );
    Ok(())
}

#[test]
fn test_protein_sol_cytosolic_intent_gating_short_skip_and_two_slice_reconciliation() {
    use pvault_core::biophysics::protein_sol_scaled_solubility;

    // 1. Short (< 20 aa) Cytosolic peptide -> protein_sol_score: None + SKIPPED
    let short_seq: Vec<Residue> = b"MKTAYIAKQRQISFV"
        .iter()
        .map(|&b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let short_ch = make_minimal_chain_dto(&short_seq);
    let short_diags = build_test_chain_diagnostics(
        &short_ch,
        ConstructCompartmentIntent::Cytosolic,
        false,
        &[],
        &[],
    );
    assert!(
        short_diags.iter().any(|d| {
            d.code.as_str() == "CYTOSOLIC_EXPRESSION_SOLUBILITY_SKIPPED"
                && d.severity == ConstructDiagnosticSeverity::Skipped
        }),
        "Short (<20 aa) Cytosolic chain must emit CYTOSOLIC_EXPRESSION_SOLUBILITY_SKIPPED: {short_diags:?}"
    );

    // 2. Non-Cytosolic intents (Secreted, Membrane) -> SKIPPED even when >= 20 aa
    let soluble_seq: Vec<Residue> = b"DEKDEKDEKVAEKDEKVAEKDEKVAEDEKVAEKDEK"
        .iter()
        .map(|&b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let mut sol_ch = make_minimal_chain_dto(&soluble_seq);
    sol_ch.protein_sol_score = None;
    for intent in [
        ConstructCompartmentIntent::Secreted,
        ConstructCompartmentIntent::Membrane,
    ] {
        let diags = build_test_chain_diagnostics(&sol_ch, intent, false, &[], &[]);
        assert!(
            diags.iter().any(|d| {
                d.code.as_str() == "CYTOSOLIC_EXPRESSION_SOLUBILITY_SKIPPED"
                    && d.severity == ConstructDiagnosticSeverity::Skipped
            }),
            "Non-Cytosolic intent {intent:?} must skip Protein-Sol: {diags:?}"
        );
    }

    // 3. Cytosolic >= 20 aa: high solubility emits PASS, low solubility emits Warning cleanly decoupled from ISOELECTRIC_CRASH_PH74
    sol_ch.protein_sol_score = Some(protein_sol_scaled_solubility(&soluble_seq));
    let pass_diags = build_test_chain_diagnostics(
        &sol_ch,
        ConstructCompartmentIntent::Cytosolic,
        false,
        &[],
        &[],
    );
    assert!(
        pass_diags.iter().any(|d| {
            d.code.as_str() == "CYTOSOLIC_EXPRESSION_SOLUBILITY_PASS"
                && d.severity == ConstructDiagnosticSeverity::Pass
        }),
        "High Protein-Sol (>= 0.45) must emit PASS: {pass_diags:?}"
    );

    let insol_str = "FWYLHRACGNQSTMIWFLHD".repeat(20);
    let insol_seq: Vec<Residue> = insol_str
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let mut insol_ch = make_minimal_chain_dto(&insol_seq);
    insol_ch.protein_sol_score = Some(protein_sol_scaled_solubility(&insol_seq));
    let low_diags = build_test_chain_diagnostics(
        &insol_ch,
        ConstructCompartmentIntent::Cytosolic,
        false,
        &[],
        &[],
    );
    assert!(
        low_diags.iter().any(|d| {
            d.code.as_str() == "CYTOSOLIC_EXPRESSION_SOLUBILITY_LOW"
                && d.severity == ConstructDiagnosticSeverity::Warning
        }),
        "Low Protein-Sol (< 0.35) must emit Warning: {low_diags:?}"
    );
}

fn run_audit_polish_chain_diags(
    chain: &ChainViabilityDto,
    include_rescue: bool,
    clade_outcome: &crate::chain_eval::CladeEvalOutcome,
    pross_abstention: Option<crate::surface_and_rescue::ProssRescueAbstention>,
) -> Vec<ConstructDiagnosticItemDto> {
    use crate::chain_eval::{
        ChainAuditExecutionMode, LinkerEvalOutcome, RescueTrackOutcome, SurfaceCysEval,
    };
    use crate::diagnostics::{AuditedSlice, OrthologComplexContext, emit_slice_diagnostics};
    use crate::surface_and_rescue::{ProssRescueAbstention, SerpRescueAbstention};
    use pvault_core::biophysics::MembraneNTermTopology;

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
        vault_name: None,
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
fn audit_polish_6_clade_conservation_fail_closed() {
    use crate::chain_eval::CladeEvalOutcome;

    let seq_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQ";
    let seq: Vec<Residue> = seq_str
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let mut ch = make_minimal_chain_dto(&seq);
    ch.homolog_count = 12;
    ch.neff = Some(8.4);

    for (label, status) in [
        (
            "unaligned_0pct",
            CladeEvalOutcome::UnalignedMismatch {
                aligned_pct_id: 0.0,
                aligned_cols: 0,
            },
        ),
        (
            "singleton",
            CladeEvalOutcome::ShallowClade {
                cluster_homologs: 1,
                aligned_homologs: 1,
                neff: 1.0,
                aligned_pct_id: 95.0,
                reason: crate::chain_eval::ShallowCladeReason::SingletonOrLowNeff,
            },
        ),
        ("fail_closed_default", CladeEvalOutcome::default()),
    ] {
        let diags = run_audit_polish_chain_diags(&ch, false, &status, None);
        assert!(
            diags.iter().any(|d| {
                d.code.as_str() == "CLADE_CONSERVATION_SKIPPED"
                    && d.severity == ConstructDiagnosticSeverity::Skipped
            }),
            "{label}: expected CLADE_CONSERVATION_SKIPPED: {diags:?}"
        );
        assert!(
            !diags
                .iter()
                .any(|d| d.code.as_str() == "CLADE_CONSERVATION_PASS"),
            "{label}: must NOT emit CLADE_CONSERVATION_PASS: {diags:?}"
        );
    }
}

#[test]
fn audit_polish_6_pross_single_source_abstention() {
    use crate::chain_eval::CladeEvalOutcome;
    use crate::surface_and_rescue::{MIN_PROSS_MSA_NEFF, ProssRescueAbstention};
    use pvault_storage::backend::LocalMmapStorage;

    let fx = build_partial_domain_rescue_fixture();
    let surf_full = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&fx.partial_p3d),
        pvault_core::types::PolypeptideSlice::full_length(&fx.dag1),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    let mut shallow_clade = fx.full_clade.clone();
    shallow_clade.neff = 4.96;
    let (shallow_rescue, shallow_abst, _) =
        crate::AuditSvc::<LocalMmapStorage>::evaluate_construct_rescue_report_with_3d_and_abstention(
            pvault_core::types::PolypeptideSlice::full_length(&fx.dag1),
            &shallow_clade,
            &fx.full_hoisted,
            &crate::surface_and_rescue::RescueEval3dContext {
                precomputed_3d: Some(&fx.partial_p3d),
                cached_active_hse: surf_full.cached_active_hse.as_deref(),
                projection: surf_full.projection.as_ref(),
                quaternary_interface_mask: None,
                cofactor_pocket_mask: None,
                construct_topology_exclude_mask: Some(surf_full.construct_topo_mask.as_ref()),
                atom_topology_exclude_mask: Some(surf_full.atom_topo_mask.as_ref()),
                metal_coordinated_construct_positions: None,
                intent: ConstructCompartmentIntent::Cytosolic,
                fold_authority: None,
                antibody_ig_v: false,
                topology_class: crate::chain_eval::ChainTopologyClass::Globular,
                active_vault_name: None,
                mpnn_models: None,
                raw_non_titratable_cys_masked: surf_full.raw_non_titratable_cys_masked,
            },
            (8, 4),
        );
    assert!(
        shallow_rescue.pross_rescue_mutations.is_empty(),
        "Shallow clade (Neff=4.96 < {MIN_PROSS_MSA_NEFF}) must suppress PROSS mutations"
    );
    assert_eq!(
        shallow_abst,
        Some(ProssRescueAbstention::ShallowClade {
            clade_neff: 4.96,
            sampled_rows: fx.full_hoisted.sampled_rows,
        })
    );
    let mut ch_rounded = make_minimal_chain_dto(&fx.dag1);
    ch_rounded.neff = Some(5.0);
    ch_rounded.surface_audit = surf_full.surface_audit;
    let pross_skip_diags = run_audit_polish_chain_diags(
        &ch_rounded,
        true,
        &CladeEvalOutcome::Audited {
            cluster_homologs: 16,
            aligned_homologs: 16,
            neff: 4.96,
            aligned_pct_id: 95.0,
            violations: Vec::new(),
            aligned_span: None,
            unaudited_segments: Vec::new(),
        },
        shallow_abst,
    );
    assert!(
        pross_skip_diags.iter().any(|d| {
            d.code.as_str() == "PROSS_RESCUE_SKIPPED"
                && d.severity == ConstructDiagnosticSeverity::Skipped
                && d.message.contains("uniref30_2601")
        }),
        "Primary clade PROSS abstention must emit PROSS_RESCUE_SKIPPED even when chain.neff rounds to 5.0: {pross_skip_diags:?}"
    );
}

#[test]
fn audit_polish_6_singleton_dms_and_protease_n_degron_remediation() {
    use pvault_storage::backend::LocalMmapStorage;

    let seq_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQ";
    let seq: Vec<Residue> = seq_str
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let fx = build_partial_domain_rescue_fixture();

    let mut singleton_hoisted = fx.full_hoisted;
    singleton_hoisted.sampled_rows = 1;
    let mut singleton_ch = make_minimal_chain_dto(&seq);
    singleton_ch.cluster_id = Some(42);
    singleton_ch.homolog_count = 1;
    singleton_ch.neff = Some(1.0);
    let mut q_dms = ConstructAuditQuery::new(seq_str);
    q_dms.vault_name = Some("sprot2503");
    q_dms.dms_span = Some(cspan(1, 5));
    let outcome = crate::AuditSvc::<LocalMmapStorage>::evaluate_optional_batch_and_dms(
        crate::chain_eval::BatchDmsResidues {
            batch_ref: Some(&seq),
            dms_frame: Some(crate::chain_eval::DmsConstructFrame {
                expressed_len: seq.len(),
                cargo_residues: &seq,
                cargo_span_expressed: ConstructSpan1::from_raw_1based(
                    1,
                    u16::try_from(seq.len()).expect("len"),
                ),
            }),
            parent_folded_core_cargo_span: None,
        },
        Some(&singleton_hoisted),
        Some(&singleton_ch),
        &q_dms,
        false,
        None,
        None,
    )
    .expect("singleton cluster DMS must degrade gracefully with DMS_SKIPPED");
    assert!(outcome.dms_window.is_none());
    let dms_skip = outcome
        .skipped_diagnostics
        .iter()
        .find(|d| {
            d.code.as_str() == "DMS_SKIPPED" && d.severity == ConstructDiagnosticSeverity::Skipped
        })
        .expect("must emit DMS_SKIPPED on singleton cluster");
    assert!(
        dms_skip.message.contains("cluster 42")
            && dms_skip.message.contains("sprot2503")
            && dms_skip.message.contains("1 homolog"),
        "Actionable singleton DMS_SKIPPED message expected, got: {}",
        dms_skip.message
    );
    assert!(
        dms_skip
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("uniref30_2601")),
        "sprot2503 singleton DMS_SKIPPED remediation should suggest uniref30_2601, got: {:?}",
        dms_skip.remediation
    );

    // Out-of-bounds centroid-frame dms_span on a cluster-only singleton MUST still fail closed (`Err`)!
    let oob_start = u16::try_from(singleton_hoisted.centroid_residues.len() + 1).expect("u16");
    let mut q_oob_centroid = ConstructAuditQuery::new("");
    q_oob_centroid.vault_name = Some("sprot2503");
    q_oob_centroid.dms_span = Some(cspan(oob_start, oob_start + 5));
    let oob_err = crate::AuditSvc::<LocalMmapStorage>::evaluate_optional_batch_and_dms(
        crate::chain_eval::BatchDmsResidues {
            batch_ref: None,
            dms_frame: None,
            parent_folded_core_cargo_span: None,
        },
        Some(&singleton_hoisted),
        Some(&singleton_ch),
        &q_oob_centroid,
        false,
        None,
        None,
    )
    .expect_err("out-of-bounds centroid dms_span must fail closed even on singleton cluster")
    .to_string();
    assert!(oob_err.contains("Invalid scan_mutagenesis_span"));
}

#[test]
fn audit_polish_6_protease_n_degron_remediation() {
    let seq_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQ";
    let tev_f_res: Vec<Residue> = format!("MGSSHHHHHHSSGENLYFQF{seq_str}")
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let mut tev_ch = make_minimal_chain_dto(&tev_f_res);
    tev_ch.cleavage_profile = Some(
        pvault_core::biophysics::evaluate_cleavage_and_mature_profile_with_sp_and_masked_cys(
            pvault_core::types::PolypeptideSlice::full_length(&tev_f_res),
            ConstructCompartmentIntent::Cytosolic,
            pvault_core::biophysics::SignalPeptideOverride::Predicted,
            0,
        ),
    );
    assert!(tev_ch.cp().cleavage_pos.is_some());
    assert!(tev_ch.cp().protease_site.is_some());
    let tev_diags = build_test_chain_diagnostics(
        &tev_ch,
        ConstructCompartmentIntent::Cytosolic,
        false,
        &[],
        &[],
    );
    let nd_diag = tev_diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::NDegronHalfLifeRisk)
        .expect("His6-TEV-F must emit N_DEGRON_HALF_LIFE_RISK");
    let rem = nd_diag.remediation.as_deref().unwrap_or("");
    assert!(
        rem.contains("Gly, Ser, or Ala spacer") && rem.contains("TEV"),
        "{rem}"
    );
    assert!(
        !rem.contains("avoid flush SUMO") && !rem.contains("use a TEV/3C protease site"),
        "{rem}"
    );
}
