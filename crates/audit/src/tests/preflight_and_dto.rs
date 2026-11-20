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
    assert_eq!(empty_rep.diagnostics.len(), 1);
    assert_eq!(empty_rep.diagnostics[0].code, "EMPTY_SEQUENCE");
    assert_eq!(
        empty_rep.diagnostics[0].severity,
        ConstructDiagnosticSeverity::Error
    );

    let dna_rep = parse_audit_chains_tolerant(">cds_seq\nATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG");
    assert_eq!(dna_rep.chains.len(), 1);
    assert!(
        dna_rep
            .diagnostics
            .iter()
            .any(|d| d.code == "NUCLEOTIDE_LIKE_SEQUENCE"
                && d.severity == ConstructDiagnosticSeverity::Error)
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
        neff: 1.0,
        homolog_count: 0,
        has_signal_peptide: bio.has_signal_peptide,
        signal_peptide_provenance: bio.signal_peptide_provenance,
        signal_peptide_cleavage_pos: signal_peptide_cleavage_pos(poly).and_then(ConstructPos1::new),
        tm_helices: bio.tm_helices,
        coiled_coils: bio.coiled_coils,
        longest_idr: bio.longest_idr,
        max_hydro_19: bio.max_hydro_19,
        gravy: bio.gravy,
        cys_count: bio.cys_count,
        aliphatic_index: bio.aliphatic_index,
        net_charge_ph74: bio.net_charge_ph74,
        status: ConstructPreFlightStatus::Pass,
        liability_motifs: Vec::new(),
        compartment_hints: Vec::new(),
        cofactors: Vec::new(),
        backup_orthologs: Vec::new(),
        cleavage_profile: evaluate_cleavage_and_mature_profile(
            poly,
            ConstructCompartmentIntent::Cytosolic,
        ),
        buffer_audit: evaluate_isoelectric_buffer_audit(residues),
        cropped_buffer_audit: None,
        chemical_liabilities: pvault_core::biophysics::scan_coil_gated_chemical_liabilities(
            residues, None,
        ),
        boundary_cap_audit: evaluate_terminal_boundary_caps(
            poly,
            1,
            u16::try_from(residues.len()).unwrap_or(1),
        ),
        soluble_core_crop: compute_soluble_core_crop(poly),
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
    assert!(diags.iter().any(|d| d.code == "INTER_DOMAIN_LINKER_SKIPPED"
        && d.severity == ConstructDiagnosticSeverity::Skipped));
    assert!(diags.iter().any(|d| d.code == "SECRETED_NGLYC_SKIPPED"
        && d.severity == ConstructDiagnosticSeverity::Skipped));
    assert!(diags.iter().any(|d| d.code == "CLADE_CONSERVATION_SKIPPED"
        && d.severity == ConstructDiagnosticSeverity::Skipped));
    assert!(
        diags.iter().any(|d| d.code == "PROSS_RESCUE_SKIPPED"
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
    assert!(parsed.diagnostics.is_empty());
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
            chain_header: Some("chain_A".to_owned()),
            construct_state: Some(ConstructDiagnosticState::Both),
            span: None,
            code: "TEST".to_owned(),
            message: "test".to_owned(),
            remediation: None,
            action_kind: Some(action.into()),
            action_payload: None,
        };
        assert_eq!(diag.action_kind.as_deref(), Some(expected));
        assert_eq!(diag.action_kind_enum(), Some(action));
    }
}

fn eval_single_hit_novelty(
    hit: P3dStructuralSearchHitDto,
) -> crate::multimer_novelty::PdbNoveltyEvaluation {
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
    let partitioned = partition_chain_motifs(
        &raw_motifs,
        &ContextualMotifContext {
            construct_slice: slice,
            intent: ConstructCompartmentIntent::Secreted,
            has_signal_peptide: false,
            sp_cleavage_pos: None,
            tm_helices: 0,
            target_core_bounds: ConstructSpan1::from_raw_1based(
                1,
                u16::try_from(sheet_seq.len()).unwrap_or(u16::MAX),
            ),
            mature_span: ConstructSpan1::from_raw_1based(
                1,
                u16::try_from(sheet_seq.len()).unwrap_or(u16::MAX),
            ),
            topology_spans: &[],
            atoms0: Some(&sheet_atoms),
            gap_runs: &[],
            projection: None,
            states_3di: None,
            refuted_3d_metal_spans: &[],
            verified_3d_hx3h_spans: &[],
            metal_coordinated_residues: &[],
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
        assert!(rep.diagnostics.iter().any(|d| d.code == "EMPTY_SEQUENCE"));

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

    // 3. Unmatched orphan construct + batch fails closed
    let orphan_seq = "WWWWWWWWWWWWWWWWWWWWWWWW";
    let orphan_batch = [orphan_seq.to_owned()];
    let mut q_orphan_batch = ConstructAuditQuery::new(orphan_seq);
    q_orphan_batch.batch_construct_seqs = Some(&orphan_batch);
    assert!(svc.audit_construct(&q_orphan_batch).is_err());

    // 4. Explicit cluster + empty WHERE bitmap + DMS fails closed
    let empty_bm = RoaringBitmap::new();
    let mut q_empty_clade = ConstructAuditQuery::new(&seqs[0]);
    q_empty_clade.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    q_empty_clade.candidate_seqs = Some(&empty_bm);
    q_empty_clade.dms_span = Some(cspan(1, 4));
    assert!(svc.audit_construct(&q_empty_clade).is_err());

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
        .find(|d| d.code == "INTER_DOMAIN_LINKER_SKIPPED")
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
        .find(|d| d.code == "INTER_DOMAIN_LINKER_SKIPPED")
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
        .find(|d| d.code == "INTER_DOMAIN_LINKER_SKIPPED")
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
