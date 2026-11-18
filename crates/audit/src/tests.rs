//! Unit tests for `pvault_query::service::audit`.

use super::chain_eval::{
    ContextualMotifContext, evaluate_mature_buffer_and_boundary_caps, partition_chain_motifs,
    scan_and_partition_chain_motifs, scan_sequence_motifs_with_projected_3di,
};
use super::diagnostics::{ChainDiagnosticsInput, build_single_chain_diagnostics};
use super::linkers_orthologs::extract_chain_header_annotations;
use super::projection::{
    AtomConstructProjection, AtomEvolutionaryPriorInput, build_atom_evolutionary_priors_with_input,
};
use super::surface_and_rescue::{
    RescueEval3dContext, build_single_sequence_clade_and_hoisted,
    evaluate_standalone_3d_rescue_without_cluster,
};
use super::variants::synthesize_chain_variant_panel;
use super::*;
use pvault_core::biophysics::{
    BiophysicsSummaryDto, ConstructCompartmentIntent, ConstructDiagnosticCategory,
    ConstructDiagnosticSeverity, ConstructPreFlightStatus, compute_soluble_core_crop,
    evaluate_cleavage_and_mature_profile, evaluate_isoelectric_buffer_audit,
    evaluate_terminal_boundary_caps, scan_coil_gated_chemical_liabilities_with_3d,
    signal_peptide_cleavage_pos,
};
use pvault_core::types::{
    CanonicalSpan0, CentroidCol0, CentroidColSpan1, ClusterId, ConstructPos1, ConstructSpan1,
    ModelAtomSpan1, Pos1, Residue, TopologyMode,
};
use pvault_query::reader::{ClusterSelector, VaultReader};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::P3dStructuralSearchHitDto;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use roaring::RoaringBitmap;
use std::io::Cursor;
use std::sync::Arc;

fn cpos(v: u16) -> ConstructPos1 {
    ConstructPos1::new(v).expect("valid 1-based construct pos")
}

fn cspan(s: u16, e: u16) -> ConstructSpan1 {
    ConstructSpan1::from_raw_1based(s, e).expect("valid 1-based construct span")
}

fn build_test_chain_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    include_rescue: bool,
    nglyc_spans: &[ConstructSpan1],
    quaternary_interface_mask: &[bool],
) -> Vec<ConstructDiagnosticItemDto> {
    build_test_chain_diagnostics_with_motifs(
        chain,
        intent,
        include_rescue,
        &[],
        nglyc_spans,
        quaternary_interface_mask,
    )
}

fn build_test_chain_diagnostics_with_motifs(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    include_rescue: bool,
    liability_motifs: &[super::chain_eval::StructuredLiabilityMotif],
    nglyc_spans: &[ConstructSpan1],
    quaternary_interface_mask: &[bool],
) -> Vec<ConstructDiagnosticItemDto> {
    build_single_chain_diagnostics(&ChainDiagnosticsInput {
        chain,
        intent,
        is_multimer: false,
        include_rescue,
        liability_motifs,
        nglyc_spans,
        quaternary_interface_mask,
        post_sp_cys_count: chain.cys_count,
        fitness_abstained_pct_id: None,
        crop_abstention_reason: None,
        is_cropped_slice: false,
    })
}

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
        header: "test_chain".to_owned(),
        seq_len: residues.len(),
        matched_accession: None,
        matched_seq_id: None,
        cluster_id: None,
        family_name: None,
        neff: 1.0,
        homolog_count: 0,
        has_signal_peptide: bio.has_signal_peptide,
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
        cofactor_hints: Vec::new(),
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
            dipole_moment_debye: 520.0,
            dipole_per_100aa: 180.0,
            high_viscosity_dipole_risk: true,
            isoelectric_point_3d: Some(7.35),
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
    assert!(
        diags
            .iter()
            .any(|d| d.code == "ELECTROSTATIC_DIPOLE_VISCOSITY_RISK"
                && d.severity == ConstructDiagnosticSeverity::Info)
    );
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
        },
    );
    assert!(
        partitioned.cofactor_hints.is_empty(),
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

fn build_test_dag1_chain_dto_with_motifs(
    dag1: &[Residue],
) -> (
    ChainViabilityDto,
    Vec<super::chain_eval::StructuredLiabilityMotif>,
) {
    let poly = pvault_core::types::PolypeptideSlice::full_length(dag1);
    let mut bio = BiophysicsSummaryDto::from_polypeptide(poly);
    let soluble_core_crop = compute_soluble_core_crop(poly);
    bio.longest_idr = soluble_core_crop.max_idr_span_len_q();
    let dag1_motifs = partition_chain_motifs(
        &pvault_query::prosite::scan_sequence_motifs(poly, None, false),
        &ContextualMotifContext {
            construct_slice: poly,
            intent: ConstructCompartmentIntent::Cytosolic,
            has_signal_peptide: bio.has_signal_peptide,
            sp_cleavage_pos: soluble_core_crop.signal_peptide_cleavage_pos,
            tm_helices: bio.tm_helices,
            target_core_bounds: ConstructSpan1::from_raw_1based(
                1,
                u16::try_from(dag1.len()).unwrap_or(u16::MAX),
            ),
            mature_span: ConstructSpan1::from_raw_1based(
                1,
                u16::try_from(dag1.len()).unwrap_or(u16::MAX),
            ),
            topology_spans: &soluble_core_crop.topology_spans,
            atoms0: None,
            gap_runs: &[],
            projection: None,
            states_3di: None,
            refuted_3d_metal_spans: &[],
            verified_3d_hx3h_spans: &[],
        },
    );
    let motif_strings: Vec<String> = dag1_motifs
        .liability_motifs
        .iter()
        .map(|m| m.display.clone())
        .collect();
    let mut dto = ChainViabilityDto {
        chain_id: 1,
        header: "DAG1_HUMAN".to_owned(),
        seq_len: dag1.len(),
        matched_accession: Some("Q14118".to_owned()),
        matched_seq_id: Some(1),
        cluster_id: Some(1),
        family_name: None,
        neff: 64.0,
        homolog_count: 120,
        has_signal_peptide: bio.has_signal_peptide,
        signal_peptide_cleavage_pos: soluble_core_crop.signal_peptide_cleavage_pos,
        tm_helices: bio.tm_helices,
        coiled_coils: bio.coiled_coils,
        longest_idr: bio.longest_idr,
        max_hydro_19: bio.max_hydro_19,
        gravy: bio.gravy,
        cys_count: bio.cys_count,
        aliphatic_index: bio.aliphatic_index,
        net_charge_ph74: bio.net_charge_ph74,
        status: ConstructPreFlightStatus::Error,
        liability_motifs: motif_strings,
        compartment_hints: Vec::new(),
        cofactor_hints: Vec::new(),
        backup_orthologs: Vec::new(),
        cleavage_profile: evaluate_cleavage_and_mature_profile(
            poly,
            ConstructCompartmentIntent::Cytosolic,
        ),
        buffer_audit: {
            let mut b = evaluate_isoelectric_buffer_audit(dag1);
            b.attach_3d_pi(Some(7.61));
            b
        },
        cropped_buffer_audit: None,
        chemical_liabilities: Vec::new(),
        boundary_cap_audit: evaluate_terminal_boundary_caps(poly, 1, 895),
        soluble_core_crop,
        domains: Vec::new(),
        template_mutations: Vec::new(),
        putative_nglyc_positions: Vec::new(),
        inter_domain_linkers: Vec::new(),
        recommended_variants: Vec::new(),
        violations: Vec::new(),
        construct_fitness: None,
        surface_audit: Some(build_test_dag1_surface_audit()),
        construct_rescue: None,
        epistasis_gating_mode: None,
        epistasis: None,
    };
    dto.recommended_variants = synthesize_chain_variant_panel(dag1, &dto);
    (dto, dag1_motifs.liability_motifs)
}

fn build_test_dag1_chain_dto(dag1: &[Residue]) -> ChainViabilityDto {
    build_test_dag1_chain_dto_with_motifs(dag1).0
}

fn build_test_dag1_surface_audit() -> ChainSurfaceAuditDto {
    ChainSurfaceAuditDto {
        max_sap_8a: 0.92,
        surface_aggregation_patches: Vec::new(),
        disulfide_pairs: vec![
            pvault_3d::DisulfideCysPairDto {
                res_i_1based: cpos(182),
                res_j_1based: cpos(264),
                cb_distance_a: 5.19,
                ca_distance_a: 5.58,
            },
            pvault_3d::DisulfideCysPairDto {
                res_i_1based: cpos(669),
                res_j_1based: cpos(713),
                cb_distance_a: 5.18,
                ca_distance_a: 5.61,
            },
        ],
        exposed_free_cysteines: Vec::new(),
        buried_free_cysteines_count: 1,
        metal_coordinated_cysteines_count: 0,
        metal_coordinated_residues: Vec::new(),
        electrostatic_patches: Vec::new(),
        dipole_moment_debye: 280.0,
        dipole_per_100aa: 56.0,
        high_viscosity_dipole_risk: false,
        isoelectric_point_3d: Some(7.61),
        protected_interface_residues_count: 52,
        ..ChainSurfaceAuditDto::default()
    }
}

#[test]
fn wave1_dag1_human_diagnostics_and_cropped_variant() {
    const DAG1_HUMAN: &str = concat!(
        "MRMSVGLSLLLPLSGRTFLLLLSVVMAQSHWPSEPSEAVRDWENQLEASMHSVLSDLHEA",
        "VPTVVGIPDGTAVVGRSFRVTIPTDLIASSGDIIKVSAAGKEALPSWLHWDSQSHTLEGL",
        "PLDTDKGVHYISVSATRLGANGSHIPQTSSVFSIEVYPEDHSELQSVRTASPDPGEVVSS",
        "ACAADEPVTVLTVILDADLTKMTPKQRIDLLHRMRSFSEVELHNMKLVPVVNNRLFDMSA",
        "FMAGPGNAKKVVENGALLSWKLGCSLNQNSVPDIHGVEAPAREGAMSAQLGYPVVGWHIA",
        "NKKPPLPKRVRRQIHATPTPVTAIGPPTTAIQEPPSRIVPTPTSPAIAPPTETMAPPVRD",
        "PVPGKPTVTIRTRGAIIQTPTLGPIQPTRVSEAGTTVPGQIRPTMTIPGYVEPTAVATPP",
        "TTTTKKPRVSTPKPATPSTDSTTTTTRRPTKKPRTPRPVPRVTTKVSITRLETASPPTRI",
        "RTTTSGVPRGGEPNQRPELKNHIDRVDAWVGTYFEVKIPSDTFYDHEDTTTDKLKLTLKL",
        "REQQLVGEKSWVQFNSNSQLMYGLPDSSHVGKHEYFMHATDKGGLSAVDAFEIHVHRRPQ",
        "GDRAPARFKAKFVGDPALVLNDIHKKIALVKKLAFAFGDRNCSTITLQNITRGSIVVEWT",
        "NNTLPLEPCPKEQIAGLSRRIAEDDGKPRPAFSNALEPDFKATSITVTGSGSCRHLQFIP",
        "VVPPRRVPSEAPPTEVPDRDPEKSSEDDVYLHTVIPAVVVAAILLIAGIIAMICYRKKRK",
        "GKLTLEDQATFIKKGVPIIFADELDDSKPPPSSSMPLILQEEKAPLPPPEYPNQSVPETT",
        "PLNQDTMGEYTPLRDEDPNAPPYQPPPPFTAPMEGKGSRPKNMTPYRSPPPYVPP"
    );
    let dag1: Vec<Residue> = DAG1_HUMAN.bytes().filter_map(Residue::from_ascii).collect();
    let (dag1_dto, dag1_motifs) = build_test_dag1_chain_dto_with_motifs(&dag1);
    let wt_crop_var = dag1_dto
        .recommended_variants
        .iter()
        .find(|v| v.variant_id == "wt_cropped_core")
        .expect("wt_cropped_core variant present");
    assert_eq!(wt_crop_var.crop_span, cspan(30, 746));
    assert_eq!(wt_crop_var.sequence.len(), 717);

    let diags = build_test_chain_diagnostics_with_motifs(
        &dag1_dto,
        ConstructCompartmentIntent::Cytosolic,
        true,
        &dag1_motifs,
        &[],
        &[],
    );
    let tm_diag = diags
        .iter()
        .find(|d| d.code == "TM_IN_CYTOSOLIC")
        .expect("TM_IN_CYTOSOLIC present");
    assert_eq!(tm_diag.action_payload.as_deref(), Some("30:746"));
    assert!(
        diags
            .iter()
            .any(|d| d.code == "ENDOGENOUS_PROTEASE_CLEAVAGE_SITE")
    );
    assert!(diags.iter().any(|d| d.code == "DISULFIDE_IN_CYTOSOLIC"));
    assert!(diags.iter().any(|d| d.code == "LONG_DISORDERED_SEGMENT"));
    assert!(
        diags
            .iter()
            .any(|d| d.code == "TERMINAL_BOUNDARY_CAP_SKIPPED")
    );
    let buf_diag = diags
        .iter()
        .find(|d| d.code == "ISOELECTRIC_3D_SHIFT_CRASH")
        .expect("ISOELECTRIC_3D_SHIFT_CRASH present when pi_3d=7.61");
    assert!(
        buf_diag.message.contains("folded pI_3D to 7.61 (1D pI = "),
        "unexpected buf_diag message: {}",
        buf_diag.message
    );
    assert!(dag1_dto.buffer_audit.active_pi > 8.0);
    assert_eq!(dag1_dto.buffer_audit.isoelectric_point_3d, Some(7.61));
}

fn build_synthetic_precomputed_3d(
    chain_residues: &[Residue],
    atoms0: Vec<pvault_3d::nerf::BackboneResidueAtoms>,
    span: Option<CanonicalSpan0>,
) -> pvault_query::service::discovery::PrecomputedCluster3d {
    let mut frame0 =
        pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(chain_residues, &atoms0, None)
            .expect("valid cartesian frame");
    frame0.quality_q = vec![88u8; chain_residues.len()];
    let states_3di = Some(pvault_3d::state3di::extract_3di_sequence(&atoms0));
    pvault_query::service::discovery::PrecomputedCluster3d {
        rep_residues: chain_residues.to_vec(),
        resolved_3d: pvault_storage::p3d::ResolvedSequenceEnsemble3D {
            source: pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault {
                chain_id: pvault_core::types::P3dChainId::new(0).expect("valid P3dChainId"),
            },
            structure_source: Some(pvault_core::types::StructureSource::AlphaFold3),
            license: None,
            chain_residues: chain_residues.to_vec(),
            ensemble: pvault_storage::p3d::StoredEnsemble3D {
                state0: frame0,
                variant_deltas: Vec::new(),
            },
            states_3di,
            span,
            full_chain_len: u16::try_from(chain_residues.len()).ok(),
            mean_plddt: Some(88),
            mean_b_factor: None,
            resolution_angstroms: None,
            primary_accession: Some("AF-Q14118-F1".to_owned()),
            secondary_accession: Some("Q14118".to_owned()),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        },
        atoms0,
    }
}

fn dag1_human_residues() -> Vec<Residue> {
    const DAG1_HUMAN: &str = concat!(
        "MRMSVGLSLLLPLSGRTFLLLLSVVMAQSHWPSEPSEAVRDWENQLEASMHSVLSDLHEA",
        "VPTVVGIPDGTAVVGRSFRVTIPTDLIASSGDIIKVSAAGKEALPSWLHWDSQSHTLEGL",
        "PLDTDKGVHYISVSATRLGANGSHIPQTSSVFSIEVYPEDHSELQSVRTASPDPGEVVSS",
        "ACAADEPVTVLTVILDADLTKMTPKQRIDLLHRMRSFSEVELHNMKLVPVVNNRLFDMSA",
        "FMAGPGNAKKVVENGALLSWKLGCSLNQNSVPDIHGVEAPAREGAMSAQLGYPVVGWHIA",
        "NKKPPLPKRVRRQIHATPTPVTAIGPPTTAIQEPPSRIVPTPTSPAIAPPTETMAPPVRD",
        "PVPGKPTVTIRTRGAIIQTPTLGPIQPTRVSEAGTTVPGQIRPTMTIPGYVEPTAVATPP",
        "TTTTKKPRVSTPKPATPSTDSTTTTTRRPTKKPRTPRPVPRVTTKVSITRLETASPPTRI",
        "RTTTSGVPRGGEPNQRPELKNHIDRVDAWVGTYFEVKIPSDTFYDHEDTTTDKLKLTLKL",
        "REQQLVGEKSWVQFNSNSQLMYGLPDSSHVGKHEYFMHATDKGGLSAVDAFEIHVHRRPQ",
        "GDRAPARFKAKFVGDPALVLNDIHKKIALVKKLAFAFGDRNCSTITLQNITRGSIVVEWT",
        "NNTLPLEPCPKEQIAGLSRRIAEDDGKPRPAFSNALEPDFKATSITVTGSGSCRHLQFIP",
        "VVPPRRVPSEAPPTEVPDRDPEKSSEDDVYLHTVIPAVVVAAILLIAGIIAMICYRKKRK",
        "GKLTLEDQATFIKKGVPIIFADELDDSKPPPSSSMPLILQEEKAPLPPPEYPNQSVPETT",
        "PLNQDTMGEYTPLRDEDPNAPPYQPPPPFTAPMEGKGSRPKNMTPYRSPPPYVPP"
    );
    DAG1_HUMAN.bytes().filter_map(Residue::from_ascii).collect()
}

fn synthesize_dag1_two_domain_bundle_atoms(
    dag1: &[Residue],
) -> Vec<pvault_3d::nerf::BackboneResidueAtoms> {
    let pi = std::f32::consts::PI;
    let angles = vec![(-57.0 * pi / 180.0, -47.0 * pi / 180.0, pi); dag1.len()];
    let mut atoms0 = pvault_3d::nerf::synthesize_ideal_backbone(dag1, &angles);
    // Pack Domain 1 (0..313) and Domain 2 (485..718) into compact 25-aa helix bundles (~30 A diameter)
    // separated by 400 A across the mucin stalk (313..485), plus cytosolic tail at +600 A.
    for (idx, atom) in atoms0.iter_mut().enumerate() {
        let base_ca = atom.ca;
        let target = if idx < 313 {
            let seg = idx / 25;
            let rem = if seg % 2 == 0 {
                idx % 25
            } else {
                24 - (idx % 25)
            };
            #[expect(clippy::cast_precision_loss, reason = "small test indices <= 313")]
            [
                ((seg * 7) % 4) as f32 * 4.0,
                ((seg * 5) % 3) as f32 * 4.0,
                rem as f32 * 0.5,
            ]
        } else if idx < 485 {
            #[expect(clippy::cast_precision_loss, reason = "small test indices <= 485")]
            [40.0 + (idx - 313) as f32 * 2.2, 0.0, 0.0]
        } else if idx < 718 {
            let d_idx = idx - 485;
            let seg = d_idx / 25;
            let rem = if seg % 2 == 0 {
                d_idx % 25
            } else {
                24 - (d_idx % 25)
            };
            #[expect(clippy::cast_precision_loss, reason = "small test indices <= 233")]
            [
                450.0 + ((seg * 7) % 3) as f32 * 4.0,
                ((seg * 5) % 3) as f32 * 4.0,
                rem as f32 * 0.5,
            ]
        } else {
            #[expect(clippy::cast_precision_loss, reason = "small test indices <= 895")]
            [600.0 + (idx - 718) as f32 * 1.5, 0.0, 0.0]
        };
        let shift = [
            target[0] - base_ca[0],
            target[1] - base_ca[1],
            target[2] - base_ca[2],
        ];
        for pt in [
            &mut atom.n,
            &mut atom.ca,
            &mut atom.c,
            &mut atom.o,
            &mut atom.cb,
        ] {
            pt[0] += shift[0];
            pt[1] += shift[1];
            pt[2] += shift[2];
        }
    }
    atoms0
}

#[test]
fn wave2_dag1_human_3d_compartment_isolation_and_mucin_dipole() {
    let dag1 = dag1_human_residues();
    let atoms0 = synthesize_dag1_two_domain_bundle_atoms(&dag1);
    let mut p3d_ctx = build_synthetic_precomputed_3d(&dag1, atoms0, None);
    p3d_ctx.resolved_3d.ensemble.state0.quality_q[313..485].fill(35);
    p3d_ctx.resolved_3d.ensemble.state0.quality_q[718..].fill(35);

    let mut iface_mask = vec![false; dag1.len()];
    compute_soluble_core_crop(pvault_core::types::PolypeptideSlice::full_length(&dag1))
        .mark_canonical_coiled_coil_heptad_mask(&dag1, &mut iface_mask);
    assert!(!iface_mask.iter().any(|&b| b));

    let surf_ctx = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&p3d_ctx),
        pvault_core::types::PolypeptideSlice::full_length(&dag1),
        ConstructCompartmentIntent::Cytosolic,
        &iface_mask,
    );
    let surf = surf_ctx.surface_audit.as_ref().expect("3D surface audit");
    assert_eq!(surf.protected_interface_residues_count, 0);
    assert!(
        surf.dipole_per_100aa < 200.0 && !surf.high_viscosity_dipole_risk,
        "Per-domain dipole must split across mucin stalk 314..485: got {} D/100aa",
        surf.dipole_per_100aa
    );
    assert!(
        surf.surface_aggregation_patches
            .iter()
            .all(|p| p.residue_1based.get() >= 30 && p.residue_1based.get() <= 718)
    );
    assert!(
        surf.electrostatic_patches
            .iter()
            .all(|p| p.residue_1based.get() >= 30 && p.residue_1based.get() <= 718)
    );
    assert!(
        surf.exposed_free_cysteines
            .iter()
            .all(|c| c.residue_1based.get() >= 30 && c.residue_1based.get() <= 718)
    );
    assert!(
        surf.disulfide_pairs
            .iter()
            .all(|d| d.res_i_1based.get() <= 718 && d.res_j_1based.get() <= 718)
    );

    let rescue = evaluate_standalone_3d_rescue_without_cluster(
        &dag1,
        ConstructCompartmentIntent::Cytosolic,
        Some(&p3d_ctx),
        &surf_ctx,
        &iface_mask,
    );
    assert!(
        rescue
            .pross_rescue_mutations
            .iter()
            .all(|m| m.position_1based.get() >= 30 && m.position_1based.get() <= 718)
    );
    assert!(
        rescue
            .serp_patches
            .iter()
            .all(|p| p.span.start_1based() >= 30 && p.span.end_1based() <= 718)
    );
}

#[test]
fn wave2_dag1_human_unified_snap_and_offending_diagnostic_spans() {
    let dag1 = dag1_human_residues();
    let iface_mask = vec![false; dag1.len()];
    let (cleavage, buffer, cap, crop) = evaluate_mature_buffer_and_boundary_caps(
        &dag1,
        ConstructCompartmentIntent::Cytosolic,
        Some(7.61),
    );
    let mut dag1_dto = build_test_dag1_chain_dto(&dag1);
    dag1_dto.cleavage_profile = cleavage;
    dag1_dto.buffer_audit = buffer;
    dag1_dto.boundary_cap_audit = cap;
    dag1_dto.soluble_core_crop = crop;
    dag1_dto.recommended_variants = synthesize_chain_variant_panel(&dag1, &dag1_dto);

    let diags = build_test_chain_diagnostics(
        &dag1_dto,
        ConstructCompartmentIntent::Cytosolic,
        true,
        &[],
        &iface_mask,
    );
    assert!(
        !diags
            .iter()
            .any(|d| d.code == "CROP_DISRUPTS_OLIGOMER_INTERFACE"),
        "Monomeric DAG1_HUMAN must never emit CROP_DISRUPTS_OLIGOMER_INTERFACE"
    );
    let cap_diag = diags
        .iter()
        .find(|d| d.code == "TERMINAL_BOUNDARY_CAP_SKIPPED")
        .expect(
            "TERMINAL_BOUNDARY_CAP_SKIPPED present when soluble_core_crop.crop_applied == true",
        );
    assert_eq!(cap_diag.span, Some(cspan(30, 746)));
    assert!(
        cap_diag.message.contains("30..=746") && !cap_diag.message.contains("887"),
        "superseded boundary note must match soluble ectodomain crop 30..=746: {}",
        cap_diag.message
    );
    let tm_diag = diags
        .iter()
        .find(|d| d.code == "TM_IN_CYTOSOLIC")
        .expect("TM_IN_CYTOSOLIC present");
    assert_eq!(tm_diag.span, Some(cspan(747, 777)));
    assert_eq!(tm_diag.action_payload.as_deref(), Some("30:746"));
    let idr_diag = diags
        .iter()
        .find(|d| d.code == "LONG_DISORDERED_SEGMENT")
        .expect("LONG_DISORDERED_SEGMENT present");
    assert_ne!(idr_diag.span, Some(cspan(30, 746)));
    let sp_diag = diags
        .iter()
        .find(|d| d.code == "SIGNAL_PEPTIDE_IN_CYTOSOLIC")
        .expect("SIGNAL_PEPTIDE_IN_CYTOSOLIC present");
    assert_eq!(sp_diag.span, Some(cspan(1, 29)));
    assert!(
        sp_diag
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("30..=746"))
    );
}

fn make_unconserved_cys_clade(
    seq: &[Residue],
) -> (
    pvault_query::reader::CladeConservationProfile,
    Vec<Option<CentroidCol0>>,
) {
    let columns: Vec<pvault_query::reader::ColumnConservationStats> = seq
        .iter()
        .enumerate()
        .map(|(idx, &r)| {
            let mut counts = [1u32; Residue::COUNT];
            counts[Residue::C.as_usize()] = 1;
            let total: u32 = counts.iter().sum();
            pvault_query::reader::ColumnConservationStats::from_counts(
                CentroidCol0::try_from_usize(idx).expect("col"),
                &counts,
                total,
                r,
            )
        })
        .collect();
    let clade = pvault_query::reader::CladeConservationProfile {
        cluster_id: ClusterId::ZERO,
        matched_seq_count: 20,
        total_cluster_seqs: 20,
        neff: 18.0,
        neff_per_sqrt_len: 3.0,
        foldability_tier: pvault_query::reader::FoldabilityTier::ModerateConfidence,
        centroid_residues: seq.to_vec(),
        columns,
    };
    let aligned_cols: Vec<Option<CentroidCol0>> =
        (0..seq.len()).map(CentroidCol0::try_from_usize).collect();
    (clade, aligned_cols)
}

#[test]
fn wave2_bidirectional_projection_partial_template_and_cys_scrubbed() {
    let mut dag1_with_cys = dag1_human_residues();
    // Place an unpaired solvent-exposed Cys at full-length position 39 (cropped construct pos 10)
    dag1_with_cys[38] = Residue::C;
    let cropped_689 = dag1_with_cys[29..718].to_vec();
    assert_eq!(cropped_689.len(), 689);
    assert_eq!(cropped_689[9], Residue::C);

    // Space atoms 20 A apart so pos 39 (index 38) has HSE_up = 0 (exposed free thiol)
    let spaced_atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..dag1_with_cys.len())
        .map(|idx| {
            #[expect(
                clippy::cast_precision_loss,
                reason = "test index <= 895 fits exactly in f32"
            )]
            let x = (idx as f32) * 20.0;
            pvault_3d::nerf::BackboneResidueAtoms {
                n: [x - 1.0, 0.0, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 1.0, 0.0, 0.0],
                o: [x + 1.5, 1.0, 0.0],
                cb: [x, 1.5, 0.0],
            }
        })
        .collect();
    let full_p3d = build_synthetic_precomputed_3d(&dag1_with_cys, spaced_atoms.clone(), None);
    let surf_ctx = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&full_p3d),
        pvault_core::types::PolypeptideSlice::cropped(&cropped_689),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    let surf = surf_ctx.surface_audit.expect("projected 3D surface");
    assert!(
        surf.exposed_free_cysteines
            .iter()
            .any(|c| c.residue_1based.get() == 10),
        "Full-length atom pos 39 must project to construct pos 10: {:?}",
        surf.exposed_free_cysteines
    );
    let crop_dto =
        compute_soluble_core_crop(pvault_core::types::PolypeptideSlice::cropped(&cropped_689));
    let no_clade_variants = synthesize_variant_panel_from_components(
        "DAG1_30_718",
        &cropped_689,
        &crop_dto,
        Some(&surf),
        None,
    );
    assert!(
        !no_clade_variants
            .iter()
            .any(|v| v.variant_id == "cys_scrubbed"),
        "Orphan construct without clade mutability evidence must omit cys_scrubbed"
    );

    let (clade, aligned_cols) = make_unconserved_cys_clade(&cropped_689);
    let variants = synthesize_variant_panel_with_context(&VariantSynthesisContext {
        header: "DAG1_30_718",
        raw_residues: &cropped_689,
        raw_termini: pvault_core::types::PolypeptideSlice::cropped(&cropped_689).termini(),
        soluble_core_crop: &crop_dto,
        surface_audit: Some(&surf),
        construct_rescue: None,
        clade_profile: Some(&clade),
        aligned_query_cols: Some(&aligned_cols),
        quaternary_interface_mask: &[],
        include_mutagenic_rescue: true,
    });
    let cys_var = variants
        .iter()
        .find(|v| v.variant_id == "cys_scrubbed")
        .expect("cys_scrubbed variant");
    assert_eq!(cys_var.sequence.len(), 689);
    assert_eq!(cys_var.sequence.as_bytes()[9], b'S');

    let partial_seq = dag1_with_cys[29..422].to_vec();
    let partial_atoms = spaced_atoms[29..422].to_vec();
    let partial_span = CanonicalSpan0::from_raw(29, 393);
    let partial_p3d = build_synthetic_precomputed_3d(&partial_seq, partial_atoms, partial_span);
    let partial_surf = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&partial_p3d),
        pvault_core::types::PolypeptideSlice::full_length(&dag1_with_cys),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    )
    .surface_audit
    .expect("partial 3D surface");
    assert_eq!(partial_surf.isoelectric_point_3d, None);
}

#[test]
fn wave2_zero_perturbation_pi_3d_matches_1d_across_intents_and_partial_90pct() {
    let make_spaced = |n: usize| -> Vec<pvault_3d::nerf::BackboneResidueAtoms> {
        (0..n)
            .map(|idx| {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "test index <= 128 fits exactly in f32"
                )]
                let x = (idx as f32) * 20.0;
                pvault_3d::nerf::BackboneResidueAtoms {
                    n: [x - 1.0, 0.0, 0.0],
                    ca: [x, 0.0, 0.0],
                    c: [x + 1.0, 0.0, 0.0],
                    o: [x + 1.5, 1.0, 0.0],
                    cb: [x, 1.5, 0.0],
                }
            })
            .collect()
    };
    let core_str = "GSHWPKAVAGKGAHGAYGKGHAYGVAGKGAHGAYGKA";
    // 1. Cytosolic + His6-TEV tag
    let his_tev: Vec<Residue> = format!("MHHHHHHSSGVDLGTENLYFQS{core_str}")
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let p3d_his = build_synthetic_precomputed_3d(&his_tev, make_spaced(his_tev.len()), None);
    let pi3d_his = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&p3d_his),
        pvault_core::types::PolypeptideSlice::full_length(&his_tev),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    )
    .surface_audit
    .and_then(|s| s.isoelectric_point_3d);
    let (_, buf_his, _, _) = evaluate_mature_buffer_and_boundary_caps(
        &his_tev,
        ConstructCompartmentIntent::Cytosolic,
        pi3d_his,
    );
    assert_eq!(buf_his.isoelectric_point_3d, Some(buf_his.active_pi));

    // 2 & 3. Secreted and Membrane with cleavable 29-aa SP
    let sp_seq: Vec<Residue> = format!("MRMSVGLSLLLPLSGRTFLLLLSVVMAQS{core_str}")
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let p3d_sp = build_synthetic_precomputed_3d(&sp_seq, make_spaced(sp_seq.len()), None);
    for intent in [
        ConstructCompartmentIntent::Secreted,
        ConstructCompartmentIntent::Membrane,
    ] {
        let pi3d = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
            Some(&p3d_sp),
            pvault_core::types::PolypeptideSlice::full_length(&sp_seq),
            intent,
            &[],
        )
        .surface_audit
        .and_then(|s| s.isoelectric_point_3d);
        let (_, buf, _, _) = evaluate_mature_buffer_and_boundary_caps(&sp_seq, intent, pi3d);
        assert_eq!(buf.isoelectric_point_3d, Some(buf.active_pi));
    }

    // 4. 90% modeled .p3d template (36/40 mature residues modeled + 4 charged unmodeled tail residues)
    let full_40: Vec<Residue> = format!("{core_str}DED")
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    assert_eq!(full_40.len(), 40);
    let modeled_36 = full_40[..36].to_vec();
    let span_36 = CanonicalSpan0::from_raw(0, 36);
    let p3d_90 = build_synthetic_precomputed_3d(&modeled_36, make_spaced(36), span_36);
    let pi3d_90 = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&p3d_90),
        pvault_core::types::PolypeptideSlice::full_length(&full_40),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    )
    .surface_audit
    .and_then(|s| s.isoelectric_point_3d);
    let (_, buf_90, _, _) = evaluate_mature_buffer_and_boundary_caps(
        &full_40,
        ConstructCompartmentIntent::Cytosolic,
        pi3d_90,
    );
    assert_eq!(buf_90.isoelectric_point_3d, Some(buf_90.active_pi));
}

#[test]
fn wave2_oligomer_interface_wording_and_offending_span_cases() {
    // Case A: Non-coiled-coil construct with 3 real inter-chain 3D contacts at excised residues 791..=795
    // plus 4 TM-region contacts at 755..=758 (which must be exempted under Cytosolic intent!)
    let mut dag1 = dag1_human_residues();
    let mut dto_3d_contact = build_test_dag1_chain_dto(&dag1);
    let mut mask_3d_only = vec![false; dag1.len()];
    mask_3d_only[754] = true; // TM pos 755 (exempt)
    mask_3d_only[755] = true; // TM pos 756 (exempt)
    mask_3d_only[756] = true; // TM pos 757 (exempt)
    mask_3d_only[757] = true; // TM pos 758 (exempt)
    mask_3d_only[790] = true; // excised C-tail pos 791
    mask_3d_only[792] = true; // excised C-tail pos 793
    mask_3d_only[794] = true; // excised C-tail pos 795
    let diags_3d = build_test_chain_diagnostics(
        &dto_3d_contact,
        ConstructCompartmentIntent::Cytosolic,
        true,
        &[],
        &mask_3d_only,
    );
    let olig_3d = diags_3d
        .iter()
        .find(|d| d.code == "CROP_DISRUPTS_OLIGOMER_INTERFACE")
        .expect("real non-TM 3D contact in excised tail triggers warning");
    assert_eq!(olig_3d.span, Some(cspan(791, 795)));
    assert!(
        olig_3d
            .message
            .contains("removes 3 protected inter-chain oligomerization interface residues")
    );
    assert!(!olig_3d.message.contains("coiled-coil heptad core"));

    // Case B: Canonical GCN4 coiled-coil in excised region cites "coiled-coil heptad core"
    let gcn4_tail: Vec<Residue> =
        "MKQLEDKVEELLSKNYHLENEVARLKKLVGERMKQLEDKVEELLSKNYHLENEVARLKKLVGER"
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
    dag1.splice(820..884, gcn4_tail);
    let dag1_poly = pvault_core::types::PolypeptideSlice::full_length(&dag1);
    dto_3d_contact.coiled_coils = BiophysicsSummaryDto::from_polypeptide(dag1_poly).coiled_coils;
    dto_3d_contact.soluble_core_crop = compute_soluble_core_crop(dag1_poly);
    dto_3d_contact.soluble_core_crop.recommended_span = Some(cspan(30, 718));
    dto_3d_contact.soluble_core_crop.crop_applied = true;
    let mut gcn4_mask = vec![false; dag1.len()];
    dto_3d_contact
        .soluble_core_crop
        .mark_canonical_coiled_coil_heptad_mask(&dag1, &mut gcn4_mask);
    let diags_cc = build_test_chain_diagnostics(
        &dto_3d_contact,
        ConstructCompartmentIntent::Cytosolic,
        true,
        &[],
        &gcn4_mask,
    );
    let olig_cc = diags_cc
        .iter()
        .find(|d| d.code == "CROP_DISRUPTS_OLIGOMER_INTERFACE")
        .expect("excised GCN4 coiled coil triggers warning");
    assert!(olig_cc.message.contains("coiled-coil heptad core"));
    let sp = olig_cc.span.expect("offending span");
    assert!(
        sp.start_1based() >= 805 && sp.end_1based() <= 895 && sp != cspan(30, 718),
        "unexpected excised GCN4 span: {sp:?}"
    );
}

struct PartialDomainRescueFixture {
    dag1: Vec<Residue>,
    partial_seq: Vec<Residue>,
    partial_p3d: pvault_query::service::discovery::PrecomputedCluster3d,
    full_clade: pvault_query::reader::CladeConservationProfile,
    full_hoisted: pvault_core::epistasis::HoistedClusterEpistasisTable,
}

fn build_partial_domain_rescue_fixture() -> PartialDomainRescueFixture {
    let dag1 = dag1_human_residues();
    let partial_seq = dag1[29..422].to_vec();
    let pi = std::f32::consts::PI;
    let helix_angles = vec![(-57.0 * pi / 180.0, -47.0 * pi / 180.0, pi); partial_seq.len()];
    let partial_atoms = pvault_3d::nerf::synthesize_ideal_backbone(&partial_seq, &helix_angles);
    let mut partial_p3d = build_synthetic_precomputed_3d(
        &partial_seq,
        partial_atoms,
        CanonicalSpan0::from_raw(0, 393),
    );
    partial_p3d.rep_residues.clone_from(&dag1);
    let (_, full_hoisted) = build_single_sequence_clade_and_hoisted(&dag1);
    let cid = ClusterId::new(1).expect("valid cid");
    let full_clade = pvault_query::reader::CladeConservationProfile {
        cluster_id: cid,
        matched_seq_count: 20,
        total_cluster_seqs: 20,
        neff: 15.0,
        neff_per_sqrt_len: 1.5,
        foldability_tier: pvault_query::reader::FoldabilityTier::InsufficientShallow,
        centroid_residues: dag1.clone(),
        columns: dag1
            .iter()
            .enumerate()
            .map(|(idx, &r)| {
                let mut counts = [0u32; Residue::COUNT];
                counts[r.as_usize()] = 8;
                counts[Residue::E.as_usize()] += 12;
                pvault_query::reader::ColumnConservationStats::from_counts(
                    CentroidCol0::try_from_usize(idx).expect("col"),
                    &counts,
                    20,
                    r,
                )
            })
            .collect(),
    };
    PartialDomainRescueFixture {
        dag1,
        partial_seq,
        partial_p3d,
        full_clade,
        full_hoisted,
    }
}

#[test]
fn wave2_partial_p3d_chain_local_span_full_construct_rescue_parity() {
    let fx = build_partial_domain_rescue_fixture();
    let surf_full = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&fx.partial_p3d),
        pvault_core::types::PolypeptideSlice::full_length(&fx.dag1),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    let priors_full = build_atom_evolutionary_priors_with_input(&AtomEvolutionaryPriorInput {
        active_3d_residues: &fx.partial_seq,
        construct_residues: &fx.dag1,
        clade_profile: &fx.full_clade,
        hoisted: &fx.full_hoisted,
        resolved_3d: &fx.partial_p3d.resolved_3d,
        projection: surf_full.projection.as_ref(),
        quaternary_interface_mask: None,
        construct_topology_exclude_mask: Some(&surf_full.construct_topo_mask),
        atom_topology_exclude_mask: Some(&surf_full.atom_topo_mask),
        metal_coordinated_construct_positions: surf_full
            .surface_audit
            .as_ref()
            .map(|s| s.metal_coordinated_residues.as_slice()),
        intent: ConstructCompartmentIntent::Cytosolic,
    });
    for (atom_idx, prior) in priors_full.iter().enumerate() {
        assert_eq!(
            prior.construct_pos.map(|p| usize::from(p.get())),
            Some(30 + atom_idx)
        );
        assert_eq!(prior.wt_residue, fx.dag1[29 + atom_idx]);
    }
    let pross_full = pvault_3d::propose_pross_surface_rescue(
        surf_full.cached_active_hse.as_deref().expect("cached hse"),
        &priors_full,
    );
    assert!(!pross_full.is_empty());
    for m in &pross_full {
        assert!((30..=422).contains(&m.position_1based.get()));
        assert_eq!(
            m.wt_aa,
            fx.dag1[usize::from(m.position_1based.get()) - 1].to_char()
        );
    }
    let rescue_orphan = evaluate_standalone_3d_rescue_without_cluster(
        &fx.dag1,
        ConstructCompartmentIntent::Cytosolic,
        Some(&fx.partial_p3d),
        &surf_full,
        &[],
    );
    for p in &rescue_orphan.serp_patches {
        assert!(
            (30..=422).contains(&p.span.start_1based())
                && (30..=422).contains(&p.span.end_1based())
        );
    }
    for m in &rescue_orphan.pross_rescue_mutations {
        assert!((30..=422).contains(&m.position_1based.get()));
        assert_eq!(
            m.wt_aa,
            fx.dag1[usize::from(m.position_1based.get()) - 1].to_char()
        );
    }
}

#[test]
fn wave2_partial_p3d_chain_local_span_cropped_construct_rescue_parity() {
    let fx = build_partial_domain_rescue_fixture();
    let cropped_689 = fx.dag1[29..718].to_vec();
    let surf_crop = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&fx.partial_p3d),
        pvault_core::types::PolypeptideSlice::cropped(&cropped_689),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    let priors_crop = build_atom_evolutionary_priors_with_input(&AtomEvolutionaryPriorInput {
        active_3d_residues: &fx.partial_seq,
        construct_residues: &cropped_689,
        clade_profile: &fx.full_clade,
        hoisted: &fx.full_hoisted,
        resolved_3d: &fx.partial_p3d.resolved_3d,
        projection: surf_crop.projection.as_ref(),
        quaternary_interface_mask: None,
        construct_topology_exclude_mask: Some(&surf_crop.construct_topo_mask),
        atom_topology_exclude_mask: Some(&surf_crop.atom_topo_mask),
        metal_coordinated_construct_positions: surf_crop
            .surface_audit
            .as_ref()
            .map(|s| s.metal_coordinated_residues.as_slice()),
        intent: ConstructCompartmentIntent::Cytosolic,
    });
    for (atom_idx, prior) in priors_crop.iter().enumerate().take(391).skip(2) {
        assert_eq!(
            prior.construct_pos.map(|p| usize::from(p.get())),
            Some(1 + atom_idx)
        );
        assert_eq!(prior.wt_residue, cropped_689[atom_idx]);
    }
    let pross_crop = pvault_3d::propose_pross_surface_rescue(
        surf_crop.cached_active_hse.as_deref().expect("cached hse"),
        &priors_crop,
    );
    assert!(!pross_crop.is_empty());
    for m in &pross_crop {
        assert!((1..=393).contains(&m.position_1based.get()));
        assert_eq!(
            m.wt_aa,
            cropped_689[usize::from(m.position_1based.get()) - 1].to_char()
        );
    }
}

fn make_wave3_metal_atom(
    zn: [f32; 3],
    dir_raw: [f32; 3],
    r_cb: f32,
    cos_u: f32,
) -> pvault_3d::nerf::BackboneResidueAtoms {
    let len_d =
        (dir_raw[0] * dir_raw[0] + dir_raw[1] * dir_raw[1] + dir_raw[2] * dir_raw[2]).sqrt();
    let d_out = [dir_raw[0] / len_d, dir_raw[1] / len_d, dir_raw[2] / len_d];
    let d_to_zn = [-d_out[0], -d_out[1], -d_out[2]];
    let cb = [
        zn[0] + r_cb * d_out[0],
        zn[1] + r_cb * d_out[1],
        zn[2] + r_cb * d_out[2],
    ];
    let seed = if d_to_zn[0].abs() < 0.8 {
        [1.0_f32, 0.0, 0.0]
    } else {
        [0.0_f32, 1.0, 0.0]
    };
    let p_raw = pvault_3d::nerf::cross(d_to_zn, seed);
    let p_len = (p_raw[0] * p_raw[0] + p_raw[1] * p_raw[1] + p_raw[2] * p_raw[2]).sqrt();
    let perp = [p_raw[0] / p_len, p_raw[1] / p_len, p_raw[2] / p_len];
    let sin_u = (1.0 - cos_u * cos_u).max(0.0).sqrt();
    let u_cb = [
        cos_u * d_to_zn[0] + sin_u * perp[0],
        cos_u * d_to_zn[1] + sin_u * perp[1],
        cos_u * d_to_zn[2] + sin_u * perp[2],
    ];
    let ca = [
        cb[0] - 1.521 * u_cb[0],
        cb[1] - 1.521 * u_cb[1],
        cb[2] - 1.521 * u_cb[2],
    ];
    pvault_3d::nerf::BackboneResidueAtoms {
        n: [ca[0] - 1.2, ca[1] + 0.7, ca[2]],
        ca,
        c: [ca[0] + 1.2, ca[1] + 0.8, ca[2]],
        o: [ca[0] + 2.0, ca[1] + 1.2, ca[2]],
        cb,
    }
}

#[test]
fn wave3_metal_serde_crop_recount_and_c2h2_pross_serp_protection() {
    let zn = [0.0_f32, 0.0, 0.0];
    let dirs = [
        [1.0_f32, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ];
    // Zif268-like C2-H2 construct (36 aa): Cys at 5, 8 (1-based 6, 9); distal NE2 His at 21, 25 (1-based 22, 26)
    let mut seq = vec![Residue::K; 36];
    seq[5] = Residue::C;
    seq[8] = Residue::C;
    seq[21] = Residue::H;
    seq[25] = Residue::H;
    let mut atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..seq.len())
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test idx <= 36")]
            let x = (i as f32) * 18.0 + 100.0;
            pvault_3d::nerf::BackboneResidueAtoms {
                n: [x - 1.0, 0.0, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 1.0, 0.0, 0.0],
                o: [x + 1.5, 1.0, 0.0],
                cb: [x, 1.5, 0.0],
            }
        })
        .collect();
    atoms[5] = make_wave3_metal_atom(zn, dirs[0], 3.40, 0.45);
    atoms[8] = make_wave3_metal_atom(zn, dirs[1], 3.40, 0.45);
    atoms[21] = make_wave3_metal_atom(zn, dirs[2], 5.55, 0.55);
    atoms[25] = make_wave3_metal_atom(zn, dirs[3], 5.55, 0.55);

    let p3d = build_synthetic_precomputed_3d(&seq, atoms, None);
    let surf_full = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&p3d),
        pvault_core::types::PolypeptideSlice::full_length(&seq),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    let sa = surf_full.surface_audit.as_ref().expect("surface audit");
    assert_eq!(sa.metal_coordinated_cysteines_count, 2);
    assert_eq!(
        sa.metal_coordinated_residues
            .iter()
            .copied()
            .map(Pos1::get)
            .collect::<Vec<_>>(),
        vec![6, 9, 22, 26]
    );
    assert!(sa.exposed_free_cysteines.is_empty());

    // Crop construct to aa 12..=36 (retaining only His22/His26, excising Cys6/Cys9):
    // projected metal_coordinated_cysteines_count MUST recount mapped Cys -> 0 (while protecting mapped His!)
    let cropped = seq[11..].to_vec();
    let proj_crop = AtomConstructProjection::build(&p3d, &cropped);
    let (_, raw_sum) = pvault_3d::compute_spatial_conservation_hse_sap_in::<
        pvault_core::types::ModelAtom,
    >(&pvault_3d::HseSapInput {
        residues: Some(&seq),
        ..pvault_3d::HseSapInput::new(&p3d.atoms0)
    });
    let cropped_sa = proj_crop.project_surface_summary(raw_sum, &cropped);
    assert_eq!(cropped_sa.metal_coordinated_cysteines_count, 0);
    assert_eq!(
        cropped_sa
            .metal_coordinated_residues
            .iter()
            .copied()
            .map(Pos1::get)
            .collect::<Vec<_>>(),
        vec![11, 15]
    );

    // Verify PROSS & SERp protect BOTH coordinating Cys (6, 9) and coordinating His (22, 26)
    let rescue_orphan = evaluate_standalone_3d_rescue_without_cluster(
        &seq,
        ConstructCompartmentIntent::Cytosolic,
        Some(&p3d),
        &surf_full,
        &[],
    );
    for m in &rescue_orphan.pross_rescue_mutations {
        assert!(
            ![6u16, 9, 22, 26].contains(&m.position_1based.get()),
            "PROSS mutated coordinating Cys/His: {m:?}"
        );
    }
    for p in &rescue_orphan.serp_patches {
        for pos in p.span.start_1based()..=p.span.end_1based() {
            assert!(
                ![6u16, 9, 22, 26].contains(&pos),
                "SERp mutated coordinating Cys/His at {pos}: {p:?}"
            );
        }
    }
}

#[test]
fn wave3_contextual_motifs_sea_ploop_nglyc_and_deamidation_warn_code() {
    let parse = |s: &str| -> Vec<Residue> { s.bytes().filter_map(Residue::from_ascii).collect() };
    let kin10 = parse(concat!(
        "MDGSGTGSRSGVESILPNYKLGRTLGIGSFGRVKIAEHALTGHKVAIKILNRRKIKNMEM",
        "EEKVRREIKILRLFMHPHIIRLYEVIETPTDIYLVMEYVNSGELFDYIVEKGRLQEDEAR",
        "NFFQQIISGVEYCHRNMVVHRDLKPENLLLDSKCNVKIADFGLSNIMRDGHFLKTSCGSP",
        "NYAAPEVISGKLYAGPEVDVWSCGVILYALLCGTLPFDDENIPNLFKKIKGGIYTLPSHL",
        "SPGARDLIPRMLVVDPMKRVTIPEIRQHPWFQAHLPRYLAVPPPDTVQQAKKIDEEILQE",
        "VINMGFDRNHLIESLRNRTQNDGTVTYYLILDNRFRASSGYLGAEFQETMEGTPRMHPAE",
        "SVASPVSHRLPGLMEYQGVGLRSQYPVERKWALGLQSRAHPREIMTEVLKALQDLNVCWK",
        "KIGHYNMKCRWVPNSSADGMLSNSMHDNNYFGDESSIIENEAAVKSPNVVKFEIQLYKTR",
        "DDKYLLDLQRVQGPQFLFLDLCAAFLAQLRVL"
    ));
    let flz1 = parse(concat!(
        "MELSSRKPYFIEEEEEENLASSLSEMEAGFSGNNNNSNNHGNPQNGVVSSSRFSYGRLNS",
        "LRNSQSYYYNQYSVSSPRSVVSGRFHDFRFDIQQPHFLDSCFLCKKPLGDNRDIYMYRGD",
        "TPFCSEECRQEQIERDEAKEKKQNLSHSVKSAMRRKEQSSPTRSRDYAFHNGTVAAA"
    ));

    let kin10_crop =
        compute_soluble_core_crop(pvault_core::types::PolypeptideSlice::full_length(&kin10));
    for intent in [
        ConstructCompartmentIntent::Cytosolic,
        ConstructCompartmentIntent::Secreted,
    ] {
        let m = scan_and_partition_chain_motifs(
            &kin10,
            intent,
            false,
            0,
            &kin10_crop.topology_spans,
            None,
        );
        assert!(
            !m.liability_motifs
                .iter()
                .any(|s| s.display.contains("sea_autoproteolysis")),
            "KIN10 P-loop GSFG must never trigger @sea_autoproteolysis: {:?}",
            m.liability_motifs
        );
        assert_eq!(m.nglyc_spans.len(), 2);
    }

    let flz1_crop =
        compute_soluble_core_crop(pvault_core::types::PolypeptideSlice::full_length(&flz1));
    let flz1_m = scan_and_partition_chain_motifs(
        &flz1,
        ConstructCompartmentIntent::Cytosolic,
        false,
        0,
        &flz1_crop.topology_spans,
        None,
    );
    assert_eq!(flz1_m.nglyc_spans.len(), 3);
    let mut flz1_dto = build_test_dag1_chain_dto(&flz1);
    flz1_dto.has_signal_peptide = false;
    flz1_dto.tm_helices = 0;
    flz1_dto.soluble_core_crop = flz1_crop;
    flz1_dto.chemical_liabilities =
        scan_coil_gated_chemical_liabilities_with_3d(&flz1, None, None, None);
    let flz1_diags_cyto = build_test_chain_diagnostics(
        &flz1_dto,
        ConstructCompartmentIntent::Cytosolic,
        true,
        &flz1_m.nglyc_spans,
        &[],
    );
    let nglyc_skip = flz1_diags_cyto
        .iter()
        .find(|d| d.code == "SECRETED_NGLYC_SKIPPED")
        .expect("SECRETED_NGLYC_SKIPPED");
    assert!(
        nglyc_skip
            .message
            .contains("(3 N-X-[S/T] motif(s) inactive)")
    );
    assert!(
        flz1_diags_cyto
            .iter()
            .any(|d| d.code == "DEAMIDATION_HOTSPOT_INFO"
                && d.severity == ConstructDiagnosticSeverity::Info)
    );
    assert!(
        !flz1_diags_cyto
            .iter()
            .any(|d| d.code == "DEAMIDATION_RAPID_HALF_LIFE_ERROR")
    );
    let flz1_diags_sec = build_test_chain_diagnostics(
        &flz1_dto,
        ConstructCompartmentIntent::Secreted,
        true,
        &flz1_m.nglyc_spans,
        &[],
    );
    assert!(
        flz1_diags_sec
            .iter()
            .any(|d| d.code == "SECRETED_N_GLYCOSYLATION"
                && d.severity == ConstructDiagnosticSeverity::Warning)
    );
}

#[test]
fn wave3_hx3h_bare_helix_vs_third_ligand_3d_gate() {
    let bare_hx3h: Vec<Residue> = "AAAHQKHHAAAAAAAA"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let pi = std::f32::consts::PI;
    let bare_atoms = pvault_3d::nerf::synthesize_ideal_backbone(
        &bare_hx3h,
        &vec![(-57.0 * pi / 180.0, -47.0 * pi / 180.0, pi); bare_hx3h.len()],
    );
    let bare_p3d = build_synthetic_precomputed_3d(&bare_hx3h, bare_atoms.clone(), None);
    let bare_m = scan_and_partition_chain_motifs(
        &bare_hx3h,
        ConstructCompartmentIntent::Cytosolic,
        false,
        0,
        &[],
        Some(&bare_p3d),
    );
    assert!(
        !bare_m.cofactor_hints.iter().any(|h| h.contains("metal")),
        "Bare helical H-x(3)-H without 3rd ligand must be suppressed: {:?}",
        bare_m.cofactor_hints
    );
    let mut site_hx3h = bare_hx3h;
    site_hx3h[14] = Residue::E;
    let mut site_atoms = bare_atoms;
    let mid_cb = [
        f32::midpoint(site_atoms[3].cb[0], site_atoms[7].cb[0]),
        f32::midpoint(site_atoms[3].cb[1], site_atoms[7].cb[1]),
        f32::midpoint(site_atoms[3].cb[2], site_atoms[7].cb[2]),
    ];
    let axis = [
        site_atoms[7].cb[0] - site_atoms[3].cb[0],
        site_atoms[7].cb[1] - site_atoms[3].cb[1],
        site_atoms[7].cb[2] - site_atoms[3].cb[2],
    ];
    // Construct an unit normal strictly perpendicular to the H4..H8 C_beta chord so
    // d(Cb_15, mid) = 4.5 A and d(Cb_15, Cb_H) = sqrt(4.5^2 + (|axis|/2)^2) > 5.0 A >= 3.20 A.
    let raw_perp = [-axis[1], axis[0], 0.0];
    let perp_norm = (raw_perp[0] * raw_perp[0] + raw_perp[1] * raw_perp[1]).sqrt();
    let perp = if perp_norm > 1e-4 {
        [raw_perp[0] / perp_norm, raw_perp[1] / perp_norm, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    site_atoms[14].cb = [
        mid_cb[0] + 4.5 * perp[0],
        mid_cb[1] + 4.5 * perp[1],
        mid_cb[2] + 4.5 * perp[2],
    ];
    site_atoms[14].ca = [
        mid_cb[0] + 6.0 * perp[0],
        mid_cb[1] + 6.0 * perp[1],
        mid_cb[2] + 6.0 * perp[2],
    ];
    let site_p3d = build_synthetic_precomputed_3d(&site_hx3h, site_atoms, None);
    let site_m = scan_and_partition_chain_motifs(
        &site_hx3h,
        ConstructCompartmentIntent::Cytosolic,
        false,
        0,
        &[],
        Some(&site_p3d),
    );
    assert!(
        site_m
            .cofactor_hints
            .iter()
            .any(|h| h.to_ascii_lowercase().contains("metal")),
        "3-ligand H-x(3)-H + sequence-distant Glu15 within 4.5 A must emit cofactor hint: {:?}",
        site_m.cofactor_hints
    );
}

#[test]
fn wave3_cys_scrubbed_enforces_conservation_hse6_interface_and_cap4() {
    // 8 exposed Cys on a 30-aa construct:
    // - pos 2 (idx 1): conserved in MSA (Cys freq = 0.80) -> MUST NOT mutate
    // - pos 5 (idx 4): hse_up = 9 (> 6) -> MUST NOT mutate
    // - pos 8 (idx 7): in quaternary_interface_mask -> MUST NOT mutate
    // - pos 11, 14, 17, 20, 23 (5 hyper-exposed unconserved Cys, hse_up = 1..=5, Cys freq = 0.05) -> cap at 4!
    let mut seq = vec![Residue::A; 30];
    let cys_positions_1b = [2u16, 5, 8, 11, 14, 17, 20, 23];
    for &p in &cys_positions_1b {
        seq[usize::from(p - 1)] = Residue::C;
    }
    let cid = ClusterId::new(1).expect("cid");
    let columns: Vec<pvault_query::reader::ColumnConservationStats> = seq
        .iter()
        .enumerate()
        .map(|(idx, &r)| {
            let mut counts = [1u32; Residue::COUNT]; // high entropy > 4 bits
            if idx == 1 {
                counts = [0u32; Residue::COUNT];
                counts[Residue::C.as_usize()] = 16;
                counts[Residue::S.as_usize()] = 4; // Cys freq = 0.80 >= 0.50
            } else {
                counts[Residue::C.as_usize()] = 1; // Cys freq = 1/20 = 0.05 < 0.50
            }
            let total: u32 = counts.iter().sum();
            pvault_query::reader::ColumnConservationStats::from_counts(
                CentroidCol0::try_from_usize(idx).expect("col"),
                &counts,
                total,
                r,
            )
        })
        .collect();
    let clade = pvault_query::reader::CladeConservationProfile {
        cluster_id: cid,
        matched_seq_count: 20,
        total_cluster_seqs: 20,
        neff: 18.0,
        neff_per_sqrt_len: 3.0,
        foldability_tier: pvault_query::reader::FoldabilityTier::ModerateConfidence,
        centroid_residues: seq.clone(),
        columns,
    };
    let aligned_cols: Vec<Option<CentroidCol0>> =
        (0..seq.len()).map(CentroidCol0::try_from_usize).collect();
    let mut iface_mask = vec![false; seq.len()];
    iface_mask[7] = true; // pos 8 protected by quaternary interface
    let exposed: Vec<pvault_3d::ExposedFreeCysDto> = [
        (2u16, 2u8),
        (5, 9),
        (8, 1),
        (11, 5),
        (14, 2),
        (17, 1),
        (20, 4),
        (23, 3),
    ]
    .into_iter()
    .map(|(residue_1based, hse_up)| pvault_3d::ExposedFreeCysDto {
        residue_1based: cpos(residue_1based),
        hse_up,
        coord_8a: 2,
    })
    .collect();
    let surf = ChainSurfaceAuditDto {
        exposed_free_cysteines: exposed,
        ..ChainSurfaceAuditDto::default()
    };
    let crop = compute_soluble_core_crop(pvault_core::types::PolypeptideSlice::full_length(&seq));
    let panel = synthesize_variant_panel_with_context(&VariantSynthesisContext {
        header: "TPS11_LIKE",
        raw_residues: &seq,
        raw_termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
        soluble_core_crop: &crop,
        surface_audit: Some(&surf),
        construct_rescue: None,
        clade_profile: Some(&clade),
        aligned_query_cols: Some(&aligned_cols),
        quaternary_interface_mask: &iface_mask,
        include_mutagenic_rescue: true,
    });
    let cys_var = panel
        .iter()
        .find(|v| v.variant_id == "cys_scrubbed")
        .expect("cys_scrubbed variant");
    assert_eq!(cys_var.mutation_count, 4);
    assert_eq!(
        cys_var.mutations_applied,
        vec!["C14S", "C17S", "C20S", "C23S"],
        "Expected top-4 lowest-HSE unconserved non-interface Cys (17:1, 14:2, 23:3, 20:4) sorted in sequence order"
    );
}

#[test]
fn rm120_experimental_crystal_serp_mobility_parity_between_audit_and_overview() {
    let mut fx = build_partial_domain_rescue_fixture();
    for (off, aa) in [Residue::K, Residue::E, Residue::Q, Residue::K]
        .into_iter()
        .enumerate()
    {
        fx.partial_seq[12 + off] = aa;
        fx.dag1[29 + 12 + off] = aa;
        fx.full_hoisted.centroid_residues[29 + 12 + off] = aa;
    }
    let pi = std::f32::consts::PI;
    let mut angles = vec![(-57.0 * pi / 180.0, -47.0 * pi / 180.0, pi); fx.partial_seq.len()];
    for ang in &mut angles[10..20] {
        *ang = (1.1, 0.4, pi);
    }
    let loop_atoms = pvault_3d::nerf::synthesize_ideal_backbone(&fx.partial_seq, &angles);
    fx.partial_p3d = build_synthetic_precomputed_3d(
        &fx.partial_seq,
        loop_atoms,
        CanonicalSpan0::from_raw(0, 393),
    );
    fx.partial_p3d.rep_residues.clone_from(&fx.dag1);
    fx.partial_p3d.resolved_3d.structure_source = Some(pvault_core::types::StructureSource::WwPdb);
    fx.partial_p3d.resolved_3d.mean_plddt = None;
    fx.partial_p3d.resolved_3d.mean_b_factor = Some(22.5);
    fx.partial_p3d.resolved_3d.resolution_angstroms = Some(1.85);
    let len = fx.partial_seq.len();
    let mut quality_q = vec![36u8; len];
    for q in &mut quality_q[10..20] {
        *q = 110;
    }
    fx.partial_p3d.resolved_3d.ensemble.state0.quality_q = quality_q;

    let dag1_slice = pvault_core::types::PolypeptideSlice::full_length(&fx.dag1);
    let surf_cached = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&fx.partial_p3d),
        dag1_slice,
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    let z_vec = pvault_3d::compute_experimental_bfactor_z_scores(
        &fx.partial_p3d.resolved_3d.ensemble.state0.quality_q,
        len,
    );
    assert!(
        z_vec.iter().any(|&z| z > 1.5),
        "Experimental crystal loop must carry positive Carugo-Argos B'-factor z-score"
    );
    let orphan_audit = evaluate_standalone_3d_rescue_without_cluster(
        &fx.dag1,
        ConstructCompartmentIntent::Cytosolic,
        Some(&fx.partial_p3d),
        &surf_cached,
        &[],
    );
    assert!(!orphan_audit.serp_patches.is_empty());

    let via_cached = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::evaluate_construct_rescue_report_with_3d(
        dag1_slice,
        &fx.full_clade,
        &fx.full_hoisted,
        &RescueEval3dContext {
            precomputed_3d: Some(&fx.partial_p3d),
            cached_active_hse: surf_cached.cached_active_hse.as_deref(),
            projection: surf_cached.projection.as_ref(),
            quaternary_interface_mask: None,
            construct_topology_exclude_mask: Some(&surf_cached.construct_topo_mask),
            atom_topology_exclude_mask: Some(&surf_cached.atom_topo_mask),
            metal_coordinated_construct_positions: None,
            intent: ConstructCompartmentIntent::Cytosolic,
        },
        (8, 8),
    );
    let via_uncached = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::evaluate_construct_rescue_report_with_3d(
        dag1_slice,
        &fx.full_clade,
        &fx.full_hoisted,
        &RescueEval3dContext {
            precomputed_3d: Some(&fx.partial_p3d),
            cached_active_hse: None,
            projection: None,
            quaternary_interface_mask: None,
            construct_topology_exclude_mask: None,
            atom_topology_exclude_mask: None,
            metal_coordinated_construct_positions: None,
            intent: ConstructCompartmentIntent::Cytosolic,
        },
        (8, 8),
    );
    assert_eq!(via_cached.serp_patches, via_uncached.serp_patches);
    assert_eq!(
        via_cached.pross_rescue_mutations,
        via_uncached.pross_rescue_mutations
    );
}

fn build_polymorphic_audit_test_service() -> (
    tempfile::TempDir,
    VaultService<LocalMmapStorage>,
    Vec<String>,
) {
    use std::fmt::Write as _;

    let base = b"ACDEFGHIKLMNPQRSTVWYACDE";
    let alt_aas = *b"VLISTNQKREDF";
    let mut seqs = Vec::with_capacity(16);
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID PolyAuditFam\n#=GF AC PF09999.1\n");
    for row in 0..16usize {
        let mut s = base.to_vec();
        // Make columns 0..12 polymorphic across members while keeping >= 50% identity for Syncmer/SW homolog hits
        for col in 0..12usize {
            if (row + col) % 3 == 1 {
                s[col] = alt_aas[(row + col) % alt_aas.len()];
            }
        }
        let seq_str = String::from_utf8(s).expect("ascii aa");
        let _ = writeln!(sto, "POLY_{row:02}/1-24 {seq_str}");
        seqs.push(seq_str);
    }
    sto.push_str("//\n");

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("ingest polymorphic stockholm");
    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_path = tmp.path().join("poly_audit.pvault");
    writer.finish(&vault_path).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
            .expect("open reader"),
    );
    (tmp, VaultService::new(reader), seqs)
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
fn wave5_info_tier_rollup_and_opt_in_rescue_default() {
    let (_tmp, svc, seqs) = build_polymorphic_audit_test_service();
    let q_default = ConstructAuditQuery::new(&seqs[0]);
    assert!(
        !q_default.include_rescue,
        "ConstructAuditQuery::new must default include_rescue to false"
    );

    // Mutate N-terminus to initiator Met1 and conserved column 20 ('Y' -> 'A') WITHOUT explicit cluster_selector (unanchored wild-type FASTA)
    let mut divergent = seqs[0].clone().into_bytes();
    divergent[0] = b'M';
    divergent[19] = b'A';
    let fasta = format!(
        ">unanchored_ortholog [COFACTOR=Zn(2+)]\n{}",
        String::from_utf8(divergent).expect("ascii")
    );
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta))
        .expect("audit unanchored");
    assert_eq!(rep.error_count, 0);
    assert_eq!(rep.warning_count, 0);
    assert!(
        rep.info_count >= 2,
        "expected Info items, got diagnostics: {:?}",
        rep.diagnostics
    );
    assert_eq!(rep.status, ConstructPreFlightStatus::Pass);
    assert_eq!(rep.chains[0].status, ConstructPreFlightStatus::Pass);
    assert!(
        rep.diagnostics.iter().any(|d| {
            d.code == "CONSERVED_CLADE_DIVERGENCE_INFO"
                && d.severity == ConstructDiagnosticSeverity::Info
                && d.message.contains("Query A20 != consensus")
        }),
        "expected CONSERVED_CLADE_DIVERGENCE_INFO with explicit Query coord, got: {:?}",
        rep.diagnostics
    );
    assert!(rep.diagnostics.iter().any(|d| {
        d.code == "COFACTOR_SUPPLEMENTATION_HINT" && d.severity == ConstructDiagnosticSeverity::Info
    }));
}

#[test]
fn wave5_unanchored_internal_conserved_deletion_still_emits_error() {
    let (_tmp, svc, seqs) = build_polymorphic_audit_test_service();
    // Delete 4 contiguous ultraconserved residues inside columns 14..18 while leaving flanks intact
    let deleted_internal = format!("{}{}", &seqs[0][..14], &seqs[0][18..]);
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&deleted_internal))
        .expect("audit internal deletion");
    assert!(
        rep.diagnostics.iter().any(|d| {
            d.code == "ULTRACONSERVED_VIOLATION" && d.severity == ConstructDiagnosticSeverity::Error
        }),
        "Multi-column internal deletion must still emit ULTRACONSERVED_VIOLATION Error when unanchored: {:?}",
        rep.diagnostics
    );
}

#[test]
fn wave5_compartment_proteases_1d_hx3h_pruning_and_radical_sam_fes() {
    let parse = |s: &str| -> Vec<Residue> { s.bytes().filter_map(Residue::from_ascii).collect() };
    // Cytosolic bacterial Radical SAM enzyme with RDKR (furin), GTS (bare 3-mer), HVGKH (1D Hx3H), and CNIQCNYC (Radical SAM)
    let nifb_like = parse("MAKRDKRLGTSAAAHVGKHAAACNIQCNYCAAAKL");
    let m_cyto = scan_and_partition_chain_motifs(
        &nifb_like,
        ConstructCompartmentIntent::Cytosolic,
        false,
        0,
        &[],
        None,
    );
    assert!(
        !m_cyto.liability_motifs.iter().any(|s| {
            s.display.contains("furin_dibasic")
                || s.display.contains("dibasic_kr")
                || s.display.contains("sea_autoproteolysis")
        }),
        "Cytosolic enzyme must suppress furin/dibasic and bare 3-mer GTS SEA false positives: {:?}",
        m_cyto.liability_motifs
    );
    assert!(
        !m_cyto
            .cofactor_hints
            .iter()
            .any(|h| h.contains("His") || h.contains("H-x(3)-H")),
        "1D sequence-only HxxxH must be pruned without 3D 3-ligand corroboration: {:?}",
        m_cyto.cofactor_hints
    );
    assert!(
        m_cyto
            .cofactor_hints
            .iter()
            .any(|h| h.to_ascii_lowercase().contains("radical sam")),
        "Radical SAM CxxxCxxC must be detected in 1D: {:?}",
        m_cyto.cofactor_hints
    );
}

#[test]
fn wave5_bipartite_monomer_template_rejection_and_colysis_ph_conflict() {
    let mk_hit = |acc: &str, cid: u32| P3dStructuralSearchHitDto {
        chain_id: cid,
        accession: acc.to_owned(),
        secondary_accession: Some(acc.to_owned()),
        description: "template".to_owned(),
        tax_id: None,
        span_len: 300,
        mean_plddt: None,
        mean_b_factor: Some(20.0),
        resolution_angstroms: Some(2.0),
        source: "wwpdb".to_owned(),
        license: String::new(),
        alignment_score: 600,
        bit_score: 280.0,
        e_value: 1e-50,
        pct_id_1d: 48,
        pct_id_3di: 55,
        cov_query: 85,
        cov_target: 85,
        query_span: cspan(1, 280),
        target_span: ModelAtomSpan1::from_raw_1based(1, 280).expect("1..=280"),
        aln_len: 280,
        matches_1d: 134,
        mismatches_1d: 146,
        gap_opens: 0,
        cigar: "280M".to_owned(),
        tm_score: 0.82,
        superposed_rmsd_angstroms: Some(1.8),
        lddt: Some(0.80),
        fold_similarity_class: "same_fold".to_owned(),
    };
    let parsed_ab = parse_audit_chains_tolerant(
        ">chain_A\nMDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDD\n>chain_B\nMHHHHHHKRDEDKRDEDKRDEDKRDEDHHHHHH\n",
    );
    // Both distinct paralogs hit ONLY monomer chain 3ZF8_A -> must NOT masquerade as a co-complex!
    let mut csr_mono =
        pvault_query::service::colabfold::ChainStructuralHitCsr::with_chain_capacity(2);
    csr_mono.push_chain_hits(vec![mk_hit("3ZF8_A", 0)]);
    csr_mono.push_chain_hits(vec![mk_hit("3ZF8_A", 0)]);
    let nov_mono = crate::AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(
        &parsed_ab.chains,
        &csr_mono,
        None,
    );
    assert!(
        nov_mono.shared_pdb_assemblies.is_empty(),
        "Monomer 3ZF8_A hit by distinct paralogs must be rejected: {:?}",
        nov_mono.shared_pdb_assemblies
    );
    assert!(
        nov_mono
            .paralog_competition_diagnostics
            .iter()
            .any(|d| d.code == "PARALOGOUS_SUBUNIT_COMPETITION"),
        "Distinct paralogs competing for single 3ZF8_A copy must emit PARALOGOUS_SUBUNIT_COMPETITION"
    );
    // Distinct chains 3PDI_A + 3PDI_B -> genuine bipartite co-complex!
    let mut csr_hetero =
        pvault_query::service::colabfold::ChainStructuralHitCsr::with_chain_capacity(2);
    csr_hetero.push_chain_hits(vec![mk_hit("3PDI_A", 0)]);
    csr_hetero.push_chain_hits(vec![mk_hit("3PDI_B", 1)]);
    let nov_hetero = crate::AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(
        &parsed_ab.chains,
        &csr_hetero,
        None,
    );
    assert_eq!(nov_hetero.shared_pdb_assemblies.len(), 1);
    assert_eq!(nov_hetero.shared_pdb_assemblies[0].pdb_id, "3PDI");

    // Co-lysis pH evaluation on multi-chain audit demotes per-chain ISOELECTRIC_CRASH_PH74 to Info
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let fasta_ph = concat!(
        ">acidic_subunit\nMDDDDDDDDEEEEEEEEACFGILMNPQSTVWY\n",
        ">neutral_pi_subunit\nMKKKKRRRRDDDDEEEEHHHHACFGILMNPQSTVW\n"
    );
    let rep_ph = svc
        .audit_construct(&ConstructAuditQuery::new(fasta_ph))
        .expect("audit pH pair");
    assert!(
        rep_ph.diagnostics.iter().all(|d| {
            !(d.code == "ISOELECTRIC_CRASH_PH74"
                && d.severity == ConstructDiagnosticSeverity::Warning)
        }),
        "Multimer co-lysis evaluation must demote per-chain ISOELECTRIC_CRASH_PH74 Warning to Info: {:?}",
        rep_ph.diagnostics
    );
    let demoted_info: Vec<_> = rep_ph
        .diagnostics
        .iter()
        .filter(|d| d.code == "ISOELECTRIC_CRASH_PH74")
        .collect();
    assert!(!demoted_info.is_empty(), "expected demoted Info row");
    for d in demoted_info {
        assert_eq!(d.severity, ConstructDiagnosticSeverity::Info);
        assert!(
            d.remediation.as_deref().is_some_and(|r| r.contains(
                "Superseded by complex co-lysis pH directive (see COMPLEX_BUFFER_PH_CONFLICT)"
            )),
            "Demoted multimer pI Info row must cross-reference COMPLEX_BUFFER_PH_CONFLICT: {d:?}"
        );
    }
}

#[test]
fn wave5_nifq_mofes_hint_and_conserved_cys_local_knuckle_promotion() {
    let nifq_seq: Vec<Residue> = concat!(
        "METQGHIRTTCTSWSRSATNGRLTRPASIVQSMDLEPPLNCEVDFDRYVLTGVLLHAFEK",
        "GAARSMTARRSKGFSATELDDALCPSTPLSQAFAMPNLQTAESSVEEEDLLGLLLAHTRP",
        "DNAMSAFFAAIIAGTAMSHDHLWLAVGLYDWSELSHLLGAHVPTLAAGNTNSMRWKKYLY",
        "RKLCEADGHISMGCTKLPTAHGAPDLLRTRRRRKTCKKPVGERSPSLLPVNGRRERFGTY",
        "KEERQ"
    )
    .bytes()
    .filter_map(Residue::from_ascii)
    .collect();
    let nifq_motifs = super::chain_eval::scan_and_partition_chain_motifs(
        &nifq_seq,
        ConstructCompartmentIntent::Cytosolic,
        false,
        0,
        &[],
        None,
    );
    assert!(
        nifq_motifs
            .cofactor_hints
            .iter()
            .any(|h| h.contains("NifQ [Mo-3Fe-4S]")),
        "NifQ sequence must emit O2-labile [Mo-3Fe-4S] cofactor hint: {:?}",
        nifq_motifs.cofactor_hints
    );
}

#[test]
fn wave5_contact_3d_gating_enforces_seq_sep_and_falls_back_when_zero_couplings_pass() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let (_, mut hoisted) = svc
        .build_hoisted_epistasis_table_with_clade_and_given_3d(ClusterId::ZERO, None, 12, 8, None)
        .expect("build ungated hoisted table");

    // Place col 0 at origin, col 2 at 5.5 Å (violates |0 - 2| < 3), col 5 at 6.0 Å (valid 3D contact),
    // and col 10 at 30.0 Å (non-contacting).
    let mut ca_coords = vec![None; hoisted.centroid_residues.len()];
    ca_coords[0] = Some([0.0, 0.0, 0.0]);
    ca_coords[2] = Some([5.5, 0.0, 0.0]);
    ca_coords[5] = Some([6.0, 0.0, 0.0]);
    ca_coords[10] = Some([30.0, 0.0, 0.0]);

    // Case 1: Only local (0, 2) and distant (0, 10) couplings -> 0 pass 3D contact gate -> must preserve APC fallback!
    let mk_pair = |i: u16, j: u16, d: f32| pvault_core::epistasis::ColumnEpistasisCoupling {
        col_i: CentroidCol0::new(i).expect("col_i"),
        col_j: CentroidCol0::new(j).expect("col_j"),
        raw_mi_bits: 0.45,
        mi_apc_bits: 0.32,
        distance_angstroms: Some(d),
    };
    hoisted.epistasis_report.top_couplings = vec![mk_pair(0, 2, 5.5), mk_pair(0, 10, 30.0)];
    let mut fallback_hoisted = hoisted.clone();
    VaultService::<LocalMmapStorage>::apply_3d_contact_gating_or_fallback(
        &mut fallback_hoisted,
        &ca_coords,
    );
    assert_eq!(
        fallback_hoisted.gating_mode,
        pvault_core::epistasis::EpistasisGatingMode::ApcBackgroundCorrected,
        "Zero passing 3D couplings must fall back to ApcBackgroundCorrected instead of wiping top_couplings"
    );
    assert_eq!(fallback_hoisted.epistasis_report.top_couplings.len(), 2);
    assert!(fallback_hoisted.contacts_3d.is_none());

    // Case 2: Adding valid spatial contact (0, 5) engages Contact3dGated and filters out |0 - 2| < 3 and 30 Å pairs!
    hoisted
        .epistasis_report
        .top_couplings
        .push(mk_pair(0, 5, 6.0));
    VaultService::<LocalMmapStorage>::apply_3d_contact_gating_or_fallback(&mut hoisted, &ca_coords);
    assert_eq!(
        hoisted.gating_mode,
        pvault_core::epistasis::EpistasisGatingMode::Contact3dGated
    );
    assert_eq!(hoisted.epistasis_report.top_couplings.len(), 1);
    assert_eq!(hoisted.epistasis_report.top_couplings[0].col_i.get(), 0);
    assert_eq!(hoisted.epistasis_report.top_couplings[0].col_j.get(), 5);
}

#[test]
fn wave5_globular_tm_refutation_preserves_full_3d_surface() {
    let seq: Vec<Residue> = concat!(
        "MKWQEYHNRDFTPKLSQACVGIMNPWYFHDERKSTQACVGIMNPWYFHDERK",
        "GAVAGAAVGAAVGAAVGAA",
        "MKWQEYHNRDFTPKLSQACVGIMNP"
    )
    .bytes()
    .filter_map(Residue::from_ascii)
    .collect();
    assert_eq!(seq.len(), 96);
    let raw_crop =
        compute_soluble_core_crop(pvault_core::types::PolypeptideSlice::full_length(&seq));
    assert!(
        raw_crop.has_any_transmembrane_span() && raw_crop.crop_applied,
        "Raw 1D crop must trigger false-positive internal TM crop before 3D burial refutation: {raw_crop:?}"
    );

    let atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..seq.len())
        .map(|idx| {
            #[expect(clippy::cast_precision_loss, reason = "test idx < 96")]
            let x = ((idx % 4) as f32) * 4.2;
            #[expect(clippy::cast_precision_loss, reason = "test idx < 96")]
            let y = (((idx / 4) % 4) as f32) * 4.2;
            #[expect(clippy::cast_precision_loss, reason = "test idx < 96")]
            let z = ((idx / 16) as f32) * 4.2;
            pvault_3d::nerf::BackboneResidueAtoms {
                n: [x - 1.1, y, z],
                ca: [x, y, z],
                c: [x + 1.1, y, z],
                o: [x + 1.6, y + 0.9, z],
                cb: [x, y + 1.5, z],
            }
        })
        .collect();
    let p3d = build_synthetic_precomputed_3d(&seq, atoms, None);
    let seq_slice = pvault_core::types::PolypeptideSlice::full_length(&seq);
    let spine_core =
        super::surface_and_rescue::PrecomputedChainSpineCore::build(seq_slice, Some(&p3d));
    assert!(
        spine_core.tm_refuted && !spine_core.soluble_core_crop.has_any_transmembrane_span(),
        "Globular 3D core burial must refute single internal 1D TM span inside spine_core: {:?}",
        spine_core.soluble_core_crop
    );
    let surf_ctx =
        crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts_with_spine(
            Some(&p3d),
            seq_slice,
            ConstructCompartmentIntent::Cytosolic,
            &spine_core,
            &[],
        );
    assert!(
        surf_ctx.construct_topo_mask.iter().all(|&b| !b),
        "Refuted globular TM span must NOT half-mask 3D surface topology_exclude_mask"
    );
}

fn place_atom_with_cb(cb: [f32; 3]) -> pvault_3d::nerf::BackboneResidueAtoms {
    pvault_3d::nerf::BackboneResidueAtoms {
        n: [cb[0] - 1.2, cb[1] - 1.0, cb[2]],
        ca: [cb[0], cb[1] - 1.5, cb[2]],
        c: [cb[0] + 1.2, cb[1] - 1.0, cb[2]],
        o: [cb[0] + 1.6, cb[1] - 0.2, cb[2]],
        cb,
    }
}

#[test]
fn test_wave6_flz13_apo_3d_tetrahedral_valence_4_and_rieske_disulfide() {
    let flz13: Vec<Residue> = concat!(
        "MILERFEIEIDRVCSGLTIRIRSYVKYGSNTFKRSLVRSDGHSVGIELKLSSSNRGSVNSVDRTLLFPSSPSSSLTFPPP",
        "FDRICACSLNLPPLSPPSSSSVPKSLSRSTSMKSASALAPTVASSEETKKPEAPAPAPVVVESKPKVVESKSSCCLCDEV",
        "GKVPEESGVILVFCSAECRGPSAGDDDCDSRSRLSAGLGSFGSGSFGRGNSAGVFVF"
    )
    .bytes()
    .filter_map(Residue::from_ascii)
    .collect();
    let mut flz_atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..flz13.len())
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test idx < 222")]
            let x = (i as f32) * 3.8;
            place_atom_with_cb([x, 0.0, 25.0])
        })
        .collect();
    // Place apo-relaxed regular tetrahedron (edge ~ 8.0 Å <= 11.5 Å) on Cys154, Cys157, Cys174, Cys178,
    // while vicinal Cys155 points outward into solvent!
    flz_atoms[153] = place_atom_with_cb([0.0, 0.0, 0.0]);
    flz_atoms[154] = place_atom_with_cb([-6.5, -6.5, -4.0]);
    flz_atoms[156] = place_atom_with_cb([8.0, 0.0, 0.0]);
    flz_atoms[173] = place_atom_with_cb([4.0, 6.93, 0.0]);
    flz_atoms[177] = place_atom_with_cb([4.0, 2.31, 6.53]);

    let flz_p3d = build_synthetic_precomputed_3d(&flz13, flz_atoms, None);
    let surf_ctx = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&flz_p3d),
        pvault_core::types::PolypeptideSlice::full_length(&flz13),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    let surf = surf_ctx.surface_audit.expect("FLZ13 3D surface");
    assert_eq!(surf.metal_coordinated_cysteines_count, 4);
    assert_eq!(
        surf.metal_coordinated_residues
            .iter()
            .copied()
            .map(Pos1::get)
            .collect::<Vec<_>>(),
        vec![154, 157, 174, 178]
    );
    assert!(
        surf.exposed_free_cysteines
            .iter()
            .any(|c| c.residue_1based.get() == 155),
        "Supernumerary Cys155 adjacent to Zn2+ site must remain flagged as exposed free Cys: {:?}",
        surf.exposed_free_cysteines
    );

    // Rieske [2Fe-2S] (`CTHLGC...CPCHGS`): metal ligands at [5, 7, 24, 27] leave disulfide Cys10-Cys26 unmasked!
    let rieske: Vec<Residue> = b"AAVPCTHLGCVVPLAGEEDGGVVCPCHGSAA"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let mut r_atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..rieske.len())
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test idx < 32")]
            let x = (i as f32) * 3.8;
            place_atom_with_cb([x, 0.0, 20.0])
        })
        .collect();
    r_atoms[4] = place_atom_with_cb([0.0, 0.0, 0.0]); // Cys5
    r_atoms[6] = place_atom_with_cb([3.8, 0.0, 0.0]); // His7
    r_atoms[23] = place_atom_with_cb([1.9, 3.3, 0.0]); // Cys24
    r_atoms[26] = place_atom_with_cb([1.9, 1.1, 3.1]); // His27
    r_atoms[9] = place_atom_with_cb([12.0, 0.0, 0.0]); // Cys10 disulfide
    r_atoms[25] = place_atom_with_cb([12.0, 3.9, 0.0]); // Cys26 disulfide (d_CB = 3.9 Å, |26-10| = 16 >= 5)
    let r_p3d = build_synthetic_precomputed_3d(&rieske, r_atoms, None);
    let r_surf = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&r_p3d),
        pvault_core::types::PolypeptideSlice::full_length(&rieske),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    )
    .surface_audit
    .expect("Rieske 3D surface");
    assert_eq!(r_surf.disulfide_pairs.len(), 1);
    assert_eq!(r_surf.disulfide_pairs[0].res_i_1based.get(), 10);
    assert_eq!(r_surf.disulfide_pairs[0].res_j_1based.get(), 26);
}

#[test]
fn test_wave6_construct_fitness_abstains_below_90pct_centroid_identity() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let centroid = svc
        .reader()
        .unpack_centroid_profile(ClusterId::ZERO)
        .expect("centroid")
        .residues;

    // 1. Point mutant and His6-TEV tagged point mutant (>= 90% aligned identity) retain construct_fitness
    let mut point_mut = centroid.clone();
    point_mut[0] = if point_mut[0] == Residue::A {
        Residue::V
    } else {
        Residue::A
    };
    let pm_fasta: String = std::iter::once(">pm\n".to_owned())
        .chain(point_mut.iter().map(|r| r.to_char().to_string()))
        .collect();
    let pm_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&pm_fasta))
        .expect("audit point mutant");
    assert!(pm_rep.chains[0].construct_fitness.is_some());

    let tagged_fasta: String = std::iter::once(">tagged_pm\nMGSSHHHHHHSSENLYFQG".to_owned())
        .chain(point_mut.iter().map(|r| r.to_char().to_string()))
        .collect();
    let tagged_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&tagged_fasta))
        .expect("audit tagged point mutant");
    assert!(tagged_rep.chains[0].construct_fitness.is_some());

    // 2. Divergent natural homolog (~80% distributed identity across the aligned domain) abstains!
    let mut div_homolog = centroid.clone();
    for (idx, r) in div_homolog.iter_mut().enumerate() {
        if idx % 5 == 2 {
            *r = if *r == Residue::A {
                Residue::S
            } else {
                Residue::A
            };
        }
    }
    let div_fasta: String = std::iter::once(">ortholog\n".to_owned())
        .chain(div_homolog.iter().map(|r| r.to_char().to_string()))
        .collect();
    let div_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&div_fasta))
        .expect("audit divergent ortholog");
    assert!(
        div_rep.chains[0].homolog_count > 0,
        "80%-identity homolog must match cluster"
    );
    assert!(
        div_rep.chains[0].construct_fitness.is_none(),
        "Divergent ortholog (< 90% centroid identity) must abstain on construct_fitness: {:?}",
        div_rep.chains[0].construct_fitness
    );
    assert!(
        div_rep
            .diagnostics
            .iter()
            .any(|d| d.code == "EPISTASIS_FITNESS_SKIPPED"
                && d.severity == ConstructDiagnosticSeverity::Skipped),
        "Must emit EPISTASIS_FITNESS_SKIPPED: {:?}",
        div_rep.diagnostics
    );
}

#[test]
fn wave5_monomer_and_multimer_3d_effective_charge_ph74_crash_parity() {
    let fasta =
        ">sub_3d_zeff\nMDDDKAAGGSSAAGGSSAAGGSSAA\n>sub_acidic\nMDDDDDDDDEEEEEEEEACFGILMNPQSTVWY\n";
    let parsed = parse_audit_chains_tolerant(fasta);
    let seq0 = &parsed.chains[0].residues;
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let mut rep = svc
        .audit_construct(&ConstructAuditQuery::new(fasta))
        .expect("audit 2-chain fixture");
    assert_eq!(rep.chains.len(), 2);
    // Attach pI_3D = 6.80 (|6.80 - 7.40| = 0.60 > 0.50, but |Z_eff(7.40)| < 1.50) to chain 0
    rep.chains[0]
        .buffer_audit
        .attach_3d_pi_for_residues(seq0, Some(6.80));
    assert!(rep.chains[0].buffer_audit.in_precipitation_zone);

    let mono_diags = build_test_chain_diagnostics(
        &rep.chains[0],
        ConstructCompartmentIntent::Cytosolic,
        true,
        &[],
        &[],
    );
    assert!(
        mono_diags
            .iter()
            .any(|d| d.code == "ISOELECTRIC_3D_SHIFT_CRASH"
                && d.severity == ConstructDiagnosticSeverity::Warning
                && d.message.contains("effective folded Z_3D(pH 7.4) =")),
        "Monomer with pI_3D=6.70 and |Z_eff(7.4)| < 2.0 must emit ISOELECTRIC_3D_SHIFT_CRASH: {mono_diags:?}"
    );
    assert!(
        !mono_diags
            .iter()
            .any(|d| d.code == "BUFFER_SOLUBILITY_PH74_PASS"),
        "Must never emit BUFFER_SOLUBILITY_PH74_PASS when |Z_eff(7.4)| < 2.0: {mono_diags:?}"
    );

    let mut multi_diags = build_single_chain_diagnostics(&ChainDiagnosticsInput {
        chain: &rep.chains[0],
        intent: ConstructCompartmentIntent::Cytosolic,
        is_multimer: true,
        include_rescue: true,
        liability_motifs: &[],
        nglyc_spans: &[],
        quaternary_interface_mask: &[],
        post_sp_cys_count: rep.chains[0].cys_count,
        fitness_abstained_pct_id: None,
        crop_abstention_reason: None,
        is_cropped_slice: false,
    });
    multi_diags.extend(build_single_chain_diagnostics(&ChainDiagnosticsInput {
        chain: &rep.chains[1],
        intent: ConstructCompartmentIntent::Cytosolic,
        is_multimer: true,
        include_rescue: true,
        liability_motifs: &[],
        nglyc_spans: &[],
        quaternary_interface_mask: &[],
        post_sp_cys_count: rep.chains[1].cys_count,
        fitness_abstained_pct_id: None,
        crop_abstention_reason: None,
        is_cropped_slice: false,
    }));
    crate::AuditSvc::<LocalMmapStorage>::evaluate_complex_colysis_ph_diagnostics(
        &parsed.chains,
        &rep.chains,
        &mut multi_diags,
    );
    assert!(
        multi_diags
            .iter()
            .any(|d| d.code == "COMPLEX_BUFFER_PH_CONFLICT"
                && d.severity == ConstructDiagnosticSeverity::Warning),
        "Multimer must emit COMPLEX_BUFFER_PH_CONFLICT: {multi_diags:?}"
    );
    assert!(
        multi_diags
            .iter()
            .any(|d| d.code == "ISOELECTRIC_3D_SHIFT_CRASH"
                && d.severity == ConstructDiagnosticSeverity::Info),
        "Multimer must demote ISOELECTRIC_3D_SHIFT_CRASH to Info: {multi_diags:?}"
    );
}

#[test]
fn wave5_cropped_construct_hx3h_masks_excised_third_ligand_and_finds_retained() {
    let tpl_str = b"MKVHAALHKQFNPWYRSTVGDEKLNAMTVEQRW";
    let tpl_seq: Vec<Residue> = tpl_str
        .iter()
        .map(|&b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let angles = vec![
        (
            (-57.0_f32).to_radians(),
            (-47.0_f32).to_radians(),
            core::f32::consts::PI,
        );
        tpl_seq.len()
    ];
    let mut atoms = pvault_3d::nerf::synthesize_ideal_backbone(&tpl_seq, &angles);
    let mid = [
        f32::midpoint(atoms[3].cb[0], atoms[7].cb[0]),
        f32::midpoint(atoms[3].cb[1], atoms[7].cb[1]),
        f32::midpoint(atoms[3].cb[2], atoms[7].cb[2]),
    ];
    for (idx, target_cb) in [
        (21usize, [mid[0] + 4.2, mid[1], mid[2]]),
        (29usize, [mid[0], mid[1] + 5.4, mid[2]]),
    ] {
        let a = &mut atoms[idx];
        let shift = [
            target_cb[0] - a.cb[0],
            target_cb[1] - a.cb[1],
            target_cb[2] - a.cb[2],
        ];
        for p in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
            p[0] += shift[0];
            p[1] += shift[1];
            p[2] += shift[2];
        }
    }
    let p3d = build_synthetic_precomputed_3d(&tpl_seq, atoms, None);

    let full_spine = super::surface_and_rescue::PrecomputedChainSpineCore::build(
        pvault_core::types::PolypeptideSlice::full_length(&tpl_seq),
        Some(&p3d),
    );
    assert_eq!(full_spine.verified_3d_hx3h_spans, vec![[4, 8]]);

    // C-terminal crop (1..=16) excises both E22 and E30: broken 2-His dyad must NOT verify
    let cropped = &tpl_seq[..16];
    let cropped_spine = super::surface_and_rescue::PrecomputedChainSpineCore::build(
        pvault_core::types::PolypeptideSlice::with_termini(
            cropped,
            pvault_core::types::SequenceTermini::INTACT_N,
        ),
        Some(&p3d),
    );
    assert!(
        cropped_spine.verified_3d_hx3h_spans.is_empty(),
        "Excised 3rd ligands must not corroborate cropped 2-His dyad"
    );

    // Internal deletion excising D21..K23 (indices 20..23) drops closer E22 while retaining E30
    let mut del_loop = tpl_seq[..20].to_vec();
    del_loop.extend_from_slice(&tpl_seq[23..]);
    let del_spine = super::surface_and_rescue::PrecomputedChainSpineCore::build(
        pvault_core::types::PolypeptideSlice::full_length(&del_loop),
        Some(&p3d),
    );
    assert_eq!(
        del_spine.verified_3d_hx3h_spans,
        vec![[4, 8]],
        "Retained E30 must corroborate H4..H8 when closer E22 was excised"
    );
}

#[test]
fn wave5_distant_curated_metal_clusters_preserve_intervening_internal_idr_linker() {
    let mut seq = Vec::with_capacity(132);
    let n_dom = b"MKVLIFWCAACIVCYKQFNPWYRSTVGD";
    let linker = b"GSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGS";
    let c_dom = b"MKVLIFWCAACIVCYKQFNPWYRSTVGDEKLN";
    for &b in n_dom.iter().chain(linker.iter()).chain(c_dom.iter()) {
        seq.push(Residue::from_ascii(b).expect("aa"));
    }
    let spine = super::surface_and_rescue::PrecomputedChainSpineCore::build(
        pvault_core::types::PolypeptideSlice::full_length(&seq),
        None,
    );
    assert!(
        spine.soluble_core_crop.max_idr_span_len_q() >= 50,
        "Baseline 60-aa GS linker must register as LowComplexityIdr"
    );
    assert!(
        !spine.soluble_core_crop.crop_applied,
        "1D IDR abstention contract must never trim 1D LowComplexityIdr regions without 3D coordinates"
    );
}

#[test]
fn step1_cropped_inserts_pass_and_synthetic_tag_cassettes_do_not_pollute_liabilities() {
    let (_tmp, svc, _seqs) = build_polymorphic_audit_test_service();
    let domain = "KTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";

    // 1. Cropped cytosolic inserts starting with 'G' or destabilizing 'K' emit Info (Status::Pass)
    for lead in ["G", "K"] {
        let cropped_insert = format!(">cropped_{lead}\n{lead}{domain}");
        let rep = svc
            .audit_construct(&ConstructAuditQuery::new(&cropped_insert))
            .expect("cropped insert audit");
        assert_eq!(
            rep.status,
            ConstructPreFlightStatus::Pass,
            "Cropped cytosolic insert ({lead}...) must Pass without Warning taint: {:?}",
            rep.diagnostics
        );
        assert!(rep.diagnostics.iter().any(|d| {
            d.code == "MISSING_INITIATOR_MET" && d.severity == ConstructDiagnosticSeverity::Info
        }));
    }

    // 2. Retained 3xFLAG (contains DG) + Twin-Strep (contains GGGSGGGSGGS): zero false liabilities/linkers
    let retained_tags = format!(
        ">retained_3xflag_twinstrep\nMDYKDHDGDYKDHDIDYKDDDDKGGSM{domain}SAWSHPQFEKGGGSGGGSGGSAWSHPQFEK"
    );
    let rep_ret = svc
        .audit_construct(&ConstructAuditQuery::new(&retained_tags))
        .expect("retained tags audit");
    let ch_ret = &rep_ret.chains[0];
    assert_eq!(ch_ret.cleavage_profile.protease_site, None);
    let ret_core = ch_ret
        .cleavage_profile
        .target_core_span
        .expect("target_core_span");
    assert!(
        ch_ret
            .chemical_liabilities
            .iter()
            .all(|s| { s.pos_1based >= ret_core.start() && s.pos_1based <= ret_core.end() }),
        "3xFLAG DG (pos 8) must be excluded while preserving in-core DG (pos 68): {:?}",
        ch_ret.chemical_liabilities
    );
    assert_eq!(ch_ret.chemical_liabilities.len(), 1);
    assert!(
        ch_ret.inter_domain_linkers.is_empty(),
        "Twin-Strep GGGS spacer must be excluded from inter_domain_linkers: {:?}",
        ch_ret.inter_domain_linkers
    );
    assert!(
        rep_ret
            .diagnostics
            .iter()
            .any(|d| d.code == "RETAINED_AFFINITY_TAG_DETECTED")
    );

    // 3. TEV P1' = Gln (ENLYFQ|Q) fires CLEAVABLE_TAG_DETECTED + NEO_NTERM_PYROGLUTAMATE Warning
    let tev_pyro = format!(">his_tev_gln\nMHHHHHHSSGENLYFQQ{domain}");
    let rep_pyro = svc
        .audit_construct(&ConstructAuditQuery::new(&tev_pyro))
        .expect("tev pyroglutamate audit");
    assert!(
        rep_pyro
            .diagnostics
            .iter()
            .any(|d| d.code == "CLEAVABLE_TAG_DETECTED")
    );
    assert!(rep_pyro.diagnostics.iter().any(|d| {
        d.code == "NEO_NTERM_PYROGLUTAMATE" && d.severity == ConstructDiagnosticSeverity::Warning
    }));

    // 4. Coil-bleed invariance: MHHHHHHGGGGS spacer adjacent to helical/ordered N-terminal NS must not bleed coil propensity
    let ordered_ns_core = "NSLLLLKLLLLAAAKAAALAAAK";
    let rep_untagged_ns = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">untagged_ns\n{ordered_ns_core}"
        )))
        .expect("untagged NS audit");
    let rep_tagged_ns = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">his_ggggs_ns\nMHHHHHHGGGGS{ordered_ns_core}"
        )))
        .expect("His-GGGGS NS audit");
    assert_eq!(rep_untagged_ns.chains[0].chemical_liabilities.len(), 0);
    assert_eq!(
        rep_tagged_ns.chains[0].chemical_liabilities.len(),
        0,
        "GGGGS spacer must not bleed coil propensity into target_core N-terminus: {:?}",
        rep_tagged_ns.chains[0].chemical_liabilities
    );

    // 5. Pre-slice capacity invariance: 3xFLAG (containing DG) before 16 target_core NG sites retains all 16 NG sites
    let sixteen_ng_core = format!("{}KTAYIAKQRQISFVK", "GGSNG".repeat(16));
    let rep_16ng = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">flag3x_16ng\nMDYKDHDGDYKDHDIDYKDDDDKGGSM{sixteen_ng_core}"
        )))
        .expect("3xFLAG + 16 NG audit");
    let ch_16ng = &rep_16ng.chains[0];
    assert_eq!(ch_16ng.chemical_liabilities.len(), 16);
    let ng_core = ch_16ng
        .cleavage_profile
        .target_core_span
        .expect("target_core_span");
    assert!(
        ch_16ng
            .chemical_liabilities
            .iter()
            .all(|s| s.motif == "NG" && s.pos_1based >= ng_core.start())
    );
}

#[test]
fn step1_masked_signal_peptide_behind_cytosolic_tag_emits_exact_span_and_misordered_warning() {
    let (_tmp, svc, _seqs) = build_polymorphic_audit_test_service();
    let domain = "KTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    // 1..=17 His6-TEV + 18..=33 secretory signal peptide + globular domain
    let masked_sp_seq = format!(">his_tev_masked_sp\nMHHHHHHSSGENLYFQGMKTIIALSYIFCLVFADDE{domain}");

    let rep_cyto = svc
        .audit_construct(&ConstructAuditQuery::new(&masked_sp_seq))
        .expect("masked SP cytosolic audit");
    let sp_diag = rep_cyto
        .diagnostics
        .iter()
        .find(|d| d.code == "SIGNAL_PEPTIDE_IN_CYTOSOLIC")
        .expect("SIGNAL_PEPTIDE_IN_CYTOSOLIC must fire on masked SP");
    assert_eq!(sp_diag.severity, ConstructDiagnosticSeverity::Warning);
    assert_eq!(sp_diag.span, Some(cspan(18, 33)));

    let mut q_sec = ConstructAuditQuery::new(&masked_sp_seq);
    q_sec.intent = ConstructCompartmentIntent::Secreted;
    let rep_sec = svc
        .audit_construct(&q_sec)
        .expect("masked SP secreted audit");
    assert!(
        rep_sec.diagnostics.iter().any(|d| {
            d.code == "MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE"
                && d.severity == ConstructDiagnosticSeverity::Warning
                && d.span == Some(cspan(1, 33))
        }),
        "Upstream tag before SP under Secreted intent must emit MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE: {:?}",
        rep_sec.diagnostics
    );
    assert!(
        !rep_sec
            .diagnostics
            .iter()
            .any(|d| d.code == "SIGNAL_PEPTIDE_DETECTED"),
        "Misordered tag before SP must NOT emit Pass SIGNAL_PEPTIDE_DETECTED"
    );

    // Unpartitionable SP + MultiPassTM + C-His6 under Membrane intent keeps crop_applied == false and TERMINAL_BOUNDARY_CAP_PASS
    let multipass_tm_fasta = ">sp_multipass_chis\nMKTIIALSYIFCLVFAKDDKLLLLLLLLLLLLLLLLLLLLLKDDKLLLLLLLLLLLLLLLLLLLLLKDDKLLLLLLLLLLLLLLLLLLLLLKDDKLEHHHHHH";
    let mut q_mem = ConstructAuditQuery::new(multipass_tm_fasta);
    q_mem.intent = ConstructCompartmentIntent::Membrane;
    let rep_mem = svc
        .audit_construct(&q_mem)
        .expect("SP + MultiPassTM + C-His6 Membrane audit");
    assert!(!rep_mem.chains[0].soluble_core_crop.crop_applied);
    assert!(
        rep_mem
            .diagnostics
            .iter()
            .any(|d| d.code == "TERMINAL_BOUNDARY_CAP_PASS"),
        "Membrane multi-pass TM construct with unpartitionable fallback must preserve TERMINAL_BOUNDARY_CAP_PASS: {:?}",
        rep_mem.diagnostics
    );
}

#[test]
fn wave0_critical1_c42s_and_equal_length_crop_tag_projection_witness() {
    let pi = std::f32::consts::PI;
    // Trace B: 60-aa WT chain with Cys at 1-based 42 and 48; construct mutates C42S (equal length 60 == 60).
    let wt_str = "KTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDCTQDNLCPAEKAVQVKVKA";
    assert_eq!(wt_str.len(), 60);
    assert_eq!(wt_str.as_bytes()[41], b'C');
    assert_eq!(wt_str.as_bytes()[47], b'C');
    let wt_seq: Vec<Residue> = wt_str.bytes().filter_map(Residue::from_ascii).collect();
    let mut c42s_seq = wt_seq.clone();
    c42s_seq[41] = Residue::S;

    let angles_60 = vec![(-57.0 * pi / 180.0, -47.0 * pi / 180.0, pi); wt_seq.len()];
    let atoms_60 = pvault_3d::nerf::synthesize_ideal_backbone(&wt_seq, &angles_60);
    let wt_p3d = build_synthetic_precomputed_3d(&wt_seq, atoms_60, None);

    let proj_c42s = AtomConstructProjection::build(&wt_p3d, &c42s_seq);
    assert!(
        !proj_c42s.is_identity,
        "C42S substitution must never claim exact sequence identity"
    );
    let surf_c42s = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&wt_p3d),
        pvault_core::types::PolypeptideSlice::full_length(&c42s_seq),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    let audit_c42s = surf_c42s.surface_audit.expect("surface audit");
    assert!(
        audit_c42s
            .exposed_free_cysteines
            .iter()
            .all(|c| c.residue_1based.get() != 42),
        "Mutated C42S residue 42 must never appear in exposed_free_cysteines: {:?}",
        audit_c42s.exposed_free_cysteines
    );
    assert!(
        audit_c42s
            .disulfide_pairs
            .iter()
            .all(|p| p.res_i_1based.get() != 42 && p.res_j_1based.get() != 42),
        "Mutated C42S residue 42 must never appear in disulfide_pairs: {:?}",
        audit_c42s.disulfide_pairs
    );

    // Trace A: 80-aa WT (`20-aa N-leader + 60-aa core`) vs 80-aa construct (`60-aa core + 20-aa C-tag`).
    let n20 = "MSVGLSLLLPLSGRTFLLLL";
    let c20 = "GGSGGSGGSGGSGGSHHHHH";
    let wt_80_seq: Vec<Residue> = format!("{n20}{wt_str}")
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let construct_80_seq: Vec<Residue> = format!("{wt_str}{c20}")
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    assert_eq!(wt_80_seq.len(), 80);
    assert_eq!(construct_80_seq.len(), 80);

    let angles_80 = vec![(-57.0 * pi / 180.0, -47.0 * pi / 180.0, pi); 80];
    let atoms_80 = pvault_3d::nerf::synthesize_ideal_backbone(&wt_80_seq, &angles_80);
    let mut p3d_80 = build_synthetic_precomputed_3d(&wt_80_seq, atoms_80, None);
    p3d_80.resolved_3d.states_3di = Some(vec![pvault_core::types::State3Di::S0; 80]);

    let proj_crop_tag = AtomConstructProjection::build(&p3d_80, &construct_80_seq);
    assert!(!proj_crop_tag.is_identity);
    assert_eq!(proj_crop_tag.atom_to_construct[0], None);
    assert_eq!(proj_crop_tag.atom_to_construct[19], None);
    assert_eq!(proj_crop_tag.atom_to_construct[20], Some(0));
    assert_eq!(proj_crop_tag.atom_to_construct[79], Some(59));

    let rebased_motifs = scan_sequence_motifs_with_projected_3di(
        pvault_core::types::PolypeptideSlice::cropped(&construct_80_seq),
        Some(&p3d_80),
        Some(&proj_crop_tag),
    );
    for m in rebased_motifs.iter().filter(|m| m.is_3di) {
        for sp in &m.spans {
            assert!(
                sp.end_1based() <= 60,
                "3Di motif span {sp:?} on 80-aa cropped+tagged construct must rebase into 1..=60 core"
            );
        }
    }
}

#[test]
fn wave0_critical5_pdom_tagged_two_domain_linker_and_cropped_fail_closed() {
    let dom1 = "KTAYIAKQRQISFVKSHFSRQLEER"; // 25 aa
    let linker = "SNATAPASN"; // 9 aa natural inter-domain connector (canonical 26..=34)
    let dom2 = "LGLIEVQAPILSRVGDGTQDNLSGA"; // 25 aa (canonical 35..=59)
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID DomA\n#=GF AC PF91001.1\nP77777_HUMAN/1-25 {dom1}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID DomB\n#=GF AC PF91002.1\nP77777_HUMAN/35-59 {dom2}\n//\n"
    );
    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_path = tmp.path().join("pdom_linker_wave0.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("stockholm ingest");
    writer.finish(&vault_path).expect("finish vault");

    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    );
    let svc = VaultService::new(Arc::clone(&reader));

    // Prepend 28-aa His6-TEV leader -> canonical linker 26..=34 shifts by +28 to 54..=62!
    let leader_28 = "MHHHHHHSSGVDLGTENLYFQSNATAPA";
    assert_eq!(leader_28.len(), 28);
    let tagged_fasta = format!(">P77777_HUMAN tagged_construct\n{leader_28}{dom1}{linker}{dom2}");
    let rep_tagged = svc
        .audit_construct(&ConstructAuditQuery::new(&tagged_fasta))
        .expect("tagged 2-domain audit");
    assert_eq!(rep_tagged.chains[0].inter_domain_linkers.len(), 1);
    let lnk = &rep_tagged.chains[0].inter_domain_linkers[0];
    assert_eq!(lnk.span, cspan(54, 62));
    assert_eq!(lnk.sequence.len(), 9);
    assert_eq!(rep_tagged.chains[0].domains.len(), 2);
    assert_eq!(rep_tagged.chains[0].domains[0].span, cspan(29, 53));
    assert_eq!(rep_tagged.chains[0].domains[0].label, "PF91001");
    assert_eq!(
        rep_tagged.chains[0].domains[0].source,
        ConstructDomainSource::PfamPdom
    );
    assert_eq!(rep_tagged.chains[0].domains[1].span, cspan(63, 87));
    assert_eq!(rep_tagged.chains[0].domains[1].label, "PF91002");
    assert_eq!(
        rep_tagged.chains[0].domains[1].source,
        ConstructDomainSource::PfamPdom
    );

    // Cropping construct to only Domain 1 (`leader_28 + dom1`) fails closed -> 0 linkers, 1 Pfam domain!
    let single_dom_fasta = format!(">P77777_HUMAN dom1_only\n{leader_28}{dom1}");
    let rep_single = svc
        .audit_construct(&ConstructAuditQuery::new(&single_dom_fasta))
        .expect("single-domain cropped audit");
    assert!(
        rep_single.chains[0].inter_domain_linkers.is_empty(),
        "Single-domain cropped construct must fail closed with empty inter_domain_linkers: {:?}",
        rep_single.chains[0].inter_domain_linkers
    );
    assert_eq!(rep_single.chains[0].domains.len(), 1);
    assert_eq!(rep_single.chains[0].domains[0].span, cspan(29, 53));
    assert_eq!(rep_single.chains[0].domains[0].label, "PF91001");
    assert_eq!(
        rep_single.chains[0].domains[0].source,
        ConstructDomainSource::PfamPdom
    );
}

#[test]
fn wave0_high2_high3_cofactor_contact_projection_and_dms_frame_parity() {
    let (_tmp, svc, seqs) = build_polymorphic_audit_test_service();

    // 1. HIGH-2: 3D chain with 5-aa N-terminal overhang before 10-aa centroid shifts atom contact 7 -> centroid col 2,
    // and drops overhang contact 2.
    let centroid: Vec<Residue> = "KTAYIAKQRQ"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let atom_chain: Vec<Residue> = "HHHHHKTAYIAKQRQ"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let mapped_contacts = pvault_query::reader::project_model_atom_contacts_to_centroid_cols(
        &atom_chain,
        &centroid,
        &[2, 7],
    );
    assert_eq!(
        mapped_contacts,
        vec![pvault_core::types::coords::CentroidCol0::new(2).expect("col 2")]
    );

    // 2. HIGH-3: Cluster-only `audit_construct` (`fasta_or_seq == ""`) uses `coordinate_frame == Centroid`.
    let mut q_cluster_only = ConstructAuditQuery::new("");
    q_cluster_only.cluster_selector = Some(ClusterSelector::ById(ClusterId::new(0).expect("cid")));
    q_cluster_only.dms_span = Some(cspan(1, 8));
    let rep_cluster = svc
        .audit_construct(&q_cluster_only)
        .expect("cluster-only DMS audit");
    let dms_cluster = rep_cluster.dms_window.expect("cluster-only dms_window");
    assert_eq!(
        dms_cluster.coordinate_frame(),
        pvault_query::reader::DmsCoordinateFrame::Centroid
    );
    assert_eq!(
        dms_cluster.target,
        pvault_core::epistasis::DmsWindowTarget::Centroid {
            span: CentroidColSpan1::from_raw_1based(1, 8).expect("1..=8")
        }
    );
    assert_eq!(
        dms_cluster.centroid_span,
        CentroidColSpan1::from_raw_1based(1, 8)
    );
    assert!(
        dms_cluster
            .top_single_mutants
            .iter()
            .all(|m| m.construct_pos.is_none())
    );

    // 3. HIGH-3: Construct-native `audit_construct` with 17-aa His6-TEV N-tag + 24-aa cluster member:
    // Window [1, 24] skips 1..=17 tag overhang and projects 18..=24 onto centroid columns 1..=7!
    let tagged_member = format!("MHHHHHHSSGENLYFQG{}", seqs[0]);
    let mut q_tagged = ConstructAuditQuery::new(&tagged_member);
    q_tagged.cluster_selector = Some(ClusterSelector::ById(ClusterId::new(0).expect("cid")));
    q_tagged.dms_span = Some(cspan(1, 24));
    let rep_tagged = svc
        .audit_construct(&q_tagged)
        .expect("construct-native DMS audit");
    let dms_tagged = rep_tagged.dms_window.expect("construct-native dms_window");
    assert_eq!(
        dms_tagged.coordinate_frame(),
        pvault_query::reader::DmsCoordinateFrame::Construct
    );
    assert_eq!(
        dms_tagged.target,
        pvault_core::epistasis::DmsWindowTarget::Construct { span: cspan(1, 24) }
    );
    assert_eq!(
        dms_tagged.centroid_span,
        CentroidColSpan1::from_raw_1based(1, 7)
    );
    assert_eq!(dms_tagged.window_cols, 7);
    for m in &dms_tagged.top_single_mutants {
        let cpos_val = m
            .construct_pos
            .expect("construct-native mutant must carry construct_pos")
            .get();
        assert!(
            (18..=24).contains(&cpos_val),
            "got construct_pos={cpos_val}"
        );
        assert_eq!(cpos_val - 17, m.centroid_col.get());
    }

    // 4. Tag-only DMS window (`1..=17`) has `window_cols == 0` and `centroid_span == None`!
    let mut q_tag_only = ConstructAuditQuery::new(&tagged_member);
    q_tag_only.cluster_selector = Some(ClusterSelector::ById(ClusterId::new(0).expect("cid")));
    q_tag_only.dms_span = Some(cspan(1, 17));
    let rep_tag_only = svc
        .audit_construct(&q_tag_only)
        .expect("tag-only DMS audit");
    let dms_tag_only = rep_tag_only.dms_window.expect("tag-only dms_window");
    assert_eq!(
        dms_tag_only.coordinate_frame(),
        pvault_query::reader::DmsCoordinateFrame::Construct
    );
    assert_eq!(dms_tag_only.window_cols, 0);
    assert_eq!(dms_tag_only.centroid_span, None);
    assert!(dms_tag_only.top_single_mutants.is_empty());
}

#[test]
fn wave1_high4_cropped_pross_variant_rebase_and_wt_guard() {
    // Cropped `pross_aggressive` variant drops tail mutations/Cys, rebases core mutations to 1..=L_variant,
    // recomputes `predicted_delta_sap_8a`, and rejects `pos == 0` or mismatched `wt_aa`.
    let raw_50 = "GGGGCGGGGGKTAYIAKQRQLSFVCSHFSRQLEERLGLIEGGGGGGGGGG";
    assert_eq!(raw_50.len(), 50);
    let raw_residues: Vec<Residue> = raw_50.bytes().filter_map(Residue::from_ascii).collect();
    assert_eq!(raw_residues[4], Residue::C); // 1-based 5 (in excised N-tail)
    assert_eq!(raw_residues[20], Residue::L); // 1-based 21 (core)
    assert_eq!(raw_residues[24], Residue::C); // 1-based 25 (core)
    let mut crop = compute_soluble_core_crop(pvault_core::types::PolypeptideSlice::full_length(
        &raw_residues,
    ));
    crop.crop_applied = true;
    crop.recommended_span = Some(cspan(11, 40));
    let surf = ChainSurfaceAuditDto {
        max_sap_8a: 1.8,
        surface_aggregation_patches: Vec::new(),
        surface_aggregation_patch_total_count: 0,
        folded_surface_residues_count: 30,
        disulfide_pairs: Vec::new(),
        exposed_free_cysteines: vec![
            pvault_3d::ExposedFreeCysDto {
                residue_1based: cpos(5),
                hse_up: 2,
                coord_8a: 3,
            },
            pvault_3d::ExposedFreeCysDto {
                residue_1based: cpos(25),
                hse_up: 2,
                coord_8a: 3,
            },
        ],
        exposed_free_cysteines_total_count: 2,
        buried_free_cysteines_count: 0,
        metal_coordinated_cysteines_count: 0,
        metal_coordinated_residues: Vec::new(),
        electrostatic_patches: Vec::new(),
        electrostatic_patch_total_count: 0,
        dipole_moment_debye: 0.0,
        dipole_per_100aa: 0.0,
        high_viscosity_dipole_risk: false,
        isoelectric_point_3d: Some(7.1),
        protected_interface_residues_count: 0,
    };
    let mk_mut = |pos: u16, wt: char, tgt: char, dsap: f32| pvault_3d::ProssRescueMutationDto {
        position_1based: cpos(pos),
        wt_aa: wt,
        target_aa: tgt,
        wt_sap_8a: 1.5,
        predicted_delta_sap_8a: dsap,
        pssm_log2_odds: 1.8,
        homolog_freq_pct: 55,
        shannon_entropy_bits: 1.6,
    };
    let rescue = pvault_query::service::ConstructRescueReportDto {
        n_degron_audit: pvault_core::biophysics::evaluate_n_degron_audit(&raw_residues),
        pross_rescue_mutations: vec![
            mk_mut(1, 'G', 'S', -0.5),
            mk_mut(5, 'G', 'D', -0.4),
            mk_mut(21, 'L', 'E', -0.75),
            mk_mut(22, 'W', 'K', -0.6),
        ],
        serp_patches: Vec::new(),
        rescue_note: None,
    };
    let panel = super::variants::synthesize_variant_panel_from_components(
        "test_crop_rebase",
        &raw_residues,
        &crop,
        Some(&surf),
        Some(&rescue),
    );
    let aggr = panel
        .iter()
        .find(|v| v.variant_id == "pross_aggressive")
        .expect("pross_aggressive must be synthesized");
    assert_eq!(aggr.sequence.len(), 30);
    assert_eq!(aggr.crop_span, cspan(11, 40));
    assert_eq!(aggr.mutations_applied, vec!["L11E".to_owned()]);
    assert_eq!(aggr.sequence.as_bytes()[10], b'E');
    assert!((aggr.predicted_delta_sap_8a - (-0.75)).abs() < 1e-5);
    assert_eq!(aggr.remaining_exposed_free_cys, 1);
}

#[test]
fn wave1_high10_and_low3_pairs_1based_and_secreted_sp_cys() {
    assert!(
        VaultService::<LocalMmapStorage>::parse_residue_contact_pairs("0:5").is_err(),
        "0-based residue contact pair must be rejected"
    );
    let ok_pairs =
        VaultService::<LocalMmapStorage>::parse_residue_contact_pairs("1:5").expect("1:5 valid");
    assert_eq!(ok_pairs.len(), 1);
    assert_eq!(ok_pairs[0].r1.get(), 1);
    assert_eq!(ok_pairs[0].r2.get(), 5);

    // 3. LOW-3: Secreted construct with 16-aa signal peptide containing 1 Cys (`MKTIIALSYIFCLVFA`) + mature 2-Cys core
    // + leader N-X-S/T sequon (`MKNTSIALSYIFCLVFA` if N-T-S in leader): verify mature even-Cys (2) suppresses ODD_CYSTEINE_COUNT_SECRETED!
    let (_tmp, svc, _seqs) = build_polymorphic_audit_test_service();
    let sp_1cys_mature_2cys =
        ">secreted_sp_cys\nMKTIIALSYIFCLVFADDEKTAYIAKQRQICFVKSHFSRQLEERLGLICVQAPILSRVG";
    let mut q_sec = ConstructAuditQuery::new(sp_1cys_mature_2cys);
    q_sec.intent = ConstructCompartmentIntent::Secreted;
    let rep_sec = svc
        .audit_construct(&q_sec)
        .expect("secreted SP + 2 mature Cys audit");
    assert!(rep_sec.chains[0].has_signal_peptide);
    assert_eq!(rep_sec.chains[0].cys_count, 3);
    assert!(
        !rep_sec
            .diagnostics
            .iter()
            .any(|d| d.code == "ODD_CYSTEINE_COUNT_SECRETED"),
        "Cleaved signal-peptide Cys must not trigger ODD_CYSTEINE_COUNT_SECRETED when mature domain has 2 Cys: {:?}",
        rep_sec.diagnostics
    );
}

#[test]
fn wave4a_multidomain_chimera_audits_secondary_domain_violations_in_construct_frame() {
    use std::fmt::Write as _;

    // DomA = 90 aa (Cluster 0), DomB = 60 aa (Cluster 1) with ultraconserved catalytic His-Trp-Asp core at cols 40..60
    let dom_a_base =
        b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGE";
    let dom_b_base = b"QVRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAHWDKATEAAVSEEFGLAPFL";
    assert_eq!(dom_a_base.len(), 90);
    assert_eq!(dom_b_base.len(), 60);
    let alt_aas = *b"VLISTNQKREDF";

    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID ChimeraDomA\n#=GF AC PF30001.1\n");
    for row in 0..24usize {
        let mut s = dom_a_base.to_vec();
        for col in 0..36usize {
            if row > 0 && (row + col) % 3 == 1 {
                s[col] = alt_aas[(row + col) % alt_aas.len()];
            }
        }
        let _ = writeln!(
            sto,
            "DOMA_{row:02}/1-90 {}",
            std::str::from_utf8(&s).unwrap()
        );
    }
    sto.push_str("//\n# STOCKHOLM 1.0\n#=GF ID ChimeraDomB\n#=GF AC PF30002.1\n");
    for row in 0..24usize {
        let mut s = dom_b_base.to_vec();
        for col in 0..24usize {
            if row > 0 && (row + col) % 3 == 1 {
                s[col] = alt_aas[(row + col) % alt_aas.len()];
            }
        }
        let _ = writeln!(
            sto,
            "DOMB_{row:02}/1-60 {}",
            std::str::from_utf8(&s).unwrap()
        );
    }
    sto.push_str("//\n");

    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_path = tmp.path().join("chimera_audit.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).expect("ingest");
    writer.finish(&vault_path).expect("finish");
    let svc = VaultService::new(Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    ));

    // Construct: WT DomA (1..=90) + 10-aa linker (91..=100) + mutated DomB (101..=160, mutating ultraconserved H41->G, W42->G at construct pos 141, 142)
    let mut dom_b_mut = dom_b_base.to_vec();
    assert_eq!(dom_b_mut[40], b'H');
    assert_eq!(dom_b_mut[41], b'W');
    dom_b_mut[40] = b'G';
    dom_b_mut[41] = b'G';
    let chimera = format!(
        ">chimera_ab\n{}GGGGSGGGGS{}",
        std::str::from_utf8(dom_a_base).unwrap(),
        std::str::from_utf8(&dom_b_mut).unwrap()
    );
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&chimera))
        .expect("chimera audit");
    let ch = &rep.chains[0];
    // Primary cluster metadata stays anchored to higher-scoring DomA (Cluster 0)
    assert_eq!(ch.cluster_id, Some(0));
    assert_eq!(ch.family_name.as_deref(), Some("PF30001"));
    // Secondary DomB ultraconserved violations must be surfaced in pure 1-based construct coordinates (141 / 142)!
    assert!(
        ch.violations
            .iter()
            .any(|v| v.query_pos_1based.map(Pos1::get) == Some(141)
                || v.query_pos_1based.map(Pos1::get) == Some(142)),
        "Expected DomB ultraconserved violation at construct pos 141/142, got: {:?}",
        ch.violations
    );
    let evo_diag = rep
        .diagnostics
        .iter()
        .find(|d| {
            d.code == "ULTRACONSERVED_VIOLATION"
                || d.code == "CONSERVED_COLUMN_VIOLATION"
                || d.code == "CONSERVED_CLADE_DIVERGENCE_INFO"
        })
        .expect("DomB conserved column violation diagnostic must be emitted");
    let span = evo_diag.span.expect("construct span");
    assert!(
        span.start_1based() >= 101 && span.start_1based() <= 160,
        "Diagnostic span {span:?} must be in Domain 2 construct coordinates (101..=160), never Domain 4 centroid col (41/42)"
    );
}

#[test]
fn wave4a_tandem_repeat_interval_isolation_detects_second_repeat_without_double_counting() {
    use std::fmt::Write as _;

    let rep_base = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYHWDKATEAAVSEEFGL";
    assert_eq!(rep_base.len(), 56);
    let alt_aas = *b"VLISTNQKREDF";
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID TandemRep\n#=GF AC PF30003.1\n");
    for row in 0..24usize {
        let mut s = rep_base.to_vec();
        for col in 0..22usize {
            if row > 0 && (row + col) % 3 == 1 {
                s[col] = alt_aas[(row + col) % alt_aas.len()];
            }
        }
        let _ = writeln!(
            sto,
            "TREP_{row:02}/1-56 {}",
            std::str::from_utf8(&s).unwrap()
        );
    }
    sto.push_str("//\n");

    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_path = tmp.path().join("tandem_audit.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).expect("ingest");
    writer.finish(&vault_path).expect("finish");
    let svc = VaultService::new(Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    ));

    // Repeat 1 (1..=56) is 100% WT; linker (57..=68) = 12 aa; Repeat 2 (69..=124) has a single mutation W42->G at construct pos 68 + 42 = 110!
    let mut rep2_mut = rep_base.to_vec();
    assert_eq!(rep2_mut[41], b'W');
    rep2_mut[41] = b'G';
    let construct = format!(
        ">repeat1_wt_repeat2_mut\n{}GGGGSGGGGSGG{}",
        std::str::from_utf8(rep_base).unwrap(),
        std::str::from_utf8(&rep2_mut).unwrap()
    );
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&construct))
        .expect("tandem repeat audit");
    let ch = &rep.chains[0];
    assert!(
        ch.violations
            .iter()
            .any(|v| v.query_pos_1based.map(Pos1::get) == Some(110)),
        "Interval-anchored repeat evaluation must detect Repeat 2 mutation at construct pos 110: {:?}",
        ch.violations
    );
    let fit = ch.construct_fitness.expect("construct_fitness");
    assert_eq!(
        fit.mutated_positions, 1,
        "Repeat 1 (WT, 0 muts) + Repeat 2 (1 mut) must report mutated_positions == 1 without double-counting"
    );
}

#[test]
fn wave4a_mature_secreted_nglyc_and_cys_exclude_sp_and_cleaved_tags() {
    let (_tmp, svc, _seqs) = build_polymorphic_audit_test_service();
    // 19-aa signal peptide with internal `NTSA` sequon AND 1 Cys (`MKNTSIALSYIFCLVFAAA`)
    // + mature secreted domain starting at pos 20 containing 2 Cys and 1 active sequon `NVTA` at 55..=58
    // + C-terminal HRV-3C cleavage site (`LEVLFQGP`) followed by cleaved tail containing `1 Cys` + `NSTA`!
    let sp_19 = "MKNTSIALSYIFCLVFAAA"; // 1..=19 (cleaves after 19; has NTSA at 3..=6 and Cys at 13)
    let mature_pre = "DDEKTAYIAKQRQICFVKSHFSRQLEERLGLICVQ"; // 20..=54 (35 aa, 2 Cys)
    let mature_nglyc = "NVTA"; // 55..=58 (active lumenal N-glyc sequon!)
    let mature_post = "APILSRVGDGTQDQLSGAEKAVQVKVKALP"; // 59..=88 (30 aa, zero N-X-S/T sequons)
    let hrv3c_tail = "LEVLFQGPCNSTAHHHHHH"; // 89..=107 (cleaves between Q94|G95; cleaved tail G95..=H107 has 1 Cys + NSTA + 6xHis!)
    let full_seq =
        format!(">sec_mature_scope\n{sp_19}{mature_pre}{mature_nglyc}{mature_post}{hrv3c_tail}");

    let mut q = ConstructAuditQuery::new(&full_seq);
    q.intent = ConstructCompartmentIntent::Secreted;
    let rep = svc
        .audit_construct(&q)
        .expect("mature secreted scope audit");
    let ch = &rep.chains[0];
    assert_eq!(ch.signal_peptide_cleavage_pos, Some(cpos(19)));
    // Raw construct has 4 Cys (1 in SP + 2 in mature + 1 in cleaved C-tail), but mature lumenal slice has 2 Cys (even)!
    assert_eq!(ch.cys_count, 4);
    assert!(
        !rep.diagnostics
            .iter()
            .any(|d| d.code == "ODD_CYSTEINE_COUNT_SECRETED"),
        "SP Cys and cleaved C-terminal tag Cys must be excluded from mature secreted Cys parity: {:?}",
        rep.diagnostics
    );
    let nglyc_diag = rep
        .diagnostics
        .iter()
        .find(|d| d.code == "SECRETED_N_GLYCOSYLATION")
        .expect("Mature sequon at 55..=58 must be reported");
    assert_eq!(
        nglyc_diag.span,
        Some(cspan(55, 58)),
        "Only mature sequon [55, 58] must survive (excluding SP 3..=6 and cleaved C-tail): {nglyc_diag:?}"
    );
    assert!(
        nglyc_diag
            .message
            .contains("1 N-linked glycosylation sequon"),
        "Expected exactly 1 active mature sequon, got: {}",
        nglyc_diag.message
    );
}

#[test]
fn wave4a_multidomain_fitness_permutation_invariance_and_disjoint_windows() {
    use super::chain_eval::{MultiDomainFitnessAccumulator, compute_domain_cover_windows};
    use pvault_core::epistasis::{ConstructFitnessSummary, MutationalEffectClass};
    use pvault_core::types::{ClusterId, SeqId, SequenceDelta};

    // 1) Permutation invariance across [Destabilizing, Beneficial] and [WT, Beneficial]
    let destab = ConstructFitnessSummary {
        mutated_positions: 1,
        delta_e_indep: -1.3,
        delta_e_epistatic: 0.0,
        delta_e_total: -1.3,
        effect_class: MutationalEffectClass::Destabilizing,
    };
    let benef = ConstructFitnessSummary {
        mutated_positions: 1,
        delta_e_indep: 0.6,
        delta_e_epistatic: 0.0,
        delta_e_total: 0.6,
        effect_class: MutationalEffectClass::Beneficial,
    };
    let wt = ConstructFitnessSummary::default();

    let mut ab = MultiDomainFitnessAccumulator::default();
    ab.push(destab);
    ab.push(benef);
    let mut ba = MultiDomainFitnessAccumulator::default();
    ba.push(benef);
    ba.push(destab);
    assert_eq!(
        ab.summary.effect_class,
        MutationalEffectClass::Destabilizing
    );
    assert_eq!(ab.summary.effect_class, ba.summary.effect_class);

    let mut wt_b = MultiDomainFitnessAccumulator::default();
    wt_b.push(wt);
    wt_b.push(benef);
    let mut b_wt = MultiDomainFitnessAccumulator::default();
    b_wt.push(benef);
    b_wt.push(wt);
    assert_eq!(wt_b.summary.effect_class, MutationalEffectClass::Beneficial);
    assert_eq!(wt_b.summary.effect_class, b_wt.summary.effect_class);

    // 2) Disjoint half-open windows + <=4 aa flank slack on odd gaps and 1..=10 aa overlaps
    let mk_hit = |qs: u16, qe: u16, cs: u16, ce: u16, clen: u16| {
        pvault_query::reader::TransitiveClusterHit {
            cluster_id: ClusterId::new(0).expect("valid"),
            centroid_seq_id: SeqId::new(1).expect("valid"),
            alignment_score: 200,
            bit_score: 100.0,
            e_value: 1e-20,
            pct_id_to_query: 50,
            pct_id_aligned: 95,
            core_pct_id: 95,
            cov_query: 45,
            cov_target: 90,
            query_span: cspan(qs, qe),
            centroid_span: CentroidColSpan1::from_raw_1based(cs, ce).expect("cs..=ce"),
            centroid_len: clen,
            member_count: 10,
            aln_len: u32::from(qe.saturating_sub(qs).saturating_add(1)),
            matches_1d: qe.saturating_sub(qs).saturating_add(1),
            mismatches_1d: 0,
            gap_opens: 0,
            cigar: String::new(),
            query_to_centroid: SequenceDelta {
                start_pos: 0,
                ops: Vec::new(),
            },
        }
    };
    // Odd gap (e0 = 90, next_s0 = 99) + large centroid overhang (cs = 25, clen - ce = 30)
    let h_odd_a = mk_hit(21, 90, 25, 94, 124);
    let h_odd_b = mk_hit(100, 160, 15, 75, 105);
    let wins_odd = compute_domain_cover_windows(&[&h_odd_a, &h_odd_b], 180);
    assert!(
        wins_odd[0].1 <= wins_odd[1].0,
        "Odd-gap windows must be strictly disjoint: {wins_odd:?}"
    );
    assert_eq!(wins_odd[0].0, 16, "Left flank slack must be capped at 4 aa");
    assert_eq!(
        wins_odd[1].1, 164,
        "Right flank slack must be capped at 4 aa"
    );

    // 7-aa boundary overlap (1..=52 and 46..=100)
    let h_ov_a = mk_hit(1, 52, 1, 52, 52);
    let h_ov_b = mk_hit(46, 100, 1, 55, 55);
    let wins_ov = compute_domain_cover_windows(&[&h_ov_a, &h_ov_b], 100);
    assert!(
        wins_ov[0].1 <= wins_ov[1].0,
        "Overlapping domain cover hits must partition cleanly at a single shared cut: {wins_ov:?}"
    );
}

fn build_wave6_p3d_vault_chain(
    accession: &str,
    seq_str: &str,
    core_range_1based: std::ops::RangeInclusive<usize>,
    span_0based: (u16, u16),
) -> (Vec<Residue>, pvault_storage::p3d::P3dChainInput) {
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{StructureSource, TaxId};

    let full_res: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
    let s0 = usize::from(span_0based.0);
    let e0 = s0 + usize::from(span_0based.1);
    let modeled_res = full_res[s0..e0].to_vec();
    let pi = std::f32::consts::PI;
    let angles = vec![(-60.0 * pi / 180.0, -45.0 * pi / 180.0, pi); modeled_res.len()];
    let atoms0 = synthesize_ideal_backbone(&modeled_res, &angles);
    let mut frame0 =
        AnchoredTorsionFrame::from_cartesian(&modeled_res, &atoms0, None).expect("frame0");
    frame0.quality_q = (0..modeled_res.len())
        .map(|atom_idx| {
            let construct_pos_1b = s0 + atom_idx + 1;
            if core_range_1based.contains(&construct_pos_1b) {
                88u8
            } else {
                32u8
            }
        })
        .collect();
    let states_3di = extract_3di_sequence(&atoms0);
    let input = pvault_storage::p3d::P3dChainInput {
        accession: accession.to_owned(),
        secondary_accession: Some(accession.to_owned()),
        description: accession.to_owned(),
        tax_id: TaxId::new(3702),
        residues: modeled_res,
        span: CanonicalSpan0::from_raw(span_0based.0, span_0based.1).expect("span"),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 88,
        col1_worst_quality_q: 32,
        states_3di,
        state0_frame: frame0,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    };
    (full_res, input)
}

fn build_wave6_three_chain_crop_service(
    dir: &std::path::Path,
) -> (VaultService<LocalMmapStorage>, String) {
    use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader, StructureVaultWriter};

    let flz1 = concat!(
        "MELSSRKPYFIEEEEEENLASSLSEMEAGFSGNNNNSNNHGNPQNGVVSSSRFSYGRLNS",
        "LRNSQSYYYNQYSVSSPRSVVSGRFHDFRFDIQQPHFLDSCFLCKKPLGDNRDIYMYRGD",
        "TPFCSEECRQEQIERDEAKEKKQNLSHSVKSAMRRKEQSSPTRSRDYAFHNGTVAAA"
    );
    let kinb2 = concat!(
        "MGNVNAREEANSNNASAVEDEDAEICSREAMSAASDGNHVAPPELMGQSPPHSPRATQSP",
        "LMFAPQVPVLPLQRPDEIHIPNPSWMQSPSSLYEEASNEQGIPTMITWCHGGKEIAVEGS",
        "WDNWKTRSRLQRSGKDFTIMKVLPSGVYEYRFIVDGQWRHAPELPLARDDAGNTFNILDL",
        "QDYVPEDIQSISGFEPPQSPENSYSNLLLGAEDYSKEPPVVPPHLQMTLLNLPAANPDIP",
        "SPLPRPQHVILNHLYMQKGKSGPSVVALGSTHRFLAKYVTVVLYKSLQR"
    );
    let flz13 = concat!(
        "MILSKRPHLMIRKLSEMLVPRSRSAAIKPEEYTASPRSPLDLNFPSPVHSKRFGSGGVGL",
        "GIVAALEETSNGINRHDPVRYSGRFRCPEIDLSDEEYTYVTSPNGPTKVYYNDDGFELSE",
        "NDYRRVHKPMVTVDEPPVIERQSVRGPTEFLSSCCLCKKKLQGKDIYMYKGEMGFCSAEC",
        "RSVQIMNDERQEQCKTQVSRNADVLSSPYAAGQRLSAGVFVF"
    );
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID FLZ1_Fam\nQ9FGQ9 {flz1}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID KINB2_Fam\nQ9SCY5 {kinb2}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FLZ13_Fam\nQ8GRN0 {flz13}\n//\n"
    );
    let vault_path = dir.join("wave6_crop.pvault");
    let p3d_path = dir.join("structures.p3d");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).expect("sto");
    writer.finish(&vault_path).expect("finish vault");

    let mut p3d_writer = StructureVaultWriter::new();
    p3d_writer
        .add_chain(build_wave6_p3d_vault_chain("Q9FGQ9", flz1, 74..=128, (0, 177)).1)
        .expect("add flz1");
    p3d_writer
        .add_chain(build_wave6_p3d_vault_chain("Q9SCY5", kinb2, 73..=289, (0, 289)).1)
        .expect("add kinb2");
    p3d_writer
        .add_chain(build_wave6_p3d_vault_chain("Q8GRN0", flz13, 1..=181, (0, 222)).1)
        .expect("add flz13");
    p3d_writer.finish(&p3d_path).expect("finish p3d");

    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    );
    let p3d_reader = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("p3d reader"),
    );
    (
        VaultService::new(reader).with_structure_vault(p3d_reader),
        format!(">Q9FGQ9\n{flz1}\n>Q9SCY5\n{kinb2}\n>Q8GRN0\n{flz13}\n"),
    )
}

#[test]
fn wave6_4layer_cropper_microsnap_and_two_slice_rollup() {
    for (state, token) in [
        (ConstructDiagnosticState::Both, "both"),
        (ConstructDiagnosticState::RawOnly, "raw_only"),
        (ConstructDiagnosticState::CroppedOnly, "cropped_only"),
    ] {
        assert_eq!(state.as_str(), token);
        assert_eq!(ConstructDiagnosticState::from_str_token(token), Some(state));
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let (svc, fasta_3) = build_wave6_three_chain_crop_service(tmp.path());
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_3))
        .expect("3-chain wave6 audit");
    assert_eq!(rep.chains.len(), 3);

    let ch_flz1 = &rep.chains[0];
    assert!(ch_flz1.soluble_core_crop.crop_applied);
    assert_eq!(
        ch_flz1.soluble_core_crop.recommended_span,
        Some(cspan(66, 135))
    );
    let flz1_crop_buf = ch_flz1.cropped_buffer_audit.expect("cropped_buffer_audit");
    assert!((flz1_crop_buf.active_pi - ch_flz1.buffer_audit.active_pi).abs() > 0.2);
    assert!(rep.diagnostics.iter().any(|d| {
        d.chain_id == Some(1)
            && d.code == "DEAMIDATION_HOTSPOT_INFO"
            && d.construct_state == Some(ConstructDiagnosticState::RawOnly)
    }));
    assert!(rep.diagnostics.iter().any(|d| {
        d.chain_id == Some(1)
            && d.code == "MISSING_INITIATOR_MET"
            && d.span == Some(cspan(66, 66))
            && d.construct_state == Some(ConstructDiagnosticState::CroppedOnly)
    }));

    let ch_kinb2 = &rep.chains[1];
    assert_eq!(
        ch_kinb2.soluble_core_crop.recommended_span,
        Some(cspan(69, 289))
    );
    assert!(
        ch_kinb2
            .soluble_core_crop
            .removed_functional_motifs
            .iter()
            .any(|m| m.motif_id == "myristoylation_n_gly" && m.span == cspan(1, 7))
    );
    assert!(
        rep.diagnostics
            .iter()
            .any(|d| { d.chain_id == Some(2) && d.code == "CROP_EXCISES_FUNCTIONAL_MOTIF" })
    );

    let ch_flz13 = &rep.chains[2];
    assert_eq!(
        ch_flz13.soluble_core_crop.recommended_span,
        Some(cspan(1, 187))
    );
    assert!(
        !rep.diagnostics
            .iter()
            .any(|d| d.chain_id == Some(3) && d.code == "TERMINAL_BOUNDARY_CAP")
    );
    assert!(rep.diagnostics.iter().any(|d| {
        d.chain_id == Some(3)
            && d.code == "TERMINAL_BOUNDARY_CAP_SKIPPED"
            && d.construct_state == Some(ConstructDiagnosticState::RawOnly)
    }));
    assert!(
        rep.diagnostics
            .iter()
            .filter(|d| d.code.starts_with("ISOELECTRIC_"))
            .all(|d| d.severity == ConstructDiagnosticSeverity::Info)
    );
}

#[test]
fn wave6_partial_template_abstention_and_complex_ph_pass() {
    use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader, StructureVaultWriter};

    let partial_seq = format!(
        "GGGGSGGGGSGGGGSGGGGS{}",
        "KTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVH"
    );
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID Partial_Fam\nPARTIAL1 {partial_seq}\n//\n");
    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_path = tmp.path().join("wave6_partial.pvault");
    let p3d_path = tmp.path().join("structures.p3d");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).expect("sto");
    writer.finish(&vault_path).expect("finish vault");

    let mut p3d_writer = StructureVaultWriter::new();
    p3d_writer
        .add_chain(build_wave6_p3d_vault_chain("PARTIAL1", &partial_seq, 21..=90, (20, 70)).1)
        .expect("add partial");
    p3d_writer.finish(&p3d_path).expect("finish p3d");

    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    );
    let p3d_reader = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("p3d reader"),
    );
    let svc = VaultService::new(reader).with_structure_vault(p3d_reader);

    let rep_partial = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">PARTIAL1\n{partial_seq}"
        )))
        .expect("partial template audit");
    assert!(!rep_partial.chains[0].soluble_core_crop.crop_applied);
    assert!(rep_partial.chains[0].cropped_buffer_audit.is_none());
    assert!(rep_partial.diagnostics.iter().any(|d| {
        d.code == "SOLUBLE_CORE_CROP_SKIPPED" && d.severity == ConstructDiagnosticSeverity::Skipped
    }));

    let safe_dimer = ">A\nMEEEDDDKKKAEAAEAAEAAEAEE\n>B\nMEEEDDDKKKAEAAEAAEAAEAEE\n";
    let rep_safe = svc
        .audit_construct(&ConstructAuditQuery::new(safe_dimer))
        .expect("safe dimer audit");
    assert!(rep_safe.diagnostics.iter().any(|d| {
        d.code == "COMPLEX_BUFFER_PH_PASS"
            && d.severity == ConstructDiagnosticSeverity::Pass
            && d.construct_state.is_none()
    }));
}

fn find_antiparallel_helix_hairpin_turn() -> [(f32, f32, f32); 3] {
    use pvault_3d::nerf::{dist_sq, synthesize_ideal_backbone};

    let pi = std::f32::consts::PI;
    let probe_res: Vec<Residue> = "M"
        .chars()
        .chain(std::iter::repeat_n('A', 52))
        .filter_map(|c| Residue::from_ascii(c as u8))
        .collect();
    let base = (-60.0_f32.to_radians(), -45.0_f32.to_radians(), pi);
    let grid = [-120.0_f32, -90.0, -60.0, 0.0, 60.0, 90.0, 120.0];
    let mut best_turn = [base; 3];
    let mut best_contacts = 0usize;

    for &phi1 in &grid {
        for &psi1 in &grid {
            for &phi2 in &grid {
                for &psi2 in &grid {
                    let mut angles = vec![base; probe_res.len()];
                    angles[25] = (phi1.to_radians(), psi1.to_radians(), pi);
                    angles[26] = (phi2.to_radians(), psi2.to_radians(), pi);
                    angles[27] = (phi1.to_radians(), (-psi2).to_radians(), pi);
                    let cand = synthesize_ideal_backbone(&probe_res, &angles);
                    let mut min_d2 = f32::INFINITY;
                    let mut contacts = 0usize;
                    for i in 2..24 {
                        for j in 29..51 {
                            let d2 = dist_sq(cand[i].ca, cand[j].ca);
                            min_d2 = min_d2.min(d2);
                            if d2 <= 64.0 {
                                contacts += 1;
                            }
                        }
                    }
                    if min_d2 >= 14.0 && contacts > best_contacts {
                        best_contacts = contacts;
                        best_turn = [angles[25], angles[26], angles[27]];
                        if best_contacts >= 28 {
                            return best_turn;
                        }
                    }
                }
            }
        }
    }
    assert!(
        best_contacts >= 12,
        "Expected compact antiparallel alpha-hairpin with >= 12 inter-helix <= 8A contacts, got {best_contacts}"
    );
    best_turn
}

fn build_multiglobule_p3d_chain(
    accession: &str,
    num_globules: usize,
    experimental_wwpdb: bool,
) -> (String, pvault_storage::p3d::P3dChainInput) {
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{StructureSource, TaxId};

    let pi = std::f32::consts::PI;
    let turn = find_antiparallel_helix_hairpin_turn();
    let helix = (-60.0_f32.to_radians(), -45.0_f32.to_radians(), pi);
    let ext = (-135.0_f32.to_radians(), 135.0_f32.to_radians(), pi);

    // Each globule = two tandem 53-aa antiparallel alpha-hairpins connected by a 4-aa loop = 110 aa (> 80 aa min globule)
    let globule_motif = "AEKLAEKLQRAEKLAEKLQRAEKLA";
    let mut seq_str = String::from("M");
    let mut angles: Vec<(f32, f32, f32)> = Vec::new();
    for g in 0..num_globules {
        if g > 0 {
            seq_str.push_str("GSAGSTGS");
            angles.extend(std::iter::repeat_n(ext, 8));
        }
        // Hairpin 1 (25 + 3 + 25 = 53) + short turn (3) + Hairpin 2 (25 + 3 + 25 = 53) = 109 aa (110 on g==0 with M1)
        if g == 0 {
            angles.push(helix);
        }
        for hp in 0..2 {
            if hp > 0 {
                seq_str.push_str("GSA");
                angles.extend_from_slice(&turn);
            }
            seq_str.push_str(globule_motif);
            angles.extend(std::iter::repeat_n(helix, 25));
            seq_str.push_str("GSA");
            angles.extend_from_slice(&turn);
            seq_str.push_str(globule_motif);
            angles.extend(std::iter::repeat_n(helix, 25));
        }
    }
    let residues: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
    assert_eq!(residues.len(), angles.len());
    let atoms0 = synthesize_ideal_backbone(&residues, &angles);
    let mut frame0 =
        AnchoredTorsionFrame::from_cartesian(&residues, &atoms0, None).expect("frame0");
    let q_byte = if experimental_wwpdb { 36u8 } else { 90u8 };
    frame0.quality_q = vec![q_byte; residues.len()];
    let states_3di = extract_3di_sequence(&atoms0);
    let span_len = u16::try_from(residues.len()).expect("u16 len");
    let input = pvault_storage::p3d::P3dChainInput {
        accession: accession.to_owned(),
        secondary_accession: Some(accession.to_owned()),
        description: accession.to_owned(),
        tax_id: TaxId::new(3702),
        residues,
        span: CanonicalSpan0::from_raw(0, span_len).expect("span"),
        resolution: experimental_wwpdb
            .then(|| pvault_core::types::ExperimentalResolution::from_angstroms(1.8))
            .flatten(),
        source: if experimental_wwpdb {
            StructureSource::WwPdb
        } else {
            StructureSource::AfdbSwissProt
        },
        col0_quality_q: q_byte,
        col1_worst_quality_q: q_byte,
        states_3di,
        state0_frame: frame0,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    };
    (seq_str, input)
}

fn build_domak_wave6_service(
    dir: &std::path::Path,
) -> (
    VaultService<LocalMmapStorage>,
    String,
    String,
    String,
    String,
) {
    use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader, StructureVaultWriter};

    let (seq_2_af, p3d_2_af) = build_multiglobule_p3d_chain("DOM2AF", 2, false);
    let (seq_2_exp, p3d_2_exp) = build_multiglobule_p3d_chain("1EXP_A", 2, true);
    let (seq_3_af, p3d_3_af) = build_multiglobule_p3d_chain("DOM3AF", 3, false);
    let single_rod_seq = format!("M{}", "AEKLAEKLQR".repeat(24));

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID Dom2Af\nDOM2AF {seq_2_af}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID Dom2Exp\n1EXP_A {seq_2_exp}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID Dom3Af\nDOM3AF {seq_3_af}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID SingleRod\nROD241 {single_rod_seq}\n//\n"
    );
    let vault_path = dir.join("domak_wave6.pvault");
    let p3d_path = dir.join("structures.p3d");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).expect("sto");
    writer.finish(&vault_path).expect("finish vault");

    let mut p3d_writer = StructureVaultWriter::new();
    p3d_writer.add_chain(p3d_2_af).expect("add 2-globule AF");
    p3d_writer
        .add_chain(p3d_2_exp)
        .expect("add 2-globule WwPdb");
    p3d_writer.add_chain(p3d_3_af).expect("add 3-globule AF");
    let rod_len = u16::try_from(single_rod_seq.len()).expect("rod len");
    p3d_writer
        .add_chain(
            build_wave6_p3d_vault_chain(
                "ROD241",
                &single_rod_seq,
                1..=single_rod_seq.len(),
                (0, rod_len),
            )
            .1,
        )
        .expect("add rod");
    p3d_writer.finish(&p3d_path).expect("finish p3d");

    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    );
    let p3d_reader = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("p3d reader"),
    );
    (
        VaultService::new(reader).with_structure_vault(p3d_reader),
        seq_2_af,
        seq_2_exp,
        seq_3_af,
        single_rod_seq,
    )
}

#[test]
fn wave6_domak_2_and_3_globule_segmentation_and_unannotated_abstention() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let (svc, seq_2_af, seq_2_exp, seq_3_af, single_rod_seq) =
        build_domak_wave6_service(tmp.path());

    // 1. 2-globule PredictedPlddt segmentation
    let rep_2af = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">DOM2AF\n{seq_2_af}")))
        .expect("2-globule AF audit");
    assert_eq!(
        rep_2af.chains[0].inter_domain_linkers.len(),
        1,
        "Expected 1 inter-domain linker on 2-globule PredictedPlddt chain, got {:?}",
        rep_2af.chains[0].inter_domain_linkers
    );
    let lnk_2af = &rep_2af.chains[0].inter_domain_linkers[0];
    assert!(
        lnk_2af.span.start_1based() <= 114 && lnk_2af.span.end_1based() >= 115,
        "2-globule linker must bracket the 111..=118 inter-globule connector, got {lnk_2af:?}"
    );

    // 2. 2-globule ExperimentalHalfBFactor segmentation
    let rep_2exp = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">1EXP_A\n{seq_2_exp}")))
        .expect("2-globule WwPdb audit");
    assert_eq!(
        rep_2exp.chains[0].inter_domain_linkers.len(),
        1,
        "Expected 1 inter-domain linker on 2-globule ExperimentalHalfBFactor chain"
    );

    // 3. 3-globule contiguous-plateau segmentation: cuts must bracket BOTH linkers and NEVER bisect the middle globule!
    let rep_3af = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">DOM3AF\n{seq_3_af}")))
        .expect("3-globule AF audit");
    assert_eq!(
        rep_3af.chains[0].inter_domain_linkers.len(),
        2,
        "Expected 2 inter-domain linkers on 3-globule chain, got {:?}",
        rep_3af.chains[0].inter_domain_linkers
    );
    let l0 = &rep_3af.chains[0].inter_domain_linkers[0];
    let l1 = &rep_3af.chains[0].inter_domain_linkers[1];
    assert!(
        l0.span.end_1based() < 135 && l1.span.start_1based() > 205,
        "3-globule DOMAK linkers must bracket Linker 1 (~111..118) and Linker 2 (~228..235) without landing inside middle globule (135..205): l0={l0:?}, l1={l1:?}"
    );

    // 4. Unsegmented single-helix rod abstains honestly ("Domain boundaries unannotated — abstaining", never "Single-domain construct")
    let rep_rod = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">ROD241\n{single_rod_seq}"
        )))
        .expect("single rod audit");
    assert!(rep_rod.chains[0].inter_domain_linkers.is_empty());
    let skip_diag = rep_rod
        .diagnostics
        .iter()
        .find(|d| d.code == "INTER_DOMAIN_LINKER_SKIPPED")
        .expect("INTER_DOMAIN_LINKER_SKIPPED");
    assert!(
        skip_diag
            .message
            .contains("Domain boundaries unannotated — abstaining"),
        "Expected honest abstention prose, got: {}",
        skip_diag.message
    );
    assert!(!skip_diag.message.contains("Single-domain construct"));

    // 5. Unconditional synthetic GGGGS linker scan without .pdom
    let synth_seq = "MKTAYIAKQRQISFVKSHFSRQLEERGGGGSGGGGSGGGGSALPDAQFEVVHSLAKWKRQTLGQH";
    let rep_synth = svc
        .audit_construct(&ConstructAuditQuery::new(synth_seq))
        .expect("synthetic GGGGS audit");
    assert!(
        !rep_synth.chains[0].inter_domain_linkers.is_empty(),
        "Synthetic GGGGS linker must be detected unconditionally without .pdom"
    );
}

fn build_novelty_wave6_service(
    dir: &std::path::Path,
) -> (
    VaultService<LocalMmapStorage>,
    &'static str,
    &'static str,
    &'static str,
    &'static str,
) {
    use pvault_core::types::{StructureSource, TaxId};
    use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader, StructureVaultWriter};

    let hom_seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKR";
    let beta1_seq =
        "MGNVNAREEANSNNASAVEDEDAEICSREAMSAASDGNHVAPPELMGQSPPHSPRATQSPLMFAPQVPVLPLQRPDEI";
    let beta2_seq =
        "MGNVNAREEANSNNASAVEDEDAEISAREAMSAASDGNHVAPPELMGQSPPHSPRATQSPLMFAPQAAVLPLQRPDEL";
    let alpha_seq =
        "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEKVRREIKILRLFMHPHIIR";

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID HomFam\nHOM1 {hom_seq}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID BetaFam\nBETA1 {beta1_seq}\nBETA2 {beta2_seq}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID AlphaFam\nALPHA1 {alpha_seq}\n//\n"
    );
    let vault_path = dir.join("novelty_wave6.pvault");
    let p3d_path = dir.join("structures.p3d");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).expect("sto");
    writer.finish(&vault_path).expect("finish vault");

    let mk_wwpdb = |acc: &str, s: &str| {
        let len = u16::try_from(s.len()).expect("len");
        let mut inp = build_wave6_p3d_vault_chain(acc, s, 1..=s.len(), (0, len)).1;
        inp.source = StructureSource::WwPdb;
        inp.resolution = pvault_core::types::ExperimentalResolution::from_angstroms(2.0);
        inp.tax_id = TaxId::new(3702);
        inp
    };
    let mut p3d_writer = StructureVaultWriter::new();
    p3d_writer
        .add_chain(mk_wwpdb("1HOM_A", hom_seq))
        .expect("1HOM_A");
    p3d_writer
        .add_chain(mk_wwpdb("1HOM_B", hom_seq))
        .expect("1HOM_B");
    p3d_writer
        .add_chain(mk_wwpdb("8BIK_E", beta1_seq))
        .expect("8BIK_E");
    p3d_writer
        .add_chain(mk_wwpdb("8BIK_A", alpha_seq))
        .expect("8BIK_A");
    p3d_writer.finish(&p3d_path).expect("finish p3d");

    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    );
    let p3d_reader = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("p3d reader"),
    );
    (
        VaultService::new(reader).with_structure_vault(p3d_reader),
        hom_seq,
        beta1_seq,
        beta2_seq,
        alpha_seq,
    )
}

fn assert_homodimer_preserves_copy_multiplicity(
    svc: &VaultService<LocalMmapStorage>,
    hom_seq: &str,
) {
    use pvault_query::colabfold::{ColabFoldSearchMode, ParalogPairingStrategy};
    use std::num::NonZeroU32;

    let hom_fasta = format!(">H1\n{hom_seq}\n>H2\n{hom_seq}\n");
    let rep_hom = svc
        .audit_construct(&ConstructAuditQuery::new(&hom_fasta))
        .expect("homodimer audit");
    assert_eq!(
        rep_hom.novelty_status,
        ConstructNoveltyStatus::AlreadySolved
    );
    let hom_asm = rep_hom
        .shared_pdb_assemblies
        .iter()
        .find(|a| a.pdb_id == "1HOM")
        .expect("1HOM assembly");
    assert_eq!(hom_asm.subunit_mappings.len(), 2);
    assert_eq!(hom_asm.subunit_mappings[0].query_chain_id, 1);
    assert_eq!(hom_asm.subunit_mappings[1].query_chain_id, 2);
    assert_ne!(
        hom_asm.subunit_mappings[0].pdb_chain,
        hom_asm.subunit_mappings[1].pdb_chain
    );
    assert!(
        !rep_hom
            .diagnostics
            .iter()
            .any(|d| d.code == "PARALOGOUS_SUBUNIT_COMPETITION"),
        "Solved homodimer must NEVER emit PARALOGOUS_SUBUNIT_COMPETITION"
    );

    let cf_hom = svc
        .synthesize_colabfold_with_viability(
            &hom_fasta,
            ColabFoldSearchMode::UnpairedAndPaired,
            NonZeroU32::new(64).expect("64"),
            ParalogPairingStrategy::BestIdentity,
        )
        .expect("colabfold homodimer");
    assert_eq!(
        cf_hom.viability.novelty_status,
        ConstructNoveltyStatus::AlreadySolved,
        "synthesize_colabfold must expand sibling 1HOM_B via BySeqHash even after pdb70.m8 template dedup"
    );
}

#[test]
fn wave6_p3d_seqhash64_homodimer_vs_heteroparalog_permutation_invariance() {
    use pvault_query::colabfold::{ColabFoldSearchMode, ParalogPairingStrategy};
    use std::num::NonZeroU32;

    let tmp = tempfile::tempdir().expect("tempdir");
    let (svc, hom_seq, beta1_seq, beta2_seq, alpha_seq) = build_novelty_wave6_service(tmp.path());
    assert_homodimer_preserves_copy_multiplicity(&svc, hom_seq);

    // B. Heteroparalog (BETA1 + BETA2 + ALPHA1) vs swapped (BETA2 + BETA1 + ALPHA1): permutation-invariant + competition diagnostic!
    let fasta_fwd = format!(">KINB2\n{beta1_seq}\n>KINB3\n{beta2_seq}\n>KIN10\n{alpha_seq}\n");
    let fasta_rev = format!(">KINB3\n{beta2_seq}\n>KINB2\n{beta1_seq}\n>KIN10\n{alpha_seq}\n");

    let rep_fwd = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_fwd))
        .expect("fwd heteroparalog");
    let rep_rev = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_rev))
        .expect("rev heteroparalog");

    let asm_fwd = rep_fwd
        .shared_pdb_assemblies
        .iter()
        .find(|a| a.pdb_id == "8BIK")
        .expect("8BIK fwd");
    let asm_rev = rep_rev
        .shared_pdb_assemblies
        .iter()
        .find(|a| a.pdb_id == "8BIK")
        .expect("8BIK rev");
    assert_eq!(asm_fwd.subunit_mappings.len(), 2);
    assert_eq!(asm_rev.subunit_mappings.len(), 2);
    assert_eq!(asm_fwd.max_pct_id_1d, asm_rev.max_pct_id_1d);
    // Higher-identity KINB2 wins 8BIK_E regardless of input FASTA row order (chain_id 1 in fwd, chain_id 2 in rev)!
    assert!(
        asm_fwd
            .subunit_mappings
            .iter()
            .any(|m| m.query_chain_id == 1 && m.pdb_chain == "E")
    );
    assert!(
        asm_rev
            .subunit_mappings
            .iter()
            .any(|m| m.query_chain_id == 2 && m.pdb_chain == "E")
    );
    let comp_fwd: Vec<_> = rep_fwd
        .diagnostics
        .iter()
        .filter(|d| d.code == "PARALOGOUS_SUBUNIT_COMPETITION")
        .collect();
    assert_eq!(comp_fwd.len(), 1);
    assert!(comp_fwd[0].message.contains("Chain #1"));
    assert!(comp_fwd[0].message.contains("Chain #2"));

    let cf_fwd = svc
        .synthesize_colabfold_with_viability(
            &fasta_fwd,
            ColabFoldSearchMode::UnpairedAndPaired,
            NonZeroU32::new(64).expect("64"),
            ParalogPairingStrategy::BestIdentity,
        )
        .expect("colabfold heteroparalog");
    let cf_viab = &cf_fwd.viability;
    assert!(
        cf_viab
            .diagnostics
            .iter()
            .any(|d| d.code == "PARALOGOUS_SUBUNIT_COMPETITION")
    );
}

#[test]
fn wave6_uniprot_header_lookup_sv_glued_suffix_ox_species_credit_and_uniref_prose() {
    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let seq_b = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEK";
    let seq_c = "MELSSRKPYFIEEEEEENLASSLSEMEAGFSGNNNNSNNHGNPQNGVVSSSRFSYGRLNS";
    // Stored cluster accessions use UniRef100_<ACC> WITHOUT TaxID on UniRef100_Q9ZV48 (tax_id = 0),
    // proving query header OX=3702 credits TaxId(3702) on exact/near-exact UniProt sp|ACC|ENTRY matches!
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID FamA\nUniRef100_Q9ZV48 {seq_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamB\n#=GS UniRef100_Q38997 DE TaxID=3702\nUniRef100_Q38997 {seq_b}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamC\n#=GS UniRef100_P99999 DE TaxID=9606\nUniRef100_P99999 {seq_c}\n//\n"
    );
    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_path = tmp.path().join("uniref30_2601.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).expect("sto");
    writer.finish(&vault_path).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    );
    let svc = VaultService::new(reader);

    // 1. Glued `SV=1_cytosolic component` header suffix sanitization + UniProt `sp|ACC|ENTRY` lookup + OX=3702 species credit
    let fasta_pair = format!(
        ">sp|Q9ZV48|TPS11_ARATH Trehalose synthase OX=3702 GN=TPS11 PE=1 SV=1_cytosolic component\n{seq_a}\n\
         >sp|Q38997|KIN10_ARATH SnRK1 alpha1 OX=3702 GN=KIN10 PE=1 SV=2_catalytic subunit\n{seq_b}\n"
    );
    let mut q_pair = ConstructAuditQuery::new(&fasta_pair);
    q_pair.vault_name = Some("uniref30_2601.pvault");
    let rep_pair = svc.audit_construct(&q_pair).expect("2-chain OX=3702 pair");
    assert_eq!(
        rep_pair.chains[0].matched_accession.as_deref(),
        Some("UniRef100_Q9ZV48")
    );
    assert_eq!(rep_pair.paired_species_count, 1);
    assert!(
        !rep_pair
            .diagnostics
            .iter()
            .any(|d| d.code == "MULTIMER_ZERO_PAIRED_SPECIES")
    );

    // 2. Add mismatched 3rd chain (`OX=562` vs `TaxID=9606`, <95% identity mutated) so 3-chain intersection is 0 on `uniref30_2601.pvault`
    let mut seq_c_mut = seq_c.as_bytes().to_vec();
    seq_c_mut[0..6].copy_from_slice(b"MWWWWW");
    let fasta_3 = format!(
        "{fasta_pair}>sp|P00001|UNPAIRED_ECOLI Unpaired OX=562 SV=1_extra_note\n{}\n",
        std::str::from_utf8(&seq_c_mut).expect("utf8")
    );
    let mut q_3 = ConstructAuditQuery::new(&fasta_3);
    q_3.vault_name = Some("uniref30_2601.pvault");
    let rep_3 = svc.audit_construct(&q_3).expect("3-chain zero paired");
    assert_eq!(rep_3.paired_species_count, 0);
    let zero_diag = rep_3
        .diagnostics
        .iter()
        .find(|d| d.code == "MULTIMER_ZERO_PAIRED_SPECIES")
        .expect("MULTIMER_ZERO_PAIRED_SPECIES");
    let rem = zero_diag.remediation.as_deref().unwrap_or("");
    assert!(
        !rem.contains("e.g., UniRef30"),
        "UniRef30 vault remediation must never tell user to switch to UniRef30, got: {rem}"
    );
    assert!(rem.contains("uniref30_2601.pvault"));
}

fn build_idr_refutation_pvault(
    tmp: &tempfile::TempDir,
    tm_ecto: &str,
) -> std::sync::Arc<pvault_storage::reader::VaultReader<pvault_storage::backend::LocalMmapStorage>>
{
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;
    use std::sync::Arc;

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID Cah2Rigid\n#=GF AC PF00194.1\nsp|P00918|CAH2_HUMAN {tm_ecto}\n//\n",
    );
    let pv_path = tmp.path().join("idr_refute.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c)).expect("parse");
    vw.finish(&pv_path).expect("finish pvault");
    Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path).expect("mmap")).expect("reader"))
}

fn build_single_cah2_p3d(
    p3d_path: &std::path::Path,
    residues: &[Residue],
    atoms: &[pvault_3d::nerf::BackboneResidueAtoms],
    frame: pvault_3d::nerf::AnchoredTorsionFrame,
    col0_q: u8,
    col1_q: u8,
) -> std::sync::Arc<
    pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
> {
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, StructureSource, TaxId};
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };
    use std::sync::Arc;

    let mut pw = StructureVaultWriter::new();
    pw.add_chain(P3dChainInput {
        accession: "AF-P00918-F1".to_owned(),
        secondary_accession: Some("CAH2_HUMAN".to_owned()),
        description: "CAH2 model".to_owned(),
        tax_id: TaxId::new(9606),
        residues: residues.to_vec(),
        span: CanonicalSpan0::from_raw(0, u16::try_from(residues.len()).unwrap()).unwrap(),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: col0_q,
        col1_worst_quality_q: col1_q,
        states_3di: extract_3di_sequence(atoms),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })
    .expect("add chain");
    pw.finish(p3d_path).expect("finish p3d");
    Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(p3d_path).expect("mmap"))
            .expect("open p3d"),
    )
}

#[test]
fn test_3d_modeled_idr_refutation_cah2_membrane_cluster_parity_and_disordered_slim_control() {
    use crate::{Cluster3dConstructEvalRequest, ConstructAuditQuery};
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use std::f32::consts::PI;
    use std::sync::Arc;

    let tm_ecto = concat!(
        "MVILLLLLLLLLLLLLLLLLV",
        "GGGGSSSSAAGGSSSSGGGGSSSSAAGGSSSSGGGGSSSSAAGGSSSSGGGGSSSSAAGGSSSS",
        "ACDEFGHIKLMNPQRSTVWY"
    );
    let residues: Vec<Residue> = tm_ecto.bytes().filter_map(Residue::from_ascii).collect();
    let bio_1d = BiophysicsSummaryDto::from_polypeptide(
        pvault_core::types::PolypeptideSlice::full_length(&residues),
    );
    assert!(bio_1d.longest_idr >= 50);

    let tmp = tempfile::tempdir().expect("tempdir");
    let pv_reader = build_idr_refutation_pvault(&tmp, tm_ecto);

    let helix_angles = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); residues.len()];
    let rigid_atoms = synthesize_ideal_backbone(&residues, &helix_angles);
    let mut rigid_frame =
        AnchoredTorsionFrame::from_cartesian(&residues, &rigid_atoms, None).expect("frame");
    rigid_frame.quality_q = vec![97u8; residues.len()];
    let p3d_rigid = build_single_cah2_p3d(
        &tmp.path().join("rigid.p3d"),
        &residues,
        &rigid_atoms,
        rigid_frame,
        97,
        95,
    );
    let svc_rigid = VaultService::new(Arc::clone(&pv_reader)).with_structure_vault(p3d_rigid);

    for intent in [
        ConstructCompartmentIntent::Cytosolic,
        ConstructCompartmentIntent::Membrane,
    ] {
        let mut q = ConstructAuditQuery::new(tm_ecto);
        q.cluster_selector = Some(pvault_query::reader::ClusterSelector::ById(
            ClusterId::new(0).unwrap(),
        ));
        q.intent = intent;
        let rep = svc_rigid.audit_construct(&q).expect("rigid audit");
        assert_eq!(rep.chains[0].longest_idr, 0);
        assert!(
            !rep.diagnostics
                .iter()
                .any(|d| d.code == "LONG_DISORDERED_SEGMENT")
        );
        let cluster_eval =
            svc_rigid.evaluate_cluster_3d_surface_and_rescue(&Cluster3dConstructEvalRequest {
                cluster_id: ClusterId::new(0).unwrap(),
                construct_residues: &residues,
                intent,
                rescue_spec: None,
            });
        assert!(
            !cluster_eval
                .soluble_core_crop
                .topology_spans
                .iter()
                .any(|s| s.kind == pvault_core::TopologySpanKind::LowComplexityIdr)
        );
    }

    let mut dis_angles = helix_angles;
    for slot in &mut dis_angles[21..85] {
        *slot = (-120.0 * PI / 180.0, 140.0 * PI / 180.0, PI);
    }
    let dis_atoms = synthesize_ideal_backbone(&residues, &dis_angles);
    let mut dis_q = vec![92u8; residues.len()];
    dis_q[21..85].fill(38);
    let mut dis_frame =
        AnchoredTorsionFrame::from_cartesian(&residues, &dis_atoms, None).expect("dis frame");
    dis_frame.quality_q = dis_q;
    let p3d_dis = build_single_cah2_p3d(
        &tmp.path().join("disordered.p3d"),
        &residues,
        &dis_atoms,
        dis_frame,
        60,
        38,
    );
    let svc_dis = VaultService::new(pv_reader).with_structure_vault(p3d_dis);
    let mut q_dis = ConstructAuditQuery::new(tm_ecto);
    q_dis.cluster_selector = Some(pvault_query::reader::ClusterSelector::ById(
        ClusterId::new(0).unwrap(),
    ));
    q_dis.intent = ConstructCompartmentIntent::Membrane;
    let rep_dis = svc_dis.audit_construct(&q_dis).expect("disordered audit");
    assert!(rep_dis.chains[0].longest_idr >= 45);
    assert!(
        rep_dis
            .diagnostics
            .iter()
            .any(|d| d.code == "LONG_DISORDERED_SEGMENT")
    );
}

fn build_domain_slice_centroid_test_vault(
    sp_mimic_dom: &str,
    anchored_motif_dom: &str,
) -> (
    tempfile::TempDir,
    std::sync::Arc<pvault_storage::reader::VaultReader<pvault_storage::backend::LocalMmapStorage>>,
) {
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;
    use std::sync::Arc;

    let sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n",
            "#=GF ID SpMimicDom\n",
            "#=GF AC PF90001.1\n",
            "P00533.2/201-250 {sp_mimic_dom}\n",
            "//\n",
            "# STOCKHOLM 1.0\n",
            "#=GF ID AnchoredMotifDom\n",
            "#=GF AC PF90002.1\n",
            "P00534.1/101-150 {anchored_motif_dom}\n",
            "//\n",
        ),
        sp_mimic_dom = sp_mimic_dom,
        anchored_motif_dom = anchored_motif_dom,
    );
    let tmp = tempfile::tempdir().expect("tempdir");
    let pv_path = tmp.path().join("pfam_dom_slice.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c)).expect("parse sto");
    vw.finish(&pv_path).expect("finish pvault");
    let reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path).expect("mmap")).expect("open"));
    (tmp, reader)
}

#[test]
fn test_domain_slice_centroid_audit_suppresses_false_signal_peptide_and_n_anchored_motifs() {
    use crate::{Cluster3dConstructEvalRequest, ConstructAuditQuery};
    use pvault_core::types::SequenceTermini;
    use std::sync::Arc;

    let sp_mimic_dom = "MKKLLLLLLLLLLLLSSAQADDDDDKKKKKEEEEERRRRRQQQQQNNNNN";
    let anchored_motif_dom = "QGAEDDDDDKKKKKEEEEERRRRRQQQQQNNNNNACDEFGHIKLMNPSTK";
    let (_tmp, reader) = build_domain_slice_centroid_test_vault(sp_mimic_dom, anchored_motif_dom);

    assert_eq!(
        reader.cluster_centroid_termini(ClusterId::ZERO),
        SequenceTermini::NONE
    );
    assert_eq!(
        reader.cluster_centroid_termini(ClusterId::new(1).unwrap()),
        SequenceTermini::NONE
    );

    let svc = VaultService::new(Arc::clone(&reader));

    let mut q_dom0 = ConstructAuditQuery::new("");
    q_dom0.cluster_selector = Some(pvault_query::reader::ClusterSelector::ById(ClusterId::ZERO));
    q_dom0.intent = ConstructCompartmentIntent::Cytosolic;
    let rep_dom0 = svc.audit_construct(&q_dom0).expect("audit domain 0");
    let c0 = &rep_dom0.chains[0];
    assert!(!c0.has_signal_peptide);
    assert_eq!(c0.signal_peptide_cleavage_pos, None);
    assert_eq!(c0.soluble_core_crop.signal_peptide_cleavage_pos, None);
    assert!(
        !rep_dom0.diagnostics.iter().any(|d| {
            d.code == "SIGNAL_PEPTIDE_IN_CYTOSOLIC"
                || d.message.contains("uncleaved hydrophobic signal peptide")
        }),
        "DomainSlice centroid must not fire false N-terminal signal-peptide alerts: {:?}",
        rep_dom0.diagnostics
    );

    let sp_res: Vec<Residue> = sp_mimic_dom
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let cluster_eval = svc.evaluate_cluster_3d_surface_and_rescue(&Cluster3dConstructEvalRequest {
        cluster_id: ClusterId::ZERO,
        construct_residues: &sp_res,
        intent: ConstructCompartmentIntent::Cytosolic,
        rescue_spec: None,
    });
    assert_eq!(
        cluster_eval.soluble_core_crop.signal_peptide_cleavage_pos,
        None
    );

    let rep_raw0 = svc
        .audit_construct(&ConstructAuditQuery::new(sp_mimic_dom))
        .expect("audit raw FASTA");
    assert!(rep_raw0.chains[0].has_signal_peptide);
    assert_eq!(
        rep_raw0.chains[0].signal_peptide_cleavage_pos,
        Some(cpos(20))
    );

    let mut q_dom1 = ConstructAuditQuery::new("");
    q_dom1.cluster_selector = Some(pvault_query::reader::ClusterSelector::ById(
        ClusterId::new(1).unwrap(),
    ));
    q_dom1.intent = ConstructCompartmentIntent::Secreted;
    let rep_dom1 = svc.audit_construct(&q_dom1).expect("audit domain 1");
    assert!(
        !rep_dom1.chains[0]
            .liability_motifs
            .iter()
            .any(|m| m.starts_with("@n_term_pyro_gln") || m.starts_with("@c_term_lys_clipping")),
        "DomainSlice centroid must not match N/C-anchored motifs: {:?}",
        rep_dom1.chains[0].liability_motifs
    );

    let mut q_raw1 = ConstructAuditQuery::new(anchored_motif_dom);
    q_raw1.intent = ConstructCompartmentIntent::Secreted;
    let rep_raw1 = svc.audit_construct(&q_raw1).expect("audit raw 1");
    assert!(
        rep_raw1.chains[0]
            .liability_motifs
            .iter()
            .any(|m| m.starts_with("@n_term_pyro_gln"))
    );
    assert!(
        rep_raw1.chains[0]
            .liability_motifs
            .iter()
            .any(|m| m.starts_with("@c_term_lys_clipping"))
    );
}

#[test]
fn schematic_template_mutations_and_domain_bounds_gate() {
    let wt = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAP"; // 35 aa
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID TestFam\n#=GF AC PF99001.1\nP99999_HUMAN/1-35 {wt}\n//\n"
    );
    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_path = tmp.path().join("schematic_muts.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("stockholm ingest");
    writer.finish(&vault_path).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    );
    let svc = VaultService::new(reader);

    // 1. Two localized substitutions (>= 90% identity, <= 8 mutations) -> exact callouts
    let mut mut_bytes = wt.as_bytes().to_vec();
    let orig1 = char::from(mut_bytes[4]);
    let orig2 = char::from(mut_bytes[12]);
    let alt1 = if orig1 == 'A' { 'G' } else { 'A' };
    let alt2 = if orig2 == 'A' { 'G' } else { 'A' };
    mut_bytes[4] = alt1 as u8;
    mut_bytes[12] = alt2 as u8;
    let mut_seq = String::from_utf8(mut_bytes).expect("valid ascii");
    let fasta = format!(">P99999_HUMAN mut\n{mut_seq}");
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta))
        .expect("audit mut construct");
    let muts = &rep.chains[0].template_mutations;
    assert_eq!(
        muts.len(),
        2,
        "matched_seq_id={:?}",
        rep.chains[0].matched_seq_id
    );
    assert_eq!(muts[0].pos_1based, cpos(5));
    assert_eq!(muts[0].ref_residue, orig1);
    assert_eq!(muts[0].alt_residue, alt1);
    assert_eq!(muts[0].hgvs_short, format!("{orig1}5{alt1}"));
    assert_eq!(muts[1].pos_1based, cpos(13));
    assert_eq!(muts[1].hgvs_short, format!("{orig2}13{alt2}"));

    let sid1 = rep.chains[0].matched_seq_id;

    // 2. > 8 substitutions -> abstains cleanly (empty Vec)
    let mut many_bytes = wt.as_bytes().to_vec();
    for b in many_bytes.iter_mut().take(9) {
        *b = if *b == b'A' { b'G' } else { b'A' };
    }
    let many_res: Vec<Residue> = many_bytes
        .iter()
        .copied()
        .filter_map(Residue::from_ascii)
        .collect();
    assert!(
        crate::AuditSvc(&svc)
            .evaluate_chain_template_mutations(&many_res, sid1)
            .is_empty(),
        "More than 8 substitutions must abstain cleanly"
    );

    // 3. Domain normalization clamps, sorts, and drops overlapping spans
    let norm = super::linkers_orthologs::normalize_non_overlapping_labeled_domains(
        vec![[25, 40], [0, 20], [15, 30], [50, 999]]
            .into_iter()
            .map(|span| super::linkers_orthologs::LabeledDomainSpan {
                span,
                family_name: None,
            })
            .collect(),
        60,
    );
    let spans: Vec<[u16; 2]> = norm.into_iter().map(|d| d.span).collect();
    assert_eq!(spans, vec![[1, 20], [25, 40], [50, 60]]);
}

#[test]
fn batch4_multimer_already_solved_requires_all_subunits() {
    // 1. Multimer AlreadySolved gate must check ALL subunits, not max_pct_id_1d / max_cov_query
    let mk_hit =
        |chain_id: u32, acc: &str, pct_id_1d: u8, cov_query: u8| P3dStructuralSearchHitDto {
            chain_id,
            accession: acc.to_owned(),
            secondary_accession: Some(acc.to_owned()),
            description: "Test chain".to_owned(),
            tax_id: None,
            span_len: 100,
            mean_plddt: None,
            mean_b_factor: Some(20.0),
            resolution_angstroms: Some(2.0),
            source: "wwpdb".to_owned(),
            license: String::new(),
            alignment_score: 500,
            bit_score: 200.0,
            e_value: 1e-40,
            pct_id_1d,
            pct_id_3di: pct_id_1d,
            cov_query,
            cov_target: cov_query,
            query_span: cspan(1, 100),
            target_span: ModelAtomSpan1::from_raw_1based(1, 100).expect("1..=100"),
            aln_len: 100,
            matches_1d: u16::from(pct_id_1d),
            mismatches_1d: 0,
            gap_opens: 0,
            cigar: "100M".to_owned(),
            tm_score: 0.85,
            superposed_rmsd_angstroms: Some(1.5),
            lddt: Some(0.85),
            fold_similarity_class: "same_fold".to_owned(),
        };

    let chains = vec![
        ParsedFastaChain {
            chain_id: 1,
            header: "Q1".to_owned(),
            raw_header: "Q1".to_owned(),
            residues: vec![Residue::A; 60],
            termini: pvault_core::types::SequenceTermini::default(),
        },
        ParsedFastaChain {
            chain_id: 2,
            header: "Q2".to_owned(),
            raw_header: "Q2".to_owned(),
            residues: vec![Residue::C; 60],
            termini: pvault_core::types::SequenceTermini::default(),
        },
    ];
    let mut csr_chimeric =
        pvault_query::service::colabfold::ChainStructuralHitCsr::with_chain_capacity(2);
    csr_chimeric.push_chain_hits(vec![mk_hit(1, "1XYZ_A", 95, 95)]);
    csr_chimeric.push_chain_hits(vec![mk_hit(2, "1XYZ_B", 25, 30)]);
    let eval_chimeric = crate::AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(
        &chains,
        &csr_chimeric,
        None,
    );
    assert_eq!(
        eval_chimeric.novelty_status,
        ConstructNoveltyStatus::HomologComplexKnown,
        "1XYZ with 95%/95% on Chain 1 but 25%/30% on Chain 2 must NOT be AlreadySolved"
    );

    // Adding 2XYZ (88%/88% on Chain 1, 85%/85% on Chain 2) must outrank 1XYZ and report AlreadySolved
    let mut csr_both =
        pvault_query::service::colabfold::ChainStructuralHitCsr::with_chain_capacity(2);
    csr_both.push_chain_hits(vec![
        mk_hit(1, "1XYZ_A", 95, 95),
        mk_hit(3, "2XYZ_A", 88, 88),
    ]);
    csr_both.push_chain_hits(vec![
        mk_hit(2, "1XYZ_B", 25, 30),
        mk_hit(4, "2XYZ_B", 85, 85),
    ]);
    let eval_both =
        crate::AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&chains, &csr_both, None);
    assert_eq!(
        eval_both.novelty_status,
        ConstructNoveltyStatus::AlreadySolved
    );
    assert_eq!(eval_both.shared_pdb_assemblies[0].pdb_id, "2XYZ");
}

#[test]
fn batch4_operon_proximity_ignores_raw_seq_id() {
    use pvault_query::colabfold::{ColabFoldSearchMode, ParalogPairingStrategy};
    use std::num::NonZeroU32;

    // Adjacent SeqIds (0 and 1) with distant RefSeq serials must NOT inflate operon_pair_count
    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let seq_b = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEK";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID Fam1\n#=GS WP_012345678.1 DE TaxID=562\nWP_012345678.1 {seq_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID Fam2\n#=GS WP_099999999.1 DE TaxID=562\nWP_099999999.1 {seq_b}\n//\n"
    );
    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_path = tmp.path().join("operon_seqid.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).expect("sto");
    writer.finish(&vault_path).expect("finish");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    );
    let svc = VaultService::new(reader);
    let fasta = format!(">Q1\n{seq_a}\n>Q2\n{seq_b}\n");
    let audit_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta))
        .expect("audit");
    assert_eq!(audit_rep.paired_species_count, 1);
    assert_eq!(
        audit_rep.operon_pair_count, 0,
        "audit_construct must not count distant RefSeq serials with adjacent SeqIds as operon-proximal"
    );
    let cf_rep = svc
        .synthesize_colabfold_with_viability(
            &fasta,
            ColabFoldSearchMode::UnpairedAndPaired,
            NonZeroU32::new(16).expect("16"),
            ParalogPairingStrategy::BestIdentity,
        )
        .expect("colabfold");
    assert_eq!(cf_rep.viability.paired_species_count, 1);
    assert_eq!(
        cf_rep.viability.operon_pair_count, 0,
        "synthesize_colabfold must not count distant RefSeq serials with adjacent SeqIds as operon-proximal"
    );
}

fn assert_short_metal_3d_corroborated_vs_rod(
    seq: &[Residue],
    compact_placements: &[(usize, [f32; 3])],
    motif_id: &str,
    expected_ligands: usize,
) {
    use pvault_3d::nerf::synthesize_ideal_backbone;
    use std::f32::consts::PI;

    let mut compact: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..seq.len())
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test idx < 32")]
            let x = (i as f32) * 3.8;
            place_atom_with_cb([x, 0.0, 25.0])
        })
        .collect();
    for &(idx, cb) in compact_placements {
        compact[idx] = place_atom_with_cb(cb);
    }
    let p3d_ok = build_synthetic_precomputed_3d(seq, compact, None);
    let surf_ok = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&p3d_ok),
        pvault_core::types::PolypeptideSlice::full_length(seq),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    )
    .surface_audit
    .expect("compact metal surface");
    assert_eq!(surf_ok.metal_coordinated_residues.len(), expected_ligands);

    let rod_angles = vec![(-135.0 * PI / 180.0, 135.0 * PI / 180.0, PI); seq.len()];
    let p3d_rod =
        build_synthetic_precomputed_3d(seq, synthesize_ideal_backbone(seq, &rod_angles), None);
    let spine_rod = super::surface_and_rescue::PrecomputedChainSpineCore::build(
        pvault_core::types::PolypeptideSlice::full_length(seq),
        Some(&p3d_rod),
    );
    assert!(
        spine_rod
            .refuted_3d_metal_spans
            .iter()
            .any(|&(id, _)| id == motif_id),
        "Unfolded linear rod {motif_id} (< 14 aa) must be refuted: {:?}",
        spine_rod.refuted_3d_metal_spans
    );
    let surf_rod =
        crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts_with_spine(
            Some(&p3d_rod),
            pvault_core::types::PolypeptideSlice::full_length(seq),
            ConstructCompartmentIntent::Cytosolic,
            &spine_rod,
            &[],
        )
        .surface_audit
        .expect("rod metal surface");
    assert!(surf_rod.metal_coordinated_residues.is_empty());
}

#[test]
fn batch5b_short_metal_spans_enforce_3d_geometry_and_reject_unfolded_rods() {
    let parse =
        |s: &[u8]| -> Vec<Residue> { s.iter().filter_map(|&b| Residue::from_ascii(b)).collect() };
    // 1. fe4s4_ferredoxin (`C-x(2)-C-x(2)-C-x(3)-C`, span_len = 11 < 14)
    assert_short_metal_3d_corroborated_vs_rod(
        &parse(b"AAKLCSECISCSKVCAAKL"),
        &[
            (4, [0.0, 0.0, 0.0]),
            (7, [7.0, 0.0, 0.0]),
            (10, [3.5, 6.06, 0.0]),
            (14, [3.5, 2.02, 5.72]),
        ],
        "fe4s4_ferredoxin",
        4,
    );
    // 2. radical_sam_cxxxcyyc (`C-x(3)-C-x(2)-C`, span_len = 8 < 14)
    assert_short_metal_3d_corroborated_vs_rod(
        &parse(b"AAKLCNIQCNYCAAKL"),
        &[
            (4, [0.0, 0.0, 0.0]),
            (8, [6.5, 0.0, 0.0]),
            (11, [3.25, 5.6, 0.0]),
        ],
        "radical_sam_cxxxcyyc",
        3,
    );
    // 3. ring_finger_c3hc4 (`C-x-H-x-[LIVMFY]-C-x(2)-C-[LIVMYA]`, span_len = 10 < 14)
    assert_short_metal_3d_corroborated_vs_rod(
        &parse(b"AAKLCKHVLCKACAAKL"),
        &[
            (4, [0.0, 0.0, 0.0]),
            (6, [5.5, 0.0, 0.0]),
            (9, [11.0, 4.0, 0.0]),
            (12, [15.0, 1.0, 0.0]),
        ],
        "ring_finger_c3hc4",
        4,
    );
}

#[test]
fn batch5b_membrane_intent_suppresses_soluble_3di_surface_priors() {
    let seq: Vec<Residue> = b"ALVWFILVWYALVWFILVWYALVWFILVWY"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..seq.len())
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test idx < 40")]
            let x = (i as f32) * 18.0;
            place_atom_with_cb([x, 0.0, 0.0])
        })
        .collect();
    let p3d = build_synthetic_precomputed_3d(&seq, atoms, None);
    let (single_clade, single_hoisted) =
        super::surface_and_rescue::build_single_sequence_clade_and_hoisted(&seq);

    let cyto_priors = build_atom_evolutionary_priors_with_input(&AtomEvolutionaryPriorInput {
        active_3d_residues: &seq,
        construct_residues: &seq,
        clade_profile: &single_clade,
        hoisted: &single_hoisted,
        resolved_3d: &p3d.resolved_3d,
        projection: None,
        quaternary_interface_mask: None,
        construct_topology_exclude_mask: None,
        atom_topology_exclude_mask: None,
        metal_coordinated_construct_positions: None,
        intent: ConstructCompartmentIntent::Cytosolic,
    });
    assert!(
        cyto_priors
            .iter()
            .any(|p| p.has_msa_coverage && p.aa_freq_pct[Residue::E.as_usize()] > 0),
        "Cytosolic orphan construct must engage State3Di-v2 soluble surface priors"
    );

    let mem_priors = build_atom_evolutionary_priors_with_input(&AtomEvolutionaryPriorInput {
        active_3d_residues: &seq,
        construct_residues: &seq,
        clade_profile: &single_clade,
        hoisted: &single_hoisted,
        resolved_3d: &p3d.resolved_3d,
        projection: None,
        quaternary_interface_mask: None,
        construct_topology_exclude_mask: None,
        atom_topology_exclude_mask: None,
        metal_coordinated_construct_positions: None,
        intent: ConstructCompartmentIntent::Membrane,
    });
    assert!(
        mem_priors
            .iter()
            .all(|p| !p.has_msa_coverage && p.aa_freq_pct[Residue::E.as_usize()] == 0),
        "Membrane intent must suppress soluble State3Di-v2 surface priors: {:?}",
        mem_priors.first()
    );

    let surf_mem = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&p3d),
        pvault_core::types::PolypeptideSlice::full_length(&seq),
        ConstructCompartmentIntent::Membrane,
        &[],
    );
    let mem_rescue = evaluate_standalone_3d_rescue_without_cluster(
        &seq,
        ConstructCompartmentIntent::Membrane,
        Some(&p3d),
        &surf_mem,
        &[],
    );
    assert!(
        mem_rescue.pross_rescue_mutations.is_empty(),
        "Membrane orphan construct must not propose soluble PROSS charged mutations: {:?}",
        mem_rescue.pross_rescue_mutations
    );
}

#[test]
fn batch5b_orphan_and_singleton_cys_scrub_requires_clade_mutability() {
    let mut seq = vec![Residue::A; 24];
    seq[4] = Residue::C;
    seq[10] = Residue::C;
    let crop = compute_soluble_core_crop(pvault_core::types::PolypeptideSlice::full_length(&seq));
    let surf = ChainSurfaceAuditDto {
        exposed_free_cysteines: vec![
            pvault_3d::ExposedFreeCysDto {
                residue_1based: cpos(5),
                hse_up: 1,
                coord_8a: 1,
            },
            pvault_3d::ExposedFreeCysDto {
                residue_1based: cpos(11),
                hse_up: 2,
                coord_8a: 1,
            },
        ],
        ..ChainSurfaceAuditDto::default()
    };

    // 1. Singleton clade (non_gap_count == 1) must NOT scrub Cys
    let (singleton_clade, _) =
        super::surface_and_rescue::build_single_sequence_clade_and_hoisted(&seq);
    let aligned_all: Vec<Option<CentroidCol0>> =
        (0..seq.len()).map(CentroidCol0::try_from_usize).collect();
    let singleton_panel = synthesize_variant_panel_with_context(&VariantSynthesisContext {
        header: "SINGLETON",
        raw_residues: &seq,
        raw_termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
        soluble_core_crop: &crop,
        surface_audit: Some(&surf),
        construct_rescue: None,
        clade_profile: Some(&singleton_clade),
        aligned_query_cols: Some(&aligned_all),
        quaternary_interface_mask: &[],
        include_mutagenic_rescue: true,
    });
    assert!(
        !singleton_panel
            .iter()
            .any(|v| v.variant_id == "cys_scrubbed"),
        "Singleton clade (non_gap_count < 2) must omit cys_scrubbed"
    );

    // 2. Multi-seq clade with pos 5 unaligned (None) and pos 11 aligned & unconserved -> only C11S
    let (clade, mut partial_cols) = make_unconserved_cys_clade(&seq);
    partial_cols[4] = None;
    let partial_panel = synthesize_variant_panel_with_context(&VariantSynthesisContext {
        header: "UNALIGNED_POS5",
        raw_residues: &seq,
        raw_termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
        soluble_core_crop: &crop,
        surface_audit: Some(&surf),
        construct_rescue: None,
        clade_profile: Some(&clade),
        aligned_query_cols: Some(&partial_cols),
        quaternary_interface_mask: &[],
        include_mutagenic_rescue: true,
    });
    let cys_var = partial_panel
        .iter()
        .find(|v| v.variant_id == "cys_scrubbed")
        .expect("aligned unconserved C11 must scrub");
    assert_eq!(cys_var.mutations_applied, vec!["C11S".to_owned()]);
}

#[test]
fn batch5b_structured_liability_motif_crop_and_protease_span() {
    let seq: Vec<Residue> = b"MAKRQKRAAAGSIIVAAAAAA"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let poly = pvault_core::types::PolypeptideSlice::full_length(&seq);
    let motifs = super::chain_eval::partition_chain_motifs(
        &pvault_query::prosite::scan_sequence_motifs(poly, None, false),
        &ContextualMotifContext {
            construct_slice: poly,
            intent: ConstructCompartmentIntent::Secreted,
            has_signal_peptide: false,
            sp_cleavage_pos: None,
            tm_helices: 0,
            target_core_bounds: Some(cspan(1, 21)),
            mature_span: Some(cspan(1, 21)),
            topology_spans: &[],
            atoms0: None,
            gap_runs: &[],
            projection: None,
            states_3di: None,
            refuted_3d_metal_spans: &[],
            verified_3d_hx3h_spans: &[],
        },
    );
    assert!(
        motifs
            .liability_motifs
            .iter()
            .any(|m| m.is_endogenous_protease && m.span == Some(cspan(11, 15))),
        "SEA motif span must be carried structurally: {:?}",
        motifs.liability_motifs
    );
    let filtered = super::chain_eval::filter_liability_motifs_to_bounds(
        &motifs.liability_motifs,
        Some(cspan(1, 10)),
    );
    assert!(
        filtered
            .iter()
            .all(|m| m.span.is_none_or(|sp| sp.end_1based() <= 10)),
        "Cropped bounds 1..=10 must exclude SEA motif at 11..=15: {filtered:?}"
    );
}
