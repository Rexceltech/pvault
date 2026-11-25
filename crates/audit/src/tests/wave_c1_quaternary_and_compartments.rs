//! Unit & integration tests for Wave C1 `.p3djoin` v10 inverted `ClusterId -> PDB` quaternary
//! assembly intersection, cluster-level `Swiss-Prot` compartment consensus hydration (`>= 40%`
//! identity gate), and first-principles biophysical compartment fallback.

use super::super::multimer::{
    ChainConflictCompartment, classify_chain_conflict_compartment,
    has_multimer_compartment_conflict,
};
use super::super::*;
use super::fixtures::synthesize_compact_globular_backbone;
use pvault_3d::DisulfideCysPairDto;
use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructPreFlightStatus, compute_soluble_core_crop,
    evaluate_cleavage_and_mature_profile, evaluate_isoelectric_buffer_audit,
    evaluate_terminal_boundary_caps,
};
use pvault_core::types::{
    CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1, CanonicalSpan0, ConstructPos1,
    ExperimentalResolution, PolypeptideSlice, RawChainAssemblyMeta, Residue, StructureSource,
    TaxId, TopologyMode,
};
use pvault_query::reader::VaultReader;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;
use std::sync::Arc;

fn shift_atoms(atoms: &[BackboneResidueAtoms], delta: [f32; 3]) -> Vec<BackboneResidueAtoms> {
    atoms
        .iter()
        .map(|a| BackboneResidueAtoms {
            n: [a.n[0] + delta[0], a.n[1] + delta[1], a.n[2] + delta[2]],
            ca: [a.ca[0] + delta[0], a.ca[1] + delta[1], a.ca[2] + delta[2]],
            c: [a.c[0] + delta[0], a.c[1] + delta[1], a.c[2] + delta[2]],
            o: [a.o[0] + delta[0], a.o[1] + delta[1], a.o[2] + delta[2]],
            cb: [a.cb[0] + delta[0], a.cb[1] + delta[1], a.cb[2] + delta[2]],
        })
        .collect()
}

fn make_synthetic_chain_dto(
    chain_id: u32,
    compartment_hints: Vec<String>,
    has_signal_peptide: bool,
    tm_helices: u8,
    disulfide_pairs: Vec<(u16, u16)>,
) -> ChainViabilityDto {
    let empty_poly = PolypeptideSlice::full_length(&[]);
    let surface_audit = (!disulfide_pairs.is_empty()).then(|| ChainSurfaceAuditDto {
        max_sap_8a: 0.4,
        folded_surface_residues_count: 40,
        exposed_free_cysteines: Vec::new(),
        exposed_free_cysteines_total_count: 0,
        buried_free_cysteines_count: 0,
        disulfide_pairs_total_count: u16::try_from(disulfide_pairs.len()).unwrap_or(u16::MAX),
        disulfide_pairs: disulfide_pairs
            .into_iter()
            .map(|(i, j)| DisulfideCysPairDto {
                res_i_1based: ConstructPos1::new(i).expect("res_i"),
                res_j_1based: ConstructPos1::new(j).expect("res_j"),
                cb_distance_a: 3.8,
                ca_distance_a: 5.4,
            })
            .collect(),
        metal_coordinated_cysteines_count: 0,
        metal_coordinated_residues: Vec::new(),
        protected_interface_residues_count: 0,
        ..ChainSurfaceAuditDto::default()
    });
    ChainViabilityDto {
        chain_id,
        identical_to_chain_id: None,
        header: format!("chain_{chain_id}"),
        seq_len: 100,
        matched_accession: None,
        matched_seq_id: None,
        cluster_id: None,
        family_name: None,
        primary_template: None,
        neff: Some(10.0),
        homolog_count: 10,
        has_signal_peptide,
        signal_peptide_provenance: None,
        signal_peptide_cleavage_pos: None,
        tm_helices,
        coiled_coils: 0,
        longest_idr: 0,
        max_hydro_19: Some(0.0),
        gravy: Some(0.0),
        cys_count: 4,
        aliphatic_index: Some(80.0),
        net_charge_ph74: Some(-2.0),
        protein_sol_score: None,
        status: ConstructPreFlightStatus::Pass,
        liability_motifs: Vec::new(),
        compartment_hints,
        cofactors: Vec::new(),
        backup_orthologs: Vec::new(),
        cleavage_profile: Some(evaluate_cleavage_and_mature_profile(
            empty_poly,
            ConstructCompartmentIntent::Cytosolic,
        )),
        buffer_audit: Some(evaluate_isoelectric_buffer_audit(&[])),
        cropped_buffer_audit: None,
        boundary_cap_audit: Some(evaluate_terminal_boundary_caps(empty_poly, 0, 0)),
        soluble_core_crop: Some(compute_soluble_core_crop(empty_poly)),
        domains: Vec::new(),
        template_mutations: Vec::new(),
        putative_nglyc_positions: Vec::new(),
        inter_domain_linkers: Vec::new(),
        recommended_variants: Vec::new(),
        violations: Vec::new(),
        construct_fitness: None,
        surface_audit,
        construct_rescue: None,
        epistasis_gating_mode: None,
        epistasis: None,
    }
}

#[test]
fn test_biophysical_compartment_fallback_and_cxxc_exclusion() {
    // 1. Signal peptide -> PureExtracellular
    let sp_chain = make_synthetic_chain_dto(1, Vec::new(), true, 0, Vec::new());
    assert_eq!(
        classify_chain_conflict_compartment(&sp_chain),
        ChainConflictCompartment::PureExtracellular
    );

    // 2. >= 2 non-CXXC structural disulfides (|i - j| >= 4) -> PureExtracellular
    let disulf_chain = make_synthetic_chain_dto(2, Vec::new(), false, 0, vec![(10, 45), (22, 88)]);
    assert_eq!(
        classify_chain_conflict_compartment(&disulf_chain),
        ChainConflictCompartment::PureExtracellular
    );

    // 3. Cytosolic Thioredoxin/Grx CXXC active-site disulfide (|i - j| == 3) -> PureIntracellular (NO FP!)
    let trx_chain = make_synthetic_chain_dto(3, Vec::new(), false, 0, vec![(32, 35), (60, 63)]);
    assert_eq!(
        classify_chain_conflict_compartment(&trx_chain),
        ChainConflictCompartment::PureIntracellular
    );

    // 4. Plain cytosolic chain WITH verified 3D surface (0 disulfides) -> PureIntracellular
    let mut cyto_chain = make_synthetic_chain_dto(4, Vec::new(), false, 0, Vec::new());
    cyto_chain.surface_audit = Some(ChainSurfaceAuditDto::default());
    assert_eq!(
        classify_chain_conflict_compartment(&cyto_chain),
        ChainConflictCompartment::PureIntracellular
    );
    // 4b. Chain WITHOUT 3D structure (surface_audit == None) & no compartment hints/SP -> Abstain
    // (cannot verify 0 disulfides without a 3D structure; `INV-S3B-MULTIMER-DISULFIDE-ABSTENTION-6`).
    let no_3d_chain = make_synthetic_chain_dto(40, Vec::new(), false, 0, Vec::new());
    assert_eq!(
        classify_chain_conflict_compartment(&no_3d_chain),
        ChainConflictCompartment::Abstain
    );

    // 5. Single non-CXXC disulfide -> Abstain
    let one_ss = make_synthetic_chain_dto(5, Vec::new(), false, 0, vec![(10, 50)]);
    assert_eq!(
        classify_chain_conflict_compartment(&one_ss),
        ChainConflictCompartment::Abstain
    );

    // 6. Transmembrane chain -> Abstain even with SP or disulfides
    let tm_chain = make_synthetic_chain_dto(6, Vec::new(), true, 1, vec![(10, 45), (22, 88)]);
    assert_eq!(
        classify_chain_conflict_compartment(&tm_chain),
        ChainConflictCompartment::Abstain
    );

    // 7. Curated dual-localized hints -> Abstain (never false-conflict!)
    let dual = make_synthetic_chain_dto(
        7,
        vec!["cytoplasm".to_owned(), "secreted".to_owned()],
        false,
        0,
        Vec::new(),
    );
    assert_eq!(
        classify_chain_conflict_compartment(&dual),
        ChainConflictCompartment::Abstain
    );

    // Conflict matrix checks:
    assert!(has_multimer_compartment_conflict(&[
        disulf_chain.clone(),
        trx_chain.clone()
    ]));
    assert!(has_multimer_compartment_conflict(&[
        sp_chain,
        cyto_chain.clone()
    ]));
    assert!(!has_multimer_compartment_conflict(&[
        trx_chain,
        cyto_chain.clone()
    ]));
    assert!(!has_multimer_compartment_conflict(&[tm_chain, cyto_chain]));
    assert!(!has_multimer_compartment_conflict(&[dual, disulf_chain]));
}

fn build_truncated_heteromer_p3d_fixture(
    p3d_path: &std::path::Path,
    seq_a: &str,
    seq_b: &str,
) -> anyhow::Result<Arc<StructureVaultReader<LocalP3dMmapStorage>>> {
    let res_a: Vec<Residue> = seq_a.bytes().filter_map(Residue::from_ascii).collect();
    let res_b: Vec<Residue> = seq_b.bytes().filter_map(Residue::from_ascii).collect();
    let atoms_a = synthesize_compact_globular_backbone(&res_a);
    let atoms_b = shift_atoms(
        &synthesize_compact_globular_backbone(&res_b),
        [14.0, 0.0, 0.0],
    );
    let mut frame_a = AnchoredTorsionFrame::from_cartesian(&res_a, &atoms_a, None)?;
    frame_a.quality_q = vec![32u8; res_a.len()];
    let mut frame_b = AnchoredTorsionFrame::from_cartesian(&res_b, &atoms_b, None)?;
    frame_b.quality_q = vec![32u8; res_b.len()];
    let s3di_a = extract_3di_sequence(&atoms_a);
    let s3di_b = extract_3di_sequence(&atoms_b);

    let mut pw = StructureVaultWriter::new();
    let mut push_exp = |acc: &str,
                        sec: &str,
                        residues: &[Residue],
                        frame: &AnchoredTorsionFrame,
                        s3di: &[pvault_core::types::State3Di],
                        res_h: Option<u16>,
                        total: u16|
     -> anyhow::Result<()> {
        let mut prep = StructureVaultWriter::prepare_chain_input_with_license(
            P3dChainInput {
                accession: acc.to_owned(),
                secondary_accession: Some(sec.to_owned()),
                description: acc.to_owned(),
                tax_id: TaxId::new(9606),
                residues: residues.to_vec(),
                span: CanonicalSpan0::from_raw(0, u16::try_from(residues.len())?).unwrap(),
                resolution: res_h.and_then(ExperimentalResolution::from_hundredths),
                source: StructureSource::WwPdb,
                col0_quality_q: 32,
                col1_worst_quality_q: 40,
                states_3di: s3di.to_vec(),
                state0_frame: frame.clone(),
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            },
            None,
        )?;
        prep.common.assembly_meta = RawChainAssemblyMeta {
            assembly1_homomer_copies: 1,
            assembly1_total_chains: total,
            flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
            reserved: [0; 3],
        };
        pw.add_prepared_chain(prep)
    };

    for i in 0..22u32 {
        let pdb_a = format!("1A{i:02}_A");
        push_exp(&pdb_a, "P11111", &res_a, &frame_a, &s3di_a, Some(150), 1)?;
        let pdb_b = format!("2B{i:02}_A");
        push_exp(&pdb_b, "P22222", &res_b, &frame_b, &s3di_b, Some(150), 1)?;
    }
    push_exp("9XYZ_A", "P11111", &res_a, &frame_a, &s3di_a, Some(210), 2)?;
    push_exp("9XYZ_B", "P22222", &res_b, &frame_b, &s3di_b, Some(210), 2)?;

    pw.finish(p3d_path)?;
    Ok(Arc::new(StructureVaultReader::open(
        LocalP3dMmapStorage::open(p3d_path)?,
    )?))
}

#[test]
fn test_p3djoin_v10_rescues_truncated_heteromer_and_identifies_cluster_compartments()
-> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let seq_b = "GVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYY";
    let p3d_path = tmp.path().join("trunc_heteromer.p3d");
    let p3d = build_truncated_heteromer_p3d_fixture(&p3d_path, seq_a, seq_b)?;

    // UniRef100-only vault with 2 clusters (P11111 = Cytoplasm, P22222 = Secreted in .reference/uniprot_sprot.dat).
    let sto = format!(
        "# STOCKHOLM 1.0\n\
         #=GF ID SubA\n\
         #=GF AC PF91001.1\n\
         UniRef100_P11111 {seq_a}\n\
         //\n\
         # STOCKHOLM 1.0\n\
         #=GF ID SubB\n\
         #=GF AC PF91002.1\n\
         UniRef100_P22222 {seq_b}\n\
         //\n"
    );
    let pv_path = tmp.path().join("uniref_hetero.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c))?;
    vw.finish(&pv_path)?;

    let ref_dir = tmp.path().join(".reference");
    std::fs::create_dir_all(&ref_dir)?;
    std::fs::write(
        ref_dir.join("uniprot_sprot.dat"),
        "ID   SUBA_HUMAN              Reviewed;         60 AA.\n\
         AC   P11111;\n\
         CC   -!- SUBCELLULAR LOCATION: Cytoplasm.\n\
         //\n\
         ID   SUBB_HUMAN              Reviewed;         60 AA.\n\
         AC   P22222;\n\
         CC   -!- SUBCELLULAR LOCATION: Secreted.\n\
         //\n",
    )?;

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path)?)?);
    let svc = VaultService::new(reader).with_structure_vault(p3d);
    let stats = svc
        .rebuild_and_save_p3d_join_sidecar()?
        .expect("v10 sidecar stats");
    assert_eq!(stats.cluster_pdb_clusters, 2);
    assert_eq!(stats.cluster_compartment_clusters, 2);

    // Query with slightly mutated sequences (still >= 85% identity, so BySeqHash doesn't match directly!)
    let mut q_a = seq_a.as_bytes().to_vec();
    q_a[0] = b'A';
    q_a[1] = b'A';
    let mut q_b = seq_b.as_bytes().to_vec();
    q_b[0] = b'A';
    q_b[1] = b'A';
    let fasta = format!(
        ">qA\n{}\n>qB\n{}\n",
        String::from_utf8(q_a)?,
        String::from_utf8(q_b)?
    );
    let mut query = ConstructAuditQuery::new(&fasta);
    query.vault_name = Some("uniref_hetero.pvault");
    let report = svc.audit_construct(&query)?;

    assert_eq!(
        report.novelty_status,
        ConstructNoveltyStatus::AlreadySolved,
        "Expected .p3djoin v10 cluster->PDB intersection to rescue 9XYZ past 22-monomer truncation; assemblies={:?}",
        report.shared_pdb_assemblies
    );
    assert!(
        report
            .shared_pdb_assemblies
            .iter()
            .any(|a| a.pdb_id.eq_ignore_ascii_case("9XYZ") && a.subunit_mappings.len() == 2),
        "Expected 9XYZ with 2/2 subunit mappings, got {:?}",
        report.shared_pdb_assemblies
    );
    assert_eq!(report.chains[0].compartment_hints, vec!["intracellular"]);
    assert_eq!(report.chains[1].compartment_hints, vec!["secreted"]);
    // Verified 2/2 experimental PDB co-complex 9XYZ (>= 80% subunit identity) bridges the
    // intracellular + secreted pair, downgrading MULTIMER_COMPARTMENT_CONFLICT from Error to Info
    // and preserving `compartment_conflict == false` (Wave 7 Lane 1B 2D decision table).
    assert!(
        !report.compartment_conflict,
        "Verified 2/2 experimental PDB co-complex 9XYZ must downgrade compartment_conflict to false!"
    );
    let conflict_diag = report
        .all_diagnostics()
        .into_iter()
        .find(|d| d.code.as_str() == "MULTIMER_COMPARTMENT_CONFLICT")
        .expect("MULTIMER_COMPARTMENT_CONFLICT diagnostic");
    assert_eq!(
        conflict_diag.severity,
        ConstructDiagnosticSeverity::Info,
        "Verified co-complex must downgrade MULTIMER_COMPARTMENT_CONFLICT to Info: {conflict_diag:?}"
    );
    assert!(
        conflict_diag.message.contains("intracellular: chain #1")
            && conflict_diag
                .message
                .contains("secreted/extracellular: chain #2")
            && conflict_diag.message.contains("9XYZ"),
        "Expected intracellular #1, secreted #2, and verified PDB 9XYZ in prose: {}",
        conflict_diag.message
    );
    assert!(
        crate::check_report_coherence(&report).is_empty(),
        "Verified co-complex report must satisfy check_report_coherence: {:?}",
        crate::check_report_coherence(&report)
    );
    Ok(())
}

#[test]
fn wave5a_self_attributing_complex_diagnostics_embed_sorted_capped_chain_ids() {
    use super::super::chain_eval::ComplexStoichiometryKind;
    use super::super::diagnostics::complex_buffer::{
        build_complex_colysis_ph_diagnostic, format_offending_chain_ids,
    };
    use pvault_core::biophysics::{
        ComplexSubunitTitrationInput, IsoelectricBufferAuditDto, evaluate_isoelectric_buffer_audit,
    };

    // 1. Canonical offending chain-ID formatter: ascending, deduplicated, capped at 8 + (+N more)
    assert_eq!(format_offending_chain_ids(&[]), "");
    assert_eq!(format_offending_chain_ids(&[0]), "");
    assert_eq!(format_offending_chain_ids(&[3]), "chain #3");
    assert_eq!(
        format_offending_chain_ids(&[5, 2, 5, 1]),
        "chains #1, #2, #5"
    );
    assert_eq!(
        format_offending_chain_ids(&[12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]),
        "chains #1, #2, #3, #4, #5, #6, #7, #8 (+4 more)"
    );

    // 2. Complex buffer pH conflict (JointSafeWindow): 12 subunits crashing at pH 7.40
    let neutral_seq: Vec<Residue> = "MAAAAKAAADAAAHAAAKAAADAAAHAAAA"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let neutral_buf = evaluate_isoelectric_buffer_audit(&neutral_seq);
    assert!(
        neutral_buf.in_precipitation_zone,
        "Synthetic neutral subunit must crash at pH 7.40"
    );
    let twelve_subunits: Vec<ComplexSubunitTitrationInput> = (1..=12usize)
        .map(|cid| ComplexSubunitTitrationInput::from_buffer_audit(cid, neutral_buf))
        .collect();
    let diag_12 = build_complex_colysis_ph_diagnostic(
        12,
        &twelve_subunits,
        ComplexStoichiometryKind::Heteromer,
    );
    assert_eq!(diag_12.code.as_str(), "COMPLEX_BUFFER_PH_CONFLICT");
    assert!(
        diag_12
            .message
            .contains("chains #1, #2, #3, #4, #5, #6, #7, #8 (+4 more)"),
        "Expected capped offending chain IDs in COMPLEX_BUFFER_PH_CONFLICT: {}",
        diag_12.message
    );

    // 3. Narrow co-lysis window (`COMPLEX_BUFFER_PH_NARROW_WINDOW`) embeds crashing chain IDs
    let mk_synthetic_buf = |pi: f32, curve: [f32; 17]| IsoelectricBufferAuditDto {
        in_precipitation_zone: (7.4 - pi).abs() <= 0.50 || curve[8].abs() < 1.5,
        active_pi: pi,
        non_titratable_cys_masked: 0,
        net_charge_ph74: curve[8],
        charge_mes_ph60: curve[2],
        charge_epps_ph85: curve[12],
        n_to_c_charge_dipole_1d: 0.0,
        recommended_acidic_buffer: None,
        recommended_acidic_charge: None,
        recommended_basic_buffer: None,
        recommended_basic_charge: None,
        charge_curve_ph55_95: Some(curve),
    };
    // Subunit #2 crashes on pH 6.00..=7.70 (safe >= 7.75); Subunit #5 crashes on pH >= 8.05
    // -> exact 6-point (0.25 pH: 7.75..=8.00) narrow safe window (`>= 5` and `< 9` grid points).
    let mut curve_a = [-4.0f32; 17];
    curve_a[0..=8].fill(0.5);
    let mut curve_b = [4.0f32; 17];
    curve_b[11..=16].fill(0.5);
    let narrow_subunits = vec![
        ComplexSubunitTitrationInput::from_buffer_audit(2, mk_synthetic_buf(7.20, curve_a)),
        ComplexSubunitTitrationInput::from_buffer_audit(5, mk_synthetic_buf(8.55, curve_b)),
    ];
    let narrow_diag = build_complex_colysis_ph_diagnostic(
        2,
        &narrow_subunits,
        ComplexStoichiometryKind::Heteromer,
    );
    assert_eq!(narrow_diag.code.as_str(), "COMPLEX_BUFFER_PH_NARROW_WINDOW");
    assert!(
        narrow_diag.message.contains("chain #2"),
        "Expected offending chain #2 in COMPLEX_BUFFER_PH_NARROW_WINDOW: {}",
        narrow_diag.message
    );

    // 4. NoJointSafeWindow embeds offending chain IDs immediately after the preserved >= 0.40 prefix
    let flat_crash = mk_synthetic_buf(7.40, [0.25f32; 17]);
    let no_win_subunits = vec![
        ComplexSubunitTitrationInput::from_buffer_audit(3, flat_crash),
        ComplexSubunitTitrationInput::from_buffer_audit(7, flat_crash),
    ];
    let no_win_diag = build_complex_colysis_ph_diagnostic(
        2,
        &no_win_subunits,
        ComplexStoichiometryKind::Heteromer,
    );
    assert_eq!(no_win_diag.code.as_str(), "COMPLEX_BUFFER_PH_CONFLICT");
    assert!(
        no_win_diag
            .message
            .starts_with("No contiguous >= 0.40 pH co-lysis window in pH 6.00..=8.50"),
        "Expected canonical prefix: {}",
        no_win_diag.message
    );
    assert!(
        no_win_diag.message.contains("chains #3, #7"),
        "Expected offending chains #3, #7 in NoJointSafeWindow: {}",
        no_win_diag.message
    );
}
