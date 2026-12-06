//! Wave 3 regression tests covering Pillar B (AFDB `pLDDT` + `NonGlobularExtended` disorder
//! overlay), Pillar C (construct-span-scoped multi-PDB standalone oligomer consensus), Pillar D
//! (fail-closed `> 3.50 Å` sidechain resolution guard + `INV-1B-5` parity + single `SURFACE_3D_SKIPPED`),
//! and Requirement 4 (unified holo cofactor multi-PDB chemical-family consensus SSOT).

use super::fixtures::{
    TestDiagFixtureSpec, TestP3dChainSpec, TestP3dChainSpecExt, TestVaultHandle, assert_no_code,
    audit_fasta, find_code, make_minimal_chain_dto, synthesize_compact_globular_backbone,
};
use super::surface_cys_cofactors::{build_service_with_entries, holo_exp_entry, plain_exp_entry};
use crate::chain_eval::{
    ChainBiologyClass, CladeEvalOutcome, FitnessEvalOutcome, InterchainDisulfideCoverage,
    SurfaceCysEval, SurfaceCysEvalContext, UnmodeledSecretedCysGuard,
};
use crate::dto::ChainSurfaceAuditDto;
use crate::projection::AtomConstructProjection;
use crate::structural_model::{
    ChainStructuralModel, Domain3dModality, DomainResidueMap, DomainTopologySpan, LowResGuardScope,
    ProjectedDomain3d, SidechainGuardState,
};
use crate::surface_and_rescue::AfdbDisorderTrack;
use crate::{AuditIssueCode, AuditPassCode, AuditSkippedCode};
use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, synthesize_ideal_backbone};
use pvault_core::biophysics::ConstructCompartmentIntent;
use pvault_core::types::{
    CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1, CofactorCode, Construct,
    ConstructSpan1, P3D_NO_ASSEMBLY_ENTRY, P3dChainId, RawChainAssemblyMeta, RawRefSeqSegment,
    Residue, SequenceTermini, StructureSource, TopologyMode,
};
use pvault_ingest::parse_stockholm_stream;
use pvault_query::reader::VaultReader;
use pvault_query::service::VaultService;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    EnsembleResolutionSource, LocalP3dMmapStorage, P3dChainInput, ResolvedSequenceEnsemble3D,
    StoredEnsemble3D, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::writer::VaultWriter;
use std::io::Cursor;
use std::num::NonZeroU16;
use std::sync::Arc;

fn parse_res(seq: &str) -> Vec<Residue> {
    seq.bytes()
        .map(|b| Residue::from_ascii(b).expect("valid residue"))
        .collect()
}

fn make_straight_helix_atoms(seq: &[Residue]) -> Vec<BackboneResidueAtoms> {
    let pi = std::f32::consts::PI;
    let angles = vec![(-60.0_f32.to_radians(), -45.0_f32.to_radians(), pi); seq.len()];
    synthesize_ideal_backbone(seq, &angles)
}

fn make_precomputed_with_quality(
    cid: u32,
    acc: &str,
    src: StructureSource,
    res_a: Option<f32>,
    seq: &[Residue],
    atoms: Vec<BackboneResidueAtoms>,
    quality_q: Vec<u8>,
) -> Arc<PrecomputedCluster3d> {
    let resolved = ResolvedSequenceEnsemble3D {
        source: EnsembleResolutionSource::LinkedStructureVault {
            chain_id: P3dChainId::new(cid).expect("cid"),
        },
        structure_source: Some(src),
        license: None,
        chain_residues: seq.to_vec(),
        ensemble: StoredEnsemble3D {
            state0: AnchoredTorsionFrame {
                anchors: Vec::new(),
                anchor_residues: Vec::new(),
                gap_runs: Vec::new(),
                torsions: Vec::new(),
                chi_offsets: Vec::new(),
                chi_slab: Vec::new(),
                bond_residuals: Vec::new(),
                quality_q,
            },
            variant_deltas: Vec::new(),
        },
        states_3di: None,
        span: None,
        full_chain_len: u16::try_from(seq.len()).ok(),
        termini: SequenceTermini::NONE,
        ref_segments: Vec::new(),
        seqres_n_lead: 0,
        seqres_c_tail: 0,
        mean_plddt: None,
        mean_b_factor: None,
        resolution_angstroms: res_a,
        primary_accession: Some(acc.to_owned()),
        secondary_accession: None,
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    };
    Arc::new(PrecomputedCluster3d::new(seq.to_vec(), resolved, atoms))
}

fn make_domain_model(
    seq: &[Residue],
    template: Arc<PrecomputedCluster3d>,
    afdb_disorder_track: Option<AfdbDisorderTrack>,
    is_heteromeric_assembly1: bool,
) -> ChainStructuralModel {
    let len = seq.len();
    let len_u16 = u16::try_from(len).expect("u16");
    let modality = Domain3dModality::classify(&template, is_heteromeric_assembly1);
    let dom = ProjectedDomain3d {
        topology: DomainTopologySpan::Contiguous(
            ConstructSpan1::from_raw_1based(1, len_u16).expect("span"),
        ),
        residue_map: DomainResidueMap::identity(len),
        template: Arc::clone(&template),
        projection: AtomConstructProjection::<Construct>::identity(len),
        vetted_cofactor_contacts:
            crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::default(),
        verified_cofactor_spans: Vec::new(),
        direct_fes_cys_construct_indices: Vec::new(),
        provenance_segments: Vec::new(),
        per_res_hse: Vec::new(),
        modality,
        afdb_disorder_track,
    };
    ChainStructuralModel {
        primary_template: Some(template),
        domains: vec![dom],
        surface_audit: Some(ChainSurfaceAuditDto::default()),
        ..ChainStructuralModel::default()
    }
}

#[test]
fn wave3_pillar_b_afdb_disorder_overlay_nmr_and_non_globular_extended() {
    let seq = parse_res(&"AEKLAEKLQR".repeat(12)); // 120 aa
    let len = seq.len();
    let straight_atoms = make_straight_helix_atoms(&seq);
    let compact_atoms = synthesize_compact_globular_backbone(&seq);

    // 1. NonGlobularExtended predicted chain (like α-synuclein AF-P37840-F1): residues 60..120
    // with pLDDT = 62 (< 70, >= 50) MUST be marked unmodeled under Piovesan et al. (2022).
    let mut q_non_glob = vec![85u8; len];
    q_non_glob[60..].fill(62);
    let pred_ext = make_precomputed_with_quality(
        1,
        "AF-EXT-F1",
        StructureSource::AfdbSwissProt,
        None,
        &seq,
        straight_atoms.clone(),
        q_non_glob.clone(),
    );
    let model_ext = make_domain_model(&seq, Arc::clone(&pred_ext), None, false);
    let spans_ext = model_ext.compute_unmodeled_3d_spans(len);
    assert_eq!(
        spans_ext,
        vec![ConstructSpan1::from_raw_1based(61, 120).expect("span")],
        "NonGlobularExtended predicted chain must flag pLDDT < 70 tail as unmodeled"
    );

    // 2. GlobularCompact predicted chain with identical pLDDT = 62 tail MUST keep canonical
    // Jumper et al. (2021) pLDDT < 50 cutoff (zero false disorder on globular loops).
    let pred_glob = make_precomputed_with_quality(
        2,
        "AF-GLOB-F1",
        StructureSource::AfdbSwissProt,
        None,
        &seq,
        compact_atoms,
        q_non_glob,
    );
    let model_glob = make_domain_model(&seq, pred_glob, None, false);
    assert!(
        model_glob.compute_unmodeled_3d_spans(len).is_empty(),
        "GlobularCompact predicted chain must preserve canonical pLDDT < 50 cutoff"
    );

    // 3. NMR template (`res == None`, like SDS-micelle α-synuclein `1XQ8_A`) cross-checked with
    // `afdb_disorder_track` (`NonGlobularExtended`) must surface the pLDDT < 70 IDR span!
    let nmr_ext = make_precomputed_with_quality(
        3,
        "1XQ8_A",
        StructureSource::WwPdb,
        None,
        &seq,
        straight_atoms,
        vec![0u8; len],
    );
    let afdb_track = AfdbDisorderTrack {
        p3d: pred_ext,
        projection: AtomConstructProjection::<Construct>::identity(len),
    };
    let model_nmr = make_domain_model(&seq, nmr_ext, Some(afdb_track), false);
    assert_eq!(
        model_nmr.compute_unmodeled_3d_spans(len),
        vec![ConstructSpan1::from_raw_1based(61, 120).expect("span")],
        "NMR template must cross-check afdb_disorder_track for intrinsic disorder"
    );
}

fn asm_standalone(copies: u16) -> RawChainAssemblyMeta {
    RawChainAssemblyMeta {
        assembly1_homomer_copies: copies,
        assembly1_total_chains: copies,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    }
}

struct RefAsmEntry {
    chain: P3dChainInput,
    asm: RawChainAssemblyMeta,
    ref_segments: Vec<RawRefSeqSegment>,
}

fn build_service_with_ref_entries(sto: &str, chains: Vec<RefAsmEntry>) -> TestVaultHandle {
    let tmp = tempfile::tempdir().expect("tempdir");
    let pv_path = tmp.path().join("w3_olig.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c)).expect("sto");
    vw.finish(&pv_path).expect("finish pv");
    let reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path).expect("mmap")).expect("open"));
    let p3d_path = tmp.path().join("w3_olig.p3d");
    let mut pw = StructureVaultWriter::new();
    for item in chains {
        let mut prep = StructureVaultWriter::prepare_chain_input(item.chain)
            .expect("prep")
            .with_assembly_entry(item.asm, P3D_NO_ASSEMBLY_ENTRY);
        if !item.ref_segments.is_empty() {
            prep = prep.with_ref_segments(item.ref_segments);
        }
        pw.add_prepared_chain(prep).expect("add prepared");
    }
    pw.finish(&p3d_path).expect("finish p3d");
    let p3d = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("p3d open"),
    );
    TestVaultHandle {
        _tmp: tmp,
        service: VaultService::new(reader).with_structure_vault(p3d),
    }
}

#[test]
fn wave3_pillar_c_multi_pdb_standalone_oligomer_consensus_and_domain_scoping() {
    let dom_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKR";
    let dom_b = "GPEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSK";
    let dom_c = "KTVQELKDRFAGLPEVIKQALENAGVSVEQLKQIAQDLKNRPLSDVIKQFLENAGLSVEQLKQIAQDLKNRPLSDVIK";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID OligMonoFam\nP70001 {dom_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID OligDimFam\nP70002 {dom_b}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID MultiDomOlig\nP70003 {dom_c}\n//\n"
    );

    let mk_asm_entry = |acc: &str, sec: &str, seq: &str, res: f32, copies: u16| RefAsmEntry {
        chain: TestP3dChainSpec::new(acc, seq)
            .secondary(sec)
            .resolution(res)
            .build(),
        asm: asm_standalone(copies),
        ref_segments: Vec::new(),
    };

    // Case 1 (P70001): 1 dimer PDB (with 4 ASU chains!) vs 3 standalone monomer PDBs ->
    // per-PDB deduplication yields 1/4 dimer (< majority) -> VETOED (no false oligomer info).
    let mut entries = vec![
        mk_asm_entry("1DIM_A", "P70001", dom_a, 1.40, 2),
        mk_asm_entry("1DIM_B", "P70001", dom_a, 1.40, 2),
        mk_asm_entry("1DIM_C", "P70001", dom_a, 1.40, 2),
        mk_asm_entry("1DIM_D", "P70001", dom_a, 1.40, 2),
        mk_asm_entry("2MON_A", "P70001", dom_a, 1.80, 1),
        mk_asm_entry("3MON_A", "P70001", dom_a, 1.90, 1),
        mk_asm_entry("4MON_A", "P70001", dom_a, 2.00, 1),
    ];

    // Case 2 (P70002): 3 standalone homodimer PDBs vs 1 monomer PDB -> 3/4 strict majority ->
    // emits PDB_NATIVE_HOMOOLIGOMER_INFO with matching modal dimer representative & "3/4".
    entries.extend([
        mk_asm_entry("5MON_A", "P70002", dom_b, 1.30, 1),
        mk_asm_entry("6DIM_A", "P70002", dom_b, 1.50, 2),
        mk_asm_entry("7DIM_A", "P70002", dom_b, 1.60, 2),
        mk_asm_entry("8DIM_A", "P70002", dom_b, 1.70, 2),
    ]);

    // Case 3 (P70003): multi-domain accession — 3 monomeric Domain-A PDBs (ref 1..len) MUST NOT
    // veto 1 submitted homotetrameric Domain-B PDB (ref 201..201+len-1).
    let acc_bytes = RawRefSeqSegment::encode_ref_accession("P70003").expect("acc");
    let mk_ref_entry = |acc: &str, seq: &str, ref_start: u16, copies: u16| {
        let slen = u16::try_from(seq.len()).expect("len");
        RefAsmEntry {
            chain: TestP3dChainSpec::new(acc, seq)
                .secondary("P70003")
                .resolution(1.70)
                .build(),
            asm: asm_standalone(copies),
            ref_segments: vec![RawRefSeqSegment {
                chain_atom_start: 0,
                chain_atom_end: slen,
                ref_start_1based: ref_start,
                ref_end_1based: ref_start + slen - 1,
                ref_accession: acc_bytes,
                flags: 1,
                reserved: [0; 7],
            }],
        }
    };
    entries.extend([
        mk_ref_entry("9DA1_A", dom_a, 1, 1),
        mk_ref_entry("9DA2_A", dom_a, 1, 1),
        mk_ref_entry("9DA3_A", dom_a, 1, 1),
        mk_ref_entry("9DB1_A", dom_c, 201, 4),
    ]);

    let h = build_service_with_ref_entries(&sto, entries);

    let rep_mono = audit_fasta(&h.service, &format!(">P70001\n{dom_a}\n"));
    assert_no_code(
        &rep_mono.all_diagnostics(),
        AuditIssueCode::PdbNativeHomooligomerInfo,
        "3/4 standalone monomer PDBs must veto minority 4-chain-ASU dimer 1DIM",
    );

    let rep_dim = audit_fasta(&h.service, &format!(">P70002\n{dom_b}\n"));
    let dim_diags = rep_dim.all_diagnostics();
    let dim_info = find_code(&dim_diags, AuditIssueCode::PdbNativeHomooligomerInfo)
        .expect("3/4 standalone homodimer majority must emit PDB_NATIVE_HOMOOLIGOMER_INFO");
    assert!(
        dim_info
            .message
            .contains("3/4 standalone experimental PDB entries")
            && dim_info.message.contains("6DIM_A"),
        "consensus message must cite 3/4 ratio and matching modal dimer rep 6DIM_A: {}",
        dim_info.message
    );

    let rep_dom_b = audit_fasta(&h.service, &format!(">P70003_DomB\n{dom_c}\n"));
    let dom_b_diags = rep_dom_b.all_diagnostics();
    let tet_info = find_code(&dom_b_diags, AuditIssueCode::PdbNativeHomooligomerInfo)
        .expect("Domain-A monomers must not veto homotetrameric Domain-B");
    assert!(
        tet_info.message.contains("homotetramer") && tet_info.message.contains("9DB1_A"),
        "Domain-B must report homotetramer 9DB1_A: {}",
        tet_info.message
    );
}

#[test]
fn wave3_pillar_d_low_res_sidechain_guard_parity_and_single_skipped_emission() {
    // 1. Secreted chain with 1 modeled Cys (odd count!) on a 4.60 Å low-res template:
    // exposed/buried free Cys cleared to 0, abstained_low_res_free_cys_count = 1 preserves INV-1B-5
    // parity (zero false ODD_CYSTEINE_COUNT_SECRETED), emits strictly ONE SURFACE_3D_SKIPPED
    // (even when paired with MultimerNoCoComplexTemplate), and emits ZERO Surface3dAndCysPass.
    let seq = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLICVQAPILSRVGDGTQDNLSG");
    let surf = ChainSurfaceAuditDto {
        folded_surface_residues_count: 40,
        template_accession: Some("6XRE_M".to_owned()),
        template_source: Some(StructureSource::WwPdb),
        ..ChainSurfaceAuditDto::default()
    };
    let eval = SurfaceCysEval::from_surface_audit_with_context(
        Some(&surf),
        &SurfaceCysEvalContext {
            intent: ConstructCompartmentIntent::Secreted,
            cofactors: &[],
            interchain_disulfide_coverage: InterchainDisulfideCoverage::MultimerNoCoComplexTemplate,
            expressed_residues: &seq,
            unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard::None,
            sidechain_guard: SidechainGuardState::LowResGuarded {
                scope: LowResGuardScope::AllDomains,
                abstained_free_cys: 1,
                worst_res_x100: NonZeroU16::new(460),
            },
        },
    );
    assert!(
        eval.evaluate_unmodeled_odd_cys_parity(ConstructCompartmentIntent::Secreted, 1)
            .is_none(),
        "INV-1B-5 parity must count abstained_low_res_free_cys_count inside accounted_3d_cys"
    );

    let mut chain = make_minimal_chain_dto(&seq);
    chain.header = "P04637_LOWRES".to_owned();
    chain.cys_count = 1;
    chain.surface_audit = Some(surf);
    chain.unmodeled_3d_spans = vec![ConstructSpan1::from_raw_1based(1, 50).expect("span")];
    let diags = TestDiagFixtureSpec::new(&chain)
        .intent(ConstructCompartmentIntent::Secreted)
        .biology(ChainBiologyClass::default())
        .post_sp_cys(1)
        .clade(CladeEvalOutcome::NoCluster)
        .fitness(FitnessEvalOutcome::NotApplicable)
        .surface_cys(eval)
        .emit();
    let skipped_surf: Vec<_> = diags
        .iter()
        .filter(|d| d.code == AuditSkippedCode::Surface3dSkipped)
        .collect();
    assert_eq!(
        skipped_surf.len(),
        1,
        "Must emit strictly ONE SURFACE_3D_SKIPPED (merging multimer clause): {diags:?}"
    );
    assert!(
        skipped_surf[0].message.contains("4.60 Å")
            && skipped_surf[0]
                .message
                .contains("inter-chain 3D disulfides"),
        "Merged SURFACE_3D_SKIPPED must report both 4.60 Å and multimer clause: {}",
        skipped_surf[0].message
    );
    assert_no_code(
        &diags,
        AuditPassCode::Surface3dAndCysPass,
        "SURFACE_3D_AND_CYS_PASS must be suppressed under AllLowResGuarded",
    );
    assert_no_code(
        &diags,
        AuditIssueCode::OddCysteineCountSecreted,
        "ODD_CYSTEINE_COUNT_SECRETED must not falsely fire when modeled Cys is low-res abstained",
    );
    assert!(
        find_code(&diags, AuditIssueCode::LongUnmodeledOrDisordered3d).is_some(),
        "Backbone unmodeled_3d_spans >= 50 aa must be preserved under low-res sidechain guard"
    );
}

#[test]
fn wave3_req4_unified_holo_consensus_vetoes_rare_hem_fad_adp_and_mn() {
    let seq_hsa = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let seq_cam = "MADQLTEEQIAEFKEAFSLFDKDGDGTITTKELGTVMRSLGQNPTEAELQDMINEVDADGNGTIDFPEFLTM";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID HsaHemFam\nP80001 {seq_hsa}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID CamAdpMnFam\nP80002 {seq_cam}\n//\n"
    );

    let mut hsa_primary = holo_exp_entry(
        "1N5U_A",
        Some("P80001"),
        seq_hsa,
        0,
        1.40,
        b"HEM",
        &[16, 17, 18],
    );
    hsa_primary
        .chain
        .bound_cofactors
        .push(CofactorCode::from_ascii_const(b"FAD"));
    let mut entries = vec![
        hsa_primary,
        plain_exp_entry("1AO6_A", Some("P80001"), seq_hsa, 0, 1.80),
        plain_exp_entry("1BM0_A", Some("P80001"), seq_hsa, 0, 1.90),
        plain_exp_entry("1E7I_A", Some("P80001"), seq_hsa, 0, 2.00),
        plain_exp_entry("1UOR_A", Some("P80001"), seq_hsa, 0, 2.10),
        plain_exp_entry("4K2C_A", Some("P80001"), seq_hsa, 0, 2.20),
    ];

    let mut cam_primary = holo_exp_entry(
        "9PCQ_A",
        Some("P80002"),
        seq_cam,
        0,
        1.50,
        b"ADP",
        &[10, 11, 12, 13],
    );
    cam_primary
        .chain
        .bound_cofactors
        .push(CofactorCode::from_ascii_const(b"MN"));
    entries.push(cam_primary);
    for i in 1..=11u32 {
        entries.push(plain_exp_entry(
            &format!("1C{i:02}_A"),
            Some("P80002"),
            seq_cam,
            0,
            1.80 + (i as f32) * 0.05,
        ));
    }

    let h = build_service_with_entries(&sto, &[], entries);

    let rep_hsa = audit_fasta(&h.service, &format!(">1N5U_A\n{seq_hsa}\n"));
    assert!(
        !rep_hsa
            .cofactors
            .iter()
            .any(|c| c.label == "HEM" || c.label == "FAD"),
        "1/6 (< 25%) HEM and FAD must be vetoed on primary template: {:?}",
        rep_hsa.cofactors
    );

    let rep_cam = audit_fasta(&h.service, &format!(">9PCQ_A\n{seq_cam}\n"));
    assert!(
        !rep_cam
            .cofactors
            .iter()
            .any(|c| c.label == "ADP" || c.label == "MN"),
        "1/12 (< 10%) ADP and (< 25%) MN must be vetoed on primary template: {:?}",
        rep_cam.cofactors
    );
}

#[test]
fn wave3_req4_unified_holo_consensus_keeps_pooled_gtp_family_across_analogs() {
    let seq_ras = "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYM";
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID RasGtpFam\nP80003 {seq_ras}\n//\n");
    let mut entries = Vec::new();
    for (acc, code, res) in [
        ("4OBE_A", b"GNP".as_slice(), 1.30),
        ("4OBF_A", b"GDP", 1.50),
        ("4OBG_A", b"GTP", 1.60),
    ] {
        entries.push(holo_exp_entry(
            acc,
            Some("P80003"),
            seq_ras,
            0,
            res,
            code,
            &[10, 11, 12, 13],
        ));
    }
    for i in 1..=3u32 {
        entries.push(plain_exp_entry(
            &format!("4OA{i}_A"),
            Some("P80003"),
            seq_ras,
            0,
            1.90,
        ));
    }

    let h = build_service_with_entries(&sto, &[], entries);
    let rep_ras = audit_fasta(&h.service, &format!(">4OBE_A\n{seq_ras}\n"));
    assert!(
        rep_ras
            .cofactors
            .iter()
            .any(|c| matches!(c.label.as_str(), "GNP" | "GDP" | "GTP")),
        "Chemical-family pooled GuanineNucleotide (3/6 = 50% >= 25%) must be retained: {:?}",
        rep_ras.cofactors
    );
}

#[test]
fn wave3_req4_stage3_sibling_recovery_requires_50pct_majority_rejects_25pct_minority() {
    let seq_min = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let seq_maj = "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYM";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID MinFam\nP81001 {seq_min}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID MajFam\nP81002 {seq_maj}\n//\n"
    );
    // Case 1 (P81001): 2/8 (25%) minority HEM siblings MUST NOT impute HEM onto apo primary `1A00_A`.
    let mut entries = vec![
        plain_exp_entry("1A00_A", Some("P81001"), seq_min, 0, 1.40),
        holo_exp_entry(
            "1H01_A",
            Some("P81001"),
            seq_min,
            0,
            1.60,
            b"HEM",
            &[16, 17, 18],
        ),
        holo_exp_entry(
            "1H02_A",
            Some("P81001"),
            seq_min,
            0,
            1.70,
            b"HEM",
            &[16, 17, 18],
        ),
    ];
    for i in 1..=5u32 {
        entries.push(plain_exp_entry(
            &format!("1A0{i}_A"),
            Some("P81001"),
            seq_min,
            0,
            1.80 + (i as f32) * 0.05,
        ));
    }
    // Case 2 (P81002): 4/8 (50%) pooled GuanineNucleotide siblings MUST recover onto apo `2A00_A`.
    entries.push(plain_exp_entry("2A00_A", Some("P81002"), seq_maj, 0, 1.40));
    for (acc, code) in [
        ("2G01_A", b"GNP".as_slice()),
        ("2G02_A", b"GDP"),
        ("2G03_A", b"GTP"),
        ("2G04_A", b"GCP"),
    ] {
        entries.push(holo_exp_entry(
            acc,
            Some("P81002"),
            seq_maj,
            0,
            1.60,
            code,
            &[10, 11, 12, 13],
        ));
    }
    for i in 1..=3u32 {
        entries.push(plain_exp_entry(
            &format!("2A0{i}_A"),
            Some("P81002"),
            seq_maj,
            0,
            1.90,
        ));
    }

    let h = build_service_with_entries(&sto, &[], entries);
    let rep_min = audit_fasta(&h.service, &format!(">1A00_A\n{seq_min}\n"));
    assert!(
        !rep_min.cofactors.iter().any(|c| c.label == "HEM"),
        "2/8 (25%) minority sibling HEM must NOT be imputed onto apo primary: {:?}",
        rep_min.cofactors
    );
    let rep_maj = audit_fasta(&h.service, &format!(">2A00_A\n{seq_maj}\n"));
    assert!(
        rep_maj
            .cofactors
            .iter()
            .any(|c| matches!(c.label.as_str(), "GNP" | "GDP" | "GTP" | "GCP")),
        "4/8 (50%) pooled GuanineNucleotide siblings must recover onto apo primary: {:?}",
        rep_maj.cofactors
    );
}

#[test]
fn wave3_req4_chimeric_fusion_bleed_excluded_and_multidomain_pocket_span_preserved() {
    let dom_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKR";
    let dom_b = "GPEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSK";
    let fusion_partner =
        "KTVQELKDRFAGLPEVIKQALENAGVSVEQLKQIAQDLKNRPLSDVIKQFLENAGLSVEQLKQIAQDLKNRPLSDVIK";
    let full_ab = format!("{dom_a}{dom_b}");
    let chim_seq = format!("{dom_a}{fusion_partner}");
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID ChimBleedFam\nP82001 {dom_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID MultiDomSpanFam\nP82002 {full_ab}\n//\n"
    );

    let acc1 = RawRefSeqSegment::encode_ref_accession("P82001").expect("acc1");
    let acc_part = RawRefSeqSegment::encode_ref_accession("P99998").expect("acc_part");
    let acc2 = RawRefSeqSegment::encode_ref_accession("P82002").expect("acc2");
    let len_a = u16::try_from(dom_a.len()).expect("len_a");
    let len_b = u16::try_from(dom_b.len()).expect("len_b");
    let len_p = u16::try_from(fusion_partner.len()).expect("len_p");
    let mk_seg = |acc: [u8; 16], s: u16, e: u16, rs: u16, re: u16, flags: u8| RawRefSeqSegment {
        chain_atom_start: s,
        chain_atom_end: e,
        ref_start_1based: rs,
        ref_end_1based: re,
        ref_accession: acc,
        flags,
        reserved: [0; 7],
    };

    // Case 1 (P82001): chimeric sibling binds HEM strictly on the fusion partner segment
    // (`len_a + 10..len_a + 12`), NOT on P82001 (`0..len_a`). Apo primary `3A00_A` MUST NOT
    // count those fusion-partner ligands as P82001 holo hits!
    let mut entries = vec![RefAsmEntry {
        chain: TestP3dChainSpec::new("3A00_A", dom_a)
            .secondary("P82001")
            .resolution(1.50)
            .build(),
        asm: asm_standalone(1),
        ref_segments: vec![mk_seg(acc1, 0, len_a, 1, len_a, 1)],
    }];
    for acc in ["3C01_A", "3C02_A"] {
        entries.push(RefAsmEntry {
            chain: TestP3dChainSpec::new(acc, &chim_seq)
                .secondary("P82001")
                .resolution(1.60)
                .cofactors(
                    vec![CofactorCode::from_ascii_const(b"HEM")],
                    vec![len_a + 10, len_a + 11, len_a + 12],
                )
                .build(),
            asm: asm_standalone(1),
            ref_segments: vec![
                mk_seg(acc1, 0, len_a, 1, len_a, 1),
                mk_seg(acc_part, len_a, len_a + len_p, 1, len_p, 0),
            ],
        });
    }

    // Case 2 (P82002): full-length primary `4F00_A` (`1..len_a+len_b`) binds HEM strictly in
    // Domain A (`16..18`), alongside 5 unrelated Domain-B-only apo PDBs (`len_a+1..len_a+len_b`).
    // Pocket-local `lig_span` (`16..18`) MUST NOT widen to full-chain span (`1..len_a+len_b`),
    // so Domain-B-only apo PDBs never inflate Domain A's denominator to 1/6 (< 25%)!
    entries.push(RefAsmEntry {
        chain: TestP3dChainSpec::new("4F00_A", &full_ab)
            .secondary("P82002")
            .resolution(1.50)
            .cofactors(
                vec![CofactorCode::from_ascii_const(b"HEM")],
                vec![16, 17, 18],
            )
            .build(),
        asm: asm_standalone(1),
        ref_segments: vec![mk_seg(acc2, 0, len_a + len_b, 1, len_a + len_b, 1)],
    });
    for i in 1..=5u32 {
        entries.push(RefAsmEntry {
            chain: TestP3dChainSpec::new(&format!("4B0{i}_A"), dom_b)
                .secondary("P82002")
                .resolution(1.70)
                .build(),
            asm: asm_standalone(1),
            ref_segments: vec![mk_seg(acc2, 0, len_b, len_a + 1, len_a + len_b, 1)],
        });
    }

    let h = build_service_with_ref_entries(&sto, entries);
    let rep_chim = audit_fasta(&h.service, &format!(">3A00_A\n{dom_a}\n"));
    assert!(
        !rep_chim.cofactors.iter().any(|c| c.label == "HEM"),
        "Fusion-partner-only HEM on chimeric sibling must not bleed into P82001: {:?}",
        rep_chim.cofactors
    );
    let rep_multi = audit_fasta(&h.service, &format!(">4F00_A\n{full_ab}\n"));
    assert!(
        rep_multi.cofactors.iter().any(|c| c.label == "HEM"),
        "Domain-B-only apo PDBs must not inflate Domain-A HEM denominator on full-length primary: {:?}",
        rep_multi.cofactors
    );
}

#[test]
fn wave3b_req1_domain3d_modality_exhaustive_capabilities_and_boundaries() {
    use crate::structural_model::{
        DisorderOverlayPolicy, DisulfideAuthority, ExpAtomicTier, SidechainAuthority,
    };
    use pvault_3d::GlobularFoldAuthority::{GlobularCompact, NonGlobularExtended};

    let m_300 = Domain3dModality::classify_with_fold(
        Some(StructureSource::WwPdb),
        Some(3.00),
        false,
        GlobularCompact,
    );
    assert_eq!(
        m_300,
        Domain3dModality::ExperimentalAtomic {
            tier: ExpAtomicTier::ApoNegativeCapable,
            heteromeric: false,
            fold: GlobularCompact,
        }
    );
    assert!(m_300.can_assert_apo_negative_cofactor());
    assert_eq!(m_300.sidechain_authority(), SidechainAuthority::FullAtomic);
    assert_eq!(
        m_300.disulfide_authority(),
        DisulfideAuthority::ExperimentalSgVerified
    );
    assert_eq!(
        m_300.disorder_overlay_policy(),
        DisorderOverlayPolicy::ExperimentalAtomicSelf
    );

    let m_320 = Domain3dModality::classify_with_fold(
        Some(StructureSource::WwPdb),
        Some(3.20),
        true,
        GlobularCompact,
    );
    assert!(!m_320.can_assert_apo_negative_cofactor());
    assert!(m_320.is_heteromeric_assembly1());
    assert_eq!(m_320.sidechain_authority(), SidechainAuthority::FullAtomic);
    assert_eq!(
        m_320.disorder_overlay_policy(),
        DisorderOverlayPolicy::ExperimentalCompactPreserveCore { afdb_floor: 50 }
    );

    let m_350 = Domain3dModality::classify_with_fold(
        Some(StructureSource::WwPdb),
        Some(3.50),
        false,
        GlobularCompact,
    );
    assert_eq!(m_350.sidechain_authority(), SidechainAuthority::FullAtomic);

    let m_351 = Domain3dModality::classify_with_fold(
        Some(StructureSource::WwPdb),
        Some(3.51),
        false,
        GlobularCompact,
    );
    assert_eq!(
        m_351.sidechain_authority(),
        SidechainAuthority::AbstainLowRes
    );

    let m_nmr_ext = Domain3dModality::classify_with_fold(
        Some(StructureSource::WwPdb),
        Some(f32::NAN),
        true,
        NonGlobularExtended,
    );
    assert_eq!(
        m_nmr_ext,
        Domain3dModality::ExperimentalNmrExtended { heteromeric: true }
    );
    assert_eq!(
        m_nmr_ext.disorder_overlay_policy(),
        DisorderOverlayPolicy::DeferToAfdb { afdb_floor: 70 }
    );
    assert_eq!(m_nmr_ext.with_verified_disulfide_pairs(1), m_nmr_ext);
    let m_nmr_promoted = m_nmr_ext.with_verified_disulfide_pairs(2);
    assert_eq!(
        m_nmr_promoted,
        Domain3dModality::ExperimentalNmrCompact { heteromeric: true }
    );
    assert!(m_nmr_promoted.is_heteromeric_assembly1());
    assert_eq!(m_nmr_promoted.fold_authority(), GlobularCompact);
    assert_eq!(
        m_nmr_promoted.disorder_overlay_policy(),
        DisorderOverlayPolicy::ExperimentalCompactPreserveCore { afdb_floor: 50 }
    );

    let m_pred = Domain3dModality::classify_with_fold(
        Some(StructureSource::AfdbSwissProt),
        None,
        false,
        NonGlobularExtended,
    );
    assert_eq!(
        m_pred.disulfide_authority(),
        DisulfideAuthority::ApoPredictedMaskZnfPfam
    );
    assert_eq!(
        m_pred.disorder_overlay_policy(),
        DisorderOverlayPolicy::PredictedSelf { floor: 70 }
    );
}

#[test]
fn wave3b_req2_nmr_compact_disulfide_core_preserved_under_non_globular_precursor_afdb() {
    // Models Insulin 2KQP_A (NMR, 3 disulfides, mature core aa 25..=110) paired with full-length
    // precursor AF-P01308-F1 (NonGlobularExtended with pLDDT 58 on folded A/B chains and 38 on SP/C).
    let seq = parse_res(&"AEKLAEKLQR".repeat(11)); // 110 aa
    let len = seq.len();
    let straight_atoms = make_straight_helix_atoms(&seq);
    let mut afdb_q = vec![38u8; len];
    afdb_q[24..54].fill(60); // B-chain: 50 <= pLDDT < 70
    afdb_q[89..110].fill(58); // A-chain: 50 <= pLDDT < 70
    let afdb_p3d = make_precomputed_with_quality(
        10,
        "AF-P01308-F1",
        StructureSource::AfdbSwissProt,
        None,
        &seq,
        straight_atoms.clone(),
        afdb_q,
    );
    let nmr_p3d = make_precomputed_with_quality(
        11,
        "2KQP_A",
        StructureSource::WwPdb,
        None,
        &seq,
        straight_atoms,
        vec![0u8; len],
    );
    let mut model = make_domain_model(
        &seq,
        nmr_p3d,
        Some(AfdbDisorderTrack {
            p3d: afdb_p3d,
            projection: AtomConstructProjection::<Construct>::identity(len),
        }),
        false,
    );
    // Promote NMR modality via >= 2 verified covalent disulfides (3 disulfides on Insulin).
    model.domains[0].modality = model.domains[0].modality.with_verified_disulfide_pairs(3);
    let spans = model.compute_unmodeled_3d_spans(len);
    assert_eq!(
        spans,
        vec![
            ConstructSpan1::from_raw_1based(1, 24).expect("sp"),
            ConstructSpan1::from_raw_1based(55, 89).expect("c-pep"),
        ],
        "ExperimentalNmrCompact must preserve folded A/B chains (pLDDT 58-60) under NonGlobularExtended precursor AFDB: {spans:?}"
    );
}

fn run_apo_znf_eval_fixture(
    source: StructureSource,
    res_a: Option<f32>,
    residues: &[Residue],
    atoms: &[BackboneResidueAtoms],
) -> crate::surface_and_rescue::UnifiedDomain3dOutcome {
    use crate::linkers_orthologs::LabeledDomainSpan;
    use crate::structural_model::{
        AdmittedChainDomains, AdmittedDomainTemplate, TemplateCoverKind,
    };
    use crate::surface_and_rescue::{
        PdomCompletenessContext, PrecomputedChainSpineCore, UnifiedDomain3dEvalInput,
    };
    use pvault_core::biophysics::{
        CleavageEvalOptions, compute_soluble_core_crop,
        evaluate_cleavage_and_mature_profile_with_options,
    };
    use pvault_core::types::PolypeptideSlice;

    let acc = if source.is_experimental() {
        "1ZNF_A"
    } else {
        "AF-P35637-F1"
    };
    let p3d = make_precomputed_with_quality(
        20,
        acc,
        source,
        res_a,
        residues,
        atoms.to_vec(),
        vec![88u8; residues.len()],
    );
    let poly = PolypeptideSlice::full_length(residues);
    let crop = compute_soluble_core_crop(poly);
    let cleavage = evaluate_cleavage_and_mature_profile_with_options(
        poly,
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    let mut spine = crate::chain_eval::PrecomputedChainSpine::empty_short_circuit(residues.len());
    spine.pre_resolved_3d = Some(Arc::clone(&p3d));
    spine.core = PrecomputedChainSpineCore::build(poly, Some(p3d.as_ref()));
    let seq_str: String = residues.iter().map(|r| r.to_char()).collect();
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID Znf\nZNF/1-{} {seq_str}\n//\n",
        residues.len()
    );
    let h = super::fixtures::open_sto_vault(&sto);
    let audit = crate::AuditSvc(&h.service);
    let mut mpnn_cache = crate::chain_eval::mpnn::ChainMpnnCache::default();
    let dom = AdmittedDomainTemplate {
        topology: DomainTopologySpan::Contiguous(
            ConstructSpan1::from_raw_1based(1, u16::try_from(residues.len()).expect("u16"))
                .expect("span"),
        ),
        residue_map: DomainResidueMap::identity(residues.len()),
        modality: Domain3dModality::classify(&p3d, false),
        p3d,
        afdb_disorder_track: None,
        proj: AtomConstructProjection::identity(residues.len()),
        provenance_segments: Vec::new(),
        evo: None,
        holo: None,
        from_primary_spine: true,
        surface_eligible: true,
    };
    let pdom_spans = [LabeledDomainSpan {
        span: ConstructSpan1::from_raw_1based(1, 55).expect("znf span"),
        family_name: Some("PF00641.22 (zf-RanBP)".to_owned()),
        canonical_len_bounds: None,
    }];
    audit.evaluate_chain_domains_surface_and_rescue(
        AdmittedChainDomains {
            cover_kind: TemplateCoverKind::SingleSpine,
            domains: vec![dom],
        },
        &UnifiedDomain3dEvalInput {
            construct_slice: poly,
            intent: ConstructCompartmentIntent::Cytosolic,
            spine: &spine,
            cargo_cleavage_profile: &cleavage,
            topology_spans: &crop.topology_spans,
            signal_peptide_cleavage_pos: crop.signal_peptide_cleavage_pos,
            has_signal_peptide: false,
            labeled_domains: &pdom_spans,
            pdom: PdomCompletenessContext::default(),
            resolved_3d_mask: pvault_core::types::FrameMask::from_vec(vec![true; residues.len()]),
            single_track_fold_authority: None,
            suite: crate::chain_eval::AuditSuiteRequest::default(),
        },
        &mut mpnn_cache,
    )
}

#[test]
fn wave3b_req3_apo_afdb_znf_3d_gated_masking_monotonicity_and_experimental_separation() {
    let mut seq = parse_res(&"AEKLQRAEKL".repeat(7));
    // Non-PROSITE spacing inside PF00641 (`zf-RanBP`, 10..42) plus a distant non-coordinating Cys46.
    for &idx in &[10usize, 18, 26, 34, 45] {
        seq[idx] = Residue::C;
    }
    let mut atoms = synthesize_compact_globular_backbone(&seq);
    // Converging Cα→Cβ pair at (10, 26) (`d(Cβ)=3.80 Å`, `d(Cα)=6.20 Å`) + 2 nearby cage donors
    // within `10.5 Å` (no PROSITE knuckle; apo-AFDB PF00641 mask suppresses the false disulfide,
    // while an experimental PDB preserves the disulfide).
    atoms[10].ca = [-3.1, 0.0, 0.0];
    atoms[10].cb = [-1.9, 0.0, 0.0];
    atoms[26].ca = [3.1, 0.0, 0.0];
    atoms[26].cb = [1.9, 0.0, 0.0];
    atoms[18].ca = [0.0, 5.2, 0.0];
    atoms[18].cb = [0.0, 4.0, 0.0];
    atoms[34].ca = [0.0, 0.0, 5.2];
    atoms[34].cb = [0.0, 0.0, 4.0];
    atoms[45].ca = [30.0, 30.0, 30.0];
    atoms[45].cb = [31.2, 30.0, 30.0];

    let apo_out = run_apo_znf_eval_fixture(StructureSource::AfdbSwissProt, None, &seq, &atoms);
    let apo_surf = apo_out.structural_model.surface_audit.expect("apo surf");
    assert_eq!(apo_surf.disulfide_pairs_total_count, 0);
    assert!(
        apo_out
            .structural_model
            .disulfide_bonded_cys_1based
            .is_empty()
    );
    assert_eq!(apo_surf.metal_coordinated_cysteines_count, 4);
    assert!(
        apo_surf
            .exposed_free_cysteines
            .iter()
            .any(|c| c.residue_1based.get() == 46)
            || apo_surf.buried_free_cysteines_count == 1,
        "Distant non-coordinating Cys46 must not be masked by PF00641 cage"
    );

    let mut ko_seq = seq.clone();
    for &idx in &[18usize, 26, 34] {
        ko_seq[idx] = Residue::A;
    }
    let ko_out = run_apo_znf_eval_fixture(StructureSource::AfdbSwissProt, None, &ko_seq, &atoms);
    let ko_surf = ko_out.structural_model.surface_audit.expect("ko surf");
    assert_eq!(
        ko_surf.metal_coordinated_cysteines_count, 0,
        "Cys-knockout ZnF with only 1 cage Cys must not mask lone Cys"
    );

    let exp_out = run_apo_znf_eval_fixture(StructureSource::WwPdb, Some(1.80), &seq, &atoms);
    let exp_surf = exp_out.structural_model.surface_audit.expect("exp surf");
    assert!(
        exp_surf.disulfide_pairs_total_count >= 1,
        "Experimental PDB disulfides must never be suppressed by apo ZnF Pfam mask"
    );
}

#[test]
fn wave3b_req5_partial_coverage_monomer_novelty_ranks_broader_nmr_ahead_of_smaller_crystal() {
    use crate::multimer::rank_monomer_pdb_novelty_hit_indices;
    use pvault_query::service::structure3d::MonomerAssemblyPreference;
    use pvault_storage::p3d::P3dStructuralSearchHitDto;

    let mk_hit = |chain_id: u32, acc: &str, cov_query: u8, tm_score: f32, res: Option<f32>| {
        let aln_len = u32::from(cov_query) * 5;
        let span_end = u16::try_from(aln_len.max(1)).expect("u16");
        P3dStructuralSearchHitDto {
            chain_id,
            accession: acc.to_owned(),
            secondary_accession: None,
            description: String::new(),
            tax_id: Some(9606),
            span_len: span_end,
            mean_plddt: None,
            mean_b_factor: None,
            resolution_angstroms: res,
            source: "wwpdb".to_owned(),
            license: String::new(),
            alignment_score: 400,
            bit_score: 200.0,
            e_value: 1e-30,
            pct_id_1d: 100,
            pct_id_3di: 95,
            cov_query,
            cov_target: 95,
            query_span: ConstructSpan1::from_raw_1based(1, span_end).expect("qspan"),
            target_span: pvault_core::types::ModelAtomSpan1::from_raw_1based(1, span_end)
                .expect("tspan"),
            aln_len,
            matches_1d: span_end,
            mismatches_1d: 0,
            gap_opens: 0,
            cigar: format!("{aln_len}M"),
            tm_score,
            superposed_rmsd_angstroms: None,
            lddt: None,
            fold_similarity_class: "same_fold".to_owned(),
        }
    };

    // Partial-domain hits (< 50% cov): 6SNJ (24%, TM 0.772, NMR None) MUST rank #1 ahead of
    // 7VQQ (17%, TM 0.751, 2.90 Å), while any majority-coverage hit (>= 50%) stays ahead of both.
    let hits = [
        mk_hit(1, "7VQQ_A", 17, 0.751, Some(2.90)),
        mk_hit(2, "6SNJ_A", 24, 0.772, None),
    ];
    let order = rank_monomer_pdb_novelty_hit_indices(
        &hits,
        None,
        None,
        MonomerAssemblyPreference::PreferSameSpeciesOrMonomer,
        false,
    );
    assert_eq!(
        order,
        vec![1, 0],
        "6SNJ (24% cov, TM 0.772) must outrank 7VQQ (17% cov, TM 0.751)"
    );

    let mixed_hits = [
        mk_hit(1, "7VQQ_A", 17, 0.751, Some(2.90)),
        mk_hit(2, "6SNJ_A", 24, 0.772, None),
        mk_hit(3, "5MAJ_A", 55, 0.80, Some(2.10)),
    ];
    let mixed_order = rank_monomer_pdb_novelty_hit_indices(
        &mixed_hits,
        None,
        None,
        MonomerAssemblyPreference::PreferSameSpeciesOrMonomer,
        false,
    );
    assert_eq!(mixed_order, vec![2, 1, 0]);
}

fn build_pdom_gap_fill_igg_spine(
    full_res: &[Residue],
    fc_p3d: &Arc<PrecomputedCluster3d>,
    afdb_q: Vec<u8>,
    afdb_acc: &str,
) -> crate::chain_eval::PrecomputedChainSpine {
    let len = full_res.len();
    let afdb_p3d = make_precomputed_with_quality(
        31,
        afdb_acc,
        StructureSource::AfdbSwissProt,
        None,
        full_res,
        make_straight_helix_atoms(full_res),
        afdb_q,
    );
    let poly = pvault_core::types::PolypeptideSlice::full_length(full_res);
    let mut spine = crate::chain_eval::PrecomputedChainSpine::empty_short_circuit(len);
    spine.pre_resolved_3d = Some(Arc::clone(fc_p3d));
    spine.core = crate::surface_and_rescue::PrecomputedChainSpineCore::build_with_spec(
        crate::surface_and_rescue::SpineCoreBuildSpec {
            construct_slice: poly,
            pre_resolved_3d: Some(fc_p3d.as_ref()),
            afdb_disorder_track: Some(AfdbDisorderTrack {
                p3d: afdb_p3d,
                projection: AtomConstructProjection::<Construct>::identity(len),
            }),
            sp_override: pvault_core::biophysics::SignalPeptideOverride::Predicted,
            direct_fes_cys_construct_indices: &[],
            vetted_primary_metal_atom_contacts:
                crate::chain_eval::holo_propagate::VettedPrimaryMetalAtomContacts::empty(),
            direct_primary_verified_cofactors: &[],
        },
    );
    spine
}

fn pdom_gap_fill_igg_spans() -> [crate::linkers_orthologs::LabeledDomainSpan; 2] {
    use crate::linkers_orthologs::LabeledDomainSpan;
    [
        LabeledDomainSpan {
            span: ConstructSpan1::from_raw_1based(21, 90).expect("ch1"),
            family_name: Some("PF07654.18 (C1-set)".to_owned()),
            canonical_len_bounds: None,
        },
        LabeledDomainSpan {
            span: ConstructSpan1::from_raw_1based(106, 220).expect("fc"),
            family_name: Some("PF07654.18 (C1-set)".to_owned()),
            canonical_len_bounds: None,
        },
    ]
}

#[test]
fn wave3b_req4_pdom_gap_fill_recovers_uncovered_folded_domain() {
    use crate::structural_model::TemplateCoverKind;
    use pvault_core::biophysics::{
        CleavageEvalOptions, compute_soluble_core_crop,
        evaluate_cleavage_and_mature_profile_with_options,
    };
    use pvault_core::types::PolypeptideSlice;

    let fc = "APELLGGPSVFLFPPKPKDTLMISRTPEVTCVVVDVSHEDPEVKFNWYVDGVEVHNAKTKPREEQYNSTYRVVSVLTVLHQDWLNGKEYKCKVSNKALPAPIEKTISKAKGQPR";
    let full_str = format!(
        "GSGSGSGSGSGSGSGSGSGSASTKGPSVFPLAPSSKSTSGGTAALGCLVKDYFPEPVTVSWNSGALTSGVHTFPAVLQSSGLYSLSSVVTEPKSCDKTHTCPPCP{fc}"
    );
    let full_res = parse_res(&full_str);
    let len = full_res.len();
    let fc_res = parse_res(fc);
    let fc_p3d = make_precomputed_with_quality(
        30,
        "5JII_B",
        StructureSource::WwPdb,
        Some(1.90),
        &fc_res,
        synthesize_compact_globular_backbone(&fc_res),
        vec![20u8; fc_res.len()],
    );
    let mut afdb_q = vec![92u8; len];
    afdb_q[..20].fill(35);
    afdb_q[90..105].fill(42);
    let spine = build_pdom_gap_fill_igg_spine(&full_res, &fc_p3d, afdb_q, "AF-P01857-F1");
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID IgG\nIGG/1-{len} {full_str}\n//\n");
    let h = super::fixtures::open_sto_vault(&sto);
    let audit = crate::AuditSvc(&h.service);
    let stage2 = crate::chain_eval::ChainHomologyStage2::default();
    let pdom_spans = pdom_gap_fill_igg_spans();
    let primary_proj = spine.core.projection.as_ref().expect("primary fc proj");
    let admitted = audit
        .try_admit_pdom_gap_fill_for_test(
            &full_res,
            &pdom_spans,
            &fc_p3d,
            primary_proj,
            &spine,
            &stage2,
        )
        .expect("CH1 must be gap-filled alongside intact Fc crystal");
    assert_eq!(admitted.len(), 2);
    assert!(
        admitted[1]
            .residue_map
            .segments()
            .first()
            .is_some_and(|s| s.construct_start0 >= 100)
    );
    assert_eq!(
        admitted[0].p3d.resolved_3d.primary_accession.as_deref(),
        Some("AF-P01857-F1")
    );
    assert_eq!(
        admitted[1].p3d.resolved_3d.primary_accession.as_deref(),
        Some("5JII_B")
    );
    let poly = PolypeptideSlice::full_length(&full_res);
    let crop = compute_soluble_core_crop(poly);
    let cleavage = evaluate_cleavage_and_mature_profile_with_options(
        poly,
        ConstructCompartmentIntent::Secreted,
        CleavageEvalOptions::default(),
    );
    let mut mpnn_cache = crate::chain_eval::mpnn::ChainMpnnCache::default();
    let unified = audit.evaluate_chain_domains_surface_and_rescue(
        crate::structural_model::AdmittedChainDomains {
            cover_kind: TemplateCoverKind::CompositePdomGapFill,
            domains: admitted,
        },
        &crate::surface_and_rescue::UnifiedDomain3dEvalInput {
            construct_slice: poly,
            intent: ConstructCompartmentIntent::Secreted,
            spine: &spine,
            cargo_cleavage_profile: &cleavage,
            topology_spans: &crop.topology_spans,
            signal_peptide_cleavage_pos: crop.signal_peptide_cleavage_pos,
            has_signal_peptide: false,
            labeled_domains: &pdom_spans,
            pdom: crate::surface_and_rescue::PdomCompletenessContext::default(),
            resolved_3d_mask: pvault_core::types::FrameMask::from_vec(vec![true; len]),
            single_track_fold_authority: None,
            suite: crate::chain_eval::AuditSuiteRequest::default(),
        },
        &mut mpnn_cache,
    );
    let unmodeled = unified.structural_model.compute_unmodeled_3d_spans(len);
    assert!(
        !unmodeled
            .iter()
            .any(|sp| sp.start_1based() <= 30 && sp.end_1based() >= 80),
        "Gap-filled CH1 21..90 must not be flagged unmodeled: {unmodeled:?}"
    );
    assert_eq!(
        unified.structural_model.evidence.cover_kind,
        TemplateCoverKind::CompositePdomGapFill
    );
}

#[test]
fn wave3b_req4_pdom_gap_fill_rejects_disordered_tad() {
    use crate::linkers_orthologs::LabeledDomainSpan;

    let tail = "GSGSGSGSGSGSGSGSGSGS";
    let ch1 = "ASTKGPSVFPLAPSSKSTSGGTAALGCLVKDYFPEPVTVSWNSGALTSGVHTFPAVLQSSGLYSLSSVVT";
    let linker = "EPKSCDKTHTCPPCP";
    let fc = "APELLGGPSVFLFPPKPKDTLMISRTPEVTCVVVDVSHEDPEVKFNWYVDGVEVHNAKTKPREEQYNSTYRVVSVLTVLHQDWLNGKEYKCKVSNKALPAPIEKTISKAKGQPR";
    let full_str = format!("{tail}{ch1}{linker}{fc}");
    let full_res = parse_res(&full_str);
    let len = full_res.len();
    let fc_res = parse_res(fc);
    let fc_p3d = make_precomputed_with_quality(
        30,
        "5JII_B",
        StructureSource::WwPdb,
        Some(1.90),
        &fc_res,
        synthesize_compact_globular_backbone(&fc_res),
        vec![20u8; fc_res.len()],
    );
    let mut low_q = vec![35u8; len];
    low_q[105..].fill(92);
    let low_spine = build_pdom_gap_fill_igg_spine(&full_res, &fc_p3d, low_q, "AF-P04637-F1");
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID IgG\nIGG/1-{len} {full_str}\n//\n");
    let h = super::fixtures::open_sto_vault(&sto);
    let audit = crate::AuditSvc(&h.service);
    let stage2 = crate::chain_eval::ChainHomologyStage2::default();
    let pdom_spans = [
        LabeledDomainSpan {
            span: ConstructSpan1::from_raw_1based(21, 90).expect("ch1"),
            family_name: Some("PF07654.18 (C1-set)".to_owned()),
            canonical_len_bounds: None,
        },
        LabeledDomainSpan {
            span: ConstructSpan1::from_raw_1based(106, 220).expect("fc"),
            family_name: Some("PF07654.18 (C1-set)".to_owned()),
            canonical_len_bounds: None,
        },
    ];
    let primary_proj = low_spine.core.projection.as_ref().expect("primary fc proj");
    assert!(
        audit
            .try_admit_pdom_gap_fill_for_test(
                &full_res,
                &pdom_spans,
                &fc_p3d,
                primary_proj,
                &low_spine,
                &stage2,
            )
            .is_none(),
        "Intrinsically disordered uncovered .pdom span (pLDDT < 70) must not be gap-filled"
    );
}

#[test]
fn wave3b_req6_cytosolic_face_er_p53_triggers_multimer_compartment_conflict_while_bip_abstains() {
    use crate::multimer::{ChainConflictCompartment, classify_chain_conflict_compartment};

    let seq = parse_res(&"AEKLQRAEKL".repeat(8));
    let mut lysc = make_minimal_chain_dto(&seq);
    lysc.compartment_hints = vec!["Secreted".to_owned()];
    lysc.has_signal_peptide = true;
    assert_eq!(
        classify_chain_conflict_compartment(&lysc),
        ChainConflictCompartment::PureExtracellular
    );

    let mut p53 = make_minimal_chain_dto(&seq);
    p53.compartment_hints = vec![
        "cytoplasm".to_owned(),
        "nucleus".to_owned(),
        "mitochondrion".to_owned(),
        "endoplasmic_reticulum".to_owned(),
    ];
    p53.surface_audit = Some(ChainSurfaceAuditDto::default());
    assert_eq!(
        classify_chain_conflict_compartment(&p53),
        ChainConflictCompartment::PureIntracellular,
        "P53_HUMAN cytosolic-face ER without SP/TM/disulfides must classify PureIntracellular"
    );

    let mut bip = make_minimal_chain_dto(&seq);
    bip.compartment_hints = vec!["endoplasmic_reticulum".to_owned()];
    bip.surface_audit = Some(ChainSurfaceAuditDto::default());
    assert_eq!(
        classify_chain_conflict_compartment(&bip),
        ChainConflictCompartment::Abstain,
        "True ER-lumenal chaperone (endoplasmic_reticulum alone) must abstain"
    );

    // P53 with 1+ oxidizing 3D disulfide must still abstain.
    let mut p53_ss = p53.clone();
    p53_ss.surface_audit = Some(ChainSurfaceAuditDto {
        disulfide_pairs_total_count: 1,
        ..ChainSurfaceAuditDto::default()
    });
    assert_eq!(
        classify_chain_conflict_compartment(&p53_ss),
        ChainConflictCompartment::Abstain
    );
}
