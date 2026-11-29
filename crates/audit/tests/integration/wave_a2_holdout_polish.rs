//! Wave A.2 Out-of-Sample Scientific Fidelity & Query Resolution Hardening Integration Oracles:
//! 1. `INV-3DI-QUERY-CERTIFIED-FIRST-1` & `INV-3DI-QUERY-NO-SILENT-ID-FALLBACK-2`:
//!    - Chimeric `6T58_A` SIFTS secondary-accession rejection on `P04637` / `P53_HUMAN` across
//!      `.p3d`, `FullLengthProtein`, `DomainSlice`, ranged `/s1-e1`, and `3Di` search;
//!    - Chimera-immune `effective_target_len` from canonical `<AC> + <AC>-F2..FN` chains;
//!    - `> 1,400 aa` multi-tile AFDB (`Q15746 + Q15746-F2` `1,620 aa`) C-terminal crystal (`2J0H_A`) preservation;
//!    - `AfdbModelSelector` (`AF-P04637-F1-model_v4`, `AF-Q15746-F2-model_v6/1500-1560`) modality-exact resolution;
//!    - Digit-leading Swiss-Prot `<ENTRY>_<SPECIES>` (`143B_HUMAN`) PDB-key disambiguation;
//!    - Headerless identifier-shaped `3Di` fail-fast lexical guard;
//!    - Strict `filter_services` vs. `query_resolution_services` ordinal isolation.
//! 2. `INV-AUDIT-CROSS-VAULT-PDOM-6` & `INV-3D-HOLO-COFACTOR-METAL-MASK-5`:
//!    - Order-independent, mask-isolated cross-vault `sprot` + `pfam_a.pdom` inter-domain linker resolution
//!      with `<AC> <-> <ENTRY>_<SPECIES>` bridging (`P12931` <-> `SRC_HUMAN`);
//!    - `> 1,400 aa` tandem-repeat cropped construct (`Q15746` / `MYLK_HUMAN` C-terminal crop) parent-first
//!      canonical domain projection via `stitch_canonical_reference_residues` without paralog hijacking;
//!    - 3-producer holo `ZN` metal-ligand masking parity across `measure_3d_geometry`, `audit_construct`,
//!      and `inspect_cluster`.

use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_audit::ConstructAuditQuery;
use pvault_audit::*;
use pvault_core::biophysics::ConstructCompartmentIntent;
use pvault_core::search::HomologSearchPassMode;
use pvault_core::types::{
    CanonicalSpan0, ClusterId, CofactorCode, DeltaOp, EntropyBin, ExperimentalResolution, Residue,
    SeqId, SequenceDelta, SequenceTermini, StructureSource, TaxId, TopologyMode, VaultEntityKind,
};
use pvault_query::colabfold::ParalogPairingStrategy;
use pvault_query::reader::{ClusterSelector, Structural3DiSearchParams, VaultReader};
use pvault_query::service::{
    Geometry3dQuery, MetadataFilterSpec, Structural3DiQueryServices, VaultCatalog, VaultService,
    execute_3di_search_with_services,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{P3dChainInput, StructureVaultReader, StructureVaultWriter};
use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
use std::num::{NonZeroU16, NonZeroU32};
use std::path::Path;
use std::sync::Arc;

fn deterministic_protein(seed: u64, len: usize) -> Vec<Residue> {
    let alphabet = [
        Residue::A,
        Residue::D,
        Residue::E,
        Residue::F,
        Residue::G,
        Residue::H,
        Residue::I,
        Residue::K,
        Residue::L,
        Residue::M,
        Residue::N,
        Residue::P,
        Residue::Q,
        Residue::R,
        Residue::S,
        Residue::T,
        Residue::V,
        Residue::W,
        Residue::Y,
    ];
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let idx = usize::try_from(state % (alphabet.len() as u64)).unwrap();
            alphabet[idx]
        })
        .collect()
}

fn residues_to_string(seq: &[Residue]) -> String {
    seq.iter().map(|r| char::from(r.to_ascii_upper())).collect()
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Synthetic test residue index <= 2000 fits exactly in f32"
)]
fn build_test_p3d_chain(
    acc: &str,
    sec: Option<&str>,
    seq: &[Residue],
    start0: u16,
    src: StructureSource,
    res_hundredths: Option<u16>,
) -> P3dChainInput {
    let angles: Vec<(f32, f32, f32)> = (0..seq.len())
        .map(|i| {
            let phase = (i as f32) * 0.27;
            (
                -1.08 + 0.12 * phase.sin(),
                -0.78 + 0.12 * phase.cos(),
                core::f32::consts::PI,
            )
        })
        .collect();
    let atoms = synthesize_ideal_backbone(seq, &angles);
    build_test_p3d_chain_from_atoms(acc, sec, seq, &atoms, start0, src, res_hundredths)
}

fn build_test_p3d_chain_from_atoms(
    acc: &str,
    sec: Option<&str>,
    seq: &[Residue],
    atoms: &[BackboneResidueAtoms],
    start0: u16,
    src: StructureSource,
    res_hundredths: Option<u16>,
) -> P3dChainInput {
    let states_3di = extract_3di_sequence(atoms);
    let mut state0_frame = AnchoredTorsionFrame::from_cartesian(seq, atoms, None).unwrap();
    let q_val = if src.is_experimental() { 35u8 } else { 92u8 };
    state0_frame.quality_q = vec![q_val; seq.len()];
    let modeled_len = u16::try_from(seq.len()).unwrap();
    P3dChainInput {
        accession: acc.to_owned(),
        secondary_accession: sec.map(str::to_owned),
        description: format!("Chain {acc}"),
        tax_id: TaxId::new(9606),
        span: CanonicalSpan0::from_raw(start0, modeled_len).unwrap(),
        resolution: res_hundredths.and_then(ExperimentalResolution::from_hundredths),
        source: src,
        col0_quality_q: q_val,
        col1_worst_quality_q: q_val,
        residues: seq.to_vec(),
        states_3di,
        state0_frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    }
}

struct ChimeraFixturePaths {
    sprot_svc: VaultService<LocalMmapStorage>,
    pfam_svc: VaultService<LocalMmapStorage>,
    p3d: Arc<StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>>,
}

fn write_chimera_pvaults(
    dir: &Path,
    p53_seq: &[Residue],
    anxa2_chimera: &[Residue],
    ywhab_seq: &[Residue],
) -> (std::path::PathBuf, std::path::PathBuf) {
    let sprot_path = dir.join("sprot.pvault");
    let mut sprot_w = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein)
        .with_spool_dir(dir);
    sprot_w
        .add_cluster(IngestCluster {
            family_accession: "P53_CLUST".to_owned(),
            family_id_name: "P53_tetramer".to_owned(),
            centroid: p53_seq.to_vec(),
            col_entropy_bins: vec![EntropyBin::Conserved; p53_seq.len()],
            members: vec![
                IngestMember::centroid(
                    "sp|P04637|P53_HUMAN".to_owned(),
                    "Cellular tumor antigen p53 OX=9606".to_owned(),
                    TaxId::new(9606),
                    60,
                )
                .with_termini(SequenceTermini::BOTH_INTACT),
            ],
        })
        .unwrap();
    sprot_w
        .add_cluster(IngestCluster {
            family_accession: "1433_CLUST".to_owned(),
            family_id_name: "14-3-3".to_owned(),
            centroid: ywhab_seq.to_vec(),
            col_entropy_bins: vec![EntropyBin::Conserved; ywhab_seq.len()],
            members: vec![
                IngestMember::centroid(
                    "sp|P31946|143B_HUMAN".to_owned(),
                    "14-3-3 protein beta/alpha OX=9606".to_owned(),
                    TaxId::new(9606),
                    50,
                )
                .with_termini(SequenceTermini::BOTH_INTACT),
            ],
        })
        .unwrap();
    sprot_w.finish(&sprot_path).unwrap();

    let pfam_path = dir.join("pfam_a.pvault");
    let mut pfam_w = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::DomainSlice)
        .with_spool_dir(dir);
    pfam_w
        .add_cluster_with_tiers(
            IngestCluster {
                family_accession: "PF00191.25".to_owned(),
                family_id_name: "Annexin".to_owned(),
                centroid: anxa2_chimera[0..55].to_vec(),
                col_entropy_bins: vec![EntropyBin::Conserved; 55],
                members: vec![IngestMember::centroid(
                    "ANXA2_HUMAN/1-55".to_owned(),
                    "Annexin repeat OX=9606".to_owned(),
                    TaxId::new(9606),
                    55,
                )],
            },
            &[1u8],
        )
        .unwrap();
    pfam_w
        .add_cluster_with_tiers(
            IngestCluster {
                family_accession: "PF00870.23".to_owned(),
                family_id_name: "P53".to_owned(),
                centroid: p53_seq[9..58].to_vec(),
                col_entropy_bins: vec![EntropyBin::Conserved; 49],
                members: vec![IngestMember::centroid(
                    "P53_HUMAN/10-58".to_owned(),
                    "P53 DNA-binding domain OX=9606".to_owned(),
                    TaxId::new(9606),
                    49,
                )],
            },
            &[1u8],
        )
        .unwrap();
    pfam_w.finish(&pfam_path).unwrap();
    (sprot_path, pfam_path)
}

fn stage_chimera_and_multitile_fixture(dir: &Path) -> ChimeraFixturePaths {
    let p53_seq = deterministic_protein(101, 60);
    let mut anxa2_chimera = deterministic_protein(202, 72);
    anxa2_chimera.extend_from_slice(&p53_seq[..8]);
    let mut tup_tagged = vec![Residue::G, Residue::S, Residue::H, Residue::M];
    tup_tagged.extend_from_slice(&p53_seq[9..58]);
    let ywhab_seq = deterministic_protein(303, 50);
    let mylk_full = deterministic_protein(404, 1620);

    let (sprot_path, pfam_path) = write_chimera_pvaults(dir, &p53_seq, &anxa2_chimera, &ywhab_seq);

    let p3d_path = dir.join("structures.p3d");
    let mut p3d_w = StructureVaultWriter::new().with_spool_dir(dir);
    for chain in [
        build_test_p3d_chain(
            "6T58_A",
            Some("P04637"),
            &anxa2_chimera,
            0,
            StructureSource::WwPdb,
            Some(140),
        ),
        build_test_p3d_chain(
            "1TUP_A",
            Some("P04637"),
            &tup_tagged,
            9,
            StructureSource::WwPdb,
            Some(220),
        ),
        build_test_p3d_chain(
            "P04637",
            Some("P53_HUMAN"),
            &p53_seq,
            0,
            StructureSource::AfdbSwissProt,
            None,
        ),
        build_test_p3d_chain(
            "P31946",
            Some("143B_HUMAN"),
            &ywhab_seq,
            0,
            StructureSource::AfdbSwissProt,
            None,
        ),
        build_test_p3d_chain(
            "Q15746",
            Some("MYLK_HUMAN"),
            &mylk_full[0..1400],
            0,
            StructureSource::AfdbSwissProt,
            None,
        ),
        build_test_p3d_chain(
            "Q15746-F2",
            Some("MYLK_HUMAN"),
            &mylk_full[420..1620],
            420,
            StructureSource::AfdbSwissProt,
            None,
        ),
        build_test_p3d_chain(
            "2J0H_A",
            Some("Q15746"),
            &mylk_full[1450..1600],
            1450,
            StructureSource::WwPdb,
            Some(190),
        ),
    ] {
        p3d_w.add_chain(chain).unwrap();
    }
    p3d_w.finish(&p3d_path).unwrap();

    let p3d = Arc::new(StructureVaultReader::open_path(&p3d_path).unwrap());
    let sprot_reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&sprot_path).unwrap()).unwrap());
    let pfam_reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&pfam_path).unwrap()).unwrap());

    let sprot_svc =
        VaultService::new(Arc::clone(&sprot_reader)).with_structure_vault(Arc::clone(&p3d));
    let pfam_svc =
        VaultService::new(Arc::clone(&pfam_reader)).with_structure_vault(Arc::clone(&p3d));
    sprot_svc.rebuild_and_save_p3d_join_sidecar().unwrap();
    pfam_svc.rebuild_and_save_p3d_join_sidecar().unwrap();

    ChimeraFixturePaths {
        sprot_svc,
        pfam_svc,
        p3d,
    }
}

#[test]
fn test_wave_a2_chimera_gate_multitile_afdb_selector_and_3di_ordinal_isolation() {
    let tmp = tempfile::tempdir().unwrap();
    let fx = stage_chimera_and_multitile_fixture(tmp.path());

    for q in ["P04637", "P53_HUMAN", "sp|P04637|P53_HUMAN"] {
        let loaded = fx.p3d.resolve_and_load_chain_by_selector(q).unwrap();
        assert_eq!(loaded.accession, "1TUP_A", "query={q} must reject 6T58_A");
        assert_eq!(loaded.residues.len(), 49);
        assert_eq!(loaded.span.start_1based(), 10);
        assert_eq!(loaded.span.end_1based(), 58);
    }
    assert_eq!(
        fx.p3d
            .resolve_and_load_chain_by_selector("6T58_A")
            .unwrap()
            .accession,
        "6T58_A"
    );

    let ranged_p3d = fx
        .p3d
        .resolve_and_load_chain_by_selector("P04637/15-45")
        .unwrap();
    assert_eq!(ranged_p3d.accession, "1TUP_A");
    assert_eq!(ranged_p3d.residues.len(), 31);
    assert_eq!(ranged_p3d.span.start_1based(), 15);

    let ranged_svc = fx
        .pfam_svc
        .resolve_and_load_p3d_chain_canonical("P04637/15-45", false)
        .unwrap();
    assert_eq!(ranged_svc.accession, "1TUP_A");
    assert_eq!(ranged_svc.residues.len(), 31);

    let stitched = fx
        .p3d
        .stitch_canonical_reference_residues("MYLK_HUMAN")
        .unwrap();
    assert_eq!(stitched.len(), 1620);
    let mylk_c_xtal = fx
        .p3d
        .resolve_and_load_chain_by_selector("Q15746/1460-1580")
        .unwrap();
    assert_eq!(mylk_c_xtal.accession, "2J0H_A");
    assert_eq!(mylk_c_xtal.residues.len(), 121);

    let af_f1 = fx
        .sprot_svc
        .resolve_and_load_p3d_chain_canonical("AF-P04637-F1-model_v4", false)
        .unwrap();
    assert_eq!(af_f1.accession, "P04637");
    assert_eq!(af_f1.source, StructureSource::AfdbSwissProt);

    let af_f2_slice = fx
        .sprot_svc
        .resolve_and_load_p3d_chain_canonical("AF-Q15746-F2-model_v6/1500-1560", false)
        .unwrap();
    assert_eq!(af_f2_slice.accession, "Q15746-F2");
    assert_eq!(af_f2_slice.residues.len(), 61);
    assert_eq!(af_f2_slice.span.start_1based(), 1500);

    verify_3di_routing_and_ordinal_isolation(&fx);
    verify_multitile_tail_and_bare_tile_selectors(&fx);
    verify_ranged_1d_and_afdb_fragment_fail_closed(&fx);
}

fn verify_ranged_1d_and_afdb_fragment_fail_closed(fx: &ChimeraFixturePaths) {
    let params_3di =
        Structural3DiSearchParams::from_min_3di_and_limit(0, NonZeroU32::new(10).unwrap());
    let all_filter = MetadataFilterSpec::default();

    let geom_slice = fx
        .sprot_svc
        .measure_3d_by_accession("P04637/15-45", Vec::new())
        .unwrap();
    assert_eq!(geom_slice.seq_len, 31);
    assert_eq!(geom_slice.accession, "1TUP_A");

    let pdb_slice = fx
        .sprot_svc
        .export_pdb_by_accession("P04637/15-45", 0)
        .unwrap();
    let ca_count = pdb_slice
        .lines()
        .filter(|l| l.starts_with("ATOM  ") && &l[12..16] == " CA ")
        .count();
    assert_eq!(ca_count, 31);

    let hits_slice = fx
        .sprot_svc
        .search_3di_with_params("P04637/15-45", &params_3di, &all_filter)
        .unwrap();
    assert!(!hits_slice.is_empty());

    assert!(
        fx.sprot_svc
            .measure_3d_by_accession("P04637/9000-9500", Vec::new())
            .is_err()
    );
    assert!(
        fx.sprot_svc
            .export_pdb_by_accession("P04637/9000-9500", 0)
            .is_err()
    );
    assert!(
        fx.sprot_svc
            .search_3di_with_params("P04637/9000-9500", &params_3di, &all_filter)
            .is_err()
    );

    for bad_af in [
        "AF-P04637-F2-model_v4",
        "P04637-F2",
        "AF-Q15746-F1-model_v6/1500-1560",
    ] {
        assert!(
            fx.sprot_svc
                .search_3di_with_params(bad_af, &params_3di, &all_filter)
                .is_err(),
            "{bad_af} must fail closed rather than silently falling back to full-length 1D"
        );
    }
}

fn verify_multitile_tail_and_bare_tile_selectors(fx: &ChimeraFixturePaths) {
    // Ranged C-terminal query past 2J0H_A (1451..=1600) and F1 (1..=1400) MUST resolve Q15746-F2
    for tail_ranged in [
        fx.p3d
            .resolve_and_load_chain_by_selector("Q15746/1601-1620")
            .unwrap(),
        fx.sprot_svc
            .resolve_and_load_p3d_chain_canonical("Q15746/1601-1620", false)
            .unwrap(),
    ] {
        assert_eq!(tail_ranged.accession, "Q15746-F2");
        assert_eq!(tail_ranged.residues.len(), 20);
        assert_eq!(tail_ranged.span.start_1based(), 1601);
    }

    // Bare `<AC>-F<N>` and `<AC>-F<N>/s1-e1` MUST resolve strictly to Q15746-F2 (never F1 or 2J0H_A)
    for bare_unranged in [
        fx.p3d
            .resolve_and_load_chain_by_selector("Q15746-F2")
            .unwrap(),
        fx.sprot_svc
            .resolve_and_load_p3d_chain_canonical("Q15746-F2", false)
            .unwrap(),
    ] {
        assert_eq!(bare_unranged.accession, "Q15746-F2");
        assert_eq!(bare_unranged.residues.len(), 1200);
    }
    for bare_ranged in [
        fx.p3d
            .resolve_and_load_chain_by_selector("Q15746-F2/1500-1560")
            .unwrap(),
        fx.sprot_svc
            .resolve_and_load_p3d_chain_canonical("Q15746-F2/1500-1560", false)
            .unwrap(),
    ] {
        assert_eq!(bare_ranged.accession, "Q15746-F2");
        assert_eq!(bare_ranged.residues.len(), 61);
        assert_eq!(bare_ranged.span.start_1based(), 1500);
    }
    let geom_f2 = fx
        .sprot_svc
        .measure_3d_by_accession("Q15746-F2/1500-1560", Vec::new())
        .unwrap();
    assert_eq!(geom_f2.accession, "Q15746-F2");
}

fn verify_3di_routing_and_ordinal_isolation(fx: &ChimeraFixturePaths) {
    let params_3di =
        Structural3DiSearchParams::from_min_3di_and_limit(0, NonZeroU32::new(10).unwrap());
    let all_filter = MetadataFilterSpec::default();
    let hits_143b = fx
        .sprot_svc
        .search_3di_with_params("143B_HUMAN", &params_3di, &all_filter)
        .unwrap();
    assert_eq!(hits_143b[0].accession, "P31946");

    let hits_p53 = fx
        .sprot_svc
        .search_3di_with_params("sp|P04637|P53_HUMAN", &params_3di, &all_filter)
        .unwrap();
    assert!(matches!(
        hits_p53[0].accession.as_str(),
        "P04637" | "1TUP_A"
    ));

    let cid1_filter = MetadataFilterSpec::parse_where(Some("cluster_id = 1")).unwrap();
    let isolated_hits = execute_3di_search_with_services(
        &fx.p3d,
        Structural3DiQueryServices {
            filter_services: &[&fx.pfam_svc],
            query_resolution_services: &[&fx.sprot_svc, &fx.pfam_svc],
        },
        "sp|P04637|P53_HUMAN",
        &params_3di,
        &cid1_filter,
    )
    .unwrap();
    assert!(!isolated_hits.is_empty());
    assert!(isolated_hits.iter().all(|h| h.accession != "P31946"));

    for bad_id in [
        "AF-Q00000-F1-model_v4",
        "sp|Q00000|FAKE_HUMAN",
        "NP_999999.1",
        "MISSING_MNEMONIC",
    ] {
        let err = fx
            .sprot_svc
            .search_3di_with_params(bad_id, &params_3di, &all_filter)
            .expect_err("unresolved identifier must fail fast");
        assert!(err.to_string().contains("did not match"));
    }
}

fn build_audit_query<'a>(fasta_or_seq: &'a str, vault_name: &'a str) -> ConstructAuditQuery<'a> {
    ConstructAuditQuery {
        fasta_or_seq,
        vault_name: Some(vault_name),
        cluster_selector: None,
        parent: None,
        candidate_seqs: None,
        intent: ConstructCompartmentIntent::Cytosolic,
        host: pvault_core::biophysics::ExpressionHost::Auto,
        pairing_strategy: ParalogPairingStrategy::BestIdentity,
        pass_mode: HomologSearchPassMode::SinglePassFast,
        max_active_cols: 32,
        top_k: 5,
        dms_top_k: None,
        include_epistasis: false,
        include_rescue: false,
        detail: pvault_audit::AuditDetailLevel::Standard,
        include_curves: false,
        batch_construct_seqs: None,
        mutations: None,
        dms_span: None,
        dna_input_mode: pvault_core::dna::DnaInputMode::Off,
        emit_dna: pvault_audit::DnaEmitMode::Off,
        avoid_enzymes: None,
    }
}

fn write_pfam_pdom_fixture(
    dir: &Path,
    src_seq: &[Residue],
    mylk_seq: &[Residue],
    ig_repeat: &[Residue],
) -> std::path::PathBuf {
    let pfam_path = dir.join("pfam_a.pvault");
    let mut pfam_w = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::DomainSlice)
        .with_spool_dir(dir);
    for (fam_ac, fam_id, acc, slice) in [
        ("PF00018.30", "SH3_1", "SRC_HUMAN/10-49", &src_seq[9..49]),
        ("PF00017.26", "SH2", "SRC_HUMAN/65-110", &src_seq[64..110]),
        (
            "PF00069.29",
            "Pkinase",
            "MYLK_HUMAN/1535-1604",
            &mylk_seq[1534..1604],
        ),
    ] {
        let len_u16 = u16::try_from(slice.len()).unwrap();
        pfam_w
            .add_cluster_with_tiers(
                IngestCluster {
                    family_accession: fam_ac.to_owned(),
                    family_id_name: fam_id.to_owned(),
                    centroid: slice.to_vec(),
                    col_entropy_bins: vec![EntropyBin::Conserved; slice.len()],
                    members: vec![IngestMember::centroid(
                        acc.to_owned(),
                        fam_id.to_owned(),
                        TaxId::new(9606),
                        len_u16,
                    )],
                },
                &[1u8],
            )
            .unwrap();
    }
    pfam_w
        .add_cluster_with_tiers(
            IngestCluster {
                family_accession: "PF07679.20".to_owned(),
                family_id_name: "I-set".to_owned(),
                centroid: ig_repeat.to_vec(),
                col_entropy_bins: vec![EntropyBin::Conserved; 60],
                members: vec![
                    IngestMember::centroid(
                        "MYLK_HUMAN/100-159".to_owned(),
                        "N-term Ig repeat".to_owned(),
                        TaxId::new(9606),
                        60,
                    ),
                    IngestMember::aligned_member(
                        "MYLK_HUMAN/1460-1519".to_owned(),
                        "C-term Ig repeat".to_owned(),
                        TaxId::new(9606),
                        60,
                        100,
                        100,
                        SequenceDelta {
                            start_pos: 0,
                            ops: vec![DeltaOp::Match {
                                len: NonZeroU16::new(60).unwrap(),
                            }],
                        },
                    ),
                ],
            },
            &[1u8, 1u8],
        )
        .unwrap();
    pfam_w.finish(&pfam_path).unwrap();
    pfam_path
}

fn stage_cross_vault_pdom_and_holo_zn_vaults(
    dir: &Path,
    src_seq: &[Residue],
    mylk_seq: &[Residue],
    ig_repeat: &[Residue],
    zn_seq: &[Residue],
) -> (
    VaultService<LocalMmapStorage>,
    VaultService<LocalMmapStorage>,
) {
    let sprot_path = dir.join("sprot.pvault");
    let mut sprot_w = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein)
        .with_spool_dir(dir);
    sprot_w
        .add_cluster(IngestCluster {
            family_accession: "SRC_CLUST".to_owned(),
            family_id_name: "Src_kinase".to_owned(),
            centroid: src_seq.to_vec(),
            col_entropy_bins: vec![EntropyBin::Conserved; src_seq.len()],
            members: vec![IngestMember::centroid(
                "sp|P12931|SRC_HUMAN".to_owned(),
                "Proto-oncogene tyrosine-protein kinase Src OX=9606".to_owned(),
                TaxId::new(9606),
                120,
            )],
        })
        .unwrap();
    sprot_w
        .add_cluster(IngestCluster {
            family_accession: "ZN_CLUST".to_owned(),
            family_id_name: "Zn_core".to_owned(),
            centroid: zn_seq.to_vec(),
            col_entropy_bins: vec![EntropyBin::Conserved; zn_seq.len()],
            members: vec![IngestMember::centroid(
                "sp|P04637|P53_HUMAN".to_owned(),
                "Zn core protein OX=9606".to_owned(),
                TaxId::new(9606),
                70,
            )],
        })
        .unwrap();
    sprot_w.finish(&sprot_path).unwrap();

    let pfam_path = write_pfam_pdom_fixture(dir, src_seq, mylk_seq, ig_repeat);

    let p3d = write_mylk_and_zn_p3d(dir, mylk_seq, zn_seq);
    let sprot_reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&sprot_path).unwrap()).unwrap());
    let pfam_reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&pfam_path).unwrap()).unwrap());
    assert!(sprot_reader.domain_sidecar().is_none());
    assert!(pfam_reader.domain_sidecar().is_some());

    let base_sprot =
        VaultService::new(Arc::clone(&sprot_reader)).with_structure_vault(Arc::clone(&p3d));
    let base_pfam =
        VaultService::new(Arc::clone(&pfam_reader)).with_structure_vault(Arc::clone(&p3d));
    base_sprot.rebuild_and_save_p3d_join_sidecar().unwrap();
    base_pfam.rebuild_and_save_p3d_join_sidecar().unwrap();
    (base_sprot, base_pfam)
}

fn write_mylk_and_zn_p3d(
    dir: &Path,
    mylk_seq: &[Residue],
    zn_seq: &[Residue],
) -> Arc<StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>> {
    let p3d_path = dir.join("structures.p3d");
    let mut p3d_w = StructureVaultWriter::new().with_spool_dir(dir);
    p3d_w
        .add_chain(build_test_p3d_chain(
            "Q15746",
            Some("MYLK_HUMAN"),
            &mylk_seq[0..1400],
            0,
            StructureSource::AfdbSwissProt,
            None,
        ))
        .unwrap();
    p3d_w
        .add_chain(build_test_p3d_chain(
            "Q15746-F2",
            Some("MYLK_HUMAN"),
            &mylk_seq[420..1620],
            420,
            StructureSource::AfdbSwissProt,
            None,
        ))
        .unwrap();

    let angles: Vec<(f32, f32, f32)> = vec![(-1.10, -0.75, core::f32::consts::PI); zn_seq.len()];
    let mut zn_atoms = synthesize_ideal_backbone(zn_seq, &angles);
    // Rigidly place the 4 tetrahedral Zn2+ ligands (C12/H15/C52/C56) into a true 3D coordination
    // sphere so NeRF anchor encoding preserves the intact <= 6 Å C3H1 pocket rather than snapping
    // C12/H15 and C52/C56 60 Å apart along the ideal helix.
    for &(idx, [x, y, z], cb) in &[
        (11usize, [-3.0_f32, 0.0, 0.0], [-1.9_f32, 0.2, 0.1]),
        (14, [3.0, 0.0, 0.0], [1.9, -0.2, 0.1]),
        (51, [0.0, -3.0, 0.0], [0.1, -1.9, -0.2]),
        (55, [0.0, 3.0, 0.0], [-0.1, 1.9, -0.2]),
    ] {
        let a = &mut zn_atoms[idx];
        a.n = [x - 1.4, y, z];
        a.ca = [x, y, z];
        a.c = [x + 1.4, y, z];
        a.o = [x + 1.4, y + 1.2, z];
        a.cb = cb;
    }
    let mut zn_chain = build_test_p3d_chain_from_atoms(
        "1TUP_A",
        Some("P04637"),
        zn_seq,
        &zn_atoms,
        0,
        StructureSource::WwPdb,
        Some(200),
    );
    zn_chain.bound_cofactors = vec![CofactorCode::from_ascii_trimmed("ZN").unwrap()];
    zn_chain.cofactor_contact_positions = vec![11, 14, 51, 55];
    p3d_w.add_chain(zn_chain).unwrap();
    p3d_w.finish(&p3d_path).unwrap();
    Arc::new(StructureVaultReader::open_path(&p3d_path).unwrap())
}

#[test]
fn test_wave_a2_cross_vault_pdom_multitile_projection_and_3producer_holo_metal_parity() {
    let tmp = tempfile::tempdir().unwrap();
    let mut src_seq = deterministic_protein(505, 120);
    for r in &mut src_seq[49..64] {
        *r = Residue::G;
    }
    src_seq[55] = Residue::K;
    src_seq[56] = Residue::R;

    let mut mylk_seq = deterministic_protein(606, 1620);
    let ig_repeat = deterministic_protein(707, 60);
    mylk_seq[99..159].copy_from_slice(&ig_repeat);
    mylk_seq[1459..1519].copy_from_slice(&ig_repeat);
    for r in &mut mylk_seq[1519..1534] {
        *r = Residue::S;
    }
    mylk_seq[1525] = Residue::R;
    mylk_seq[1526] = Residue::R;

    let mut zn_seq = deterministic_protein(808, 70);
    for r in &mut zn_seq {
        if *r == Residue::C {
            *r = Residue::A;
        }
    }
    zn_seq[11] = Residue::C;
    zn_seq[14] = Residue::H;
    zn_seq[51] = Residue::C;
    zn_seq[55] = Residue::C;

    let (base_sprot, base_pfam) = stage_cross_vault_pdom_and_holo_zn_vaults(
        tmp.path(),
        &src_seq,
        &mylk_seq,
        &ig_repeat,
        &zn_seq,
    );

    let mut cat_a = VaultCatalog::new("sprot", base_sprot.clone());
    cat_a.insert_named_vault("sprot", base_sprot.clone());
    cat_a.insert_named_vault("pfam_a", base_pfam.clone());
    let (_, default_from_a) = cat_a
        .resolve_targets(None)
        .unwrap()
        .targets
        .into_iter()
        .next()
        .unwrap();
    let (_, sprot_from_a) = cat_a.resolve_single_named_vault("sprot").unwrap();

    let mut cat_b = VaultCatalog::new("pfam_a", base_pfam.clone());
    cat_b.insert_named_vault("pfam_a", base_pfam.clone());
    cat_b.insert_named_vault("sprot", base_sprot);
    let (_, sprot_from_b) = cat_b.resolve_single_named_vault("sprot").unwrap();

    assert_eq!(default_from_a.domain_vaults().len(), 1);
    assert_eq!(sprot_from_a.domain_vaults().len(), 1);
    assert!(sprot_from_a.env_vaults().is_empty());

    let src_fasta = format!(">P12931\n{}", residues_to_string(&src_seq));
    for svc in [&sprot_from_a, &sprot_from_b] {
        let rep = svc
            .audit_construct(&build_audit_query(&src_fasta, "sprot"))
            .unwrap();
        let doms = &rep.chains[0].domains;
        assert_eq!(doms.len(), 2);
        assert_eq!(
            (doms[0].span.start_1based(), doms[0].span.end_1based()),
            (10, 49)
        );
        assert_eq!(
            (doms[1].span.start_1based(), doms[1].span.end_1based()),
            (65, 110)
        );
        assert!(!doms[0].label.starts_with("Domain "));
        let lnks = &rep.chains[0].inter_domain_linkers;
        assert_eq!(lnks.len(), 1);
        assert_eq!(lnks[0].span.start_1based(), 50);
        assert_eq!(lnks[0].span.end_1based(), 64);
    }

    let mylk_crop_fasta = format!(">Q15746\n{}", residues_to_string(&mylk_seq[1449..1610]));
    let mylk_rep = base_pfam
        .audit_construct(&build_audit_query(&mylk_crop_fasta, "pfam_a"))
        .unwrap();
    let mylk_lnks = &mylk_rep.chains[0].inter_domain_linkers;
    assert_eq!(mylk_lnks.len(), 1);
    assert_eq!(mylk_lnks[0].span.start_1based(), 71);
    assert_eq!(mylk_lnks[0].span.end_1based(), 85);

    assert_3producer_holo_zn_parity(&sprot_from_a, &zn_seq);
    assert_multidomain_ranged_selection(&sprot_from_a, &base_pfam);
}

fn assert_multidomain_ranged_selection(
    sprot_svc: &VaultService<LocalMmapStorage>,
    pfam_svc: &VaultService<LocalMmapStorage>,
) {
    // 1. Multi-domain `DomainSlice` (`MYLK_HUMAN/100-159`, `1460-1519`, `1535-1604`):
    //    `Q15746/1535-1604` bridges `Q15746 -> MYLK_HUMAN` with `stem_cap = 64` and selects the 3rd brick (70 aa), NOT 60-aa brick #1!
    let geom_pkinase = pfam_svc
        .measure_3d_by_accession("Q15746/1535-1604", Vec::new())
        .unwrap();
    assert_eq!(geom_pkinase.seq_len, 70);

    let params_3di =
        Structural3DiSearchParams::from_min_3di_and_limit(0, NonZeroU32::new(10).unwrap());
    let all_filter = MetadataFilterSpec::default();
    let hits_pkinase = pfam_svc
        .search_3di_with_params("Q15746/1535-1604", &params_3di, &all_filter)
        .unwrap();
    assert!(!hits_pkinase.is_empty());

    // 2. Fuzzy boundary-shifted `SRC_HUMAN/66-110` skips `SRC_HUMAN/10-49` and matches `SRC_HUMAN/65-110` via Tier 3c reciprocal overlap
    let hits_fuzzy_sh2 = pfam_svc
        .search_3di_with_params("SRC_HUMAN/66-110", &params_3di, &all_filter)
        .unwrap();
    assert!(!hits_fuzzy_sh2.is_empty());

    // 3. `P12931` has NO `.p3d` chain -> Tier 3c slices `P12931/65-110` (`BySequenceOnly`) from 120-aa `FullLengthProtein` `sprot`,
    //    while `P12931/65-200` (`> 120 aa`) fails closed!
    let hits_p12931_sh2 = sprot_svc
        .search_3di_with_params("P12931/65-110", &params_3di, &all_filter)
        .unwrap();
    assert!(!hits_p12931_sh2.is_empty());
    assert!(
        sprot_svc
            .search_3di_with_params("P12931/65-200", &params_3di, &all_filter)
            .is_err()
    );
}

fn assert_3producer_holo_zn_parity(sprot_svc: &VaultService<LocalMmapStorage>, zn_seq: &[Residue]) {
    let geom = sprot_svc
        .measure_3d_geometry(&Geometry3dQuery::new(SeqId::new(1).unwrap(), Vec::new()))
        .unwrap();
    assert_eq!(
        geom.spatial_conservation
            .as_ref()
            .unwrap()
            .metal_coordinated_cysteines_count,
        3
    );

    let zn_fasta = format!(">sp|P04637|P53_HUMAN\n{}", residues_to_string(zn_seq));
    let zn_audit = sprot_svc
        .audit_construct(&build_audit_query(&zn_fasta, "sprot"))
        .unwrap();
    assert_eq!(
        zn_audit.chains[0]
            .surface_audit
            .as_ref()
            .unwrap()
            .metal_coordinated_cysteines_count,
        3
    );

    let inspected = sprot_svc
        .inspect_cluster(ClusterSelector::ById(ClusterId::new(1).unwrap()), 10)
        .unwrap();
    assert_eq!(
        inspected
            .spatial_conservation
            .as_ref()
            .unwrap()
            .metal_coordinated_cysteines_count,
        3
    );
    assert_eq!(
        inspected
            .cofactor_contact_positions
            .iter()
            .copied()
            .map(pvault_core::types::Pos1::get)
            .collect::<Vec<_>>(),
        vec![12, 15, 52, 56],
        "ClusterInspectionDto::cofactor_contact_positions must emit 1-based CentroidCol1 coordinates"
    );
}

fn build_single_member_cluster(
    family: &str,
    acc: &str,
    desc: &str,
    seq: &[Residue],
    tax_id: u32,
) -> IngestCluster {
    IngestCluster {
        family_accession: family.to_owned(),
        family_id_name: family.to_owned(),
        centroid: seq.to_vec(),
        col_entropy_bins: vec![EntropyBin::Conserved; seq.len()],
        members: vec![IngestMember::centroid(
            acc.to_owned(),
            desc.to_owned(),
            TaxId::new(tax_id),
            u16::try_from(seq.len()).unwrap(),
        )],
    }
}

#[test]
fn test_wave_a2_discover_sibling_domain_vaults_ignores_tmp_and_hidden_dotfiles() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let seq = deterministic_protein(909, 40);

    let sprot_path = dir.join("sprot.pvault");
    let mut sw = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein)
        .with_spool_dir(dir);
    sw.add_cluster(build_single_member_cluster(
        "FamSprot",
        "sp|P12931|SRC_HUMAN",
        "Tyrosine-protein kinase Src",
        &seq,
        9606,
    ))
    .unwrap();
    sw.finish(&sprot_path).unwrap();
    let sprot_reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&sprot_path).unwrap()).unwrap());

    // Stage a real, valid `.tmp_pfam_a.pvault` + `.tmp_pfam_a.pdom` (atomic PVC swap staging prefix)
    let tmp_pfam_path = dir.join(".tmp_pfam_a.pvault");
    let mut tw = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::DomainSlice)
        .with_spool_dir(dir);
    tw.add_cluster_with_tiers(
        build_single_member_cluster("PF00018.1", "SRC_HUMAN/1-20", "SH3", &seq[0..20], 9606),
        &[1u8],
    )
    .unwrap();
    tw.finish(&tmp_pfam_path).unwrap();
    assert!(dir.join(".tmp_pfam_a.pdom").is_file());

    // 1. Only `.tmp_pfam_a.{pvault,pdom}` present -> MUST be ignored (`INV-PVAULT-DEPLOY-3`)
    let none_discovered =
        pvault_storage::discover_sibling_domain_vaults(&sprot_path, &sprot_reader);
    assert!(
        none_discovered.is_empty(),
        "atomic-swap .tmp_pfam_a dotfile must never be mmap'd or attached"
    );

    // 2. Add canonical `pfam_a.{pvault,pvpack,pdom}` alongside `.tmp_pfam_a.*` -> MUST attach ONLY `pfam_a` (len == 1)
    let pfam_path = dir.join("pfam_a.pvault");
    std::fs::copy(&tmp_pfam_path, &pfam_path).unwrap();
    std::fs::copy(dir.join(".tmp_pfam_a.pdom"), dir.join("pfam_a.pdom")).unwrap();
    if dir.join(".tmp_pfam_a.pvpack").is_file() {
        std::fs::copy(dir.join(".tmp_pfam_a.pvpack"), dir.join("pfam_a.pvpack")).unwrap();
    }

    let discovered = pvault_storage::discover_sibling_domain_vaults(&sprot_path, &sprot_reader);
    assert_eq!(discovered.len(), 1);
    assert!(discovered[0].domain_sidecar().is_some());
}

#[test]
fn test_wave_a2_af_f1_backed_chimera_fallback_and_exp_only_canon_len_tier() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let p53_393 = deterministic_protein(1010, 393);
    let mut chimera_800 = deterministic_protein(2020, 790);
    chimera_800.extend_from_slice(&p53_393[..10]);

    // 1. `.p3d` holds `"AF-P04637-F1"` + chimeric `"6T58_A"` -> `"P04637"` MUST reject `6T58_A` and resolve `AF-P04637-F1`
    let af_p3d_path = dir.join("af_f1_chimera.p3d");
    let mut af_w = StructureVaultWriter::new().with_spool_dir(dir);
    af_w.add_chain(build_test_p3d_chain(
        "6T58_A",
        Some("P04637"),
        &chimera_800,
        0,
        StructureSource::WwPdb,
        Some(120),
    ))
    .unwrap();
    af_w.add_chain(build_test_p3d_chain(
        "AF-P04637-F1",
        Some("P53_HUMAN"),
        &p53_393,
        0,
        StructureSource::AfdbSwissProt,
        None,
    ))
    .unwrap();
    af_w.finish(&af_p3d_path).unwrap();
    let af_p3d = StructureVaultReader::open_path(&af_p3d_path).unwrap();
    assert_eq!(
        af_p3d
            .resolve_and_load_chain_by_selector("P04637")
            .unwrap()
            .accession,
        "AF-P04637-F1"
    );

    // 2. Experimental-only `.p3d` (`380 aa` full-length @ 2.20 Å vs `280 aa` domain @ 1.50 Å + `800 aa` chimera @ 1.20 Å):
    //    `fallback_canon_ref` (`393 aa` in FullLengthProtein `.pvault`) keeps `380 aa` in FullOrNearFull ahead of `280 aa`!
    let sprot_path = dir.join("sprot_exp_only.pvault");
    let mut sw = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein)
        .with_spool_dir(dir);
    sw.add_cluster(build_single_member_cluster(
        "P53_FULL",
        "sp|P04637|P53_HUMAN",
        "Cellular tumor antigen p53",
        &p53_393,
        9606,
    ))
    .unwrap();
    sw.finish(&sprot_path).unwrap();

    let exp_p3d_path = dir.join("exp_only.p3d");
    let mut ew = StructureVaultWriter::new().with_spool_dir(dir);
    ew.add_chain(build_test_p3d_chain(
        "6T58_A",
        Some("P04637"),
        &chimera_800,
        0,
        StructureSource::WwPdb,
        Some(120),
    ))
    .unwrap();
    ew.add_chain(build_test_p3d_chain(
        "2OCJ_A",
        Some("P04637"),
        &p53_393[50..330],
        50,
        StructureSource::WwPdb,
        Some(150),
    ))
    .unwrap();
    ew.add_chain(build_test_p3d_chain(
        "8F2H_A",
        Some("P04637"),
        &p53_393[0..380],
        0,
        StructureSource::WwPdb,
        Some(220),
    ))
    .unwrap();
    ew.finish(&exp_p3d_path).unwrap();

    let sprot_reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&sprot_path).unwrap()).unwrap());
    let exp_p3d = Arc::new(StructureVaultReader::open_path(&exp_p3d_path).unwrap());
    let sprot_svc = VaultService::new(sprot_reader).with_structure_vault(exp_p3d);

    let resolved = sprot_svc
        .resolve_and_load_p3d_chain_canonical("P04637", false)
        .unwrap();
    assert_eq!(resolved.accession, "8F2H_A");
    assert_eq!(resolved.residues.len(), 380);
}

#[test]
fn test_wave_a2_afdb_selector_resolves_pipe_prefixed_primary_accession_across_surfaces() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let p53_393 = deterministic_protein(7701, 393);

    let sprot_path = dir.join("sprot_pipe.pvault");
    let mut sw = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein)
        .with_spool_dir(dir);
    sw.add_cluster(build_single_member_cluster(
        "P53_FULL",
        "sp|P04637|P53_HUMAN",
        "Cellular tumor antigen p53",
        &p53_393,
        9606,
    ))
    .unwrap();
    sw.finish(&sprot_path).unwrap();

    // Production structures.p3d stores AfdbSwissProt with pipe-prefixed primary_accession "sp|P04637|P53_HUMAN"
    // alongside experimental crystal "1TUP_A" (94..=292).
    let p3d_path = dir.join("structures_pipe.p3d");
    let mut pw = StructureVaultWriter::new().with_spool_dir(dir);
    pw.add_chain(build_test_p3d_chain(
        "1TUP_A",
        Some("P04637"),
        &p53_393[93..292],
        93,
        StructureSource::WwPdb,
        Some(220),
    ))
    .unwrap();
    pw.add_chain(build_test_p3d_chain(
        "sp|P04637|P53_HUMAN",
        Some("P53_HUMAN"),
        &p53_393,
        0,
        StructureSource::AfdbSwissProt,
        None,
    ))
    .unwrap();
    pw.finish(&p3d_path).unwrap();

    let sprot_reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&sprot_path).unwrap()).unwrap());
    let p3d = Arc::new(StructureVaultReader::open_path(&p3d_path).unwrap());
    let sprot_svc = VaultService::new(sprot_reader).with_structure_vault(p3d);

    let geom = sprot_svc
        .measure_3d_by_accession("AF-P04637-F1-model_v4", Vec::new())
        .unwrap();
    assert_eq!(geom.accession, "sp|P04637|P53_HUMAN");
    assert_eq!(geom.seq_len, 393);

    let pdb_txt = sprot_svc
        .export_pdb_by_accession("AF-P04637-F1-model_v4", 0)
        .unwrap();
    assert!(pdb_txt.contains("ATOM"));

    let ranged_geom = sprot_svc
        .measure_3d_by_accession("AF-P04637-F1-model_v4/1-50", Vec::new())
        .unwrap();
    assert_eq!(ranged_geom.seq_len, 50);

    let params_3di =
        Structural3DiSearchParams::from_min_3di_and_limit(0, NonZeroU32::new(10).unwrap());
    let hits = sprot_svc
        .search_3di_with_params(
            "AF-P04637-F1-model_v4",
            &params_3di,
            &MetadataFilterSpec::default(),
        )
        .unwrap();
    assert!(hits.iter().any(|h| h.accession == "sp|P04637|P53_HUMAN"));
}

#[test]
fn test_wave_a2_pipe_prefixed_multitile_afdb_stitching_and_f2_selector() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let mylk_1914 = deterministic_protein(7719, 1914);

    let p3d_path = dir.join("multitile_pipe.p3d");
    let mut pw = StructureVaultWriter::new().with_spool_dir(dir);
    pw.add_chain(build_test_p3d_chain(
        "sp|Q15746|MYLK_HUMAN",
        Some("MYLK_HUMAN"),
        &mylk_1914[0..1400],
        0,
        StructureSource::AfdbSwissProt,
        None,
    ))
    .unwrap();
    pw.add_chain(build_test_p3d_chain(
        "sp|Q15746-F2|MYLK_HUMAN",
        Some("MYLK_HUMAN"),
        &mylk_1914[514..1914],
        514,
        StructureSource::AfdbSwissProt,
        None,
    ))
    .unwrap();
    pw.finish(&p3d_path).unwrap();

    let p3d = Arc::new(StructureVaultReader::open_path(&p3d_path).unwrap());
    let stitched = p3d
        .stitch_canonical_reference_residues("Q15746")
        .expect("pipe-prefixed F1 + F2 tiles must stitch cleanly");
    assert_eq!(stitched.len(), 1914);
    assert_eq!(stitched, mylk_1914);

    let f2_chain = p3d
        .resolve_and_load_chain_by_selector("AF-Q15746-F2-model_v4")
        .unwrap();
    assert_eq!(f2_chain.accession, "sp|Q15746-F2|MYLK_HUMAN");
    assert_eq!(f2_chain.residues.len(), 1400);
    assert_eq!(f2_chain.span.start_1based(), 515);
}

fn synthesize_src_family_cluster() -> (IngestCluster, Vec<Residue>) {
    use pvault_core::blosum::decode_sub_rank;
    use pvault_core::types::SubRank;

    let src_drome = deterministic_protein(8801, 165);
    let mut src_human = Vec::with_capacity(165);
    let mut ops = Vec::new();
    for blk in 0..41usize {
        let base = blk * 4;
        src_human.extend_from_slice(&src_drome[base..base + 3]);
        ops.push(DeltaOp::Match {
            len: NonZeroU16::new(3).unwrap(),
        });
        src_human.push(decode_sub_rank(src_drome[base + 3], SubRank::R0));
        ops.push(DeltaOp::Substitute {
            ranks: vec![SubRank::R0],
        });
    }
    src_human.push(src_drome[164]);
    ops.push(DeltaOp::Match {
        len: NonZeroU16::new(1).unwrap(),
    });
    let cluster = IngestCluster {
        family_accession: "SRC_FAMILY".to_owned(),
        family_id_name: "SRC_FAMILY".to_owned(),
        centroid: src_drome,
        col_entropy_bins: vec![EntropyBin::Conserved; 165],
        members: vec![
            IngestMember::centroid(
                "sp|Q9V9J3|SRC42_DROME".to_owned(),
                "Tyrosine-protein kinase Src42A".to_owned(),
                TaxId::new(7227),
                165,
            ),
            IngestMember::aligned_member(
                "sp|P12931|SRC_HUMAN".to_owned(),
                "Proto-oncogene tyrosine-protein kinase Src".to_owned(),
                TaxId::new(9606),
                165,
                75,
                100,
                SequenceDelta { start_pos: 0, ops },
            ),
        ],
    };
    (cluster, src_human)
}

fn build_src_vs_fgr_audit_fixture(
    dir: &Path,
) -> (
    VaultService<LocalMmapStorage>,
    Arc<VaultReader<LocalMmapStorage>>,
    Vec<Residue>,
) {
    let (src_cluster, src_human) = synthesize_src_family_cluster();
    let mut fgr_viral = deterministic_protein(8802, 10);
    fgr_viral.extend_from_slice(&src_human[19..119]);
    fgr_viral.extend_from_slice(&deterministic_protein(8803, 60));

    let sprot_path = dir.join("sprot_src.pvault");
    let mut sw = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein)
        .with_spool_dir(dir);
    sw.add_cluster(build_single_member_cluster(
        "FGR_VIRAL",
        "sp|P00544|FGR_FSVGR",
        "Tyrosine-protein kinase transforming protein Fgr",
        &fgr_viral,
        11676,
    ))
    .unwrap();
    sw.add_cluster(src_cluster).unwrap();
    sw.add_cluster(build_single_member_cluster(
        "PKINASE_TYR",
        "sp|P00519|ABL1_HUMAN",
        "Kinase catalytic module",
        &src_human[119..165],
        9606,
    ))
    .unwrap();
    let p53_decoy: Vec<Residue> = (0..165)
        .map(|k| [Residue::W, Residue::C, Residue::H, Residue::M][k % 4])
        .collect();
    sw.add_cluster(build_single_member_cluster(
        "P53_DECOY",
        "sp|P04637|P53_HUMAN",
        "Cellular tumor antigen p53",
        &p53_decoy,
        9606,
    ))
    .unwrap();
    sw.finish(&sprot_path).unwrap();

    let pfam_path = dir.join("pfam_src.pvault");
    let mut pw = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::DomainSlice)
        .with_spool_dir(dir);
    for (fam_id, acc, slice) in [
        ("SH3_1", "SRC_HUMAN/20-59", &src_human[19..59]),
        ("SH2", "SRC_HUMAN/70-109", &src_human[69..109]),
        ("SH3_1", "SRC42_DROME/20-59", &src_human[19..59]),
        ("SH2", "SRC42_DROME/70-109", &src_human[69..109]),
        ("SH3_1", "FGR_FSVGR/11-50", &fgr_viral[10..50]),
        ("SH2", "FGR_FSVGR/61-100", &fgr_viral[60..100]),
        ("P53_TAD", "P53_HUMAN/15-54", &p53_decoy[14..54]),
        ("P53", "P53_HUMAN/75-124", &p53_decoy[74..124]),
    ] {
        pw.add_cluster_with_tiers(
            build_single_member_cluster(fam_id, acc, fam_id, slice, 9606),
            &[1u8],
        )
        .unwrap();
    }
    pw.finish(&pfam_path).unwrap();

    let sprot_reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&sprot_path).unwrap()).unwrap());
    let pfam_reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&pfam_path).unwrap()).unwrap());
    let sprot_svc =
        VaultService::new(Arc::clone(&sprot_reader)).with_domain_vaults(vec![pfam_reader]);
    (sprot_svc, sprot_reader, src_human)
}

#[test]
fn test_wave_a2_seeded_unique_member_promotes_own_cluster_and_exact_parent_domain_projection() {
    let tmp = tempfile::tempdir().unwrap();
    let (sprot_svc, sprot_reader, src_human) = build_src_vs_fgr_audit_fixture(tmp.path());

    let src_sid = sprot_reader
        .metadata()
        .lookup_accession("sp|P12931|SRC_HUMAN")
        .unwrap();
    let expected_src_cid = sprot_reader
        .index_view()
        .cluster_id_for_seq(src_sid)
        .unwrap();
    let mut cand_bm = roaring::RoaringBitmap::new();
    cand_bm.insert(src_sid.get());

    // 1. Singleton WHERE seeding (`accession = 'sp|P12931|SRC_HUMAN'`): promotes SRC_HUMAN's cluster to matched[0],
    //    anchors exact WT member (`INV-W4A-2`) with 0 mutations / ΔE = 0.0 / 100% identity even when centroid is 75% id,
    //    AND projects exact [20, 59] + [70, 109] domains!
    let mut seeded_q = build_audit_query("", "sprot");
    seeded_q.candidate_seqs = Some(&cand_bm);
    let rep = sprot_svc.audit_construct(&seeded_q).unwrap();
    assert_eq!(
        rep.chains[0].matched_accession.as_deref(),
        Some("sp|P12931|SRC_HUMAN")
    );
    assert_eq!(rep.chains[0].cluster_id, Some(expected_src_cid.get()));
    let fit = rep.chains[0].construct_fitness.as_ref().expect(
        "Exact WT member SRC_HUMAN must anchor cleanly via INV-W4A-2 even at 75% centroid id",
    );
    assert_eq!(fit.mutated_positions, 0);
    assert!((fit.reference_pct_id - 100.0).abs() < 0.05);
    assert!(fit.delta_e_total.abs() < 1e-4);
    assert_eq!(
        fit.effect_class,
        Some(pvault_core::epistasis::MutationalEffectClass::NearlyNeutral)
    );
    assert_eq!(rep.chains[0].domains.len(), 2);
    assert_eq!(
        (
            rep.chains[0].domains[0].span.start_1based(),
            rep.chains[0].domains[0].span.end_1based()
        ),
        (20, 59)
    );
    assert_eq!(
        (
            rep.chains[0].domains[1].span.start_1based(),
            rep.chains[0].domains[1].span.end_1based()
        ),
        (70, 109)
    );
    assert_eq!(rep.chains[0].inter_domain_linkers.len(), 1);
    assert_eq!(
        (
            rep.chains[0].inter_domain_linkers[0].span.start_1based(),
            rep.chains[0].inter_domain_linkers[0].span.end_1based()
        ),
        (60, 69)
    );

    // 2. Cropped construct FASTA with `>sp|P12931|SRC_HUMAN_crop` header (`residues 15..119`, 105 aa) where
    //    `FGR_FSVGR` (`110 aa >= 109`) competes in Tier 1: `resolve_preferred_exact_chain_sid` prefers
    //    exact `sp|P12931|SRC_HUMAN` (`165 aa`), yielding `[6, 45]` and `[56, 95]` with zero 9-aa shift!
    let cropped_fasta = format!(
        ">sp|P12931|SRC_HUMAN_crop\n{}",
        residues_to_string(&src_human[14..119])
    );
    let crop_rep = sprot_svc
        .audit_construct(&build_audit_query(&cropped_fasta, "sprot"))
        .unwrap();
    assert_eq!(crop_rep.chains[0].domains.len(), 2);
    assert_eq!(
        (
            crop_rep.chains[0].domains[0].span.start_1based(),
            crop_rep.chains[0].domains[0].span.end_1based()
        ),
        (6, 45)
    );
    assert_eq!(
        (
            crop_rep.chains[0].domains[1].span.start_1based(),
            crop_rep.chains[0].domains[1].span.end_1based()
        ),
        (56, 95)
    );
}

#[test]
fn test_wave_a2_chimeric_fusion_and_mislabeled_header_domain_projection_guards() {
    use pvault_core::blosum::BLOSUM62_SCORES;

    let tmp = tempfile::tempdir().unwrap();
    let (sprot_svc, _sprot_reader, src_human) = build_src_vs_fgr_audit_fixture(tmp.path());

    // (a) Chimeric fusion construct: SRC_HUMAN[0..69] (N-tail + SH3_1 20..=59 + linker) fused to a
    //     non-homologous 96-aa GFP-like tail -> projects ONLY domain 1 (SH3_1) with 0 phantom linkers!
    let mut fusion_seq = src_human[0..69].to_vec();
    for &orig in &src_human[69..165] {
        let anti = [Residue::W, Residue::P, Residue::D, Residue::G]
            .into_iter()
            .find(|&cand| cand != orig && BLOSUM62_SCORES[orig.as_usize()][cand.as_usize()] < 0)
            .unwrap_or(Residue::W);
        fusion_seq.push(anti);
    }
    let fusion_fasta = format!(
        ">sp|P12931|SRC_HUMAN_SH3_FUSION\n{}",
        residues_to_string(&fusion_seq)
    );
    let fusion_rep = sprot_svc
        .audit_construct(&build_audit_query(&fusion_fasta, "sprot"))
        .unwrap();
    assert_eq!(
        fusion_rep.chains[0].domains.len(),
        1,
        "chimeric fusion tail must not inherit excised SH2 domain: {:?}",
        fusion_rep.chains[0].domains
    );
    assert_eq!(
        (
            fusion_rep.chains[0].domains[0].span.start_1based(),
            fusion_rep.chains[0].domains[0].span.end_1based()
        ),
        (20, 59)
    );
    assert!(
        fusion_rep.chains[0].inter_domain_linkers.is_empty(),
        "single surviving SH3 domain in chimeric fusion must emit 0 phantom linkers"
    );

    // (b) Stale/mislabeled exact FASTA header `>sp|P04637|P53_HUMAN` on SRC_HUMAN residues (where P04637
    //     is in sprot_src.pvault AND P53_HUMAN has 2 .pdom domains in pfam_src.pdom!) -> rejects P04637
    //     and resolves homologous [20, 59] + [70, 109] domains and [60, 69] linker!
    let mislabeled_fasta = format!(">sp|P04637|P53_HUMAN\n{}", residues_to_string(&src_human));
    let mis_rep = sprot_svc
        .audit_construct(&build_audit_query(&mislabeled_fasta, "sprot"))
        .unwrap();
    assert_eq!(mis_rep.chains[0].domains.len(), 2);
    assert_eq!(
        (
            mis_rep.chains[0].domains[0].span.start_1based(),
            mis_rep.chains[0].domains[0].span.end_1based()
        ),
        (20, 59)
    );
    assert_eq!(
        (
            mis_rep.chains[0].domains[1].span.start_1based(),
            mis_rep.chains[0].domains[1].span.end_1based()
        ),
        (70, 109)
    );
    assert_eq!(mis_rep.chains[0].inter_domain_linkers.len(), 1);
    assert_eq!(
        (
            mis_rep.chains[0].inter_domain_linkers[0]
                .span
                .start_1based(),
            mis_rep.chains[0].inter_domain_linkers[0].span.end_1based()
        ),
        (60, 69)
    );
}
