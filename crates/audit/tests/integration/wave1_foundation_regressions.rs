//! Wave-1 Construct Audit Foundation regression tests (Requirements 1–5):
//! 1. Disulfide Redox & Mass/A280/`met1_excised` SSOT (`ResolvedDisulfideState`, zero `DefaultByIntent`).
//! 2. Non-chimeric `.p3d` lookup/alias/federated/parent resolution & `pfam_a` domain-slice canonical upgrade / Stage-4 offset.
//! 3. Fail-closed `parent=` parsing (`>= 25 aa` canonical 20-AA only) + `AMBIGUOUS_RESIDUE_DETECTED` with `*`/`O`.
//! 4. `RawToExpressedCoordMap` zero `-1` drift / `**` / `> 65,535` gaps / truncation clamping, zero `@n_glycosylation` in `liability_motifs`, and post-cleavage cargo-standardized `template_coverage_pct`.
//! 5. Compartment-neutral `EXPOSED_FREE_CYSTEINE_3D` and secreted C-term tag linker Furin end-to-end.

use super::common::{
    ExperimentalP3dChainSpec, TestP3dChainSpec, TestP3dChainSpecExt, assert_coherent,
    build_deep_stockholm_cluster, build_deep_stockholm_cluster_cys_preserved,
    build_sto_p3d_service, build_sto_vault_service, make_experimental_chain_from_atoms,
    make_experimental_p3d_chain, parse_res, place_atom_with_cb, synthesize_globular_backbone,
    write_stockholm_pvault,
};
use pvault_audit::{
    AuditConflictCode, AuditObservationCode, AuditSkippedCode, ConstructAuditQuery, VaultAuditExt,
};
use pvault_core::biophysics::{AaComposition, ConstructCompartmentIntent};
use pvault_core::types::{REF_SEG_FLAG_PRIMARY_ACC, RawRefSeqSegment};
use pvault_query::reader::LookupQuery;
use pvault_query::service::{FederatedDedupMode, LookupEnrichment, VaultService, federated_lookup};
use pvault_storage::p3d::{
    LocalP3dMmapStorage, PreparedP3dChain, StructureVaultReader, StructureVaultWriter,
};
use std::path::Path;
use std::sync::Arc;

const LYSO_MATURE: &str = "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL";

fn write_prepared_p3d(
    dir: &Path,
    name: &str,
    chains: Vec<PreparedP3dChain>,
) -> Arc<StructureVaultReader<LocalP3dMmapStorage>> {
    let p3d_path = dir.join(format!("{name}.p3d"));
    let mut writer = StructureVaultWriter::new();
    for ch in chains {
        writer.add_prepared_chain(ch).expect("add prepared chain");
    }
    writer.finish(&p3d_path).expect("finish p3d writer");
    let storage = LocalP3dMmapStorage::open(&p3d_path).expect("open p3d mmap");
    Arc::new(StructureVaultReader::open(storage).expect("open p3d reader"))
}

fn make_ref_seg(
    atom_s: u16,
    atom_e: u16,
    ref_s1: u16,
    ref_e1: u16,
    acc: &str,
    primary: bool,
) -> RawRefSeqSegment {
    RawRefSeqSegment {
        ref_accession: RawRefSeqSegment::encode_ref_accession(acc).expect("encode ref acc"),
        chain_atom_start: atom_s,
        chain_atom_end: atom_e,
        ref_start_1based: ref_s1,
        ref_end_1based: ref_e1,
        flags: if primary { REF_SEG_FLAG_PRIMARY_ACC } else { 0 },
        reserved: [0; 7],
    }
}

fn deterministic_protein(len: usize, seed: u64) -> String {
    const AA: &[u8; 20] = b"ADEFGHIKLMNPQRSTVWYA";
    let mut s = String::with_capacity(len);
    s.push('M');
    let mut state = seed | 1;
    for _ in 1..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let idx = usize::try_from((state >> 33) % 19).unwrap_or(0);
        s.push(AA[idx] as char);
    }
    s
}

#[test]
fn wave1_req1_secreted_surface_3d_skipped_mw_exact_mass_and_a280_parity() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let tandem = format!("MRSLLILVLCFLPLAALG{LYSO_MATURE}GGGGS{LYSO_MATURE}");
    let sto = build_deep_stockholm_cluster_cys_preserved("LYSO_FAM", "P00698", LYSO_MATURE, &[]);
    let svc = build_sto_vault_service(tmp.path(), "lyso_no3d", &sto);

    let mut q = ConstructAuditQuery::new(&tandem);
    q.intent = ConstructCompartmentIntent::Secreted;
    let rep = svc.audit_construct(&q).expect("audit tandem lyso");
    assert_coherent("wave1_req1_secreted_no3d", &rep);

    assert!(
        rep.skipped
            .iter()
            .any(|s| s.code == AuditSkippedCode::Surface3dSkipped),
        "expected SURFACE_3D_SKIPPED without .p3d"
    );
    let ch = &rep.chains[0];
    let cp = ch.cleavage_profile.as_ref().expect("cleavage_profile");
    let em = ch.exact_mass.as_ref().expect("exact_mass");
    let expected_mat_mw = em
        .mature_reduced
        .as_ref()
        .map_or(em.expressed.average_da, |m| m.average_da);
    assert!(
        (f64::from(cp.mature_mw_da.expect("mature_mw_da")) - expected_mat_mw).abs() < 0.02,
        "cleavage_profile.mature_mw_da ({:?}) vs exact_mass ({expected_mat_mw})",
        cp.mature_mw_da
    );
    let cp_json = serde_json::to_value(cp).expect("serialize cleavage_profile");
    assert!(cp_json.get("mature_a280_molar_reduced").is_none());
    assert!(cp_json.get("mature_n_degron").is_none());
    assert!(cp_json.get("n_degron_summary").is_none());
}

#[test]
fn wave1_req1_cytosolic_3d_pdb_disulfide_met1_excised_uses_reduced_formula() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut seq_bytes = deterministic_protein(100, 0x51A1).into_bytes();
    seq_bytes[0] = b'M';
    seq_bytes[1] = b'A';
    seq_bytes[19] = b'C';
    seq_bytes[49] = b'C';
    let seq = String::from_utf8(seq_bytes).expect("utf8");
    let seq_res = parse_res(&seq);

    let mut atoms = synthesize_globular_backbone(&seq_res);
    // Place Cys20 (idx 19) and Cys50 (idx 49) CB atoms 3.7 Å apart (synthetic disulfide geometry).
    atoms[19] = place_atom_with_cb([5.0, 5.0, 5.0]);
    atoms[49] = place_atom_with_cb([8.7, 5.0, 5.0]);

    let sto = build_deep_stockholm_cluster_cys_preserved("CYTO_SS", "P90001", &seq, &[19, 49]);
    let p3d_ch = make_experimental_chain_from_atoms(ExperimentalP3dChainSpec {
        accession: "9CYT_A",
        secondary_accession: Some("P90001"),
        seq: &seq,
        atoms: &atoms,
        resolution_a: 1.8,
        cofactors: Vec::new(),
        cofactor_contacts: Vec::new(),
    });
    let svc = build_sto_p3d_service(tmp.path(), &sto, vec![p3d_ch]);

    let mut q = ConstructAuditQuery::new(&seq);
    q.intent = ConstructCompartmentIntent::Cytosolic;
    let rep = svc.audit_construct(&q).expect("cytosolic 3D audit");
    assert_coherent("wave1_req1_cytosolic_3d", &rep);

    let ch = &rep.chains[0];
    let sa = ch.surface_audit.as_ref().expect("surface_audit");
    assert!(sa.disulfide_pairs_total_count >= 1);
    assert!(
        rep.conflicts
            .iter()
            .any(|i| i.code == AuditConflictCode::DisulfideInCytosolic),
        "DISULFIDE_IN_CYTOSOLIC must still fire from raw 3D template disulfide"
    );
    let em = ch.exact_mass.as_ref().expect("exact_mass");
    let met_exc_avg = em
        .met1_excised_avg_da
        .expect("M-A construct must emit met1_excised_avg_da");
    let delta_da = em.expressed.average_da - met_exc_avg;
    assert!(
        (delta_da - 131.196).abs() < 0.05,
        "Cytosolic met1_excised must subtract Met1 strictly from reduced expressed mass (delta={delta_da:.3} Da)"
    );
    let cp = ch.cleavage_profile.as_ref().expect("cleavage_profile");
    let expected_reduced_a280 =
        AaComposition::from_residues(&seq_res).extinction_coeff_280_reduced();
    assert_eq!(cp.mature_a280_molar, expected_reduced_a280);
    assert!(
        (f64::from(cp.mature_mw_da.expect("mature_mw_da")) - em.expressed.average_da).abs() < 0.02
    );
}

fn build_chimera_test_chains(
    trxa_109: &str,
    puf60_104: &str,
    cah2_120: &str,
) -> (PreparedP3dChain, PreparedP3dChain) {
    let chimera_213 = format!("{trxa_109}{puf60_104}");
    let seg_trxa = make_ref_seg(0, 109, 1, 109, "P0AA25", true);
    let seg_partner = make_ref_seg(109, 213, 1, 104, "Q8IZT8", false);
    let chimera_prep = StructureVaultWriter::prepare_chain_input(
        TestP3dChainSpec::new("6LUR_D", &chimera_213)
            .secondary("P0AA25")
            .resolution(2.1)
            .geometry(pvault_test_utils::TestBackboneGeometry::CylindricalGlobular)
            .build(),
    )
    .expect("prepare chimera")
    .with_ref_segments(vec![seg_trxa, seg_partner]);

    let cah2_seg = make_ref_seg(0, 120, 1, 120, "P00918", true);
    let cah2_prep = StructureVaultWriter::prepare_chain_input(
        TestP3dChainSpec::new("2CBA_A", cah2_120)
            .secondary("P00918")
            .resolution(1.5)
            .geometry(pvault_test_utils::TestBackboneGeometry::CylindricalGlobular)
            .build(),
    )
    .expect("prepare cah2")
    .with_ref_segments(vec![cah2_seg]);
    (chimera_prep, cah2_prep)
}

#[test]
fn wave1_req2_chimeric_p3d_lookup_alias_federated_and_canonical_parent() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let trxa_109 = deterministic_protein(109, 0x0AA25);
    let puf60_104 = deterministic_protein(104, 0x81278);
    let cah2_120 = deterministic_protein(120, 0x00918);

    // Vault contains ONLY UniRef100_Q8IZT8 (human partner) + P00918 (CAH2_HUMAN) — NO P0AA25!
    let sto = format!(
        "{}{}",
        build_deep_stockholm_cluster("HS3S5_FAM", "UniRef100_Q8IZT8", &puf60_104, &[]),
        build_deep_stockholm_cluster("CAH2_FAM", "sp|P00918|CAH2_HUMAN", &cah2_120, &[]),
    );
    let reader = write_stockholm_pvault(tmp.path(), "uniref_mock", &sto).expect("write pvault");
    let (chimera_a, cah2_a) = build_chimera_test_chains(&trxa_109, &puf60_104, &cah2_120);
    let p3d_chimera_only = write_prepared_p3d(tmp.path(), "chimera_only", vec![chimera_a, cah2_a]);
    let svc_only = VaultService::new(reader).with_structure_vault(p3d_chimera_only.clone());
    svc_only.prewarm_p3d_join_index();

    let enr = LookupEnrichment::default();
    for query in ["P0AA25", "p0aa25", "P0AA25-1"] {
        let hits = svc_only
            .lookup(LookupQuery::ExactAccession(query), enr)
            .expect("lookup");
        assert!(
            hits.is_empty(),
            "single-vault lookup('{query}') leaked: {hits:?}"
        );
    }
    let direct_6lur = svc_only
        .lookup(LookupQuery::ExactAccession("6LUR_D"), enr)
        .expect("lookup 6LUR_D");
    assert_eq!(direct_6lur.len(), 1);
    assert_eq!(direct_6lur[0].accession, "6LUR_D");
    assert!(
        svc_only
            .lookup(LookupQuery::ExactAccession("P00918-2"), enr)
            .expect("P00918-2 exact")
            .is_empty(),
        "Explicit UniProt isoform ExactAccession('P00918-2') must fail closed without silent canonical fallback"
    );
    assert!(
        !svc_only
            .lookup(
                LookupQuery::AccessionStem {
                    stem: "P00918-2",
                    limit: std::num::NonZeroU32::MIN,
                },
                enr
            )
            .expect("P00918-2 stem")
            .is_empty(),
        "Explicit AccessionStem('P00918-2') continues to resolve canonical CAH2"
    );
    assert!(
        !svc_only
            .lookup(LookupQuery::ExactAccession("CAH2_HUMAN"), enr)
            .expect("CAH2_HUMAN")
            .is_empty()
    );

    // Federated 2-vault lookup (uniref_mock + empty_v2 sharing chimeric p3d) must also return 0!
    let sto_other =
        build_deep_stockholm_cluster("OTHER", "Q99999", &deterministic_protein(80, 99), &[]);
    let reader_other = write_stockholm_pvault(tmp.path(), "other_v2", &sto_other).expect("other");
    let svc_other = VaultService::new(reader_other).with_structure_vault(p3d_chimera_only);
    let fed_services = [("uniref_mock", svc_only), ("other_v2", svc_other)];
    for query in ["P0AA25", "p0aa25", "P0AA25-1"] {
        let fed_hits = federated_lookup(
            &fed_services,
            LookupQuery::ExactAccession(query),
            FederatedDedupMode::default(),
            enr,
        )
        .expect("federated lookup");
        assert!(
            fed_hits.is_empty(),
            "federated lookup('{query}') leaked: {fed_hits:?}"
        );
    }
    let mut q_fail = ConstructAuditQuery::new("");
    q_fail.parent = Some("P0AA25");
    assert!(fed_services[0].1.audit_construct(&q_fail).is_err());

    // When canonical 109-aa AFDB tile AF-P0AA25-F1 is ALSO present, parent="P0AA25" resolves 109 aa!
    let (chimera_b, cah2_b) = build_chimera_test_chains(&trxa_109, &puf60_104, &cah2_120);
    let afdb_prep = StructureVaultWriter::prepare_chain_input(
        TestP3dChainSpec::afdb("AF-P0AA25-F1", &trxa_109)
            .secondary("P0AA25")
            .geometry(pvault_test_utils::TestBackboneGeometry::CylindricalGlobular)
            .build(),
    )
    .expect("prepare afdb");
    let p3d_afdb = write_prepared_p3d(tmp.path(), "with_afdb", vec![chimera_b, afdb_prep, cah2_b]);
    let reader2 = write_stockholm_pvault(tmp.path(), "uniref_mock2", &sto).expect("write pvault2");
    let svc_afdb = VaultService::new(reader2).with_structure_vault(p3d_afdb);
    svc_afdb.prewarm_p3d_join_index();

    let mut q_ok = ConstructAuditQuery::new("");
    q_ok.parent = Some("P0AA25");
    let rep_ok = svc_afdb
        .audit_construct(&q_ok)
        .expect("parent='P0AA25' canonical TrxA");
    assert_coherent("wave1_req2_afdb_trxa", &rep_ok);
    assert_eq!(rep_ok.chains[0].seq_len, 109);
}

#[test]
fn wave1_req2_pfam_domain_slice_upgrade_and_stage4_offset_diagnostic() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let full_260 = deterministic_protein(260, 0xCA42);
    let slice_11_259 = &full_260[10..259]; // 249 aa (1-based 11..=259)
    assert_eq!(slice_11_259.len(), 249);

    let sto = format!(
        "{}{}",
        build_deep_stockholm_cluster("PF00194", "sp|P00918|CAH2_HUMAN/11-259", slice_11_259, &[]),
        build_deep_stockholm_cluster("PF99999", "CAH2_ENTRY/11-259", slice_11_259, &[]),
    );

    // 1. Without .p3d: parent="P00918" with sequence="" keeps 249-aa slice + emits PARENT_DOMAIN_SLICE_OFFSET.
    let svc_no3d = build_sto_vault_service(tmp.path(), "pfam_no3d", &sto);
    let mut q_no3d = ConstructAuditQuery::new("");
    q_no3d.parent = Some("P00918");
    let rep_no3d = svc_no3d
        .audit_construct(&q_no3d)
        .expect("pfam_no3d parent audit");
    assert_coherent("wave1_req2_pfam_no3d", &rep_no3d);
    assert_eq!(rep_no3d.chains[0].seq_len, 249);
    let offset_issue = rep_no3d
        .observations
        .iter()
        .find(|i| i.code == AuditObservationCode::ParentDomainSliceOffset)
        .expect("PARENT_DOMAIN_SLICE_OFFSET must survive parent-seeded sequence='' audit");
    assert!(
        offset_issue.message.contains("11..=259") && offset_issue.message.contains("-10"),
        "offset diagnostic should document slice range and shift: {}",
        offset_issue.message
    );

    // 2. With canonical 260-aa AFDB tile in .p3d: both P00918 and CAH2_ENTRY upgrade to 260 aa.
    let afdb_260 = TestP3dChainSpec::afdb("AF-P00918-F1", &full_260)
        .secondary("P00918")
        .geometry(pvault_test_utils::TestBackboneGeometry::CylindricalGlobular)
        .build();
    let afdb_entry = TestP3dChainSpec::afdb("AF-CAH2_ENTRY-F1", &full_260)
        .secondary("CAH2_ENTRY")
        .geometry(pvault_test_utils::TestBackboneGeometry::CylindricalGlobular)
        .build();
    let svc_3d = build_sto_p3d_service(tmp.path(), &sto, vec![afdb_260, afdb_entry]);

    for parent_tok in ["P00918", "CAH2_ENTRY"] {
        let mut q_up = ConstructAuditQuery::new("");
        q_up.parent = Some(parent_tok);
        let rep_up = svc_3d
            .audit_construct(&q_up)
            .expect("canonical upgrade audit");
        assert_coherent("wave1_req2_pfam_upgraded", &rep_up);
        assert_eq!(rep_up.chains[0].seq_len, 260);
        assert!(rep_up.chains[0].cluster_id.is_some());
        assert!(
            !rep_up
                .observations
                .iter()
                .any(|i| i.code == AuditObservationCode::ParentDomainSliceOffset)
        );
    }

    // 3. Explicit user domain-slice request preserves the requested 249-aa slice without upgrading.
    let mut q_explicit = ConstructAuditQuery::new("");
    q_explicit.parent = Some("sp|P00918|CAH2_HUMAN/11-259");
    let rep_exp = svc_3d
        .audit_construct(&q_explicit)
        .expect("explicit domain slice");
    assert_eq!(rep_exp.chains[0].seq_len, 249);
}

#[test]
fn wave1_req3_fail_closed_parent_parsing_and_ambiguous_residue_with_stop_and_o() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let wt = deterministic_protein(60, 0x3333);
    let sto = build_deep_stockholm_cluster("TEST_FAM", "P12345", &wt, &[]);
    let svc = build_sto_vault_service(tmp.path(), "req3", &sto);

    for bad_parent in [
        "THIOREDOXIN",
        "NOTANACCESSIONNAME",
        "ACDEFGHIKLMNPQRSTVWYACDE",
        "ACDEFGHIKLMNPQRSTVWYACDEO",
        "ACDEFGHIKLMNPQRSTVWYACDEX",
    ] {
        let mut q = ConstructAuditQuery::new("");
        q.parent = Some(bad_parent);
        let err = svc
            .audit_construct(&q)
            .expect_err(&format!("parent='{bad_parent}' must fail closed"));
        let msg = err.to_string();
        assert!(
            msg.contains("accession not found") && msg.contains(">= 25 aa"),
            "{msg}"
        );
    }

    let mut q_ok = ConstructAuditQuery::new("");
    q_ok.parent = Some("ACDEFGHIKLMNPQRSTVWYACDEF");
    let rep_ok = svc.audit_construct(&q_ok).expect("25-aa canonical parent");
    assert_eq!(rep_ok.chains[0].seq_len, 25);

    // Pre-stop X/B/O are retained and audited; internal `*` truncates before `*` (`INV-W7-7`).
    let seq_mixed = format!("MACDEXBFGHO*{}", "ADEFGHI".repeat(8));
    let rep_mix = svc
        .audit_construct(&ConstructAuditQuery::new(&seq_mixed))
        .expect("mixed special chars");
    assert_coherent("wave1_req3_mixed", &rep_mix);
    assert_eq!(rep_mix.chains[0].seq_len, 11);
    assert!(
        rep_mix.has_conflict_code(AuditConflictCode::InternalStopCodon),
        "{:?}",
        rep_mix.conflicts
    );
    assert!(
        rep_mix.has_observation_code(AuditObservationCode::AmbiguousResidueDetected),
        "{:?}",
        rep_mix.observations
    );
    assert!(
        rep_mix.has_conflict_code(AuditConflictCode::PyrrolysineUagRecodingRisk),
        "{:?}",
        rep_mix.conflicts
    );
}

#[test]
fn wave1_req4_coord_map_zero_drift_consecutive_stops_high_gap_and_truncation() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let wt = deterministic_protein(60, 0x4444);
    let sto = build_deep_stockholm_cluster("REQ4_FAM", "P44444", &wt, &[]);
    let svc = build_sto_vault_service(tmp.path(), "req4", &sto);

    // Pre-stop `X` and `O` retain exact raw/expressed positions; internal `*` truncates strictly
    // before `*` (`INV-W7-7`), isolating post-stop untranslated residues (`X` after `*` ignored).
    let seq1 = format!("MACDEXFGHO*X{}", "ADEFGHIKLM".repeat(5));
    let rep1 = svc
        .audit_construct(&ConstructAuditQuery::new(&seq1))
        .expect("coord map audit");
    assert_coherent("wave1_req4_coord_map", &rep1);
    assert_eq!(rep1.chains[0].seq_len, 10);
    let stop = rep1
        .conflicts
        .iter()
        .find(|i| i.code == AuditConflictCode::InternalStopCodon)
        .expect("stop");
    let ambig = rep1
        .observations
        .iter()
        .find(|i| i.code == AuditObservationCode::AmbiguousResidueDetected)
        .expect("ambig");
    let pyl = rep1
        .conflicts
        .iter()
        .find(|i| i.code == AuditConflictCode::PyrrolysineUagRecodingRisk)
        .expect("pyl");
    assert!(stop.message.contains(" 11"), "{}", stop.message);
    assert!(ambig.message.contains(" 6"), "{}", ambig.message);
    assert!(
        !ambig.message.contains(" 12"),
        "post-stop X at raw 12 must be isolated: {}",
        ambig.message
    );
    assert!(pyl.message.contains("Pyl10"), "{}", pyl.message);

    let seq2 = format!("MACDE**FGHI{}", "ADEFGHIKLM".repeat(5));
    let rep2 = svc
        .audit_construct(&ConstructAuditQuery::new(&seq2))
        .expect("double stop");
    let stop2 = rep2
        .conflicts
        .iter()
        .find(|i| i.code == AuditConflictCode::InternalStopCodon)
        .expect("double stop issue");
    assert!(stop2.message.contains("6, 7"), "{}", stop2.message);

    let seq_huge_gaps = format!("{}MACDE*X{}", "-".repeat(70_000), "ADEFGHIKLM".repeat(5));
    let rep_gaps = svc
        .audit_construct(&ConstructAuditQuery::new(&seq_huge_gaps))
        .expect("high-gap paste");
    assert_coherent("wave1_req4_high_gaps", &rep_gaps);
    let stop_big = rep_gaps
        .conflicts
        .iter()
        .find(|i| i.code == AuditConflictCode::InternalStopCodon)
        .expect("high-gap stop");
    assert!(stop_big.message.contains("70006"), "{}", stop_big.message);

    let ch1 = "A".repeat(16_300);
    let ch2 = format!("{}*X{}", "G".repeat(50), "V".repeat(200));
    let trunc_fasta = format!(">C1\n{ch1}\n>C2\n{ch2}\n");
    let rep_trunc = svc
        .audit_construct(&ConstructAuditQuery::new(&trunc_fasta))
        .expect("truncated multichain");
    assert_coherent("wave1_req4_truncation_bounds", &rep_trunc);
    assert!(rep_trunc.chains[1].seq_len <= 84);
}

#[test]
fn wave1_req4_dna_truncation_keeps_spans_in_bounds() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let wt = deterministic_protein(60, 0x4445);
    let sto = build_deep_stockholm_cluster("REQ4_DNA", "P44445", &wt, &[]);
    let svc = build_sto_vault_service(tmp.path(), "req4_dna", &sto);

    // Multi-chain DNA translation hitting MAX_AUDIT_RESIDUES = 16,384 mid-chain with ambiguous
    // codons beyond `rem` must preserve span.end_1based() <= chain.seq_len!
    let dna_c1 = format!("ATG{}", "GCT".repeat(16_349)); // 16,350 aa (49,050 bp)
    let dna_c2 = format!("ATG{}{}{}TAA", "GCT".repeat(40), "NNN", "GCT".repeat(40));
    let dna_fasta = format!(">D1\n{dna_c1}\n>D2\n{dna_c2}\n");
    let mut q_dna = ConstructAuditQuery::new(&dna_fasta);
    q_dna.dna_input_mode = pvault_core::dna::DnaInputMode::Frame1;
    let rep_dna_trunc = svc
        .audit_construct(&q_dna)
        .expect("truncated DNA multichain");
    assert_coherent("wave1_req4_dna_truncation_bounds", &rep_dna_trunc);
    assert!(rep_dna_trunc.chains[1].seq_len <= 34);
}

#[test]
fn wave1_req4_zero_nglyc_in_liability_motifs_and_tagged_cargo_coverage_framing() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut cargo_bytes = deterministic_protein(100, 0x7777).into_bytes();
    cargo_bytes[19] = b'N';
    cargo_bytes[20] = b'A';
    cargo_bytes[21] = b'S';
    cargo_bytes[22] = b'A';
    let cargo = String::from_utf8(cargo_bytes).expect("utf8");

    let sto = build_deep_stockholm_cluster("CARGO_FAM", "P77777", &cargo, &[]);
    let p3d_ch = make_experimental_p3d_chain("7CAR_A", Some("P77777"), &cargo, 1.9);
    let svc = build_sto_p3d_service(tmp.path(), &sto, vec![p3d_ch]);

    let his_tev_cargo = format!("MHHHHHHSSGENLYFQ{cargo}");
    let mut q = ConstructAuditQuery::new(&his_tev_cargo);
    q.intent = ConstructCompartmentIntent::Secreted;
    let rep = svc.audit_construct(&q).expect("His6-TEV-cargo audit");
    assert_coherent("wave1_req4_his_tev_cargo", &rep);

    let ch = &rep.chains[0];
    assert!(!ch.nglyc_sequon_spans.is_empty());
    assert!(
        !ch.liability_motifs
            .iter()
            .any(|m| m.contains("@n_glycosylation"))
    );
    let sa = ch.surface_audit.as_ref().expect("surface_audit");
    let cargo_cov = sa
        .template_coverage_pct
        .expect("cargo-standardized coverage");
    assert_eq!(
        cargo_cov, 100,
        "His6-TEV-cargo should report 100% post-cleavage cargo coverage"
    );
    assert!(ch.unmodeled_3d_spans.is_empty());

    let mbp = concat!(
        "MKIEEGKLVIWINGDKGYNGLAEVGKKFEKDTGIKVTVEHPDKLEEKFPQVAATGDGPDIIFWAHDRFGGYAQSGLLAEIT",
        "PDKAFQDKLYPFTWDAVRYNGKLIAYPIAVEALSLIYNKDLLPNPPKTWEEIPALDKELKAKGKSALMFNLQEPYFTWPL",
        "IAADGGYAFKYENGKYDIKDVGVDNAGAKAGLTFLVDLIKNKHMNADTDYSIAEAAFNKGETAMTINGPWAWSNIDTSKV",
        "NYGVTVLPTFKGQPSKPFVGVLSAGINAASPNKELAKEFLENYLLTDEGLEAVNKDKPLGAVALKSYEEELAKDPRIAAT",
        "MENAQKGEIMPNIPQMSAFWYAVRTAVINAASGRQTVDEALKDAQTRITK"
    );
    for (label, construct) in [
        ("MBP-TEV-cargo", format!("{mbp}SSGENLYFQ{cargo}")),
        ("cargo-TEV-MBP", format!("{cargo}SSGENLYFQ{mbp}")),
    ] {
        let mut q_fus = ConstructAuditQuery::new(&construct);
        q_fus.intent = ConstructCompartmentIntent::Cytosolic;
        let rep_fus = svc.audit_construct(&q_fus).expect(label);
        assert_coherent(label, &rep_fus);
        let ch_f = &rep_fus.chains[0];
        let sa_f = ch_f.surface_audit.as_ref().expect("fusion surface_audit");
        let cargo_f = sa_f
            .template_coverage_pct
            .expect("fusion post-cleavage cargo cov");
        assert!(
            cargo_f >= 95,
            "{label}: expected >= 95% post-cleavage cargo coverage, got {cargo_f}"
        );
        assert_eq!(
            cargo_f == 100,
            ch_f.unmodeled_3d_spans.is_empty(),
            "{label}: template_coverage_pct==100 ({cargo_f}) must biject with unmodeled_3d_spans={:?}",
            ch_f.unmodeled_3d_spans
        );
        let cp_f = ch_f.cleavage_profile.as_ref().expect("fusion cleavage");
        let em_f = ch_f.exact_mass.as_ref().expect("fusion exact_mass");
        let mat_mw = em_f
            .mature_reduced
            .as_ref()
            .map_or(em_f.expressed.average_da, |m| m.average_da);
        assert!((f64::from(cp_f.mature_mw_da.expect("mature_mw_da")) - mat_mw).abs() < 0.02);
    }
}
