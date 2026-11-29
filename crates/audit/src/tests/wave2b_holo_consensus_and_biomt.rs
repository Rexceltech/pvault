//! Wave 2 Lane B verification tests:
//! - `INV-W2B-HOLO-CONSENSUS-1`: Domain-scoped cross-PDB experimental holo consensus gate &
//!   $O(1)$ pre-truncation `SoA` prefiltering (`holo_propagate.rs`).
//! - `INV-W2B-BIOMT-STOICH-RANK-2`: Unified Biological Assembly 1 (`PV3DASM2` / `BIOMT`)
//!   expansion, pre-materialization `CanonicalSe3OpKey` deduplication, `INV-2` physical
//!   connectivity grounding, and direct-ASU tie-breaking (`multimer_novelty.rs`,
//!   `sibling_assembly.rs`).

use super::super::chain_eval::holo_propagate::{
    CanonicalCofactorGroup, CanonicalDomainSpan, ConsensusCofactorKey,
    HOLO_CONSENSUS_MIN_EXP_ENTRIES, SpanHoloConsensus,
};
use super::super::sibling_assembly::ResolvedAssemblyChain;
use super::super::*;
use super::fixtures::synthesize_compact_globular_backbone;
use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::types::{
    ASM_OP_ASU_IDENTICAL, ASM_OP_BIOMT_ASSEMBLY1, ASM_OP_CONFORMER_RMSD_OK,
    CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1, CanonicalSpan0, CofactorCode,
    ExperimentalResolution, P3D_NO_ASSEMBLY_ENTRY, P3dChainId, RawAssemblyOp, RawChainAssemblyMeta,
    Residue, StructureSource, TaxId, TopologyMode,
};
use pvault_query::reader::VaultReader;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

fn parse_res(seq: &str) -> Vec<Residue> {
    seq.bytes().filter_map(Residue::from_ascii).collect()
}

struct TestP3dEntry {
    chain: P3dChainInput,
    asm: Option<(RawChainAssemblyMeta, Option<usize>)>,
}

struct SynthChainSpec<'a> {
    acc: &'a str,
    sec: Option<&'a str>,
    seq: &'a str,
    span_start: u16,
    source: StructureSource,
    resolution: Option<f32>,
    offset: [f32; 3],
    bound_cofactors: Vec<CofactorCode>,
    contact_positions: Vec<u16>,
}

fn build_synth_p3d_chain(spec: SynthChainSpec<'_>) -> P3dChainInput {
    let residues = parse_res(spec.seq);
    let mut atoms = synthesize_compact_globular_backbone(&residues);
    for a in &mut atoms {
        for pt in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
            pt[0] += spec.offset[0];
            pt[1] += spec.offset[1];
            pt[2] += spec.offset[2];
        }
    }
    let mut frame =
        AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("build frame");
    let (col0_q, col1_q) = if spec.source.is_experimental() {
        frame.quality_q = vec![32u8; residues.len()];
        (32u8, 32u8)
    } else {
        frame.quality_q = vec![92u8; residues.len()];
        (92u8, 92u8)
    };
    P3dChainInput {
        accession: spec.acc.to_owned(),
        secondary_accession: spec.sec.map(str::to_owned),
        description: format!("Synthetic {}", spec.acc),
        tax_id: TaxId::new(9606),
        residues: residues.clone(),
        span: CanonicalSpan0::from_raw(
            spec.span_start,
            u16::try_from(residues.len()).expect("len u16"),
        )
        .expect("span"),
        resolution: spec
            .resolution
            .and_then(ExperimentalResolution::from_angstroms),
        source: spec.source,
        col0_quality_q: col0_q,
        col1_worst_quality_q: col1_q,
        states_3di: extract_3di_sequence(&atoms),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: spec.bound_cofactors,
        cofactor_contact_positions: spec.contact_positions,
    }
}

fn plain_exp_entry(
    acc: &str,
    sec: Option<&str>,
    seq: &str,
    span_start: u16,
    resolution: f32,
) -> TestP3dEntry {
    TestP3dEntry {
        chain: build_synth_p3d_chain(SynthChainSpec {
            acc,
            sec,
            seq,
            span_start,
            source: StructureSource::WwPdb,
            resolution: Some(resolution),
            offset: [0.0, 0.0, 0.0],
            bound_cofactors: Vec::new(),
            contact_positions: Vec::new(),
        }),
        asm: None,
    }
}

fn holo_exp_entry(
    acc: &str,
    sec: Option<&str>,
    seq: &str,
    span_start: u16,
    resolution: f32,
    code: &[u8],
    contacts: &[u16],
) -> TestP3dEntry {
    TestP3dEntry {
        chain: build_synth_p3d_chain(SynthChainSpec {
            acc,
            sec,
            seq,
            span_start,
            source: StructureSource::WwPdb,
            resolution: Some(resolution),
            offset: [0.0, 0.0, 0.0],
            bound_cofactors: vec![CofactorCode::from_ascii_const(code)],
            contact_positions: contacts.to_vec(),
        }),
        asm: None,
    }
}

fn asm_exp_entry(
    acc: &str,
    seq: &str,
    resolution: f32,
    offset: [f32; 3],
    meta: RawChainAssemblyMeta,
    local_eid: Option<usize>,
) -> TestP3dEntry {
    TestP3dEntry {
        chain: build_synth_p3d_chain(SynthChainSpec {
            acc,
            sec: None,
            seq,
            span_start: 0,
            source: StructureSource::WwPdb,
            resolution: Some(resolution),
            offset,
            bound_cofactors: Vec::new(),
            contact_positions: Vec::new(),
        }),
        asm: Some((meta, local_eid)),
    }
}

fn build_compact_zn_entry(
    acc: &str,
    sec: Option<&str>,
    seq: &str,
    resolution: f32,
) -> TestP3dEntry {
    let residues = parse_res(seq);
    let mut atoms = synthesize_compact_globular_backbone(&residues);
    let shell_coords: [(usize, [f32; 3]); 4] = [
        (5, [1.5, 0.0, 0.0]),
        (7, [-1.5, 0.0, 0.0]),
        (9, [0.0, 1.5, 0.0]),
        (11, [0.0, -1.5, 0.0]),
    ];
    for (idx, ca) in shell_coords {
        atoms[idx] = BackboneResidueAtoms {
            n: [ca[0] - 0.5, ca[1], ca[2]],
            ca,
            c: [ca[0] + 0.5, ca[1], ca[2]],
            o: [ca[0] + 0.5, ca[1] + 1.0, ca[2]],
            cb: [ca[0], ca[1] + 0.6, ca[2]],
        };
    }
    let mut frame =
        AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("zn frame");
    frame.quality_q = vec![36u8; residues.len()];
    TestP3dEntry {
        chain: P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: sec.map(str::to_owned),
            description: format!("Synthetic Zn {acc}"),
            tax_id: TaxId::new(9606),
            residues: residues.clone(),
            span: CanonicalSpan0::from_raw(0, u16::try_from(residues.len()).expect("len u16"))
                .expect("span"),
            resolution: ExperimentalResolution::from_angstroms(resolution),
            source: StructureSource::WwPdb,
            col0_quality_q: 36,
            col1_worst_quality_q: 36,
            states_3di: extract_3di_sequence(&atoms),
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: vec![CofactorCode::from_ascii_const(b"ZN")],
            cofactor_contact_positions: vec![5, 7, 9, 11],
        },
        asm: None,
    }
}

fn build_service_with_entries(
    dir: &Path,
    sto: &str,
    entries: &[Vec<RawAssemblyOp>],
    chains: Vec<TestP3dEntry>,
) -> VaultService<LocalMmapStorage> {
    let pv_path = dir.join("w2b.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c)).expect("sto");
    vw.finish(&pv_path).expect("finish pv");
    let reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path).expect("mmap")).expect("open"));

    let p3d_path = dir.join("w2b.p3d");
    let mut pw = StructureVaultWriter::new();
    let entry_ids: Vec<u32> = entries
        .iter()
        .map(|ops| pw.register_assembly_entry(ops).expect("register entry"))
        .collect();
    for item in chains {
        if let Some((meta, local_eid)) = item.asm {
            let eid = local_eid.map_or(P3D_NO_ASSEMBLY_ENTRY, |idx| entry_ids[idx]);
            let prep = StructureVaultWriter::prepare_chain_input(item.chain)
                .expect("prepare")
                .with_assembly_entry(meta, eid);
            pw.add_prepared_chain(prep).expect("add prepared");
        } else {
            pw.add_chain(item.chain).expect("add chain");
        }
    }
    pw.finish(&p3d_path).expect("finish p3d");
    let p3d = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("p3d open"),
    );
    VaultService::new(reader).with_structure_vault(p3d)
}

fn make_biomt_op(source_ordinal: u32, label: &str, delta: [f32; 3], flags: u8) -> RawAssemblyOp {
    RawAssemblyOp {
        rot_3x3: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        trans: delta,
        source_chain_id: source_ordinal,
        mate_chain_label: RawAssemblyOp::encode_mate_chain_label(label),
        flags,
        assembly_id: 1,
        reserved: [0; 6],
    }
}

fn mutate_n_positions(seq: &str, count: usize) -> String {
    let mut bytes = seq.as_bytes().to_vec();
    let step = (bytes.len() / count.max(1)).max(1);
    for k in 0..count {
        let pos = (k * step + 3) % bytes.len();
        bytes[pos] = if bytes[pos] == b'A' { b'G' } else { b'A' };
    }
    String::from_utf8(bytes).expect("ascii")
}

// =============================================================================
// Part 1: Cross-PDB Domain-Scoped Holo Consensus (`INV-W2B-HOLO-CONSENSUS-1`)
// =============================================================================

#[test]
fn holo_consensus_monotonicity_span_coverage_and_chemical_group_pooling_unit() {
    let hem = CofactorCode::from_ascii_const(b"HEM");
    let hec = CofactorCode::from_ascii_const(b"HEC");
    let atp = CofactorCode::from_ascii_const(b"ATP");
    let ags = CofactorCode::from_ascii_const(b"AGS");
    let zn = CofactorCode::from_ascii_const(b"ZN");
    let mg = CofactorCode::from_ascii_const(b"MG");
    let sti = CofactorCode::from_ascii_const(b"STI");

    assert_eq!(
        ConsensusCofactorKey::from_code(hem),
        Some(ConsensusCofactorKey::Group(CanonicalCofactorGroup::Heme))
    );
    assert_eq!(
        ConsensusCofactorKey::from_code(hec),
        Some(ConsensusCofactorKey::Group(CanonicalCofactorGroup::Heme))
    );
    assert_eq!(
        ConsensusCofactorKey::from_code(atp),
        Some(ConsensusCofactorKey::Group(
            CanonicalCofactorGroup::AdenineNucleotide
        ))
    );
    assert_eq!(
        ConsensusCofactorKey::from_code(ags),
        Some(ConsensusCofactorKey::Group(
            CanonicalCofactorGroup::AdenineNucleotide
        ))
    );
    assert_eq!(
        ConsensusCofactorKey::from_code(zn),
        Some(ConsensusCofactorKey::Group(CanonicalCofactorGroup::Zinc))
    );
    assert_eq!(
        ConsensusCofactorKey::from_code(mg),
        Some(ConsensusCofactorKey::Group(
            CanonicalCofactorGroup::Magnesium
        ))
    );
    let sf4 = CofactorCode::from_ascii_const(b"SF4");
    assert_eq!(ConsensusCofactorKey::from_code(sf4), None);
    assert_eq!(ConsensusCofactorKey::from_code(sti), None);

    let mut keys = vec![
        (ConsensusCofactorKey::Group(CanonicalCofactorGroup::Heme), 9),
        (
            ConsensusCofactorKey::Group(CanonicalCofactorGroup::AdenineNucleotide),
            10,
        ),
        (ConsensusCofactorKey::Group(CanonicalCofactorGroup::Zinc), 9),
        (
            ConsensusCofactorKey::Group(CanonicalCofactorGroup::Magnesium),
            10,
        ),
    ];
    keys.sort_unstable_by_key(|&(k, _)| k);
    let active_100 = SpanHoloConsensus::Active {
        total_distinct_exp_entries: 100,
        group_entry_counts: keys,
    };
    assert!(!active_100.admits_code(hem) && !active_100.admits_code(hec));
    assert!(active_100.admits_code(atp) && active_100.admits_code(ags));
    assert!(!active_100.admits_code(zn) && active_100.admits_code(mg));
    assert!(active_100.admits_code(sf4) && active_100.admits_code(sti));
    assert!(
        SpanHoloConsensus::Inactive.admits_code(hem)
            && SpanHoloConsensus::Inactive.admits_code(atp)
            && SpanHoloConsensus::Inactive.admits_code(zn)
    );

    let sparse_9 = SpanHoloConsensus::Active {
        total_distinct_exp_entries: HOLO_CONSENSUS_MIN_EXP_ENTRIES - 1,
        group_entry_counts: vec![(ConsensusCofactorKey::Group(CanonicalCofactorGroup::Heme), 1)],
    };
    assert!(sparse_9.admits_code(hem), "N = 9 (< 10) must bypass gate");

    let full = CanonicalDomainSpan { start: 0, len: 800 };
    let catalytic = CanonicalDomainSpan {
        start: 500,
        len: 250,
    };
    let nterm_dom = CanonicalDomainSpan { start: 0, len: 200 };
    let epitope = CanonicalDomainSpan {
        start: 100,
        len: 20,
    };
    let mature_albu = CanonicalDomainSpan {
        start: 24,
        len: 585,
    };
    let pre_albu = CanonicalDomainSpan { start: 0, len: 609 };
    assert!(full.covers_queried_span(catalytic) && mature_albu.covers_queried_span(pre_albu));
    assert!(
        !nterm_dom.covers_queried_span(full)
            && !epitope.covers_queried_span(full)
            && !nterm_dom.covers_queried_span(catalytic)
    );
}

#[test]
fn holo_consensus_demotes_rare_atp_additive_and_carrier_heme_direct_and_propagated() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID LyscFam\nP00698 {seq}\n//\n# STOCKHOLM 1.0\n#=GF ID AlbuFam\nP02768 {seq}\n//\n"
    );

    let mut p3d_chains = vec![holo_exp_entry(
        "8AAZ_A",
        Some("P00698"),
        seq,
        0,
        1.10,
        b"ATP",
        &[5, 6, 7, 8],
    )];
    for idx in 1..12u32 {
        p3d_chains.push(plain_exp_entry(
            &format!("1L{idx:02}_A"),
            Some("P00698"),
            seq,
            0,
            1.80,
        ));
    }
    for (acc, res) in [("1N5U_A", 1.20), ("1O9X_A", 1.30)] {
        p3d_chains.push(holo_exp_entry(
            acc,
            Some("P02768"),
            seq,
            0,
            res,
            b"HEM",
            &[16, 17, 18],
        ));
    }
    for idx in 1..20u32 {
        p3d_chains.push(plain_exp_entry(
            &format!("2A{idx:02}_A"),
            Some("P02768"),
            seq,
            0,
            2.00,
        ));
    }

    let svc = build_service_with_entries(tmp.path(), &sto, &[], p3d_chains);

    let rep_lysc = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">P00698\n{seq}\n")))
        .expect("lysc audit");
    assert!(!rep_lysc.cofactors.iter().any(|c| c.label == "ATP"));
    assert!(
        rep_lysc
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "COFACTOR_CHECK_SKIPPED")
    );

    let rep_albu = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">P02768\n{seq}\n")))
        .expect("albu audit");
    assert!(!rep_albu.cofactors.iter().any(|c| c.label == "HEM"));

    let rep_albu_prop = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">2A01_A\n{seq}\n")))
        .expect("albu apo-primary audit");
    assert!(!rep_albu_prop.cofactors.iter().any(|c| c.label == "HEM"));
}

#[test]
fn holo_consensus_preserves_under_10_and_pooled_heme_and_nucleotide_groups() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let seq_sparse = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let seq_p450 = "GPEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTI";
    let seq_kin = "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYM";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID SparseFam\nP02144 {seq_sparse}\n//\n# STOCKHOLM 1.0\n#=GF ID P450Fam\nP11712 {seq_p450}\n//\n# STOCKHOLM 1.0\n#=GF ID KinFam\nP99200 {seq_kin}\n//\n"
    );

    let mut p3d_chains = vec![holo_exp_entry(
        "3RGK_A",
        Some("P02144"),
        seq_sparse,
        0,
        1.30,
        b"HEM",
        &[16, 17, 18],
    )];
    for idx in 1..9u32 {
        p3d_chains.push(plain_exp_entry(
            &format!("3M{idx:02}_A"),
            Some("P02144"),
            seq_sparse,
            0,
            2.00,
        ));
    }

    p3d_chains.push(holo_exp_entry(
        "5W0C_A",
        Some("P11712"),
        seq_p450,
        0,
        1.40,
        b"HEM",
        &[22, 23, 24],
    ));
    p3d_chains.push(holo_exp_entry(
        "5W0D_A",
        Some("P11712"),
        seq_p450,
        0,
        1.50,
        b"HEC",
        &[22, 23, 24],
    ));
    for idx in 1..14u32 {
        p3d_chains.push(plain_exp_entry(
            &format!("5C{idx:02}_A"),
            Some("P11712"),
            seq_p450,
            0,
            2.10,
        ));
    }

    for (acc, code, res) in [
        ("6K01_A", b"ATP".as_slice(), 1.35),
        ("6K02_A", b"ADP".as_slice(), 1.50),
        ("6K03_A", b"ANP".as_slice(), 1.55),
    ] {
        p3d_chains.push(holo_exp_entry(
            acc,
            Some("P99200"),
            seq_kin,
            0,
            res,
            code,
            &[10, 11, 12, 13],
        ));
    }
    for idx in 4..16u32 {
        p3d_chains.push(plain_exp_entry(
            &format!("6K{idx:02}_A"),
            Some("P99200"),
            seq_kin,
            0,
            2.00,
        ));
    }

    let svc = build_service_with_entries(tmp.path(), &sto, &[], p3d_chains);
    for (acc, seq, expected) in [
        ("P02144", seq_sparse, "HEM"),
        ("P11712", seq_p450, "HEM"),
        ("P99200", seq_kin, "ATP"),
    ] {
        let rep = svc
            .audit_construct(&ConstructAuditQuery::new(&format!(">{acc}\n{seq}\n")))
            .expect("audit");
        assert!(
            rep.cofactors.iter().any(|c| c.label == expected),
            "{acc} must preserve {expected}: {:?}",
            rep.cofactors
        );
    }
}

#[test]
fn holo_consensus_asymmetric_span_scoping_prevents_multidomain_and_peptide_dilution() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dom_n = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQT";
    let link = "GGGGSGGGGSGGGGSGGGGSGGGGSGGGGSGGGGSGGGGSGGGGSGGGGSGGGGSGGGGS";
    let dom_c = "GPEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNT";
    let full = format!("{dom_n}{link}{dom_c}");
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID MultiDomCat\nP88001 {dom_c}\n//\n# STOCKHOLM 1.0\n#=GF ID FullLenHolo\nP88002 {full}\n//\n"
    );

    let mut p3d_chains = Vec::new();
    for idx in 0..20u32 {
        p3d_chains.push(plain_exp_entry(
            &format!("7N{idx:02}_A"),
            Some("P88001"),
            dom_n,
            0,
            1.60,
        ));
    }
    for idx in 0..5u32 {
        let acc = format!("7C{idx:02}_A");
        let res = if idx == 0 { 1.30 } else { 1.90 };
        if idx < 4 {
            p3d_chains.push(holo_exp_entry(
                &acc,
                Some("P88001"),
                dom_c,
                140,
                res,
                b"ATP",
                &[10, 11, 12, 13],
            ));
        } else {
            p3d_chains.push(plain_exp_entry(&acc, Some("P88001"), dom_c, 140, res));
        }
    }

    for (acc, res) in [("8F01_A", 1.40), ("8F02_A", 1.50)] {
        p3d_chains.push(holo_exp_entry(
            acc,
            Some("P88002"),
            &full,
            0,
            res,
            b"HEM",
            &[16, 17, 18],
        ));
    }
    let pep20 = &full[10..30];
    for idx in 0..12u32 {
        p3d_chains.push(plain_exp_entry(
            &format!("8P{idx:02}_A"),
            Some("P88002"),
            pep20,
            10,
            1.20,
        ));
    }
    for idx in 0..10u32 {
        p3d_chains.push(plain_exp_entry(
            &format!("8D{idx:02}_A"),
            Some("P88002"),
            dom_n,
            0,
            1.30,
        ));
    }

    let svc = build_service_with_entries(tmp.path(), &sto, &[], p3d_chains);
    let rep_cat = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">P88001\n{dom_c}\n")))
        .expect("cat audit");
    assert!(rep_cat.cofactors.iter().any(|c| c.label == "ATP"));

    let rep_full = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">P88002\n{full}\n")))
        .expect("full audit");
    assert!(rep_full.cofactors.iter().any(|c| c.label == "HEM"));
}

#[test]
fn holo_consensus_soa_prefilter_prevents_scan_hit_budget_starvation() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let seq = "MKTAYCKCAHCHSFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID StarveFam\nP99100 {seq}\n//\n");

    let mut p3d_chains = vec![TestP3dEntry {
        chain: build_synth_p3d_chain(SynthChainSpec {
            acc: "AF-P99100-F1",
            sec: Some("P99100"),
            seq,
            span_start: 0,
            source: StructureSource::AfdbSwissProt,
            resolution: None,
            offset: [0.0, 0.0, 0.0],
            bound_cofactors: Vec::new(),
            contact_positions: Vec::new(),
        }),
        asm: None,
    }];
    // 9 high-res HEM-only PDBs (9/100 = 9% < 10%) + 90 apo PDBs + #10 lower-res ZN sibling.
    for idx in 0..9u32 {
        #[expect(clippy::cast_precision_loss, reason = "idx < 9 fits exactly in f32")]
        let res = 1.10 + (idx as f32) * 0.01;
        p3d_chains.push(holo_exp_entry(
            &format!("9H{idx:02}_A"),
            Some("P99100"),
            seq,
            0,
            res,
            b"HEM",
            &[16, 17, 18],
        ));
    }
    for idx in 0..90u32 {
        p3d_chains.push(plain_exp_entry(
            &format!("9A{idx:02}_A"),
            Some("P99100"),
            seq,
            0,
            2.60,
        ));
    }
    let mut sf4_entry = build_compact_zn_entry("9Z99_A", Some("P99100"), seq, 2.40);
    sf4_entry.chain.bound_cofactors = vec![CofactorCode::from_ascii_const(b"SF4")];
    p3d_chains.push(sf4_entry);

    let svc = build_service_with_entries(tmp.path(), &sto, &[], p3d_chains);
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">AF-P99100-F1\n{seq}\n"
        )))
        .expect("starve audit");

    assert!(!rep.cofactors.iter().any(|c| c.label == "HEM"));
    assert!(
        rep.cofactors.iter().any(|c| c.label == "SF4"),
        "Pre-truncation O(1) SoA consensus prefilter must prevent 9 rare-HEM siblings from starving #10 ungated SF4 sibling: {:?}",
        rep.cofactors
    );
}

// =============================================================================
// Part 2: Unified BIOMT Expansion, Dedup & Direct-ASU Ranking
// (`INV-W2B-BIOMT-STOICH-RANK-2`)
// =============================================================================

#[test]
fn resolved_assembly_chain_is_direct_asu_chain_matches_pv3dasm2_semantics() {
    let cid = P3dChainId::new(1).expect("cid");
    assert!(ResolvedAssemblyChain::stored(cid).is_direct_asu_chain());

    let kabsch_asu = make_biomt_op(
        1,
        "B",
        [0.0, 5.5, 0.0],
        ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_ASU_IDENTICAL | ASM_OP_CONFORMER_RMSD_OK,
    );
    assert!(ResolvedAssemblyChain::virtual_mate(cid, kabsch_asu).is_direct_asu_chain());

    let kabsch_biomt_mate = make_biomt_op(
        1,
        "B#2",
        [0.0, 11.0, 0.0],
        ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_ASU_IDENTICAL | ASM_OP_CONFORMER_RMSD_OK,
    );
    assert!(!ResolvedAssemblyChain::virtual_mate(cid, kabsch_biomt_mate).is_direct_asu_chain());

    let pure_biomt = make_biomt_op(
        1,
        "A#2",
        [0.0, 5.5, 0.0],
        ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_CONFORMER_RMSD_OK,
    );
    assert!(!ResolvedAssemblyChain::virtual_mate(cid, pure_biomt).is_direct_asu_chain());

    let legacy_asu = make_biomt_op(1, "B", [0.0, 5.5, 0.0], ASM_OP_ASU_IDENTICAL);
    assert!(ResolvedAssemblyChain::virtual_mate(cid, legacy_asu).is_direct_asu_chain());
}

#[test]
fn biomt_tetramer_outranks_lower_id_4asu_ortholog_with_and_without_asm_meta_flag() {
    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let seq_b = "GPEVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTI";
    let seq_a_87 = mutate_n_positions(seq_a, 9);
    let seq_b_87 = mutate_n_positions(seq_b, 9);
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID HbAlpha\nHBA_WT {seq_a}\n//\n# STOCKHOLM 1.0\n#=GF ID HbBeta\nHBB_WT {seq_b}\n//\n"
    );
    let biomt_flags = ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_CONFORMER_RMSD_OK;
    let meta_4asu = RawChainAssemblyMeta {
        assembly1_homomer_copies: 2,
        assembly1_total_chains: 4,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };

    for has_meta_flag in [true, false] {
        let tmp = tempfile::tempdir().expect("tempdir");
        let meta_biomt = if has_meta_flag {
            meta_4asu
        } else {
            RawChainAssemblyMeta::EMPTY
        };
        let entries = vec![
            vec![
                make_biomt_op(0, "A", [0.0, 0.0, 0.0], biomt_flags),
                make_biomt_op(0, "A#2", [0.0, 5.5, 0.0], biomt_flags),
                make_biomt_op(1, "B", [0.0, 0.0, 0.0], biomt_flags),
                make_biomt_op(1, "B#2", [0.0, 5.5, 0.0], biomt_flags),
            ],
            vec![
                make_biomt_op(2, "A", [0.0, 0.0, 0.0], biomt_flags),
                make_biomt_op(3, "C", [0.0, 0.0, 0.0], biomt_flags),
                make_biomt_op(4, "B", [0.0, 0.0, 0.0], biomt_flags),
                make_biomt_op(5, "D", [0.0, 0.0, 0.0], biomt_flags),
            ],
        ];
        let chains = vec![
            asm_exp_entry("1BZM_A", seq_a, 1.60, [0.0, 0.0, 0.0], meta_biomt, Some(0)),
            asm_exp_entry("1BZM_B", seq_b, 1.60, [5.5, 0.0, 0.0], meta_biomt, Some(0)),
            asm_exp_entry(
                "4YUZ_A",
                &seq_a_87,
                2.40,
                [0.0, 0.0, 0.0],
                meta_4asu,
                Some(1),
            ),
            asm_exp_entry(
                "4YUZ_C",
                &seq_a_87,
                2.40,
                [0.0, 5.5, 0.0],
                meta_4asu,
                Some(1),
            ),
            asm_exp_entry(
                "4YUZ_B",
                &seq_b_87,
                2.40,
                [5.5, 0.0, 0.0],
                meta_4asu,
                Some(1),
            ),
            asm_exp_entry(
                "4YUZ_D",
                &seq_b_87,
                2.40,
                [5.5, 5.5, 0.0],
                meta_4asu,
                Some(1),
            ),
        ];

        let svc = build_service_with_entries(tmp.path(), &sto, &entries, chains);
        let fasta_ab = format!(">A1\n{seq_a}\n>A2\n{seq_a}\n>B1\n{seq_b}\n>B2\n{seq_b}\n");
        let fasta_perm = format!(">B2\n{seq_b}\n>A1\n{seq_a}\n>B1\n{seq_b}\n>A2\n{seq_a}\n");
        for fasta in [fasta_ab, fasta_perm] {
            let rep = svc
                .audit_construct(&ConstructAuditQuery::new(&fasta))
                .expect("hb a2b2 audit");
            assert_eq!(rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
            let top = rep.shared_pdb_assemblies.first().expect("top assembly");
            assert_eq!(top.pdb_id, "1BZM");
            assert_eq!(top.subunit_mappings.len(), 4);
        }
    }
}

#[test]
fn equal_identity_4asu_beats_biomt_and_kabsch_2asu_biomt_counts_2_direct_asu() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID TtrFam\nTTR_WT {seq_a}\n//\n");
    let meta = RawChainAssemblyMeta {
        assembly1_homomer_copies: 4,
        assembly1_total_chains: 4,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };
    let biomt_only = ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_CONFORMER_RMSD_OK;
    let kabsch_biomt = ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_ASU_IDENTICAL | ASM_OP_CONFORMER_RMSD_OK;

    // 1KAB: Kabsch-deduped 2-ASU x 2-BIOMT -> direct_asu == 2 (NOT 3).
    // 2TR3: 3 direct ASU + 1 BIOMT mate -> direct_asu == 3.
    // 3ASU: 4 direct ASU -> direct_asu == 4.
    let entries = vec![
        vec![
            make_biomt_op(0, "A", [0.0, 0.0, 0.0], biomt_only),
            make_biomt_op(0, "B", [5.5, 0.0, 0.0], kabsch_biomt),
            make_biomt_op(0, "A#2", [0.0, 5.5, 0.0], biomt_only),
            make_biomt_op(0, "B#2", [5.5, 5.5, 0.0], kabsch_biomt),
        ],
        vec![
            make_biomt_op(1, "A", [0.0, 0.0, 0.0], biomt_only),
            make_biomt_op(1, "B", [5.5, 0.0, 0.0], kabsch_biomt),
            make_biomt_op(1, "C", [0.0, 5.5, 0.0], kabsch_biomt),
            make_biomt_op(1, "A#2", [5.5, 5.5, 0.0], biomt_only),
        ],
        vec![
            make_biomt_op(2, "A", [0.0, 0.0, 0.0], biomt_only),
            make_biomt_op(2, "B", [5.5, 0.0, 0.0], kabsch_biomt),
            make_biomt_op(2, "C", [0.0, 5.5, 0.0], kabsch_biomt),
            make_biomt_op(2, "D", [5.5, 5.5, 0.0], kabsch_biomt),
        ],
    ];
    let chains = vec![
        asm_exp_entry("1KAB_A", seq_a, 1.50, [0.0, 0.0, 0.0], meta, Some(0)),
        asm_exp_entry("2TR3_A", seq_a, 1.50, [0.0, 0.0, 0.0], meta, Some(1)),
        asm_exp_entry("3ASU_A", seq_a, 1.50, [0.0, 0.0, 0.0], meta, Some(2)),
    ];

    let svc = build_service_with_entries(tmp.path(), &sto, &entries, chains);
    let fasta = format!(">T1\n{seq_a}\n>T2\n{seq_a}\n>T3\n{seq_a}\n>T4\n{seq_a}\n");
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta))
        .expect("ttr tiebreak audit");
    let ids: Vec<&str> = rep
        .shared_pdb_assemblies
        .iter()
        .map(|a| a.pdb_id.as_str())
        .collect();
    assert_eq!(ids, vec!["3ASU", "2TR3", "1KAB"]);
}

#[test]
fn truncated_4byte_labels_do_not_collapse_and_duplicate_se3_ops_collapse_before_materialization() {
    let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID DedupFam\nDDP_WT {seq}\n//\n");
    let biomt_flags = ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_CONFORMER_RMSD_OK;

    // 1. 4-byte truncated labels ("AAA#2", "AAA#3", "AAA#4" -> b"AAA#") with distinct SE(3) ops stay distinct.
    let tmp1 = tempfile::tempdir().expect("tempdir");
    let meta4 = RawChainAssemblyMeta {
        assembly1_homomer_copies: 4,
        assembly1_total_chains: 4,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };
    let svc1 = build_service_with_entries(
        tmp1.path(),
        &sto,
        &[vec![
            make_biomt_op(0, "AAA", [0.0, 0.0, 0.0], biomt_flags),
            make_biomt_op(0, "AAA#2", [5.5, 0.0, 0.0], biomt_flags),
            make_biomt_op(0, "AAA#3", [0.0, 5.5, 0.0], biomt_flags),
            make_biomt_op(0, "AAA#4", [5.5, 5.5, 0.0], biomt_flags),
        ]],
        vec![asm_exp_entry(
            "4LBL_AAA",
            seq,
            1.60,
            [0.0, 0.0, 0.0],
            meta4,
            Some(0),
        )],
    );
    let rep1 = svc1
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">Q1\n{seq}\n>Q2\n{seq}\n>Q3\n{seq}\n>Q4\n{seq}\n"
        )))
        .expect("4lbl audit");
    assert_eq!(rep1.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    assert_eq!(rep1.shared_pdb_assemblies[0].subunit_mappings.len(), 4);

    // 2. Duplicate identical SE(3) ops (-0.0 vs +0.0) collapse before materialization (no 0.0 A ghost homodimer).
    let tmp2 = tempfile::tempdir().expect("tempdir");
    let meta1 = RawChainAssemblyMeta {
        assembly1_homomer_copies: 1,
        assembly1_total_chains: 1,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };
    let svc2 = build_service_with_entries(
        tmp2.path(),
        &sto,
        &[vec![
            make_biomt_op(0, "A", [0.0, 0.0, 0.0], biomt_flags),
            make_biomt_op(0, "A#2", [-0.0, 0.0, -0.0], biomt_flags),
        ]],
        vec![asm_exp_entry(
            "1DUP_A",
            seq,
            1.60,
            [0.0, 0.0, 0.0],
            meta1,
            Some(0),
        )],
    );
    let rep2 = svc2
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">Q1\n{seq}\n>Q2\n{seq}\n"
        )))
        .expect("dup audit");
    assert_eq!(rep2.novelty_status, ConstructNoveltyStatus::NovelComplex);
    assert!(rep2.shared_pdb_assemblies.is_empty());
}

#[test]
fn disconnected_biomt_and_identity_biomt_asu_chains_are_pruned_by_inv2_and_never_promote() {
    let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID DisconnFam\nDSC_WT {seq}\n//\n");
    let biomt_flags = ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_CONFORMER_RMSD_OK;
    let meta4 = RawChainAssemblyMeta {
        assembly1_homomer_copies: 4,
        assembly1_total_chains: 4,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };

    // 1. Disconnected BIOMT mates (150 A away) pruned by INV-2 both with and without HAS_ASSEMBLY1_META.
    for has_meta_flag in [true, false] {
        let tmp = tempfile::tempdir().expect("tempdir");
        let meta = if has_meta_flag {
            meta4
        } else {
            RawChainAssemblyMeta::EMPTY
        };
        let svc = build_service_with_entries(
            tmp.path(),
            &sto,
            &[vec![
                make_biomt_op(0, "A", [0.0, 0.0, 0.0], biomt_flags),
                make_biomt_op(1, "B", [0.0, 0.0, 0.0], biomt_flags),
                make_biomt_op(0, "A#2", [150.0, 0.0, 0.0], biomt_flags),
                make_biomt_op(1, "B#2", [150.0, 0.0, 0.0], biomt_flags),
            ]],
            vec![
                asm_exp_entry("2DIS_A", seq, 1.60, [0.0, 0.0, 0.0], meta, Some(0)),
                asm_exp_entry("2DIS_B", seq, 1.60, [5.5, 0.0, 0.0], meta, Some(0)),
            ],
        );
        let rep = svc
            .audit_construct(&ConstructAuditQuery::new(&format!(
                ">Q1\n{seq}\n>Q2\n{seq}\n>Q3\n{seq}\n>Q4\n{seq}\n"
            )))
            .expect("disconnected biomt audit");
        assert_eq!(
            rep.novelty_status,
            ConstructNoveltyStatus::HomologComplexKnown
        );
        assert_eq!(rep.shared_pdb_assemblies[0].subunit_mappings.len(), 2);
    }

    // 2. Disconnected identity-BIOMT stored ASU chains (se3_op == None, 150 A apart) pruned by INV-2.
    let tmp = tempfile::tempdir().expect("tempdir");
    let meta2 = RawChainAssemblyMeta {
        assembly1_homomer_copies: 2,
        assembly1_total_chains: 2,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    };
    let svc = build_service_with_entries(
        tmp.path(),
        &sto,
        &[vec![
            make_biomt_op(0, "A", [0.0, 0.0, 0.0], biomt_flags),
            make_biomt_op(1, "B", [0.0, 0.0, 0.0], biomt_flags),
        ]],
        vec![
            asm_exp_entry("3DIS_A", seq, 1.60, [0.0, 0.0, 0.0], meta2, Some(0)),
            asm_exp_entry("3DIS_B", seq, 1.60, [150.0, 0.0, 0.0], meta2, Some(0)),
        ],
    );
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">Q1\n{seq}\n>Q2\n{seq}\n"
        )))
        .expect("disconnected identity biomt audit");
    assert_eq!(rep.novelty_status, ConstructNoveltyStatus::NovelComplex);
    assert!(rep.shared_pdb_assemblies.is_empty());
}

#[test]
fn unannotated_legacy_pdb_per_chain_eids_collapse_to_single_entry_below_ten() {
    let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS";
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID LegacyConsensusFam\nP9LEG0 {seq}\n//\n");
    let legacy_op_flags = ASM_OP_ASU_IDENTICAL | ASM_OP_CONFORMER_RMSD_OK;

    // 9 distinct experimental PDB entries (< 10, so consensus MUST stay Inactive):
    // - Entry 1 (`1LEG`): unannotated legacy PDB (`RawChainAssemblyMeta::EMPTY`) with TWO
    //   retained chains assigned DISTINCT per-chain `assembly_entry_id`s (`Some(0)` & `Some(1)`),
    //   where `1LEG_A` binds `HEM` (resolution 1.50 A so it is selected as `primary_3d`).
    // - Entry 2 (`2LEG`): unannotated legacy PDB (`RawChainAssemblyMeta::EMPTY`) with mixed
    //   `Some(2)` (`2LEG_A`) and `None` (`2LEG_B`).
    // - Entries 3..=9 (`3LEG`..`9LEG`): 7 apo experimental monomers.
    // Without `has_assembly1_meta() && in_assembly1()` gating on the `AssemblyEntry` fast path,
    // `1LEG` (2 keys) + `2LEG` (2 keys) + 7 = 11 >= 10 would falsely activate the gate and reject
    // `1LEG_A`'s `HEM` (1/11 < 10%). With the gate, distinct PDB count is 9 < 10, preserving `HEM`.
    let mut chains = vec![
        TestP3dEntry {
            chain: build_synth_p3d_chain(SynthChainSpec {
                acc: "1LEG_A",
                sec: Some("P9LEG0"),
                seq,
                span_start: 0,
                source: StructureSource::WwPdb,
                resolution: Some(1.50),
                offset: [0.0, 0.0, 0.0],
                bound_cofactors: vec![CofactorCode::from_ascii_const(b"HEM")],
                contact_positions: vec![17, 18, 19, 20],
            }),
            asm: Some((RawChainAssemblyMeta::EMPTY, Some(0))),
        },
        TestP3dEntry {
            chain: build_synth_p3d_chain(SynthChainSpec {
                acc: "1LEG_B",
                sec: Some("P9LEG0"),
                seq,
                span_start: 0,
                source: StructureSource::WwPdb,
                resolution: Some(1.90),
                offset: [10.0, 0.0, 0.0],
                bound_cofactors: Vec::new(),
                contact_positions: Vec::new(),
            }),
            asm: Some((RawChainAssemblyMeta::EMPTY, Some(1))),
        },
        TestP3dEntry {
            chain: build_synth_p3d_chain(SynthChainSpec {
                acc: "2LEG_A",
                sec: Some("P9LEG0"),
                seq,
                span_start: 0,
                source: StructureSource::WwPdb,
                resolution: Some(1.90),
                offset: [0.0, 0.0, 0.0],
                bound_cofactors: Vec::new(),
                contact_positions: Vec::new(),
            }),
            asm: Some((RawChainAssemblyMeta::EMPTY, Some(2))),
        },
        TestP3dEntry {
            chain: build_synth_p3d_chain(SynthChainSpec {
                acc: "2LEG_B",
                sec: Some("P9LEG0"),
                seq,
                span_start: 0,
                source: StructureSource::WwPdb,
                resolution: Some(1.90),
                offset: [10.0, 0.0, 0.0],
                bound_cofactors: Vec::new(),
                contact_positions: Vec::new(),
            }),
            asm: Some((RawChainAssemblyMeta::EMPTY, None)),
        },
    ];
    for idx in 3..=9u32 {
        chains.push(plain_exp_entry(
            &format!("{idx}LEG_A"),
            Some("P9LEG0"),
            seq,
            0,
            2.00,
        ));
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_service_with_entries(
        tmp.path(),
        &sto,
        &[
            vec![make_biomt_op(0, "C", [5.5, 0.0, 0.0], legacy_op_flags)],
            vec![make_biomt_op(1, "D", [5.5, 0.0, 0.0], legacy_op_flags)],
            vec![make_biomt_op(2, "C", [5.5, 0.0, 0.0], legacy_op_flags)],
        ],
        chains,
    );
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">LEG\n{seq}\n")))
        .expect("legacy consensus audit");
    assert!(
        rep.cofactors.iter().any(|c| c.label == "HEM"),
        "9 distinct PDB entries (including unannotated legacy multi-eid entries) must stay < 10 and preserve HEM: {:?}",
        rep.cofactors
    );
}

fn build_metal_consensus_p3d(path: &Path, seq: &str) -> StructureVaultReader {
    use pvault_core::types::{
        LIGAND_FLAG_COORD_VALENCE_VERIFIED, P3dLigandContactInput, RawLigandChemistryDesc,
    };

    let chem = |don, cys, hde, min_d, flags| RawLigandChemistryDesc {
        donor_atom_count: don,
        cys_donors: cys,
        his_asp_glu_donors: hde,
        min_dist_tenth_a: min_d,
        flags,
        reserved: 0,
    };
    let mut pw = StructureVaultWriter::new();
    let mk = |acc: &str, sec: &str| build_compact_zn_entry(acc, Some(sec), seq, 1.80).chain;

    pw.add_chain_with_ligand_contacts(
        mk("1ZV0_A", "P9M001"),
        vec![P3dLigandContactInput {
            code: CofactorCode::from_ascii_const(b"ZN"),
            chemistry: chem(4, 2, 2, 22, LIGAND_FLAG_COORD_VALENCE_VERIFIED),
            contact_positions: vec![5, 7, 9, 11],
        }],
    )
    .expect("valid zn");
    for idx in 1..=5u32 {
        pw.add_chain_with_ligand_contacts(
            mk(&format!("1ZS{idx}_A"), "P9M001"),
            vec![P3dLigandContactInput {
                code: CofactorCode::from_ascii_const(b"ZN"),
                chemistry: chem(2, 0, 1, 25, 0),
                contact_positions: vec![5, 7, 9, 11],
            }],
        )
        .expect("salt zn");
    }
    for idx in 0..6u32 {
        pw.add_chain(plain_exp_entry(&format!("1ZA{idx}_A"), Some("P9M001"), seq, 0, 1.9).chain)
            .expect("apo");
    }

    let atp_chem = chem(8, 0, 2, 27, 0);
    let co_mg = chem(1, 0, 1, 21, 0);
    pw.add_chain_with_ligand_contacts(
        mk("2MG0_A", "P9M002"),
        vec![
            P3dLigandContactInput {
                code: CofactorCode::from_ascii_const(b"ATP"),
                chemistry: atp_chem,
                contact_positions: vec![5, 7, 9],
            },
            P3dLigandContactInput {
                code: CofactorCode::from_ascii_const(b"MG"),
                chemistry: co_mg,
                contact_positions: vec![5, 7],
            },
        ],
    )
    .expect("co-assisted mg");
    for idx in 1..=9u32 {
        pw.add_chain_with_ligand_contacts(
            mk(&format!("2MD{idx}_A"), "P9M002"),
            vec![
                P3dLigandContactInput {
                    code: CofactorCode::from_ascii_const(b"ATP"),
                    chemistry: atp_chem,
                    contact_positions: vec![40, 41, 42],
                },
                P3dLigandContactInput {
                    code: CofactorCode::from_ascii_const(b"MG"),
                    chemistry: co_mg,
                    contact_positions: vec![5, 7],
                },
            ],
        )
        .expect("disjoint mg");
    }
    pw.finish(path).expect("finish");
    StructureVaultReader::open(LocalP3dMmapStorage::open(path).expect("mmap")).expect("open")
}

#[test]
fn pv3dcof2_monoatomic_metal_consensus_valence_and_coassisted_overlap_guard() {
    use crate::chain_eval::holo_propagate::AccessionHoloConsensusCache;

    let seq = "MKTAYCHCHAHCHSFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEV";
    let tmp = tempfile::tempdir().expect("tmp metal consensus");
    let p3d = build_metal_consensus_p3d(&tmp.path().join("metal_cons.p3d"), seq);
    let span = CanonicalDomainSpan {
        start: 0,
        len: u16::try_from(seq.len()).expect("len"),
    };
    let zn = CofactorCode::from_ascii_const(b"ZN");
    let mg = CofactorCode::from_ascii_const(b"MG");

    let mut dummy = super::fixtures::build_synthetic_precomputed_3d(
        &parse_res(seq),
        synthesize_compact_globular_backbone(&parse_res(seq)),
        None,
    );
    dummy.resolved_3d.secondary_accession = Some("P9M001".to_owned());
    let mut cache1 = AccessionHoloConsensusCache::new(Some(&dummy), None);
    assert_eq!(
        cache1.count_group_occupancy_for_span(&p3d, span, zn),
        (1, 12)
    );
    assert!(
        !cache1
            .build_span_consensus_for_codes(&p3d, span, &[zn])
            .admits_code(zn),
        "1/12 valid ZN (excluding 5 crystal-salt ZN) must be suppressed"
    );

    dummy.resolved_3d.secondary_accession = Some("P9M002".to_owned());
    let mut cache2 = AccessionHoloConsensusCache::new(Some(&dummy), None);
    assert_eq!(
        cache2.count_group_occupancy_for_span(&p3d, span, mg),
        (1, 10),
        "Disjoint ATP+MG crystal-salt entries must not count toward MG occupancy"
    );
    assert!(
        cache2
            .build_span_consensus_for_codes(&p3d, span, &[mg])
            .admits_code(mg),
        "1/10 (10%) overlapping MG must pass"
    );
}
