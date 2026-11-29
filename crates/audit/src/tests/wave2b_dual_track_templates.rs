//! Wave 2B verification tests: coarse identity/coverage tiered experimental & NMR 3D template
//! selection (`INV-3D-TEMPLATE-TIER-RANK-1`) and dual-track parallel AFDB pLDDT disorder
//! authority (`INV-3D-DUAL-TRACK-DISORDER-2`, `INV-3D-DUAL-TRACK-COFACTOR-PROJECTION-3`).

use super::super::*;
use super::fixtures::{
    build_synthetic_precomputed_3d, place_atom_with_cb, synthesize_compact_globular_backbone,
};
use crate::crop_3d::{
    FourLayerCropInput, GlobularFoldAuthority, resolve_4layer_3d_soluble_core_crop,
};
use crate::surface_and_rescue::{
    AfdbDisorderTrack, DualTrackTemplateResolveSpec, PrecomputedChainSpineCore, SpineCoreBuildSpec,
};
use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::biophysics::{
    CleavageEvalOptions, ConstructCompartmentIntent, DisorderSpanProvenance, SignalPeptideOverride,
    TopologySpanKind, compute_soluble_core_crop,
};
use pvault_core::types::{
    CanonicalSpan0, ClusterId, CofactorCode, ConstructSpan1, ExperimentalResolution,
    ModelAtomSpan1, PolypeptideSlice, Residue, StructureSource, TaxId, TopologyMode,
};
use pvault_query::reader::VaultReader;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, P3dStructuralSearchHitDto, StructureVaultReader,
    StructureVaultWriter,
};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;
use std::sync::Arc;

/// Canonical human preproinsulin (`INS_HUMAN`, `P01308`, 110 aa: SP `1..=24`, proinsulin `25..=110`).
const INS_HUMAN_110: &str = concat!(
    "MALWMRLLPLLALLALWGPDPAAA",
    "FVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN"
);

/// Canonical `123 aa` `His6_before_SP_INS` (`13-aa MGSSHHHHHHSSG` + `110-aa INS_HUMAN`, buried SP `14..=37`).
const HIS6_BEFORE_SP_INS_123: &str = concat!(
    "MGSSHHHHHHSSG",
    "MALWMRLLPLLALLALWGPDPAAA",
    "FVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN"
);

struct TestP3dChainSpec<'a> {
    acc: &'a str,
    sec: Option<&'a str>,
    residues: &'a [Residue],
    span_start: u16,
    atoms: &'a [BackboneResidueAtoms],
    source: StructureSource,
    resolution: Option<f32>,
    quality_q: Vec<u8>,
}

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn build_service(
    dir: &std::path::Path,
    acc: &str,
    seq: &str,
    p3d_chains: Vec<P3dChainInput>,
) -> VaultService<LocalMmapStorage> {
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID Wave2bFam\n{acc} {seq}\n//\n");
    let pv_path = dir.join("wave2b.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c)).expect("sto");
    vw.finish(&pv_path).expect("finish pv");
    let reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path).expect("mmap")).expect("open"));
    if p3d_chains.is_empty() {
        return VaultService::new(reader);
    }
    let p3d_path = dir.join("wave2b.p3d");
    let mut pw = StructureVaultWriter::new();
    for ch in p3d_chains {
        pw.add_chain(ch).expect("add chain");
    }
    pw.finish(&p3d_path).expect("finish p3d");
    let p3d_reader = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("p3d reader"),
    );
    VaultService::new(reader).with_structure_vault(p3d_reader)
}

fn place_disulfide_pair(atoms: &mut [BackboneResidueAtoms], i: usize, j: usize, base: [f32; 3]) {
    let ca_i = [base[0], base[1], base[2]];
    let ca_j = [base[0] + 5.4, base[1], base[2]];
    let cb_i = [base[0] + 0.8, base[1] + 1.2, base[2]];
    let cb_j = [base[0] + 4.6, base[1] + 1.2, base[2]];
    atoms[i] = BackboneResidueAtoms {
        n: [ca_i[0] - 1.2, ca_i[1] - 0.8, ca_i[2]],
        ca: ca_i,
        c: [ca_i[0] - 0.4, ca_i[1] + 1.4, ca_i[2]],
        o: [ca_i[0] - 0.8, ca_i[1] + 2.4, ca_i[2]],
        cb: cb_i,
    };
    atoms[j] = BackboneResidueAtoms {
        n: [ca_j[0] + 1.2, ca_j[1] - 0.8, ca_j[2]],
        ca: ca_j,
        c: [ca_j[0] + 0.4, ca_j[1] + 1.4, ca_j[2]],
        o: [ca_j[0] + 0.8, ca_j[1] + 2.4, ca_j[2]],
        cb: cb_j,
    };
}

fn build_p3d_chain(spec: TestP3dChainSpec<'_>) -> P3dChainInput {
    let mut frame =
        AnchoredTorsionFrame::from_cartesian(spec.residues, spec.atoms, None).expect("frame");
    let (col0_q, col1_q) = if spec.quality_q.is_empty() {
        (0u8, 0u8)
    } else {
        let sum: u32 = spec.quality_q.iter().map(|&q| u32::from(q)).sum();
        let mean =
            u8::try_from(sum / u32::try_from(spec.quality_q.len()).expect("len")).unwrap_or(0);
        let ext = if spec.source.is_experimental() {
            spec.quality_q.iter().copied().max().unwrap_or(0)
        } else {
            spec.quality_q.iter().copied().min().unwrap_or(0)
        };
        (mean, ext)
    };
    frame.quality_q = spec.quality_q;
    P3dChainInput {
        accession: spec.acc.to_owned(),
        secondary_accession: spec.sec.map(str::to_owned),
        description: format!("Synthetic {}", spec.acc),
        tax_id: TaxId::new(9606),
        residues: spec.residues.to_vec(),
        span: CanonicalSpan0::from_raw(
            spec.span_start,
            u16::try_from(spec.residues.len()).expect("u16"),
        )
        .expect("span"),
        resolution: spec
            .resolution
            .and_then(ExperimentalResolution::from_angstroms),
        source: spec.source,
        col0_quality_q: col0_q,
        col1_worst_quality_q: col1_q,
        states_3di: extract_3di_sequence(spec.atoms),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    }
}

fn assert_wt_and_mutant_select_template(
    acc: &str,
    wt_str: &str,
    mut_str: &str,
    chains: Vec<P3dChainInput>,
    expected_template: &str,
) {
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_service(tmp.path(), acc, wt_str, chains);
    for (hdr, seq) in [("WT_TEM1", wt_str), ("TEM1_S70A_dead", mut_str)] {
        let rep = svc
            .audit_construct(&ConstructAuditQuery::new(&format!(">{hdr}\n{seq}")))
            .expect("audit");
        assert_eq!(
            rep.chains[0]
                .surface_audit
                .as_ref()
                .and_then(|s| s.template_accession.as_deref()),
            Some(expected_template),
            "header {hdr} must select {expected_template}"
        );
    }
}

#[test]
fn one_mutation_stability_prefers_xray_nmr_and_highres_experimental_over_afdb() {
    let wt_str = concat!(
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
        "ALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWE",
        "RVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDL"
    );
    let wt_res = parse_res(wt_str);
    let mut pdb_mut_res = wt_res.clone();
    pdb_mut_res[70] = Residue::A;
    let mut query_mut_bytes = wt_str.as_bytes().to_vec();
    query_mut_bytes[25] = b'A';
    let query_mut_str = String::from_utf8(query_mut_bytes).expect("utf8");
    let wt_atoms = synthesize_compact_globular_backbone(&wt_res);
    let mut_atoms = synthesize_compact_globular_backbone(&pdb_mut_res);

    // 1. 100% AFDB (with bare-AC extraction from AF-P62593-F1 and secondary_accession = None)
    //    vs 99% high-res X-ray (1.80 A) -> BOTH WT and point mutant select 1BTL_A.
    assert_wt_and_mutant_select_template(
        "P62593",
        wt_str,
        &query_mut_str,
        vec![
            build_p3d_chain(TestP3dChainSpec {
                acc: "AF-P62593-F1",
                sec: None,
                residues: &wt_res,
                span_start: 0,
                atoms: &wt_atoms,
                source: StructureSource::AfdbSwissProt,
                resolution: None,
                quality_q: vec![94u8; wt_res.len()],
            }),
            build_p3d_chain(TestP3dChainSpec {
                acc: "1BTL_A",
                sec: Some("P62593"),
                residues: &pdb_mut_res,
                span_start: 0,
                atoms: &mut_atoms,
                source: StructureSource::WwPdb,
                resolution: Some(1.80),
                quality_q: vec![36u8; pdb_mut_res.len()],
            }),
        ],
        "1BTL_A",
    );

    // 2. 100% AFDB vs 99% NMR (resolution = None) -> BOTH WT and mutant select 2NMR_A.
    assert_wt_and_mutant_select_template(
        "P62594",
        wt_str,
        &query_mut_str,
        vec![
            build_p3d_chain(TestP3dChainSpec {
                acc: "AF-P62594-F1",
                sec: Some("P62594"),
                residues: &wt_res,
                span_start: 0,
                atoms: &wt_atoms,
                source: StructureSource::AfdbSwissProt,
                resolution: None,
                quality_q: vec![94u8; wt_res.len()],
            }),
            build_p3d_chain(TestP3dChainSpec {
                acc: "2NMR_A",
                sec: Some("P62594"),
                residues: &pdb_mut_res,
                span_start: 0,
                atoms: &mut_atoms,
                source: StructureSource::WwPdb,
                resolution: None,
                quality_q: Vec::new(),
            }),
        ],
        "2NMR_A",
    );

    // 3. Cross-experimental 1-mutation stability: 100% 3.20 A OtherExperimental vs 99% 1.60 A HighRes.
    assert_wt_and_mutant_select_template(
        "P62595",
        wt_str,
        &query_mut_str,
        vec![
            build_p3d_chain(TestP3dChainSpec {
                acc: "3LOW_A",
                sec: Some("P62595"),
                residues: &wt_res,
                span_start: 0,
                atoms: &wt_atoms,
                source: StructureSource::WwPdb,
                resolution: Some(3.20),
                quality_q: vec![60u8; wt_res.len()],
            }),
            build_p3d_chain(TestP3dChainSpec {
                acc: "1HIR_A",
                sec: Some("P62595"),
                residues: &pdb_mut_res,
                span_start: 0,
                atoms: &mut_atoms,
                source: StructureSource::WwPdb,
                resolution: Some(1.60),
                quality_q: vec![28u8; pdb_mut_res.len()],
            }),
        ],
        "1HIR_A",
    );
}

#[test]
fn preproinsulin_and_canonical_123aa_his6_before_sp_ins_prefer_nmr_2kqp_and_preserve_all_3_disulfides()
 {
    let ins_res = parse_res(INS_HUMAN_110);
    let his6_ins_res = parse_res(HIS6_BEFORE_SP_INS_123);
    assert_eq!((ins_res.len(), his6_ins_res.len()), (110, 123));
    let proins_res = &ins_res[24..110];

    let mut afdb_atoms = synthesize_compact_globular_backbone(&ins_res);
    for (k, &c_idx) in [30usize, 42, 95, 108].iter().enumerate() {
        #[expect(clippy::cast_precision_loss, reason = "k < 4")]
        let x = 80.0 + (k as f32) * 25.0;
        afdb_atoms[c_idx] = place_atom_with_cb([x, 80.0, 0.0]);
    }
    place_disulfide_pair(&mut afdb_atoms, 94, 99, [40.0, 40.0, 0.0]);
    let mut afdb_plddt = vec![42u8; 110];
    afdb_plddt[24..54].fill(78);
    afdb_plddt[89..110].fill(78);

    let mut nmr_atoms = synthesize_compact_globular_backbone(proins_res);
    place_disulfide_pair(&mut nmr_atoms, 6, 71, [0.0, 40.0, 0.0]);
    place_disulfide_pair(&mut nmr_atoms, 18, 84, [20.0, 40.0, 0.0]);
    place_disulfide_pair(&mut nmr_atoms, 70, 75, [40.0, 40.0, 0.0]);

    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_service(
        tmp.path(),
        "P01308",
        INS_HUMAN_110,
        vec![
            build_p3d_chain(TestP3dChainSpec {
                acc: "AF-P01308-F1",
                sec: Some("P01308"),
                residues: &ins_res,
                span_start: 0,
                atoms: &afdb_atoms,
                source: StructureSource::AfdbSwissProt,
                resolution: None,
                quality_q: afdb_plddt,
            }),
            build_p3d_chain(TestP3dChainSpec {
                acc: "2KQP_A",
                sec: Some("P01308"),
                residues: proins_res,
                span_start: 24,
                atoms: &nmr_atoms,
                source: StructureSource::WwPdb,
                resolution: None,
                quality_q: Vec::new(),
            }),
        ],
    );

    for (hdr, seq) in [
        ("INS_HUMAN", INS_HUMAN_110),
        ("His6_before_SP_INS", HIS6_BEFORE_SP_INS_123),
    ] {
        let fasta = format!(">{hdr}\n{seq}");
        let mut q = ConstructAuditQuery::new(&fasta);
        q.intent = ConstructCompartmentIntent::Secreted;
        let rep = svc.audit_construct(&q).expect("audit");
        let surf = rep.chains[0].surface_audit.as_ref().expect("surface");
        assert_eq!(surf.template_accession.as_deref(), Some("2KQP_A"));
        assert_eq!(surf.disulfide_pairs_total_count, 3);
        assert_eq!(surf.exposed_free_cysteines_total_count, 0);
    }

    let cluster_eval = svc.evaluate_cluster_3d_surface_and_rescue(&Cluster3dConstructEvalRequest {
        cluster_id: ClusterId::new(0).expect("cid 0"),
        construct_residues: &ins_res,
        intent: ConstructCompartmentIntent::Secreted,
        rescue_spec: None,
    });
    let cluster_surf = cluster_eval.surface_audit.expect("cluster surface");
    assert_eq!(cluster_surf.template_accession.as_deref(), Some("2KQP_A"));
    assert_eq!(cluster_surf.disulfide_pairs_total_count, 3);
}

#[test]
fn post_sp_mature_coverage_dimensional_homogeneity_and_redundant_wwpdb_presort() {
    use crate::projection::AtomConstructProjection;

    let construct_res = parse_res(HIS6_BEFORE_SP_INS_123);
    let tag_only_seq = construct_res[..65].to_vec();
    let tag_atoms = synthesize_compact_globular_backbone(&tag_only_seq);
    let tag_p3d = build_synthetic_precomputed_3d(&tag_only_seq, tag_atoms, None);
    let proj =
        AtomConstructProjection::<pvault_core::types::Construct>::build(&tag_p3d, &construct_res);
    let cov =
        proj.projected_identity_and_coverage(tag_p3d.active_3d_residues(), &construct_res, 65);
    assert!(cov.raw_cov_pct >= 50);
    assert_eq!(cov.mature_cov_pct, 0);
    assert_eq!(
        proj.projected_identity_and_coverage(tag_p3d.active_3d_residues(), &construct_res, 999)
            .mature_cov_pct,
        0
    );

    let wt_str = concat!(
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
        "ALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWE"
    );
    let wt_res = parse_res(wt_str);
    let wt_atoms = synthesize_compact_globular_backbone(&wt_res);
    let mut chains = vec![build_p3d_chain(TestP3dChainSpec {
        acc: "AF-P77777-F1",
        sec: Some("P77777"),
        residues: &wt_res,
        span_start: 0,
        atoms: &wt_atoms,
        source: StructureSource::AfdbSwissProt,
        resolution: None,
        quality_q: vec![94u8; wt_res.len()],
    })];
    for idx in 0..10u8 {
        chains.push(build_p3d_chain(TestP3dChainSpec {
            acc: &format!("4LO{idx}_A"),
            sec: Some("P77777"),
            residues: &wt_res,
            span_start: 0,
            atoms: &wt_atoms,
            source: StructureSource::WwPdb,
            resolution: Some(3.40),
            quality_q: vec![70u8; wt_res.len()],
        }));
    }
    chains.push(build_p3d_chain(TestP3dChainSpec {
        acc: "1BST_A",
        sec: Some("P77777"),
        residues: &wt_res,
        span_start: 0,
        atoms: &wt_atoms,
        source: StructureSource::WwPdb,
        resolution: Some(1.50),
        quality_q: vec![24u8; wt_res.len()],
    }));
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_service(tmp.path(), "P77777", wt_str, chains);
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">REDUNDANT\n{wt_str}")))
        .expect("redundant pdb audit");
    assert_eq!(
        rep.chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref()),
        Some("1BST_A")
    );
}

#[test]
fn explicit_header_pins_precede_byseqhash_and_preserve_multichain_permutation_invariance() {
    let wt_str = concat!(
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
        "ALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWE"
    );
    let wt_res = parse_res(wt_str);
    let wt_atoms = synthesize_compact_globular_backbone(&wt_res);
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_service(
        tmp.path(),
        "P88888",
        wt_str,
        vec![
            build_p3d_chain(TestP3dChainSpec {
                acc: "AF-P88888-F1",
                sec: Some("P88888"),
                residues: &wt_res,
                span_start: 0,
                atoms: &wt_atoms,
                source: StructureSource::AfdbSwissProt,
                resolution: None,
                quality_q: vec![95u8; wt_res.len()],
            }),
            build_p3d_chain(TestP3dChainSpec {
                acc: "1PIN_A",
                sec: Some("P88888"),
                residues: &wt_res,
                span_start: 0,
                atoms: &wt_atoms,
                source: StructureSource::WwPdb,
                resolution: Some(1.70),
                quality_q: vec![30u8; wt_res.len()],
            }),
            build_p3d_chain(TestP3dChainSpec {
                acc: "2NMR_A",
                sec: Some("P88888"),
                residues: &wt_res,
                span_start: 0,
                atoms: &wt_atoms,
                source: StructureSource::WwPdb,
                resolution: None,
                quality_q: Vec::new(),
            }),
        ],
    );

    let tpl_of = |fasta: &str| -> Vec<Option<String>> {
        let rep = svc
            .audit_construct(&ConstructAuditQuery::new(fasta))
            .expect("audit");
        rep.chains
            .iter()
            .map(|c| {
                rep.resolve_chain(c.chain_id)
                    .and_then(|r| r.surface_audit.as_ref())
                    .and_then(|s| s.template_accession.clone())
            })
            .collect()
    };

    assert_eq!(
        tpl_of(&format!(">AF-P88888-F1\n{wt_str}")),
        vec![Some("AF-P88888-F1".to_owned())]
    );
    assert_eq!(
        tpl_of(&format!(">2NMR_A\n{wt_str}")),
        vec![Some("2NMR_A".to_owned())]
    );
    // Multi-copy identical homomer classes resolve header-agnostically per SubunitEquivalenceClass
    // (INV-SEAM-5 / P0-6) so both copies pick the canonical experimental template 1PIN_A in both orders!
    assert_eq!(
        tpl_of(&format!(">AF-P88888-F1\n{wt_str}\n>WT\n{wt_str}")),
        vec![Some("1PIN_A".to_owned()), Some("1PIN_A".to_owned())]
    );
    assert_eq!(
        tpl_of(&format!(">WT\n{wt_str}\n>AF-P88888-F1\n{wt_str}")),
        vec![Some("1PIN_A".to_owned()), Some("1PIN_A".to_owned())]
    );
}

#[test]
fn dual_track_experimental_pdb_disulfides_with_parallel_afdb_plddt_tail_cropping() {
    let n_tail = "GGGGSGGGGSGGGGSGGGGSGGGGSGGGG"; // 29 aa
    let mut core_bytes = concat!(
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
        "ALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWE",
        "RVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQ"
    )
    .as_bytes()
    .to_vec(); // 171 aa
    for idx in [15usize, 45, 75, 105, 130, 155] {
        core_bytes[idx] = b'C';
    }
    let full_str = format!(
        "{n_tail}{}PEDSQEPKSEDSQEPKSEDSQEPKSEDSQE",
        String::from_utf8(core_bytes).expect("utf8")
    );
    let full_res = parse_res(&full_str);
    let core_res = &full_res[29..200];

    let mut pdb_atoms = synthesize_compact_globular_backbone(core_res);
    place_disulfide_pair(&mut pdb_atoms, 15, 45, [0.0, 50.0, 0.0]);
    place_disulfide_pair(&mut pdb_atoms, 75, 105, [20.0, 50.0, 0.0]);
    place_disulfide_pair(&mut pdb_atoms, 130, 155, [40.0, 50.0, 0.0]);
    let mut pdb_chain = build_p3d_chain(TestP3dChainSpec {
        acc: "4COR_A",
        sec: Some("P55501"),
        residues: core_res,
        span_start: 29,
        atoms: &pdb_atoms,
        source: StructureSource::WwPdb,
        resolution: Some(1.85),
        quality_q: vec![34u8; core_res.len()],
    });
    pdb_chain.bound_cofactors = vec![CofactorCode::from_ascii_const(b"ATP")];
    pdb_chain.cofactor_contact_positions = vec![10, 11, 12];

    let mut afdb_atoms = synthesize_compact_globular_backbone(&full_res);
    for (k, atom) in afdb_atoms[..29].iter_mut().enumerate() {
        #[expect(clippy::cast_precision_loss, reason = "k < 29")]
        let x = -120.0 + (k as f32) * 3.8;
        *atom = place_atom_with_cb([x, -80.0, -80.0]);
    }
    for (k, atom) in afdb_atoms[200..].iter_mut().enumerate() {
        #[expect(clippy::cast_precision_loss, reason = "k < 30")]
        let x = 120.0 + (k as f32) * 3.8;
        *atom = place_atom_with_cb([x, 80.0, 80.0]);
    }
    for (k, &c_idx) in [44usize, 74, 104, 134, 159, 184].iter().enumerate() {
        #[expect(clippy::cast_precision_loss, reason = "k < 6")]
        let y = 140.0 + (k as f32) * 20.0;
        afdb_atoms[c_idx] = place_atom_with_cb([0.0, y, 0.0]);
    }
    let mut afdb_q = vec![32u8; 230];
    afdb_q[29..200].fill(92);
    let afdb_chain = build_p3d_chain(TestP3dChainSpec {
        acc: "AF-P55501-F1",
        sec: Some("P55501"),
        residues: &full_res,
        span_start: 0,
        atoms: &afdb_atoms,
        source: StructureSource::AfdbSwissProt,
        resolution: None,
        quality_q: afdb_q,
    });

    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_service(tmp.path(), "P55501", &full_str, vec![afdb_chain, pdb_chain]);
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">DUAL_TRACK\n{full_str}"
        )))
        .expect("dual-track audit");
    let ch = &rep.chains[0];
    let surf = ch.surface_audit.as_ref().expect("surface audit");

    assert_eq!(surf.template_accession.as_deref(), Some("4COR_A"));
    assert_eq!(
        surf.template_source
            .map(pvault_core::types::StructureSource::as_str),
        Some("pdb100")
    );
    assert_eq!(surf.disulfide_pairs_total_count, 3);
    assert!(ch.crop().crop_applied);
    assert!(ch.crop().trimmed_n_term_residues >= 15);
    assert!(ch.crop().trimmed_c_term_residues >= 15);
    let rec = ch.crop().recommended_span.expect("rec span");
    assert!(rec.start_1based() <= 38 && rec.end_1based() >= 190);
    assert!(ch.crop().topology_spans.iter().any(|sp| {
        sp.kind == TopologySpanKind::LowComplexityIdr
            && sp.provenance == Some(DisorderSpanProvenance::Confirmed3d)
    }));
}

#[test]
fn dual_track_reconciled_fold_authority_prevents_split_brain() {
    use core::f32::consts::PI;

    let seq_str = concat!(
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
        "ALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWE"
    );
    let res = parse_res(seq_str);
    let poly = PolypeptideSlice::full_length(&res);

    let compact_atoms = synthesize_compact_globular_backbone(&res);
    let mut pdb_primary = build_synthetic_precomputed_3d(&res, compact_atoms, None);
    pdb_primary.resolved_3d.structure_source = Some(StructureSource::WwPdb);
    pdb_primary.resolved_3d.ensemble.state0.quality_q = vec![34u8; res.len()];

    let ext_angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); res.len()];
    let ext_atoms = synthesize_ideal_backbone(&res, &ext_angles);
    let mut distorted_afdb = build_synthetic_precomputed_3d(&res, ext_atoms, None);
    distorted_afdb.resolved_3d.structure_source = Some(StructureSource::AfdbSwissProt);
    distorted_afdb.resolved_3d.ensemble.state0.quality_q = vec![60u8; res.len()];

    let afdb_proj = crate::projection::AtomConstructProjection::build(&distorted_afdb, &res);
    let core = PrecomputedChainSpineCore::build_with_spec(SpineCoreBuildSpec {
        construct_slice: poly,
        pre_resolved_3d: Some(&pdb_primary),
        afdb_disorder_track: Some(AfdbDisorderTrack {
            p3d: Arc::new(distorted_afdb),
            projection: afdb_proj,
        }),
        sp_override: SignalPeptideOverride::Predicted,
        curated_stored_tm_helices: None,
        propagated_metal_cys_construct_indices: &[],
        vetted_cofactor_contacts: crate::chain_eval::holo_propagate::VettedCofactorContacts::empty(
        ),
        vetted_primary_atom_contacts:
            crate::chain_eval::holo_propagate::VettedPrimaryAtomContacts::empty(),
        direct_primary_verified_cofactors: &[],
    });
    let spine = crate::chain_eval::PrecomputedChainSpine {
        matched_motifs: Vec::new(),
        pre_resolved_3d: Some(Arc::new(pdb_primary)),
        core,
        quaternary_interface_mask: pvault_core::types::FrameMask::falses(res.len()),
        interchain_3d_mask: pvault_core::types::FrameMask::falses(res.len()),
        interchain_disulfide_mask: pvault_core::types::FrameMask::falses(res.len()),
        cofactor_pocket_mask: pvault_core::types::FrameMask::falses(res.len()),
        vetted_cofactor_contacts:
            crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::empty(),
        vetted_primary_atom_contacts:
            crate::chain_eval::holo_propagate::VettedPrimaryAtomContactsBuf::empty(),
        direct_primary_verified_cofactors: Vec::new(),
        propagated_metal_cys_construct_indices: Vec::new(),
        verified_3d_cofactors: Vec::new(),
        verified_3d_cofactor_spans: Vec::new(),
        has_shared_3d_co_complex: false,
    };
    let cargo_cleavage = pvault_core::biophysics::evaluate_cleavage_and_mature_profile_with_options(
        poly,
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    let out = resolve_4layer_3d_soluble_core_crop(&FourLayerCropInput {
        construct_slice: poly,
        intent: ConstructCompartmentIntent::Cytosolic,
        topology_class: crate::chain_eval::biology::ChainTopologyClass::Globular,
        raw_membrane_n_term_topology: pvault_core::biophysics::MembraneNTermTopology::Indeterminate,
        has_signal_peptide: false,
        base_crop: compute_soluble_core_crop(poly),
        pre_abstention_reason: None,
        spine: &spine,
        admitted_domains: &[],
        clade_profile: None,
        aligned_query_cols: None,
        cargo_cleavage_profile: &cargo_cleavage,
    });
    assert_eq!(
        out.fold_authority,
        Some(GlobularFoldAuthority::NonGlobularExtended)
    );
    assert_eq!(
        crate::crop_3d::classify_effective_3d_fold_authority(
            spine.pre_resolved_3d.as_deref().expect("pdb primary"),
            spine
                .core
                .afdb_disorder_track
                .as_ref()
                .map(|t| t.p3d.as_ref()),
        ),
        GlobularFoldAuthority::NonGlobularExtended,
        "AFDB monomeric NonGlobularExtended must remain unified across crop_3d and SERp even when paired with an experimental fibril/co-crystal PDB"
    );
}

#[test]
fn dual_track_zero_overhead_on_afdb_primary_and_distant_afdb_abstention() {
    let seq_str = concat!(
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
        "ALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWE"
    );
    let res = parse_res(seq_str);
    let poly = PolypeptideSlice::full_length(&res);
    let wt_atoms = synthesize_compact_globular_backbone(&res);

    let tmp = tempfile::tempdir().expect("tempdir");
    let svc_afdb_only = build_service(
        tmp.path(),
        "P44401",
        seq_str,
        vec![build_p3d_chain(TestP3dChainSpec {
            acc: "AF-P44401-F1",
            sec: Some("P44401"),
            residues: &res,
            span_start: 0,
            atoms: &wt_atoms,
            source: StructureSource::AfdbSwissProt,
            resolution: None,
            quality_q: vec![92u8; res.len()],
        })],
    );
    let res_afdb = crate::AuditSvc(&svc_afdb_only).resolve_primary_and_disorder_3d_templates(
        &DualTrackTemplateResolveSpec {
            header: ">AF_ONLY",
            construct_slice: poly,
            sp_override: SignalPeptideOverride::Predicted,
            target_cid: ClusterId::new(0),
            exact_member_anchor: None,
            structural_hits: &[],
        },
    );
    assert!(res_afdb.primary_3d.is_some());
    assert!(res_afdb.afdb_disorder_track.is_none());

    let mut distant_res = res.clone();
    for slot in &mut distant_res[..30] {
        *slot = if *slot == Residue::A {
            Residue::G
        } else {
            Residue::A
        };
    }
    let distant_atoms = synthesize_compact_globular_backbone(&distant_res);
    let tmp2 = tempfile::tempdir().expect("tempdir2");
    let svc_distant = build_service(
        tmp2.path(),
        "P44402",
        seq_str,
        vec![
            build_p3d_chain(TestP3dChainSpec {
                acc: "2EXP_A",
                sec: Some("P44402"),
                residues: &res,
                span_start: 0,
                atoms: &wt_atoms,
                source: StructureSource::WwPdb,
                resolution: None,
                quality_q: Vec::new(),
            }),
            build_p3d_chain(TestP3dChainSpec {
                acc: "AF-P44402-F1",
                sec: Some("P44402"),
                residues: &distant_res,
                span_start: 0,
                atoms: &distant_atoms,
                source: StructureSource::AfdbSwissProt,
                resolution: None,
                quality_q: vec![90u8; distant_res.len()],
            }),
        ],
    );
    let res_distant = crate::AuditSvc(&svc_distant).resolve_primary_and_disorder_3d_templates(
        &DualTrackTemplateResolveSpec {
            header: ">DISTANT",
            construct_slice: poly,
            sp_override: SignalPeptideOverride::Predicted,
            target_cid: ClusterId::new(0),
            exact_member_anchor: None,
            structural_hits: &[],
        },
    );
    assert_eq!(
        res_distant
            .primary_3d
            .as_ref()
            .and_then(|p| p.resolved_3d.primary_accession.as_deref()),
        Some("2EXP_A")
    );
    assert!(res_distant.afdb_disorder_track.is_none());
}

#[derive(Copy, Clone)]
struct TestStage5HitSpec<'a> {
    chain_id: u32,
    acc: &'a str,
    source: &'a str,
    resolution: Option<f32>,
    pct_id_1d: u8,
    cov_query: u8,
    q_start_1: u16,
    q_end_1: u16,
    span_len: u16,
    aln_len: u32,
    tm_score: f32,
}

fn build_stage5_hit(spec: TestStage5HitSpec<'_>) -> P3dStructuralSearchHitDto {
    P3dStructuralSearchHitDto {
        chain_id: spec.chain_id,
        accession: spec.acc.to_string(),
        secondary_accession: None,
        description: String::new(),
        tax_id: Some(9606),
        span_len: spec.span_len,
        mean_plddt: None,
        mean_b_factor: None,
        resolution_angstroms: spec.resolution,
        source: spec.source.to_string(),
        license: String::new(),
        alignment_score: 500,
        bit_score: 150.0,
        e_value: 1e-20,
        pct_id_1d: spec.pct_id_1d,
        pct_id_3di: spec.pct_id_1d,
        cov_query: spec.cov_query,
        cov_target: 100,
        query_span: ConstructSpan1::from_raw_1based(spec.q_start_1, spec.q_end_1)
            .expect("query_span"),
        target_span: ModelAtomSpan1::from_raw_1based(1, spec.span_len).expect("target_span"),
        aln_len: spec.aln_len,
        matches_1d: u16::try_from(spec.aln_len).unwrap_or(u16::MAX),
        mismatches_1d: 0,
        gap_opens: 0,
        cigar: format!("{}M", spec.aln_len),
        tm_score: spec.tm_score,
        superposed_rmsd_angstroms: Some(1.0),
        lddt: Some(0.9),
        fold_similarity_class: String::new(),
    }
}

fn lookup_p3d_chain_id(svc: &VaultService<LocalMmapStorage>, acc: &str) -> u32 {
    svc.structure_vault()
        .expect("p3d")
        .resolve_join(pvault_storage::p3d::CrossTableJoinKey::ByAccession(acc))
        .first()
        .expect("chain_id for accession")
        .get()
}

fn build_stage5_fallback_test_hits(
    svc: &VaultService<LocalMmapStorage>,
) -> Vec<P3dStructuralSearchHitDto> {
    vec![
        build_stage5_hit(TestStage5HitSpec {
            chain_id: lookup_p3d_chain_id(svc, "1DST_A"),
            acc: "1DST_A",
            source: "wwpdb",
            resolution: Some(1.5),
            pct_id_1d: 53,
            cov_query: 100,
            q_start_1: 1,
            q_end_1: 120,
            span_len: 120,
            aln_len: 120,
            tm_score: 0.90,
        }),
        build_stage5_hit(TestStage5HitSpec {
            chain_id: lookup_p3d_chain_id(svc, "1PRT_A"),
            acc: "1PRT_A",
            source: "wwpdb",
            resolution: Some(1.5),
            pct_id_1d: 100,
            cov_query: 52,
            q_start_1: 1,
            q_end_1: 63,
            span_len: 63,
            aln_len: 63,
            tm_score: 0.85,
        }),
        build_stage5_hit(TestStage5HitSpec {
            chain_id: lookup_p3d_chain_id(svc, "AF-STAGE5-F1"),
            acc: "AF-STAGE5-F1",
            source: "afdb_swissprot",
            resolution: None,
            pct_id_1d: 99,
            cov_query: 100,
            q_start_1: 1,
            q_end_1: 120,
            span_len: 120,
            aln_len: 120,
            tm_score: 0.96,
        }),
    ]
}

#[test]
fn stage5_fallback_prefers_full_length_afdb_over_distant_or_partial_exp_hit() {
    let query_str = concat!(
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
        "ALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWE"
    );
    let query_res = parse_res(query_str);
    let poly = PolypeptideSlice::full_length(&query_res);

    let mut distant_exp_res = query_res.clone();
    for slot in &mut distant_exp_res[..56] {
        *slot = if *slot == Residue::A {
            Residue::G
        } else {
            Residue::A
        };
    }
    let partial_exp_res = query_res[..63].to_vec();
    let mut afdb_res = query_res.clone();
    afdb_res[10] = Residue::S;

    let dist_atoms = synthesize_compact_globular_backbone(&distant_exp_res);
    let part_atoms = synthesize_compact_globular_backbone(&partial_exp_res);
    let afdb_atoms = synthesize_compact_globular_backbone(&afdb_res);

    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_service(
        tmp.path(),
        "UNRELATED",
        "GGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGG",
        vec![
            build_p3d_chain(TestP3dChainSpec {
                acc: "1DST_A",
                sec: None,
                residues: &distant_exp_res,
                span_start: 0,
                atoms: &dist_atoms,
                source: StructureSource::WwPdb,
                resolution: Some(1.5),
                quality_q: Vec::new(),
            }),
            build_p3d_chain(TestP3dChainSpec {
                acc: "1PRT_A",
                sec: None,
                residues: &partial_exp_res,
                span_start: 0,
                atoms: &part_atoms,
                source: StructureSource::WwPdb,
                resolution: Some(1.5),
                quality_q: Vec::new(),
            }),
            build_p3d_chain(TestP3dChainSpec {
                acc: "AF-STAGE5-F1",
                sec: None,
                residues: &afdb_res,
                span_start: 0,
                atoms: &afdb_atoms,
                source: StructureSource::AfdbSwissProt,
                resolution: None,
                quality_q: vec![92u8; afdb_res.len()],
            }),
        ],
    );

    let hits = build_stage5_fallback_test_hits(&svc);
    let resolved = crate::AuditSvc(&svc).resolve_primary_and_disorder_3d_templates(
        &DualTrackTemplateResolveSpec {
            header: ">NOVEL_STAGE5_QUERY",
            construct_slice: poly,
            sp_override: SignalPeptideOverride::Predicted,
            target_cid: None,
            exact_member_anchor: None,
            structural_hits: &hits,
        },
    );
    assert_eq!(
        resolved
            .primary_3d
            .as_ref()
            .and_then(|p| p.resolved_3d.primary_accession.as_deref()),
        Some("AF-STAGE5-F1")
    );
    assert!(resolved.afdb_disorder_track.is_none());
}

#[test]
fn stage5_fallback_verifies_exact_post_load_projection_against_inflated_query_span() {
    let mut query_res = parse_res(INS_HUMAN_110);
    // Point mutation in mature region so BySeqHash does not match either template directly.
    query_res[50] = Residue::S;
    let poly = PolypeptideSlice::full_length(&query_res);

    let gapped_exp_res = parse_res(INS_HUMAN_110)[..61].to_vec();
    let mature_nmr_res = parse_res(INS_HUMAN_110)[24..].to_vec();
    let gapped_atoms = synthesize_compact_globular_backbone(&gapped_exp_res);
    let nmr_atoms = synthesize_compact_globular_backbone(&mature_nmr_res);

    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_service(
        tmp.path(),
        "UNRELATED",
        "GGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGG",
        vec![
            build_p3d_chain(TestP3dChainSpec {
                acc: "1GAP_A",
                sec: None,
                residues: &gapped_exp_res,
                span_start: 0,
                atoms: &gapped_atoms,
                source: StructureSource::WwPdb,
                resolution: Some(1.5),
                quality_q: Vec::new(),
            }),
            build_p3d_chain(TestP3dChainSpec {
                acc: "2KQP_A",
                sec: None,
                residues: &mature_nmr_res,
                span_start: 24,
                atoms: &nmr_atoms,
                source: StructureSource::WwPdb,
                resolution: None,
                quality_q: Vec::new(),
            }),
        ],
    );

    // 1GAP_A's inflated query_span (1..=110) with aln_len=61 causes pre-load mature upper bound
    // 61/86 = 70% (FoldedCoreComplete) at 1.5 A HighResExperimental, beating 2KQP_A pre-load.
    // Exact post-load AtomConstructProjection measures only 37/86 = 43% mature / 55% raw
    // (SubstantialDomain), so 2KQP_A (100% mature = FoldedCoreComplete) MUST win.
    let hits = vec![
        build_stage5_hit(TestStage5HitSpec {
            chain_id: lookup_p3d_chain_id(&svc, "1GAP_A"),
            acc: "1GAP_A",
            source: "wwpdb",
            resolution: Some(1.5),
            pct_id_1d: 98,
            cov_query: 55,
            q_start_1: 1,
            q_end_1: 110,
            span_len: 61,
            aln_len: 61,
            tm_score: 0.90,
        }),
        build_stage5_hit(TestStage5HitSpec {
            chain_id: lookup_p3d_chain_id(&svc, "2KQP_A"),
            acc: "2KQP_A",
            source: "wwpdb",
            resolution: None,
            pct_id_1d: 98,
            cov_query: 78,
            q_start_1: 25,
            q_end_1: 110,
            span_len: 86,
            aln_len: 86,
            tm_score: 0.92,
        }),
    ];

    let resolved = crate::AuditSvc(&svc).resolve_primary_and_disorder_3d_templates(
        &DualTrackTemplateResolveSpec {
            header: ">PREPROINSULIN_STAGE5_GAPPED",
            construct_slice: poly,
            sp_override: SignalPeptideOverride::Predicted,
            target_cid: None,
            exact_member_anchor: None,
            structural_hits: &hits,
        },
    );
    assert_eq!(
        resolved
            .primary_3d
            .as_ref()
            .and_then(|p| p.resolved_3d.primary_accession.as_deref()),
        Some("2KQP_A")
    );
}

#[test]
fn chimeric_by_accession_fusions_do_not_starve_certified_nmr_template_promotion() {
    let ins_res = parse_res(INS_HUMAN_110);
    let proins_res = &ins_res[24..110];
    let poly = PolypeptideSlice::full_length(&ins_res);
    let afdb_atoms = synthesize_compact_globular_backbone(&ins_res);
    let nmr_atoms = synthesize_compact_globular_backbone(proins_res);

    // 10 unrelated 120-aa high-res (1.50 A) chimeric fusion chains tagged with secondary
    // accession "P01308" (more than MAX_EXP_PROMOTION_CANDIDATES = 8). Their optimistic span
    // coverage is 100% at 1.50 A, so an unpartitioned 8-slot cap would starve NMR 2KQP_A.
    let chimeric_seq = "KTEWDMQRYN".repeat(12);
    let chimeric_res = parse_res(&chimeric_seq);
    let chimeric_atoms = synthesize_compact_globular_backbone(&chimeric_res);
    let chimeric_accs: Vec<String> = (0..10).map(|i| format!("1CH{i}_A")).collect();

    let mut p3d_chains = vec![
        build_p3d_chain(TestP3dChainSpec {
            acc: "AF-P01308-F1",
            sec: Some("P01308"),
            residues: &ins_res,
            span_start: 0,
            atoms: &afdb_atoms,
            source: StructureSource::AfdbSwissProt,
            resolution: None,
            quality_q: vec![85u8; ins_res.len()],
        }),
        build_p3d_chain(TestP3dChainSpec {
            acc: "2KQP_A",
            sec: Some("P01308"),
            residues: proins_res,
            span_start: 24,
            atoms: &nmr_atoms,
            source: StructureSource::WwPdb,
            resolution: None,
            quality_q: Vec::new(),
        }),
    ];
    for acc in &chimeric_accs {
        p3d_chains.push(build_p3d_chain(TestP3dChainSpec {
            acc,
            sec: Some("P01308"),
            residues: &chimeric_res,
            span_start: 0,
            atoms: &chimeric_atoms,
            source: StructureSource::WwPdb,
            resolution: Some(1.50),
            quality_q: vec![25u8; chimeric_res.len()],
        }));
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_service(tmp.path(), "P01308", INS_HUMAN_110, p3d_chains);
    let hits = vec![build_stage5_hit(TestStage5HitSpec {
        chain_id: lookup_p3d_chain_id(&svc, "2KQP_A"),
        acc: "2KQP_A",
        source: "wwpdb",
        resolution: None,
        pct_id_1d: 100,
        cov_query: 78,
        q_start_1: 25,
        q_end_1: 110,
        span_len: 86,
        aln_len: 86,
        tm_score: 0.92,
    })];

    let resolved = crate::AuditSvc(&svc).resolve_primary_and_disorder_3d_templates(
        &DualTrackTemplateResolveSpec {
            header: ">INS_HUMAN",
            construct_slice: poly,
            sp_override: SignalPeptideOverride::Predicted,
            target_cid: ClusterId::new(0),
            exact_member_anchor: None,
            structural_hits: &hits,
        },
    );
    assert_eq!(
        resolved
            .primary_3d
            .as_ref()
            .and_then(|p| p.resolved_3d.primary_accession.as_deref()),
        Some("2KQP_A"),
        "certified Stage-5 NMR template must not be starved by unverified chimeric ByAccession fusions"
    );
    assert_eq!(
        resolved.afdb_disorder_track.as_ref().and_then(|t| t
            .p3d
            .resolved_3d
            .primary_accession
            .as_deref()),
        Some("AF-P01308-F1")
    );
}
