//! Evicted unit tests for `pvault_audit::composite_3d`.

use crate::chain_eval::PrecomputedChainSpine;
use crate::composite_3d::{CompositeSurfaceAccumulator, CompositeWindowAccumulators};
use crate::dto::{ChainSurfaceAuditDto, ProjectedDomainTemplateDto};
use crate::structural_model::DomainResidueMap;
use pvault_core::types::{CofactorCode, ConstructSpan1, Residue, StructureSource};

fn mk_domain(
    start: u16,
    end: u16,
    acc: &str,
    src: Option<StructureSource>,
    id_pct: u8,
    mapped: u16,
) -> ProjectedDomainTemplateDto {
    ProjectedDomainTemplateDto {
        query_span: ConstructSpan1::from_raw_1based(start, end).expect("span"),
        template_accession: acc.to_owned(),
        template_source: src,
        identity_pct: id_pct,
        mapped_residues: mapped,
    }
}

#[test]
fn composite_surface_accumulator_selects_primary_template_deterministically() {
    // Larger mapped_residues wins; tie breaks by higher identity_pct, then lower start_1based.
    let dom_a = mk_domain(1, 120, "2LZM_A", Some(StructureSource::WwPdb), 92, 110);
    let dom_b = mk_domain(130, 260, "1EMA_A", Some(StructureSource::WwPdb), 98, 110);
    let dom_c = mk_domain(
        270,
        340,
        "AF_DOM3",
        Some(StructureSource::AfdbSwissProt),
        99,
        65,
    );

    let map_a = DomainResidueMap::contiguous(0, 120);
    let map_b = DomainResidueMap::contiguous(129, 260);
    let map_c = DomainResidueMap::contiguous(269, 340);

    let mut acc1 = CompositeSurfaceAccumulator::default();
    acc1.push_window_surface(
        ChainSurfaceAuditDto::default(),
        &map_a,
        std::slice::from_ref(&dom_a),
    );
    acc1.push_window_surface(
        ChainSurfaceAuditDto::default(),
        &map_b,
        std::slice::from_ref(&dom_b),
    );
    acc1.push_window_surface(
        ChainSurfaceAuditDto::default(),
        &map_c,
        std::slice::from_ref(&dom_c),
    );
    let surf1 = acc1.finalize();

    let mut acc2 = CompositeSurfaceAccumulator::default();
    acc2.push_window_surface(ChainSurfaceAuditDto::default(), &map_c, &[dom_c]);
    acc2.push_window_surface(ChainSurfaceAuditDto::default(), &map_b, &[dom_b]);
    acc2.push_window_surface(ChainSurfaceAuditDto::default(), &map_a, &[dom_a]);
    let surf2 = acc2.finalize();

    assert_eq!(surf1.template_accession.as_deref(), Some("1EMA_A"));
    assert_eq!(surf1.template_source, Some(StructureSource::WwPdb));
    assert_eq!(surf2.template_accession, surf1.template_accession);
    assert_eq!(surf2.template_source, surf1.template_source);

    // Unknown sentinels map cleanly to None (0 B omitted on wire).
    let mut acc_unk = CompositeSurfaceAccumulator::default();
    acc_unk.push_window_surface(
        ChainSurfaceAuditDto::default(),
        &DomainResidueMap::contiguous(0, 80),
        &[mk_domain(1, 80, "unknown", None, 80, 75)],
    );
    let surf_unk = acc_unk.finalize();
    assert_eq!(surf_unk.template_accession, None);
    assert_eq!(surf_unk.template_source, None);
}

fn parse_res_test(s: &str) -> Vec<Residue> {
    s.bytes()
        .map(|b| Residue::from_ascii(b).expect("valid aa"))
        .collect()
}

fn mutate_to_identity(src: &[Residue], target_id_pct: usize) -> Vec<Residue> {
    const ALT: [Residue; 6] = [
        Residue::D,
        Residue::E,
        Residue::K,
        Residue::N,
        Residue::Q,
        Residue::T,
    ];
    let keep = (src.len() * target_id_pct) / 100;
    let mut out = src.to_vec();
    for (i, slot) in out.iter_mut().enumerate().skip(keep) {
        let mut pick = ALT[i % ALT.len()];
        if pick == *slot {
            pick = ALT[(i + 1) % ALT.len()];
        }
        *slot = pick;
    }
    out
}

struct CompositeTestChainSpec<'a> {
    acc: &'a str,
    sec: Option<&'a str>,
    residues: &'a [Residue],
    source: StructureSource,
    resolution: Option<f32>,
    quality_val: u8,
    cofactors: Vec<CofactorCode>,
    cofactor_contacts: Vec<u16>,
}

fn build_composite_p3d_chain(
    spec: CompositeTestChainSpec<'_>,
) -> pvault_storage::p3d::P3dChainInput {
    let angles = vec![(-1.05_f32, -0.78_f32, core::f32::consts::PI); spec.residues.len()];
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(spec.residues, &angles);
    let mut frame =
        pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(spec.residues, &atoms, None)
            .expect("frame");
    frame.quality_q = vec![spec.quality_val; spec.residues.len()];
    let states_3di = pvault_3d::state3di::extract_3di_sequence(&atoms);
    pvault_storage::p3d::P3dChainInput {
        accession: spec.acc.to_owned(),
        secondary_accession: spec.sec.map(str::to_owned),
        description: format!("Synthetic {}", spec.acc),
        tax_id: pvault_core::types::TaxId::new(9606),
        residues: spec.residues.to_vec(),
        span: pvault_core::types::CanonicalSpan0::from_raw(
            0,
            u16::try_from(spec.residues.len()).expect("len u16"),
        )
        .expect("span"),
        resolution: spec
            .resolution
            .and_then(pvault_core::types::ExperimentalResolution::from_angstroms),
        source: spec.source,
        col0_quality_q: spec.quality_val,
        col1_worst_quality_q: spec.quality_val,
        states_3di,
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: spec.cofactors,
        cofactor_contact_positions: spec.cofactor_contacts,
    }
}

fn build_composite_fixture_service(
    dir: &std::path::Path,
    cluster_acc: &str,
    cluster_seq: &str,
    chains: Vec<pvault_storage::p3d::P3dChainInput>,
) -> pvault_query::service::VaultService<pvault_storage::backend::LocalMmapStorage> {
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID CompFam\n{cluster_acc} {cluster_seq}\n//\n");
    let pv_path = dir.join("comp.pvault");
    let mut vw =
        pvault_storage::writer::VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
    pvault_test_utils::parse_stockholm_stream(std::io::Cursor::new(sto.as_bytes()), |c| {
        vw.add_cluster(c)
    })
    .expect("sto");
    vw.finish(&pv_path).expect("finish pv");
    let reader = std::sync::Arc::new(
        pvault_query::reader::VaultReader::open(
            pvault_storage::backend::LocalMmapStorage::open(&pv_path).expect("mmap pv"),
        )
        .expect("open pv"),
    );

    let p3d_path = dir.join("comp.p3d");
    let mut pw = pvault_storage::p3d::StructureVaultWriter::new();
    for ch in chains {
        pw.add_chain(ch).expect("add p3d chain");
    }
    pw.finish(&p3d_path).expect("finish p3d");
    let p3d = std::sync::Arc::new(
        pvault_storage::p3d::StructureVaultReader::open(
            pvault_storage::p3d::LocalP3dMmapStorage::open(&p3d_path).expect("mmap p3d"),
        )
        .expect("open p3d"),
    );
    pvault_query::service::VaultService::new(reader).with_structure_vault(p3d)
}

#[test]
fn composite_p1d_fallback_upgrades_60pct_apo_afdb_to_100pct_holo_pdb_and_preserves_zn() {
    // 60-aa synthetic CAH2-like domain with compact catalytic His coordination shell
    const CAH2_DOM: &str = "MSHHWGYGKHNGPHHHHKDFHIAKGERQSPVDIDHTAKYDPSLKPLSVSYDQATSLRILN";
    let dom_res = parse_res_test(CAH2_DOM);
    let gorgo_60pct = mutate_to_identity(&dom_res, 60);
    let gorgo_str: String = gorgo_60pct.iter().map(|r| r.to_char()).collect();

    let tmp = tempfile::tempdir().expect("tempdir");
    let zn = CofactorCode::from_ascii_const(b"ZN");
    // Chain 1: 60%-id apo AFDB linked via cluster accession Q7M316
    let afdb_apo = build_composite_p3d_chain(CompositeTestChainSpec {
        acc: "AF-Q7M316-F1",
        sec: Some("Q7M316"),
        residues: &gorgo_60pct,
        source: StructureSource::AfdbSwissProt,
        resolution: None,
        quality_val: 92,
        cofactors: Vec::new(),
        cofactor_contacts: Vec::new(),
    });
    // Chain 2: 100%-id experimental holo PDB 7U5X_A (unlinked to Q7M316, discoverable via .p3d.p1d)
    let pdb_holo = build_composite_p3d_chain(CompositeTestChainSpec {
        acc: "7U5X_A",
        sec: Some("P00918"),
        residues: &dom_res,
        source: StructureSource::WwPdb,
        resolution: Some(1.5),
        quality_val: 18,
        cofactors: vec![zn],
        cofactor_contacts: vec![13, 14, 15, 16],
    });

    let svc = build_composite_fixture_service(
        tmp.path(),
        "sp|Q7M316|CAH1_GORGO",
        &gorgo_str,
        vec![afdb_apo, pdb_holo],
    );
    let audit = crate::AuditSvc(&svc);
    let empty_spine = PrecomputedChainSpine::empty_short_circuit(dom_res.len());
    let id_map = DomainResidueMap::identity(dom_res.len());
    let best = audit
        .resolve_window_best_match(
            &dom_res,
            &id_map,
            pvault_core::types::ClusterId::ZERO,
            &empty_spine,
        )
        .expect("must resolve upgraded experimental holo PDB");

    assert_eq!(best.3[0].template_accession, "7U5X_A");
    assert_eq!(best.3[0].template_source, Some(StructureSource::WwPdb));
    assert!(best.3[0].identity_pct >= 95);
    assert!(
        best.0.resolved_3d.bound_cofactors.contains(&zn),
        "upgraded experimental holo PDB must preserve catalytic ZN cofactor"
    );
    // 60%-id AFDB must NOT be promoted into afdb_disorder_track (fails 80% AFDB disorder gate)
    assert!(best.1.is_none());

    // Verify verified 3D cofactor extraction on the winning template retains ZN
    let mut acc = CompositeWindowAccumulators {
        cofactor_pocket_mask: vec![false; dom_res.len()],
        ..CompositeWindowAccumulators::default()
    };
    let _ = audit.merge_window_holo_cofactors(
        best.0.as_ref(),
        best.1.as_ref().map(|t| t.p3d.as_ref()),
        &dom_res,
        &id_map,
        crate::chain_eval::holo_propagate::SecretoryRedoxContext::from_has_signal_peptide(false),
        &mut acc,
    );
    assert!(
        acc.verified_3d_cofactors.contains(&zn),
        "merged window holo cofactors must contain verified ZN"
    );
}

#[test]
fn composite_p1d_fallback_promotes_high_id_afdb_disorder_and_never_regresses_to_distant_pdb() {
    const DOM_SEQ: &str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let dom_res = parse_res_test(DOM_SEQ);
    let afdb_95 = mutate_to_identity(&dom_res, 95);
    let afdb_95_str: String = afdb_95.iter().map(|r| r.to_char()).collect();
    let pdb_distant_45 = mutate_to_identity(&dom_res, 45);
    let empty_spine = PrecomputedChainSpine::empty_short_circuit(dom_res.len());
    let id_map = DomainResidueMap::identity(dom_res.len());

    // Case A: 95%-id AFDB cluster link + 100%-id experimental holo PDB in .p3d.p1d ->
    //         upgrades primary to 100%-id PDB AND promotes 95%-id AFDB to afdb_disorder_track.
    {
        let tmp = tempfile::tempdir().expect("tempdir");
        let afdb_hi = build_composite_p3d_chain(CompositeTestChainSpec {
            acc: "AF-P11111-F1",
            sec: Some("P11111"),
            residues: &afdb_95,
            source: StructureSource::AfdbSwissProt,
            resolution: None,
            quality_val: 94,
            cofactors: Vec::new(),
            cofactor_contacts: Vec::new(),
        });
        let pdb_exact = build_composite_p3d_chain(CompositeTestChainSpec {
            acc: "8ABC_A",
            sec: Some("P22222"),
            residues: &dom_res,
            source: StructureSource::WwPdb,
            resolution: Some(1.8),
            quality_val: 20,
            cofactors: Vec::new(),
            cofactor_contacts: Vec::new(),
        });
        let svc = build_composite_fixture_service(
            tmp.path(),
            "sp|P11111|TEST_HI",
            &afdb_95_str,
            vec![afdb_hi, pdb_exact],
        );
        let best = crate::AuditSvc(&svc)
            .resolve_window_best_match(
                &dom_res,
                &id_map,
                pvault_core::types::ClusterId::ZERO,
                &empty_spine,
            )
            .expect("upgraded to 8ABC_A");
        assert_eq!(best.3[0].template_accession, "8ABC_A");
        assert_eq!(best.3[0].template_source, Some(StructureSource::WwPdb));
        let disorder = best
            .1
            .as_ref()
            .expect("95%-id cluster AFDB primary must be promoted into afdb_disorder_track");
        assert_eq!(
            disorder.p3d.resolved_3d.primary_accession.as_deref(),
            Some("AF-P11111-F1")
        );
    }

    // Case B: 95%-id AFDB cluster link + only 45%-id distant PDB -> retains 95%-id AFDB
    {
        let tmp = tempfile::tempdir().expect("tempdir");
        let afdb_hi = build_composite_p3d_chain(CompositeTestChainSpec {
            acc: "AF-P11111-F1",
            sec: Some("P11111"),
            residues: &afdb_95,
            source: StructureSource::AfdbSwissProt,
            resolution: None,
            quality_val: 94,
            cofactors: Vec::new(),
            cofactor_contacts: Vec::new(),
        });
        let pdb_dist = build_composite_p3d_chain(CompositeTestChainSpec {
            acc: "9DIST_A",
            sec: Some("P33333"),
            residues: &pdb_distant_45,
            source: StructureSource::WwPdb,
            resolution: Some(1.9),
            quality_val: 20,
            cofactors: Vec::new(),
            cofactor_contacts: Vec::new(),
        });
        let svc = build_composite_fixture_service(
            tmp.path(),
            "sp|P11111|TEST_HI",
            &afdb_95_str,
            vec![afdb_hi, pdb_dist],
        );
        let best = crate::AuditSvc(&svc)
            .resolve_window_best_match(
                &dom_res,
                &id_map,
                pvault_core::types::ClusterId::ZERO,
                &empty_spine,
            )
            .expect("retains 95%-id AFDB");
        assert_eq!(best.3[0].template_accession, "AF-P11111-F1");
        assert_eq!(
            best.3[0].template_source,
            Some(StructureSource::AfdbSwissProt)
        );
    }
}
