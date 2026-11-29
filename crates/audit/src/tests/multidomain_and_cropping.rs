use super::super::chain_eval::scan_sequence_motifs_with_projected_3di;
use super::super::projection::AtomConstructProjection;
use super::super::*;
use super::fixtures::*;
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticSeverity, ConstructPreFlightStatus,
    compute_soluble_core_crop,
};
use pvault_core::types::{CentroidColSpan1, ClusterId, Pos1, Residue, TopologyMode};
use pvault_query::reader::{ClusterSelector, VaultReader};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;
use std::sync::Arc;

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
            rep.all_diagnostics()
        );
        assert!(rep.all_diagnostics().iter().any(|d| {
            d.code.as_str() == "MISSING_INITIATOR_MET"
                && d.severity == ConstructDiagnosticSeverity::Info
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
    assert_eq!(ch_ret.cp().protease_site, None);
    assert!(ch_ret.cp().target_core_span.is_some());
    assert!(
        ch_ret.inter_domain_linkers.is_empty(),
        "Twin-Strep GGGS spacer must be excluded from inter_domain_linkers: {:?}",
        ch_ret.inter_domain_linkers
    );
    assert!(
        rep_ret
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "RETAINED_AFFINITY_TAG_DETECTED")
    );

    // 3. TEV P1' = Gln (ENLYFQ|Q) fires CLEAVABLE_TAG_DETECTED + NEO_NTERM_PYROGLUTAMATE Warning
    let tev_pyro = format!(">his_tev_gln\nMHHHHHHSSGENLYFQQ{domain}");
    let rep_pyro = svc
        .audit_construct(&ConstructAuditQuery::new(&tev_pyro))
        .expect("tev pyroglutamate audit");
    assert!(
        rep_pyro
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "CLEAVABLE_TAG_DETECTED")
    );
    assert!(rep_pyro.all_diagnostics().iter().any(|d| {
        d.code.as_str() == "NEO_NTERM_PYROGLUTAMATE"
            && d.severity == ConstructDiagnosticSeverity::Warning
    }));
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
        .all_diagnostics()
        .into_iter()
        .find(|d| d.code.as_str() == "SIGNAL_PEPTIDE_IN_CYTOSOLIC")
        .expect("SIGNAL_PEPTIDE_IN_CYTOSOLIC must fire on masked SP");
    assert_eq!(sp_diag.severity, ConstructDiagnosticSeverity::Warning);
    assert_eq!(sp_diag.span, Some(cspan(18, 33)));

    let mut q_sec = ConstructAuditQuery::new(&masked_sp_seq);
    q_sec.intent = ConstructCompartmentIntent::Secreted;
    let rep_sec = svc
        .audit_construct(&q_sec)
        .expect("masked SP secreted audit");
    assert!(
        rep_sec.all_diagnostics().iter().any(|d| {
            d.code.as_str() == "MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE"
                && d.severity == ConstructDiagnosticSeverity::Warning
                && d.span == Some(cspan(1, 33))
        }),
        "Upstream tag before SP under Secreted intent must emit MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE: {:?}",
        rep_sec.all_diagnostics()
    );
    assert!(
        !rep_sec
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "SIGNAL_PEPTIDE_DETECTED"),
        "Misordered tag before SP must NOT emit Pass SIGNAL_PEPTIDE_DETECTED"
    );

    // SP + MultiPassTM + C-His6 under Membrane intent retains the required native SP (1..=16)
    // alongside ALL 3 transmembrane helices + C-His6 (`INV-W4B-CROP-INTENT-1`: SP-only trim is
    // `CropDecision::NotNeeded` under `Membrane` intent, so `crop_applied == false` and raw
    // `recommended_span == 1..=103`).
    let multipass_tm_fasta = ">sp_multipass_chis\nMKTIIALSYIFCLVFAKDDKLLLLLLLLLLLLLLLLLLLLLKDDKLLLLLLLLLLLLLLLLLLLLLKDDKLLLLLLLLLLLLLLLLLLLLLKDDKLEHHHHHH";
    let mut q_mem = ConstructAuditQuery::new(multipass_tm_fasta);
    q_mem.intent = ConstructCompartmentIntent::Membrane;
    let rep_mem = svc
        .audit_construct(&q_mem)
        .expect("SP + MultiPassTM + C-His6 Membrane audit");
    let mem_crop = rep_mem.chains[0].crop();
    assert!(
        !mem_crop.crop_applied,
        "Membrane SP-only trim must resolve to CropDecision::NotNeeded (crop_applied == false): {mem_crop:?}"
    );
    let rec_span = mem_crop.recommended_span.expect("recommended span");
    assert_eq!(rec_span.start_1based(), 1);
    assert_eq!(rec_span.end_1based(), 103);
    for tm in mem_crop
        .topology_spans
        .iter()
        .filter(|s| s.kind == pvault_core::biophysics::TopologySpanKind::TransmembraneHelix)
    {
        assert!(
            rec_span.start_1based() <= tm.span.start_1based()
                && rec_span.end_1based() >= tm.span.end_1based(),
            "Membrane intent must preserve TM helix {:?} inside {:?}",
            tm.span,
            rec_span
        );
    }
    assert!(
        !rep_mem
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "SOLUBLE_CORE_CROP_AVAILABLE"),
        "Membrane SP-only construct must never emit SOLUBLE_CORE_CROP_AVAILABLE: {:?}",
        rep_mem.all_diagnostics()
    );
    assert!(
        rep_mem
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "TERMINAL_BOUNDARY_CAP_PASS"),
        "Membrane multi-pass TM construct must emit TERMINAL_BOUNDARY_CAP_PASS: {:?}",
        rep_mem.all_diagnostics()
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

    let proj_c42s =
        AtomConstructProjection::<pvault_core::types::Construct>::build(&wt_p3d, &c42s_seq);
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
    assert_eq!(
        proj_crop_tag.atom_to_construct[20],
        pvault_core::types::ConstructPos0::new(0)
    );
    assert_eq!(
        proj_crop_tag.atom_to_construct[79],
        pvault_core::types::ConstructPos0::new(59)
    );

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
        assert_eq!(cpos_val - 17, m.centroid_col.expect("centroid_col").get());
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
        folded_surface_residues_count: 30,
        disulfide_pairs: Vec::new(),
        disulfide_pairs_total_count: 0,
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
        protected_interface_residues_count: 0,
        ..ChainSurfaceAuditDto::default()
    };
    let mk_mut = |pos: u16, wt: char, tgt: char, dsap: f32| pvault_3d::ProssRescueMutationDto {
        position_1based: cpos(pos),
        wt_aa: wt,
        target_aa: tgt,
        wt_sap_8a: 1.5,
        predicted_delta_sap_8a: dsap,
        pssm_log2_odds: Some(1.8),
        homolog_freq_pct: Some(55),
        shannon_entropy_bits: Some(1.6),
        mpnn_ddg_log_odds: None,
    };
    let rescue = pvault_query::service::ConstructRescueReportDto {
        pross_rescue_mutations: vec![
            mk_mut(1, 'G', 'S', -0.5),
            mk_mut(5, 'G', 'D', -0.4),
            // Cropped core is basic (pI ~ 8.59, Z ~ +1.6); L21K increases net charge away from
            // pH 7.4 precipitation dead-zone (whereas L21E is blocked by INV-D2-PROSS-COLLOIDAL-6).
            mk_mut(21, 'L', 'K', -0.75),
            mk_mut(22, 'W', 'K', -0.6),
        ],
        serp_patches: Vec::new(),
        pross_rescue_source: None,
        rescue_note: None,
    };
    let panel = crate::variants::synthesize_variant_panel_from_components(
        "test_crop_rebase",
        &raw_residues,
        &crop,
        Some(&surf),
        Some(&rescue),
    );
    // Under `INV-W4B-VARIANT-COMPOSE-2`, both PROSS tiers compose onto the recommended crop
    // (11..=40); because only 1 valid mutation (L11K) survives in-span, `pross_conservative`
    // carries it and `pross_aggressive` is deduplicated instead of duplicating identical output.
    let cons = panel
        .iter()
        .find(|v| v.variant_id == "pross_conservative")
        .expect("pross_conservative must be synthesized on cropped span");
    let cons_seq = cons.sequence.as_deref().expect("cons sequence");
    assert_eq!(cons_seq.len(), 30);
    assert_eq!(cons.crop_span, cspan(11, 40));
    assert_eq!(
        cons.mutations_applied
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        vec!["L21K".to_owned()]
    );
    assert_eq!(cons_seq.as_bytes()[10], b'K');
    assert!((cons.predicted_delta_sap_8a - (-0.75)).abs() < 1e-5);
    assert_eq!(cons.remaining_exposed_free_cys, 1);
    assert!(
        !panel.iter().any(|v| v.variant_id == "pross_aggressive"),
        "pross_aggressive must be deduplicated when <= 3 mutations survive in-span"
    );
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
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "ODD_CYSTEINE_COUNT_SECRETED"),
        "Cleaved signal-peptide Cys must not trigger ODD_CYSTEINE_COUNT_SECRETED when mature domain has 2 Cys: {:?}",
        rep_sec.all_diagnostics()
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
        .all_diagnostics()
        .into_iter()
        .find(|d| {
            d.code.as_str() == "ULTRACONSERVED_VIOLATION"
                || d.code.as_str() == "CONSERVED_COLUMN_VIOLATION"
                || d.code.as_str() == "CONSERVED_CLADE_DIVERGENCE_INFO"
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
    assert_eq!(
        ch.violations.len(),
        1,
        "Repeat 1 (WT, 0 viols) + Repeat 2 (1 viol at pos 110) must not double-count: {:?}",
        ch.violations
    );
    assert!(
        ch.construct_fitness.is_none(),
        "Unanchored tandem repeat without destabilizing sabotage abstains from raw centroid-delta ΔE: {:?}",
        ch.construct_fitness
    );
    assert!(
        rep.all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "EPISTASIS_FITNESS_SKIPPED"),
        "Must emit EPISTASIS_FITNESS_SKIPPED for unanchored multidomain ortholog: {:?}",
        rep.all_diagnostics()
    );
}

#[test]
fn wave4a_mature_secreted_nglyc_and_cys_exclude_sp_and_cleaved_tags() {
    let (_tmp, svc, _seqs) = build_polymorphic_audit_test_service();
    // 19-aa signal peptide with internal `NTSA` sequon AND 1 Cys (`MKNTSIALSYIFCLVFAAA`)
    // + mature secreted domain starting at pos 20 containing 2 Cys and 1 active sequon `NVTA` at 55..=58
    // + C-terminal HRV-3C cleavage site (`LEVLFQGP`) followed by cleaved tail containing `1 Cys` + `NSTA`!
    let sp_19 = "MKNTSALLLLLCLVFSAQA"; // 1..=19 (cleaves after 19; has NTSA at 3..=6 and Cys at 12)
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
        !rep.all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "ODD_CYSTEINE_COUNT_SECRETED"),
        "SP Cys and cleaved C-terminal tag Cys must be excluded from mature secreted Cys parity: {:?}",
        rep.all_diagnostics()
    );
    let nglyc_diag = rep
        .all_diagnostics()
        .into_iter()
        .find(|d| d.code.as_str() == "SECRETED_N_GLYCOSYLATION")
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
    use super::super::chain_eval::{MultiDomainFitnessAccumulator, compute_domain_cover_windows};
    use pvault_core::epistasis::{ConstructFitnessSummary, MutationalEffectClass};
    use pvault_core::types::{ClusterId, SeqId, SequenceDelta};

    // 1) Permutation invariance across [Destabilizing, Beneficial] and [WT, Beneficial]
    let destab = ConstructFitnessSummary {
        mutated_positions: 1,
        delta_e_indep: -1.3,
        delta_e_epistatic: 0.0,
        delta_e_total: -1.3,
        effect_class: Some(MutationalEffectClass::Destabilizing),
        ..ConstructFitnessSummary::default()
    };
    let benef = ConstructFitnessSummary {
        mutated_positions: 1,
        delta_e_indep: 0.6,
        delta_e_epistatic: 0.0,
        delta_e_total: 0.6,
        effect_class: Some(MutationalEffectClass::Beneficial),
        ..ConstructFitnessSummary::default()
    };
    let wt = ConstructFitnessSummary::default();

    let mut ab = MultiDomainFitnessAccumulator::default();
    ab.push(&destab);
    ab.push(&benef);
    let mut ba = MultiDomainFitnessAccumulator::default();
    ba.push(&benef);
    ba.push(&destab);
    assert_eq!(
        ab.summary.effect_class,
        Some(MutationalEffectClass::Destabilizing)
    );
    assert_eq!(ab.summary.effect_class, ba.summary.effect_class);

    let mut wt_b = MultiDomainFitnessAccumulator::default();
    wt_b.push(&wt);
    wt_b.push(&benef);
    let mut b_wt = MultiDomainFitnessAccumulator::default();
    b_wt.push(&benef);
    b_wt.push(&wt);
    assert_eq!(
        wt_b.summary.effect_class,
        Some(MutationalEffectClass::Beneficial)
    );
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
    let tmp = tempfile::tempdir().expect("tempdir");
    let (svc, fasta_3) = build_wave6_three_chain_crop_service(tmp.path());
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_3))
        .expect("3-chain wave6 audit");
    assert_eq!(rep.chains.len(), 3);
    assert_eq!(
        rep.error_count + rep.warning_count + rep.info_count + rep.pass_count + rep.skipped_count,
        rep.all_diagnostics().len(),
        "1:1 raw count invariant must hold on report.all_diagnostics()"
    );

    let ch_flz1 = &rep.chains[0];
    assert!(ch_flz1.crop().crop_applied);
    assert_eq!(ch_flz1.crop().recommended_span, Some(cspan(66, 135)));
    let flz1_crop_buf = ch_flz1.cropped_buffer_audit.expect("cropped_buffer_audit");
    assert!((flz1_crop_buf.active_pi - ch_flz1.buf().active_pi).abs() > 0.2);
    assert!(
        !rep.all_diagnostics().iter().any(|d| {
            d.chain_id == Some(1)
                && d.code.as_str() == "MISSING_INITIATOR_MET"
                && d.span == Some(cspan(66, 66))
        }),
        "Post-crop MISSING_INITIATOR_MET must not leak into raw diagnostics"
    );
    assert!(rep.all_post_crop_diagnostics().iter().any(|d| {
        d.chain_id == Some(1)
            && d.code.as_str() == "MISSING_INITIATOR_MET"
            && d.span == Some(cspan(66, 66))
    }));

    let ch_kinb2 = &rep.chains[1];
    assert_eq!(ch_kinb2.crop().recommended_span, Some(cspan(69, 289)));
    assert!(
        ch_kinb2
            .crop()
            .removed_functional_motifs
            .iter()
            .any(|m| m.motif_id == "myristoylation_n_gly" && m.span == cspan(1, 7))
    );
    assert!(
        !rep.all_diagnostics()
            .iter()
            .any(|d| d.chain_id == Some(2) && d.code.as_str() == "CROP_EXCISES_FUNCTIONAL_MOTIF"),
        "CROP_EXCISES_FUNCTIONAL_MOTIF must live exclusively in post_crop_diagnostics"
    );
    assert!(
        rep.all_post_crop_diagnostics().iter().any(|d| {
            d.chain_id == Some(2) && d.code.as_str() == "CROP_EXCISES_FUNCTIONAL_MOTIF"
        }),
        "CROP_EXCISES_FUNCTIONAL_MOTIF must fire on cropped slice: {:?}",
        rep.all_post_crop_diagnostics()
    );

    let ch_flz13 = &rep.chains[2];
    assert_eq!(ch_flz13.crop().recommended_span, Some(cspan(1, 187)));
    assert!(
        !rep.all_diagnostics()
            .iter()
            .any(|d| d.chain_id == Some(3) && d.code.as_str() == "TERMINAL_BOUNDARY_CAP")
    );
    assert!(
        rep.all_diagnostics().iter().any(|d| {
            d.chain_id == Some(3) && d.code.as_str() == "TERMINAL_BOUNDARY_CAP_SKIPPED"
        })
    );
    // No duplicate INTER_DOMAIN_LINKER_SKIPPED in post_crop_diagnostics when already in raw diagnostics
    for cid in [1u32, 2, 3] {
        let raw_has_linker_skip = rep
            .all_diagnostics()
            .iter()
            .any(|d| d.chain_id == Some(cid) && d.code.as_str() == "INTER_DOMAIN_LINKER_SKIPPED");
        if raw_has_linker_skip {
            assert!(
                !rep.all_post_crop_diagnostics()
                    .iter()
                    .any(|d| d.chain_id == Some(cid)
                        && d.code.as_str() == "INTER_DOMAIN_LINKER_SKIPPED"),
                "Duplicate INTER_DOMAIN_LINKER_SKIPPED must be deduplicated out of post_crop_diagnostics for Chain #{cid}"
            );
        }
    }
    assert!(
        rep.all_diagnostics()
            .into_iter()
            .filter(|d| d.code.as_str().starts_with("ISOELECTRIC_"))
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
    assert!(!rep_partial.chains[0].crop().crop_applied);
    assert!(rep_partial.chains[0].cropped_buffer_audit.is_none());
    assert!(rep_partial.all_diagnostics().iter().any(|d| {
        d.code.as_str() == "SOLUBLE_CORE_CROP_SKIPPED"
            && d.severity == ConstructDiagnosticSeverity::Skipped
    }));

    let safe_dimer = ">A\nMEEEDDDKKKAEAAEAAEAAEAEE\n>B\nMEEEDDDKKKAEAAEAAEAAEAEE\n";
    let rep_safe = svc
        .audit_construct(&ConstructAuditQuery::new(safe_dimer))
        .expect("safe dimer audit");
    assert!(rep_safe.all_diagnostics().iter().any(|d| {
        d.code.as_str() == "COMPLEX_BUFFER_PH_PASS"
            && d.severity == ConstructDiagnosticSeverity::Pass
    }));
    assert!(rep_safe.all_post_crop_diagnostics().is_empty());
}

#[test]
fn edge_case_5_micro_snap_penalizes_his_via_n_degron_ssot() {
    use super::super::crop_3d::score_nterm_cut_candidate;

    let kinb2_prefix: Vec<Residue> = b"MGNVNAREEANSNNASAVEDEDAEICSREAMSAASDGNHVAPPELMGQSPPH"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    // Position 39 (1-based) is H (`His39`), position 40 is V (`Val40`)
    assert_eq!(kinb2_prefix[38], Residue::H);
    assert_eq!(kinb2_prefix[39], Residue::V);

    let score_his = score_nterm_cut_candidate(&kinb2_prefix, 39, 39);
    let score_val = score_nterm_cut_candidate(&kinb2_prefix, 40, 39);
    assert_eq!(
        score_his, 100,
        "Eukaryotic UBR1/2 Type-1 primary N-degron His must carry penalty 100"
    );
    assert_eq!(
        score_val, 17,
        "Val40 at +1 offset must carry penalty 15 + 2*1 = 17"
    );
    assert!(score_val < score_his);

    // Within a ±3 micro-snap window centered at nominal=39 (`36..=42`: `DGNHVAP`), Val40 beats His39
    // and G37 (`37`, `G`, penalty 0 + 4 = 4) beats both if allowed; within `38..=41` (`NHVA`), Val40 wins.
    let best_in_nhva = (38u16..=41)
        .min_by_key(|&c| (score_nterm_cut_candidate(&kinb2_prefix, c, 39), c))
        .expect("best cut");
    assert_eq!(
        best_in_nhva, 40,
        "Micro-snapper must choose Val40 over His39 in NHVA window"
    );
}

fn make_idr_test_chain(
    seq_len: usize,
    idr_span: (u16, u16),
    crop_applied: bool,
    rec_span: (u16, u16),
    sp_pos: Option<u16>,
) -> ChainViabilityDto {
    use pvault_core::biophysics::{
        CleavageMatureProfileDto, IsoelectricBufferAuditDto, SolubleCoreCropDto,
        TerminalBoundaryCapAuditDto, TopologySpanDto, TopologySpanKind,
    };

    let len_u16 = idr_span.1 - idr_span.0 + 1;
    ChainViabilityDto {
        chain_id: 1,
        identical_to_chain_id: None,
        header: "test_idr".to_owned(),
        seq_len,
        matched_accession: None,
        matched_seq_id: None,
        cluster_id: None,
        family_name: None,
        primary_template: None,
        neff: Some(0.0),
        homolog_count: 0,
        has_signal_peptide: sp_pos.is_some(),
        signal_peptide_provenance: Some(
            pvault_core::biophysics::SignalPeptideProvenance::Predicted,
        ),
        signal_peptide_cleavage_pos: sp_pos.map(cpos),
        tm_helices: 0,
        coiled_coils: 0,
        longest_idr: len_u16,
        max_hydro_19: Some(0.1),
        gravy: Some(-0.4),
        cys_count: 0,
        aliphatic_index: Some(70.0),
        net_charge_ph74: Some(-3.0),
        protein_sol_score: None,
        status: ConstructPreFlightStatus::Pass,
        liability_motifs: Vec::new(),
        compartment_hints: Vec::new(),
        cofactors: Vec::new(),
        backup_orthologs: Vec::new(),
        cleavage_profile: Some(CleavageMatureProfileDto::default()),
        buffer_audit: Some(IsoelectricBufferAuditDto::default()),
        cropped_buffer_audit: None,
        boundary_cap_audit: Some(TerminalBoundaryCapAuditDto::default()),
        soluble_core_crop: Some(SolubleCoreCropDto {
            recommended_span: Some(cspan(rec_span.0, rec_span.1)),
            crop_applied,
            trimmed_n_term_residues: rec_span.0.saturating_sub(1),
            trimmed_c_term_residues: u16::try_from(seq_len)
                .unwrap_or(u16::MAX)
                .saturating_sub(rec_span.1),
            signal_peptide_cleavage_pos: sp_pos.map(cpos),
            topology_spans: vec![TopologySpanDto {
                kind: TopologySpanKind::LowComplexityIdr,
                span: cspan(idr_span.0, idr_span.1),
                peak_score: 0.9,
                heptad_stutters: None,
                oligomer_state: None,
                provenance: Some(pvault_core::biophysics::DisorderSpanProvenance::Confirmed3d),
            }],
            rationale: Vec::new(),
            removed_functional_motifs: Vec::new(),
        }),
        domains: Vec::new(),
        template_mutations: Vec::new(),
        putative_nglyc_positions: Vec::new(),
        inter_domain_linkers: Vec::new(),
        recommended_variants: Vec::new(),
        violations: Vec::new(),
        construct_fitness: None,
        surface_audit: None,
        construct_rescue: None,
        epistasis_gating_mode: None,
        epistasis: None,
    }
}

fn run_idr_diags(
    ch: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    abstention: Option<&str>,
    is_cropped: bool,
) -> Vec<ConstructDiagnosticItemDto> {
    use super::super::diagnostics::{AuditedSlice, emit_slice_diagnostics};
    let clade_outcome = crate::chain_eval::CladeEvalOutcome::NoCluster;
    let pross_off = crate::chain_eval::RescueTrackOutcome::NotRequested;
    let serp_off = crate::chain_eval::RescueTrackOutcome::NotRequested;
    let surface_cys_eval = crate::chain_eval::SurfaceCysEval::from_surface_audit(
        ch.surface_audit.as_ref(),
        intent,
        &ch.cofactors,
    );
    let linker_eval = crate::chain_eval::LinkerEvalOutcome::from_domains_and_linkers(
        &ch.domains,
        ch.inter_domain_linkers.clone(),
    );
    let crop_decision = abstention.map_or_else(
        || crate::crop_3d::resolve_intent_crop_decision(ch.crop(), intent, None, None),
        |reason| crate::CropDecision::Abstained {
            reason: reason.to_owned(),
            span: ch.crop().recommended_span,
        },
    );
    emit_slice_diagnostics(&AuditedSlice {
        chain: ch,
        vault_name: None,
        execution_mode: crate::chain_eval::ChainAuditExecutionMode::FullProtein,
        policy: crate::AuditPolicyContext::new(
            intent,
            pvault_core::biophysics::ExpressionHost::Auto,
            false,
            false,
        ),
        stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
        ortholog_ctx: crate::diagnostics::OrthologComplexContext::MonomerOrHomomer,
        biology: super::fixtures::derive_test_biology_class(ch),
        liability_motifs: &[],
        nglyc_sites: &[],
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        post_sp_cys_count: 0,
        clade_outcome: &clade_outcome,
        fitness_outcome: &crate::chain_eval::FitnessEvalOutcome::NotApplicable,
        pross_outcome: &pross_off,
        serp_outcome: &serp_off,
        surface_cys_eval: &surface_cys_eval,
        domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
        linker_eval: &linker_eval,
        crop_decision: &crop_decision,
        suite_flags: crate::diagnostics::AuditSuiteRequestFlags::default(),
        slice_kind: if is_cropped {
            crate::diagnostics::SliceKind::CroppedCore {
                crop_span: ch
                    .soluble_core_crop
                    .as_ref()
                    .and_then(|c| c.recommended_span)
                    .unwrap_or_else(|| {
                        let end = u16::try_from(ch.seq_len.max(1)).expect("u16");
                        pvault_core::types::ConstructSpan1::from_raw_1based(1, end).expect("span")
                    }),
                raw_has_native_leading_sp: false,
            }
        } else {
            crate::diagnostics::SliceKind::FullConstruct
        },
        pyrrolysine_positions: &[],
        bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
        organelle_outcome: crate::chain_eval::OrganelleTargetingOutcome::NotApplicable,
        raw_membrane_n_term_topology:
            pvault_core::biophysics::MembraneNTermTopology::CytosolicInside,
        selenocysteine_positions: &[],
        one_d_ctx: crate::diagnostics::OneDDiagnosticsContext::default(),
    })
}

#[test]
fn edge_case_2a_terminal_idr_prose_guard_uncropped_post_sp_and_membrane() {
    let flz1_ch = make_idr_test_chain(177, (4, 67), false, (1, 177), None);
    let flz1_rem = run_idr_diags(
        &flz1_ch,
        ConstructCompartmentIntent::Cytosolic,
        Some("MSA anchor aa 6..=10"),
        false,
    )
    .into_iter()
    .find(|d| d.code.as_str() == "LONG_DISORDERED_SEGMENT")
    .and_then(|d| d.remediation)
    .unwrap_or_default();
    assert!(flz1_rem.contains("Terminal low-complexity/disordered tail"));
    assert!(flz1_rem.contains("SOLUBLE_CORE_CROP_SKIPPED"));
    assert!(!flz1_rem.contains("Internal"));
    assert!(!flz1_rem.contains("Δloop -> GGS"));

    let int_ch = make_idr_test_chain(177, (60, 120), false, (1, 177), None);
    let int_rem = run_idr_diags(&int_ch, ConstructCompartmentIntent::Cytosolic, None, false)
        .into_iter()
        .find(|d| d.code.as_str() == "LONG_DISORDERED_SEGMENT")
        .and_then(|d| d.remediation)
        .unwrap_or_default();
    assert!(int_rem.contains("Internal") && int_rem.contains("Δloop -> GGS"));

    let post_sp_ch = make_idr_test_chain(200, (26, 85), false, (1, 200), Some(22));
    let post_sp_rem = run_idr_diags(
        &post_sp_ch,
        ConstructCompartmentIntent::Secreted,
        None,
        false,
    )
    .into_iter()
    .find(|d| d.code.as_str() == "LONG_DISORDERED_SEGMENT")
    .and_then(|d| d.remediation)
    .unwrap_or_default();
    assert!(post_sp_rem.contains("Terminal low-complexity/disordered tail"));
    assert!(!post_sp_rem.contains("SOLUBLE_CORE_CROP_SKIPPED"));

    let mem_ch = make_idr_test_chain(177, (4, 67), false, (1, 177), None);
    let mem_rem = run_idr_diags(&mem_ch, ConstructCompartmentIntent::Membrane, None, false)
        .into_iter()
        .find(|d| d.code.as_str() == "LONG_DISORDERED_SEGMENT")
        .and_then(|d| d.remediation)
        .unwrap_or_default();
    assert!(mem_rem.contains("Terminal low-complexity/disordered tail"));
    assert!(!mem_rem.contains("SOLUBLE_CORE_CROP_SKIPPED"));
}

#[test]
fn edge_case_2a_terminal_idr_prose_guard_cropped_one_sided_and_partially_trimmed() {
    use super::super::diagnostics::dedup_post_crop_against_raw;

    let zero_trims = |ch: &mut ChainViabilityDto| {
        let crop = ch.soluble_core_crop.as_mut().expect("crop");
        crop.trimmed_n_term_residues = 0;
        crop.trimmed_c_term_residues = 0;
    };

    // 1. Cropped chain with cs > 1 (61..=260 on 300 aa) carrying interior IDR (140..=195)
    let raw_cropped_int = make_idr_test_chain(300, (140, 195), true, (61, 260), None);
    let mut slice_cropped_int = make_idr_test_chain(200, (140, 195), false, (61, 260), None);
    zero_trims(&mut slice_cropped_int);
    let raw_int = run_idr_diags(
        &raw_cropped_int,
        ConstructCompartmentIntent::Cytosolic,
        None,
        false,
    );
    let slice_int = run_idr_diags(
        &slice_cropped_int,
        ConstructCompartmentIntent::Cytosolic,
        None,
        true,
    );
    assert!(
        slice_int
            .iter()
            .any(|d| d.code.as_str() == "LONG_DISORDERED_SEGMENT"),
        "Pre-dedup cropped interior IDR must remain present on cropped slice"
    );
    let post_int = dedup_post_crop_against_raw(&raw_int, slice_int);
    let int_crop_diag = raw_int
        .iter()
        .find(|d| d.code.as_str() == "LONG_DISORDERED_SEGMENT")
        .expect("cropped interior IDR");
    // RW-19: unchanged interior IDR Warning/Info row is deduplicated from delta-only post_crop
    // issues and omitted from resolved_codes (persists unchanged across crop).
    assert!(
        !post_int
            .diagnostics
            .iter()
            .any(|d| d.code.as_str() == "LONG_DISORDERED_SEGMENT")
            && !post_int
                .resolved_codes
                .contains(&crate::AuditDiagnosticCode::LongDisorderedSegment),
        "Unchanged post-crop interior IDR row must be deduplicated without marking resolved: {post_int:?}"
    );
    assert!(
        int_crop_diag
            .remediation
            .as_deref()
            .unwrap_or("")
            .contains("Internal low-complexity/disordered linker")
    );

    // 2. One-sided cropped chain (1..=239 on 300 aa) retaining opposite-terminus IDR (4..=67)
    let raw_one_sided = make_idr_test_chain(300, (4, 67), true, (1, 239), None);
    let mut slice_one_sided = make_idr_test_chain(239, (4, 67), false, (1, 239), None);
    zero_trims(&mut slice_one_sided);
    let raw_os = run_idr_diags(
        &raw_one_sided,
        ConstructCompartmentIntent::Cytosolic,
        None,
        false,
    );
    let slice_os = run_idr_diags(
        &slice_one_sided,
        ConstructCompartmentIntent::Cytosolic,
        None,
        true,
    );
    assert!(
        slice_os
            .iter()
            .any(|d| d.code.as_str() == "LONG_DISORDERED_SEGMENT"),
        "Pre-dedup one-sided surviving IDR must remain present on cropped slice"
    );
    let post_os = dedup_post_crop_against_raw(&raw_os, slice_os);
    let one_sided_diag = raw_os
        .iter()
        .find(|d| d.code.as_str() == "LONG_DISORDERED_SEGMENT")
        .expect("one-sided terminal IDR");
    assert!(
        !post_os
            .resolved_codes
            .contains(&crate::AuditDiagnosticCode::LongDisorderedSegment),
        "One-sided surviving IDR must never be marked resolved by crop: {post_os:?}"
    );
    let one_sided_rem = one_sided_diag.remediation.as_deref().unwrap_or("");
    assert!(one_sided_rem.contains("Terminal low-complexity/disordered tail"));
    assert!(!one_sided_rem.contains("Internal"));
    assert!(!one_sided_rem.contains("Δloop -> GGS"));
    assert!(!one_sided_rem.contains("SOLUBLE_CORE_CROP_SKIPPED"));
}

#[test]
fn edge_case_2a_terminal_idr_prose_guard_partially_trimmed() {
    // Partially-trimmed terminal IDR (1..=70 cropped to 16..=200 -> clamped 16..=70 on cropped slice)
    let mut slice_partial = make_idr_test_chain(185, (16, 70), false, (16, 200), None);
    let crop = slice_partial.soluble_core_crop.as_mut().expect("crop");
    crop.trimmed_n_term_residues = 0;
    crop.trimmed_c_term_residues = 0;
    let partial_rem = run_idr_diags(
        &slice_partial,
        ConstructCompartmentIntent::Cytosolic,
        None,
        true,
    )
    .into_iter()
    .find(|d| d.code.as_str() == "LONG_DISORDERED_SEGMENT")
    .and_then(|d| d.remediation)
    .unwrap_or_default();
    assert!(partial_rem.contains("Terminal low-complexity/disordered tail"));
    assert!(!partial_rem.contains("Internal"));
    assert!(!partial_rem.contains("Δloop -> GGS"));
}

fn build_synthetic_test_spine(
    full_seq: &[Residue],
    atoms0: Vec<pvault_3d::nerf::BackboneResidueAtoms>,
    quality_q: Vec<u8>,
) -> super::super::chain_eval::PrecomputedChainSpine {
    use super::super::chain_eval::PrecomputedChainSpine;
    use super::super::surface_and_rescue::PrecomputedChainSpineCore;
    let poly = pvault_core::types::PolypeptideSlice::full_length(full_seq);
    let mut p3d = build_synthetic_precomputed_3d(full_seq, atoms0, None);
    p3d.resolved_3d.ensemble.state0.quality_q = quality_q;
    let core = PrecomputedChainSpineCore::build(poly, Some(&p3d));
    PrecomputedChainSpine {
        matched_motifs: Vec::new(),
        pre_resolved_3d: Some(std::sync::Arc::new(p3d)),
        core,
        quaternary_interface_mask: pvault_core::types::FrameMask::falses(full_seq.len()),
        interchain_3d_mask: pvault_core::types::FrameMask::falses(full_seq.len()),
        interchain_disulfide_mask: pvault_core::types::FrameMask::falses(full_seq.len()),
        cofactor_pocket_mask: pvault_core::types::FrameMask::falses(full_seq.len()),
        vetted_cofactor_contacts:
            crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::empty(),
        vetted_primary_atom_contacts:
            crate::chain_eval::holo_propagate::VettedPrimaryAtomContactsBuf::empty(),
        direct_primary_verified_cofactors: Vec::new(),
        propagated_metal_cys_construct_indices: Vec::new(),
        verified_3d_cofactors: Vec::new(),
        verified_3d_cofactor_spans: Vec::new(),
        has_shared_3d_co_complex: false,
    }
}

#[test]
fn edge_case_2a_crop_abstention_reasons_msa_motif_moderate_plddt_and_min_trim() {
    use super::super::crop_3d::{FourLayerCropInput, resolve_4layer_3d_soluble_core_crop};
    use super::super::surface_and_rescue::build_single_sequence_clade_and_hoisted;
    use pvault_core::types::{CentroidCol0, PolypeptideSlice};

    // 120-aa construct: 40-aa N-terminal low-complexity tail + 80-aa folded core (41..=120)
    let tail40 = "GGGGSGGGGSGGGGSGGGGSGGGGSGGGGSGGGGSGGGGS";
    let core80 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQT";
    let full_seq: Vec<Residue> = format!("{tail40}{core80}")
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    assert_eq!(full_seq.len(), 120);
    let poly = PolypeptideSlice::full_length(&full_seq);
    let base_crop = compute_soluble_core_crop(poly);
    let atoms0 = synthesize_compact_core_with_extended_tails(&full_seq, 40, 120);
    let make_spine = |quality_q| build_synthetic_test_spine(&full_seq, atoms0.clone(), quality_q);

    // (a) MSA-conserved motif anchor at aa 6..=10 blocks N-terminal crop over mobile (pLDDT 32) tail
    let mut q_msa = vec![32u8; 120];
    q_msa[40..120].fill(88);
    let spine_msa = make_spine(q_msa);
    let (mut clade, _) = build_single_sequence_clade_and_hoisted(&full_seq);
    clade.neff = 50.0;
    for (i, col) in clade.columns.iter_mut().enumerate() {
        col.occupancy = if (5..10).contains(&i) { 0.85 } else { 0.05 };
        col.shannon_entropy_bits = if (5..10).contains(&i) { 0.80 } else { 4.20 };
    }
    let aligned: Vec<Option<CentroidCol0>> = (0..120)
        .map(|i| CentroidCol0::new(u16::try_from(i).expect("u16")))
        .collect();
    let cargo_cleavage = pvault_core::biophysics::evaluate_cleavage_and_mature_profile_with_options(
        poly,
        ConstructCompartmentIntent::Cytosolic,
        pvault_core::biophysics::CleavageEvalOptions::default(),
    );
    let run_crop = |crop_in, spine, clade_profile, aligned_query_cols| {
        resolve_4layer_3d_soluble_core_crop(&FourLayerCropInput {
            construct_slice: poly,
            intent: ConstructCompartmentIntent::Cytosolic,
            topology_class: crate::chain_eval::biology::ChainTopologyClass::Globular,
            raw_membrane_n_term_topology:
                pvault_core::biophysics::MembraneNTermTopology::Indeterminate,
            has_signal_peptide: false,
            base_crop: crop_in,
            pre_abstention_reason: None,
            spine,
            admitted_domains: &[],
            clade_profile,
            aligned_query_cols,
            cargo_cleavage_profile: &cargo_cleavage,
        })
    };
    let out_msa = run_crop(base_crop.clone(), &spine_msa, Some(&clade), Some(&aligned));
    assert!(!out_msa.crop.crop_applied);
    let msa_msg = out_msa.abstention_reason.expect("MSA abstention reason");
    assert!(
        msa_msg.contains("aa 6..=10") && msa_msg.contains("conserved MSA anchor"),
        "{msa_msg}"
    );

    // (b) Single-tailed chain: N-term has moderate pLDDT 58 (fails <50 mobility gate) while folded C-term
    //     extends to aa 120 (CoreAnchorWithinMinTrim). Must report moderate 3D confidence overhang!
    let mut q_mod = vec![58u8; 120];
    q_mod[40..120].fill(88);
    let spine_mod = make_spine(q_mod);
    let out_mod = run_crop(base_crop.clone(), &spine_mod, None, None);
    assert!(!out_mod.crop.crop_applied);
    let mod_msg = out_mod
        .abstention_reason
        .expect("moderate confidence abstention reason");
    assert!(
        mod_msg.contains("moderate 3D structural confidence") && !mod_msg.contains("< 15 aa"),
        "Single-tailed moderate-pLDDT overhang must not be masked by folded C-term: {mod_msg}"
    );

    // (c) Quaternary-interface / 3D core anchor at aa 11 leaves < 15 aa net trim after 4-aa
    //     loop cushion while the 40-aa 1D terminal IDR remains intact -> CoreAnchorWithinMinTrim.
    let mut q_short = vec![32u8; 120];
    q_short[40..120].fill(88);
    let mut spine_short = make_spine(q_short);
    spine_short.quaternary_interface_mask.as_bool_mut_slice()[10] = true;
    let out_short = run_crop(base_crop, &spine_short, None, None);
    assert!(!out_short.crop.crop_applied);
    let short_msg = out_short
        .abstention_reason
        .expect("min trim abstention reason");
    assert!(
        short_msg.contains("< 15 aa"),
        "Expected < 15 aa core anchor abstention reason, got: {short_msg}"
    );
}

#[test]
fn edge_case_1b_1c_surface_audit_raw_cys_alignment_and_cropped_complex_ph_sweep() {
    use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader, StructureVaultWriter};

    // Chain 1: acidic folded core (pI ~ 5.1, 1 exposed core Cys at pos 30) + basic C-terminal
    // disordered tail (aa 81..=120, containing 1 exposed tail Cys at pos 100 and excess K/R so
    // raw pI falls inside the pH 7.40 precipitation crash zone while cropped core pI is safe ~5.1).
    let core80 = "MKTAYIAEQRQISFVESHFSRELEERLGLCEVQAPILSRVGDGTQDNLSGAEKAVQVEVKALPDAQFEVVESLAEWERQT";
    let tail40 = "GGGSKKGSKKGGSGGGSGGCSKGGGSKGGSKGGGSKGGGS";
    let chain1_seq = format!("{core80}{tail40}");
    assert_eq!(chain1_seq.len(), 120);
    // Chain 2: uncropped acidic partner (always safe at pH 7.40)
    let chain2_seq =
        "MEEEDDDAAEAAEAAEAAEAAEEEDDDAAEAAEAAEAAEAAEEEDDDAAEAAEAAEAAEAAEEEDDDAAEAAEAAEAAEA";

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID TailCys_Fam\nCH1_TPL {chain1_seq}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID Acidic_Partner\nCH2_TPL {chain2_seq}\n//\n"
    );
    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_path = tmp.path().join("edge_1b_1c.pvault");
    let p3d_path = tmp.path().join("structures.p3d");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).expect("sto");
    writer.finish(&vault_path).expect("finish vault");

    let mut p3d_writer = StructureVaultWriter::new();
    p3d_writer
        .add_chain(build_wave6_p3d_vault_chain("CH1_TPL", &chain1_seq, 1..=76, (0, 120)).1)
        .expect("add ch1");
    p3d_writer
        .add_chain(build_wave6_p3d_vault_chain("CH2_TPL", chain2_seq, 1..=80, (0, 80)).1)
        .expect("add ch2");
    p3d_writer.finish(&p3d_path).expect("finish p3d");

    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    );
    let p3d_reader = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("p3d reader"),
    );
    let svc = VaultService::new(reader).with_structure_vault(p3d_reader);

    let fasta = format!(">CH1_TPL\n{chain1_seq}\n>CH2_TPL\n{chain2_seq}\n");
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta))
        .expect("2-chain edge 1b/1c audit");
    assert_eq!(rep.chains.len(), 2);
    let ch1 = &rep.chains[0];
    assert!(
        ch1.crop().crop_applied,
        "Chain 1 basic disordered tail must crop"
    );
    assert!(ch1.buf().in_precipitation_zone);
    assert!(
        !ch1.cropped_buffer_audit
            .expect("cropped buf")
            .in_precipitation_zone
    );

    // #1B: Chain 1 surface_audit carries MatureRaw cysteines (2 exposed: core + tail), matching
    // raw EXPOSED_FREE_CYSTEINE_3D ("2 "), while post_crop_diagnostics reports cropped core count ("1 ").
    let surf1 = ch1.surface_audit.as_ref().expect("ch1 surface_audit");
    assert_eq!(surf1.exposed_free_cysteines_total_count, 2);
    assert_eq!(surf1.exposed_free_cysteines.len(), 2);
    assert_eq!(surf1.template_accession.as_deref(), Some("CH1_TPL"));
    assert_eq!(
        surf1.template_source,
        Some(pvault_core::types::StructureSource::AfdbSwissProt)
    );
    let raw_cys_diag = rep
        .all_diagnostics()
        .into_iter()
        .find(|d| d.chain_id == Some(1) && d.code == AuditDiagnosticCode::ExposedFreeCysteine3d)
        .expect("Raw EXPOSED_FREE_CYSTEINE_3D");
    assert!(
        raw_cys_diag.message.starts_with("2 "),
        "{}",
        raw_cys_diag.message
    );
    let crop_cys_diag = rep
        .all_post_crop_diagnostics()
        .into_iter()
        .find(|d| d.chain_id == Some(1) && d.code == AuditDiagnosticCode::ExposedFreeCysteine3d)
        .expect("Post-crop EXPOSED_FREE_CYSTEINE_3D");
    assert!(
        crop_cys_diag.message.starts_with("1 "),
        "{}",
        crop_cys_diag.message
    );

    // #1C: Complex co-lysis pH emits COMPLEX_BUFFER_PH_CONFLICT in diagnostics and COMPLEX_BUFFER_PH_PASS in post_crop_diagnostics
    assert!(rep.all_diagnostics().iter().any(|d| d.chain_id.is_none() && d.code == AuditDiagnosticCode::ComplexBufferPhConflict));
    assert!(
        !rep.all_diagnostics()
            .iter()
            .any(|d| d.chain_id.is_none() && d.code == AuditDiagnosticCode::ComplexBufferPhPass)
    );
    assert!(
        rep.all_post_crop_diagnostics()
            .iter()
            .any(|d| d.chain_id.is_none() && d.code == AuditDiagnosticCode::ComplexBufferPhPass)
    );
    let expected_raw_warnings = rep
        .all_diagnostics()
        .into_iter()
        .filter(|d| d.severity == ConstructDiagnosticSeverity::Warning)
        .count();
    assert_eq!(rep.warning_count, expected_raw_warnings);
    assert_eq!(
        rep.error_count + rep.warning_count + rep.info_count + rep.pass_count + rep.skipped_count,
        rep.all_diagnostics().len()
    );
}

#[test]
fn wave1c_dedup_post_crop_anchor_and_presence_only_pass_exemption() {
    use super::super::diagnostics::dedup_post_crop_against_raw;

    let ch = make_idr_test_chain(150, (1, 30), true, (31, 150), None);
    // Case 1: Counterpart-less raw warning resolved on crop while all surviving cropped rows are
    // identical Pass/Skipped -> Non-Empty Resolution Anchor retains one canonical Pass row.
    let raw_warn = vec![
        ConstructDiagnosticItemDto::for_chain(
            &ch,
            ConstructDiagnosticSeverity::Warning,
            ConstructDiagnosticCategory::CleavageAndTermini,
            Some(cspan(5, 10)),
            crate::AuditDiagnosticCode::EndogenousProteaseCleavageSite,
            "Tail Furin site".to_owned(),
        ),
        ConstructDiagnosticItemDto::for_chain(
            &ch,
            ConstructDiagnosticSeverity::Skipped,
            ConstructDiagnosticCategory::CleavageAndTermini,
            None,
            crate::AuditDiagnosticCode::InterDomainLinkerSkipped,
            "Single-domain architecture [1..=150]".to_owned(),
        ),
        ConstructDiagnosticItemDto::for_chain(
            &ch,
            ConstructDiagnosticSeverity::Pass,
            ConstructDiagnosticCategory::BufferAndIsoelectric,
            Some(cspan(1, 150)),
            crate::AuditDiagnosticCode::BufferSolubilityPh74Pass,
            "Safe at pH 7.40".to_owned(),
        ),
    ];
    let full_post_all_matching = vec![
        ConstructDiagnosticItemDto::for_chain(
            &ch,
            ConstructDiagnosticSeverity::Skipped,
            ConstructDiagnosticCategory::CleavageAndTermini,
            None,
            crate::AuditDiagnosticCode::InterDomainLinkerSkipped,
            "Single-domain architecture [31..=150]".to_owned(),
        ),
        ConstructDiagnosticItemDto::for_chain(
            &ch,
            ConstructDiagnosticSeverity::Pass,
            ConstructDiagnosticCategory::BufferAndIsoelectric,
            Some(cspan(31, 150)),
            crate::AuditDiagnosticCode::BufferSolubilityPh74Pass,
            "Safe at pH 7.40".to_owned(),
        ),
    ];
    let anchored = dedup_post_crop_against_raw(&raw_warn, full_post_all_matching);
    assert_eq!(anchored.diagnostics.len(), 1);
    assert_eq!(
        anchored.diagnostics[0].code.as_str(),
        "BUFFER_SOLUBILITY_PH74_PASS"
    );
    assert_eq!(
        anchored.diagnostics[0].severity,
        ConstructDiagnosticSeverity::Pass
    );
    assert_eq!(
        anchored.resolved_codes,
        vec![crate::AuditDiagnosticCode::EndogenousProteaseCleavageSite]
    );
}

#[test]
fn wave1c_dedup_post_crop_presence_only_pass_exemption() {
    use super::super::diagnostics::dedup_post_crop_against_raw;

    let ch = make_idr_test_chain(150, (1, 30), true, (31, 150), None);
    // Presence-only Pass codes (`CLEAVABLE_TAG_DETECTED`, `SIGNAL_PEPTIDE_DETECTED`)
    // are exempted from dedup so they appear in post_crop_diagnostics iff retained on cropped core,
    // while `INTER_DOMAIN_LINKER_SKIPPED` IS deduplicated even with clamped domain spans.
    let raw_with_sp = vec![
        ConstructDiagnosticItemDto::for_chain(
            &ch,
            ConstructDiagnosticSeverity::Pass,
            ConstructDiagnosticCategory::TopologyAndIntent,
            Some(cspan(1, 20)),
            crate::AuditDiagnosticCode::SignalPeptideDetected,
            "Signal peptide aa 1..=20".to_owned(),
        ),
        ConstructDiagnosticItemDto::for_chain(
            &ch,
            ConstructDiagnosticSeverity::Skipped,
            ConstructDiagnosticCategory::CleavageAndTermini,
            None,
            crate::AuditDiagnosticCode::InterDomainLinkerSkipped,
            "Single-domain architecture [1..=150]".to_owned(),
        ),
    ];
    let post_with_sp = vec![
        ConstructDiagnosticItemDto::for_chain(
            &ch,
            ConstructDiagnosticSeverity::Pass,
            ConstructDiagnosticCategory::TopologyAndIntent,
            Some(cspan(1, 20)),
            crate::AuditDiagnosticCode::SignalPeptideDetected,
            "Signal peptide aa 1..=20".to_owned(),
        ),
        ConstructDiagnosticItemDto::for_chain(
            &ch,
            ConstructDiagnosticSeverity::Skipped,
            ConstructDiagnosticCategory::CleavageAndTermini,
            None,
            crate::AuditDiagnosticCode::InterDomainLinkerSkipped,
            "Single-domain architecture [1..=120]".to_owned(),
        ),
    ];
    let deduped = dedup_post_crop_against_raw(&raw_with_sp, post_with_sp);
    assert_eq!(deduped.diagnostics.len(), 1);
    assert_eq!(
        deduped.diagnostics[0].code.as_str(),
        "SIGNAL_PEPTIDE_DETECTED"
    );
    assert!(deduped.resolved_codes.is_empty());
}
