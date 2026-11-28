//! Permanent Real-World Wet-Lab Construct Workflow Canary Suite (`INV-SEAM-COHERENCE-HOOK-1`).
//!
//! Fast, deterministic, 100% self-contained fixture-backed integration tests exercising
//! representative wet-lab construct audit workflows end-to-end through `VaultAuditExt`:
//! 1. Monomer WT/mutant, DMS window, cold batch leaderboard, `parent` + DMS, and explicit
//!    `--cluster-id` (`ClusterPin` / `COH-SOLVED-PDB-DRIFT-1`).
//! 2. Homodimer (`A2`, zero `DUPLICATE_CHAIN_SEQUENCE`) & heterodimer `NovelComplex`
//!    per-chain solved PDB promotion.
//! 3. Cleavable N-terminal tags (`His6-TEV`, `His6-DDDDK`, `His6-IEGR`, `His6-SUMO`) and
//!    multi-domain tagged constructs verifying scar-free `TargetCoreView` clade `violations[]`
//!    (`ViolationOutsideTargetCore`).
//! 4. Secreted vs. cytosolic signal-peptide intent workflows.
//! 5. Stage 1c `SeqHash64` + `.p3djoin` exact-member bridge + Fragment-Centroid Guard on a
//!    fragment-centroid cluster vs. intact homolog cluster.

#![allow(
    clippy::allow_attributes,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "Integration test assertions"
)]

use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_audit::{
    AuditDiagnosticCode, ClusterPin, ConstructAuditQuery, ConstructNoveltyStatus, VaultAuditExt,
    check_report_coherence, check_report_coherence_for_pin,
};
use pvault_core::biophysics::ConstructCompartmentIntent;
use pvault_core::types::{
    CanonicalSpan0, ClusterId, ConstructSpan1, ExperimentalResolution, Residue, StructureSource,
    TaxId, TopologyMode,
};
use pvault_query::reader::{ClusterSelector, VaultReader};
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::fmt::Write as _;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

/// 259-aa human carbonic anhydrase II (`P00918` / CAH2) core sequence.
const CAH2_WT_259: &str = concat!(
    "SHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDDSQDKAVLK",
    "GGPLDGTYRLIQFHFHWGSLDGQGSEHTVDKKKYAAELHLVHWNTKYGDFGKAVQQPDGLAVLGIFLKVGSAKPGLQKV",
    "VDVLDSIKTKGKSADFTNFDPRGLLPESLDYWTYPGSLTTPPLLECVTWIVLKEPISVSSEQVLKFRKLNFNGEGEPEE",
    "LMVDNWRPAQPLKNRQIKASFK"
);

/// Independent 140-aa globular alpha/beta protein (unrelated to CAH2) for heterodimer & multi-domain fixtures.
const PARTNER_GLOB_140: &str = concat!(
    "MVSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHMK",
    "QHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGH"
);

/// Clean 20-aa eukaryotic signal peptide (`Ala-X-Ala` cleavage after pos 20).
const SIGNAL_PEPTIDE_20: &str = "MKWVTFISLLFLFSSAYSAQ";

/// Cleavable N-terminal tag cassettes (`His6-TEV`, `His6-DDDDK`, `His6-IEGR`, `His6-SUMO`).
const HIS6_TEV_PREFIX: &str = "MGSSHHHHHHSSGENLYFQG";
const HIS6_DDDDK_PREFIX: &str = "MGSSHHHHHHSSGDDDDK";
const HIS6_IEGR_PREFIX: &str = "MGSSHHHHHHSSGIEGR";
const HIS6_SUMO_PREFIX: &str = concat!(
    "MGSSHHHHHHSSG",
    "MSDSEVNQEAKPEVKPEVKPETHINLKVSDGSSEIFFKIKKTTPLRRLMEAFAKRQGKEMDSLRFLYDGIRIQADQTPEDLDMEDNDIIEAHREQIGG"
);

fn parse_res(seq: &str) -> Vec<Residue> {
    seq.bytes().filter_map(Residue::from_ascii).collect()
}

fn mutate_ascii(base: &str, subs: &[(usize, u8)]) -> String {
    let mut bytes = base.as_bytes().to_vec();
    for &(idx0, aa) in subs {
        bytes[idx0] = aa;
    }
    String::from_utf8(bytes).expect("ascii")
}

fn synthesize_compact_globular_backbone(residues: &[Residue]) -> Vec<BackboneResidueAtoms> {
    let pi = std::f32::consts::PI;
    let angles = vec![(-58.0_f32.to_radians(), -47.0_f32.to_radians(), pi); residues.len()];
    let mut atoms = synthesize_ideal_backbone(residues, &angles);
    for (idx, a) in atoms.iter_mut().enumerate() {
        let t = idx as f32;
        let radius = 10.5 + 3.0 * (t * 0.17).sin();
        let angle = t * 0.41;
        let z = (t * 0.27).cos() * 8.5;
        let ca = [radius * angle.cos(), radius * angle.sin(), z];
        let delta = [ca[0] - a.ca[0], ca[1] - a.ca[1], ca[2] - a.ca[2]];
        for p in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
            p[0] += delta[0];
            p[1] += delta[1];
            p[2] += delta[2];
        }
    }
    atoms
}

fn make_experimental_p3d_chain(
    accession: &str,
    secondary_accession: Option<&str>,
    seq: &str,
    resolution_a: f32,
) -> P3dChainInput {
    let residues = parse_res(seq);
    let atoms = synthesize_compact_globular_backbone(&residues);
    let mut frame = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("frame");
    frame.quality_q = vec![20u8; residues.len()];
    let len_u16 = u16::try_from(residues.len()).expect("len u16");
    P3dChainInput {
        accession: accession.to_owned(),
        secondary_accession: secondary_accession.map(str::to_owned),
        description: format!("Experimental {accession}"),
        tax_id: TaxId::new(9606),
        residues,
        span: CanonicalSpan0::from_raw(0, len_u16).expect("span"),
        resolution: ExperimentalResolution::from_angstroms(resolution_a),
        source: StructureSource::WwPdb,
        col0_quality_q: 20,
        col1_worst_quality_q: 20,
        states_3di: extract_3di_sequence(&atoms),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    }
}

fn build_deep_stockholm_cluster(
    fam_id: &str,
    centroid_acc: &str,
    centroid_seq: &str,
    protected_cols0: &[usize],
) -> String {
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID {fam_id}\n");
    let _ = writeln!(sto, "{centroid_acc} {centroid_seq}");
    let alts = b"DEKRNQSTAVIL";
    let base = centroid_seq.as_bytes();
    for row in 1..=18usize {
        let mut s = base.to_vec();
        for (col, slot) in s.iter_mut().enumerate() {
            if *slot == b'C' || protected_cols0.contains(&col) {
                continue;
            }
            if (col + row * 7) % 21 == 0 {
                let cand = alts[(col + row) % alts.len()];
                if cand != *slot {
                    *slot = cand;
                }
            }
        }
        let s_str = String::from_utf8(s).expect("ascii");
        let _ = writeln!(sto, "{fam_id}_HOM_{row:02} {s_str}");
    }
    sto.push_str("//\n");
    sto
}

fn build_service(
    dir: &Path,
    sto: &str,
    p3d_chains: Vec<P3dChainInput>,
) -> VaultService<LocalMmapStorage> {
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse stockholm");
    let vault_path = dir.join("canary.pvault");
    writer.finish(&vault_path).expect("finish pv");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
            .expect("open reader"),
    );
    if p3d_chains.is_empty() {
        return VaultService::new(reader);
    }
    let p3d_path = dir.join("canary.p3d");
    let mut p3d_writer = StructureVaultWriter::new();
    for ch in p3d_chains {
        p3d_writer.add_chain(ch).expect("add p3d chain");
    }
    p3d_writer.finish(&p3d_path).expect("finish p3d");
    let p3d = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("open p3d mmap"))
            .expect("open p3d"),
    );
    let svc = VaultService::new(reader).with_structure_vault(p3d);
    svc.prewarm_p3d_join_index();
    svc
}

fn assert_promoted_clean_template(
    rep: &pvault_audit::ConstructAuditReportDto,
    expected_acc: &str,
    label: &str,
) {
    assert_eq!(
        rep.chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref()),
        Some(expected_acc),
        "{label}: must promote exact solved {expected_acc} (COH-SOLVED-PDB-DRIFT-1)"
    );
    assert!(
        rep.chains[0].template_mutations.is_empty(),
        "{label}: must have 0 bogus template_mutations against {expected_acc}"
    );
    assert!(
        check_report_coherence(rep).is_empty(),
        "{label}: coherence violations: {:?}",
        check_report_coherence(rep)
    );
}

#[test]
fn canary_monomer_dms_batch_parent_and_explicit_pin_no_solved_pdb_drift() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = build_deep_stockholm_cluster("CAH2_FAM", "P00918", CAH2_WT_259, &[89, 90, 91, 93]);
    let cah2_7mut = mutate_ascii(
        CAH2_WT_259,
        &[
            (10, b'A'),
            (30, b'E'),
            (55, b'K'),
            (80, b'Q'),
            (120, b'R'),
            (165, b'D'),
            (210, b'T'),
        ],
    );
    let svc = build_service(
        tmp.path(),
        &sto,
        vec![
            make_experimental_p3d_chain("4YWP_A", Some("P00918"), &cah2_7mut, 1.1),
            make_experimental_p3d_chain("2FOU_A", Some("P00918"), CAH2_WT_259, 1.8),
        ],
    );
    let wt_fasta = format!(">CAH2_WT\n{CAH2_WT_259}\n");

    // 1. Bare WT monomer
    let rep_wt = svc
        .audit_construct(&ConstructAuditQuery::new(&wt_fasta))
        .expect("wt monomer");
    assert_eq!(rep_wt.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    assert_promoted_clean_template(&rep_wt, "2FOU_A", "WT monomer");
    let cid = ClusterId::new(rep_wt.chains[0].cluster_id.expect("cluster_id")).expect("cid");

    // 2. Single-point mutant monomer (I91R)
    let mut_i91r = mutate_ascii(CAH2_WT_259, &[(90, b'R')]);
    let rep_mut = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">CAH2_I91R\n{mut_i91r}\n"
        )))
        .expect("mutant monomer");
    assert!(check_report_coherence(&rep_mut).is_empty());

    // 3. DMS window with AutoSeededForSuite pin
    let mut dms_q = ConstructAuditQuery::new(&wt_fasta);
    dms_q.dms_span = ConstructSpan1::from_raw_1based(85, 95);
    let rep_dms_suite = svc
        .audit_construct_with_cluster_pin(&dms_q, ClusterPin::AutoSeededForSuite(cid))
        .expect("dms auto-seeded");
    assert!(rep_dms_suite.dms_window.is_some());
    assert_promoted_clean_template(&rep_dms_suite, "2FOU_A", "AutoSeededForSuite DMS");

    // 4. Cold batch leaderboard
    let mut_v2 = mutate_ascii(CAH2_WT_259, &[(90, b'K')]);
    let batch_seqs = vec![
        format!(">WT\n{CAH2_WT_259}"),
        format!(">I91R\n{mut_i91r}"),
        format!(">I91K\n{mut_v2}"),
    ];
    let mut batch_q = ConstructAuditQuery::new("");
    batch_q.batch_construct_seqs = Some(&batch_seqs);
    let rep_batch = svc.audit_construct(&batch_q).expect("cold batch");
    assert!(rep_batch.batch_leaderboard.is_some());
    assert_promoted_clean_template(&rep_batch, "2FOU_A", "cold batch");

    // 5. Parent + DMS
    let mut parent_dms_q = ConstructAuditQuery::new("");
    parent_dms_q.parent = Some("P00918");
    parent_dms_q.dms_span = ConstructSpan1::from_raw_1based(85, 95);
    let rep_parent_dms = svc.audit_construct(&parent_dms_q).expect("parent + dms");
    assert!(rep_parent_dms.dms_window.is_some());
    assert_promoted_clean_template(&rep_parent_dms, "2FOU_A", "parent + DMS");

    // 6. Explicit user `--cluster-id` pin remains valid under `check_report_coherence_for_pin`
    //    and matches direct `ClusterPin::UserExplicit(cid)` invocation with `cluster_selector: None`.
    let mut explicit_q = ConstructAuditQuery::new(&wt_fasta);
    explicit_q.cluster_selector = Some(ClusterSelector::ById(cid));
    let rep_explicit = svc.audit_construct(&explicit_q).expect("explicit pin");
    assert!(
        check_report_coherence_for_pin(&rep_explicit, ClusterPin::UserExplicit(cid)).is_empty()
    );
    assert_user_explicit_pin_parity_and_bounds(&svc, &wt_fasta, cid, &rep_explicit);
}

fn assert_user_explicit_pin_parity_and_bounds(
    svc: &VaultService<LocalMmapStorage>,
    wt_fasta: &str,
    cid: ClusterId,
    rep_explicit: &pvault_audit::ConstructAuditReportDto,
) {
    let rep_explicit_via_pin = svc
        .audit_construct_with_cluster_pin(
            &ConstructAuditQuery::new(wt_fasta),
            ClusterPin::UserExplicit(cid),
        )
        .expect("explicit pin via trait param");
    assert_eq!(
        rep_explicit_via_pin.chains[0].surface_audit, rep_explicit.chains[0].surface_audit,
        "UserExplicit pin via audit_construct_with_cluster_pin must match query.cluster_selector"
    );
    assert_eq!(
        rep_explicit_via_pin.chains[0].construct_fitness, rep_explicit.chains[0].construct_fitness,
        "UserExplicit pin must synchronize downstream explicit_cluster_selector gates"
    );
    let oob_cid = ClusterId::new(999_999).expect("oob cid");
    assert!(
        svc.audit_construct_with_cluster_pin(
            &ConstructAuditQuery::new(wt_fasta),
            ClusterPin::UserExplicit(oob_cid),
        )
        .is_err(),
        "Out-of-bounds UserExplicit ClusterPin must fail closed with Err"
    );
    assert!(
        svc.audit_construct_with_cluster_pin(
            &ConstructAuditQuery::new(wt_fasta),
            ClusterPin::AutoSeededForSuite(oob_cid),
        )
        .is_err(),
        "Out-of-bounds AutoSeededForSuite ClusterPin must fail closed with Err"
    );
}

#[test]
fn canary_homodimer_and_novel_complex_heterodimer_per_chain_pdb_promotion() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = format!(
        "{}{}",
        build_deep_stockholm_cluster("CAH2_FAM", "P00918", CAH2_WT_259, &[89, 90]),
        build_deep_stockholm_cluster("PARTNER_FAM", "P42212", PARTNER_GLOB_140, &[40, 41]),
    );
    let cah2_7mut = mutate_ascii(
        CAH2_WT_259,
        &[
            (10, b'A'),
            (30, b'E'),
            (55, b'K'),
            (80, b'Q'),
            (120, b'R'),
            (165, b'D'),
            (210, b'T'),
        ],
    );
    let partner_6mut = mutate_ascii(
        PARTNER_GLOB_140,
        &[
            (12, b'A'),
            (28, b'K'),
            (54, b'E'),
            (78, b'R'),
            (102, b'D'),
            (125, b'T'),
        ],
    );
    // Distinct monomer PDB entries (no shared co-complex PDB ID) -> NovelComplex heterodimer.
    let svc = build_service(
        tmp.path(),
        &sto,
        vec![
            make_experimental_p3d_chain("4YWP_A", Some("P00918"), &cah2_7mut, 1.1),
            make_experimental_p3d_chain("2FOU_A", Some("P00918"), CAH2_WT_259, 1.8),
            make_experimental_p3d_chain("9MUT_A", Some("P42212"), &partner_6mut, 1.0),
            make_experimental_p3d_chain("8SMU_A", Some("P42212"), PARTNER_GLOB_140, 1.9),
        ],
    );

    // 1. Homodimer (alpha_2): zero DUPLICATE_CHAIN_SEQUENCE, intact identical_to_chain_id
    let homodimer_fasta = format!(">SUB_A\n{CAH2_WT_259}\n>SUB_B\n{CAH2_WT_259}\n");
    let rep_homo = svc
        .audit_construct(&ConstructAuditQuery::new(&homodimer_fasta))
        .expect("homodimer");
    assert_eq!(rep_homo.chains.len(), 2);
    assert_eq!(rep_homo.chains[0].identical_to_chain_id, None);
    assert_eq!(rep_homo.chains[1].identical_to_chain_id, Some(1));
    assert!(
        !rep_homo
            .issues
            .iter()
            .any(|i| i.code.as_str() == "DUPLICATE_CHAIN_SEQUENCE"),
        "DUPLICATE_CHAIN_SEQUENCE must be retired"
    );
    assert!(check_report_coherence(&rep_homo).is_empty());

    // 2. Heterodimer NovelComplex: each chain must promote its own exact solved WT PDB
    let hetero_fasta = format!(">CAH2\n{CAH2_WT_259}\n>PARTNER\n{PARTNER_GLOB_140}\n");
    let rep_hetero = svc
        .audit_construct(&ConstructAuditQuery::new(&hetero_fasta))
        .expect("heterodimer");
    assert_eq!(
        rep_hetero.novelty_status,
        ConstructNoveltyStatus::NovelComplex
    );
    assert_eq!(
        rep_hetero.chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref()),
        Some("2FOU_A"),
        "NovelComplex chain 1 must promote exact solved 2FOU_A over 7-mutant 4YWP_A"
    );
    assert_eq!(
        rep_hetero.chains[1]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref()),
        Some("8SMU_A"),
        "NovelComplex chain 2 must promote exact solved 8SMU_A over 6-mutant 9MUT_A"
    );
    assert!(rep_hetero.chains[0].template_mutations.is_empty());
    assert!(rep_hetero.chains[1].template_mutations.is_empty());
    assert!(check_report_coherence(&rep_hetero).is_empty());
}

#[test]
fn canary_cleavable_tags_and_multidomain_scar_free_clade_violations() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Protect first 10 residues & conserved internal positions so any pre-cleavage scar leak or
    // internal conserved mutation immediately shows up in `violations[]`.
    let cah2_protected: Vec<usize> = (0..10).chain([50, 51, 90, 91]).collect();
    let partner_protected: Vec<usize> = (0..10).chain([45, 46, 80, 81]).collect();
    let sto = format!(
        "{}{}",
        build_deep_stockholm_cluster("CAH2_FAM", "P00918", CAH2_WT_259, &cah2_protected),
        build_deep_stockholm_cluster(
            "PARTNER_FAM",
            "P42212",
            PARTNER_GLOB_140,
            &partner_protected
        ),
    );
    let svc = build_service(
        tmp.path(),
        &sto,
        vec![
            make_experimental_p3d_chain("2FOU_A", Some("P00918"), CAH2_WT_259, 1.8),
            make_experimental_p3d_chain("8SMU_A", Some("P42212"), PARTNER_GLOB_140, 1.9),
        ],
    );

    // Mutate conserved internal core position 90 (0-based) to guarantee violations[] is exercised.
    let cah2_mut_core = mutate_ascii(CAH2_WT_259, &[(90, b'W')]);
    for (tag_name, prefix) in [
        ("His6_TEV", HIS6_TEV_PREFIX),
        ("His6_DDDDK", HIS6_DDDDK_PREFIX),
        ("His6_IEGR", HIS6_IEGR_PREFIX),
        ("His6_SUMO", HIS6_SUMO_PREFIX),
    ] {
        let fasta = format!(">{tag_name}_CAH2\n{prefix}{cah2_mut_core}\n");
        let rep = svc
            .audit_construct(&ConstructAuditQuery::new(&fasta))
            .expect(tag_name);
        let ch = &rep.chains[0];
        let core_span = ch
            .cleavage_profile
            .as_ref()
            .and_then(|cp| cp.target_core_span.or(cp.mature_span))
            .expect("target_core_span");
        assert!(
            core_span.start_1based() > 1,
            "{tag_name} must trim N-terminal cleavage cassette (got {core_span:?})"
        );
        for v in &ch.violations {
            if let Some(qpos) = v.query_pos_1based {
                assert!(
                    qpos.get() >= core_span.start_1based() && qpos.get() <= core_span.end_1based(),
                    "{tag_name}: violation at pos {} leaked outside target_core_span {}..={}",
                    qpos.get(),
                    core_span.start_1based(),
                    core_span.end_1based()
                );
            }
        }
        assert!(
            check_report_coherence(&rep).is_empty(),
            "{tag_name} coherence failed: {:?}",
            check_report_coherence(&rep)
        );
    }

    // Multi-domain tagged construct (`His6-DDDDK` + CAH2_mut + flexible linker + PARTNER_mut)
    let partner_mut_core = mutate_ascii(PARTNER_GLOB_140, &[(45, b'W')]);
    let chimera = format!("{HIS6_DDDDK_PREFIX}{cah2_mut_core}GGGGSGGGGSGGGGS{partner_mut_core}");
    let rep_multi = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">TAGGED_CHIMERA\n{chimera}\n"
        )))
        .expect("tagged multidomain chimera");
    let ch_m = &rep_multi.chains[0];
    let core_span = ch_m
        .cleavage_profile
        .as_ref()
        .and_then(|cp| cp.target_core_span.or(cp.mature_span))
        .expect("chimera target_core_span");
    for v in &ch_m.violations {
        if let Some(qpos) = v.query_pos_1based {
            assert!(
                qpos.get() >= core_span.start_1based() && qpos.get() <= core_span.end_1based(),
                "multi-domain chimera violation at pos {} leaked outside target_core_span {}..={}",
                qpos.get(),
                core_span.start_1based(),
                core_span.end_1based()
            );
        }
    }
    assert!(
        check_report_coherence(&rep_multi).is_empty(),
        "tagged multi-domain chimera coherence failed: {:?}",
        check_report_coherence(&rep_multi)
    );
}

#[test]
fn canary_secreted_vs_cytosolic_signal_peptide_intents() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = build_deep_stockholm_cluster("PARTNER_FAM", "P42212", PARTNER_GLOB_140, &[]);
    let svc = build_service(
        tmp.path(),
        &sto,
        vec![make_experimental_p3d_chain(
            "8SMU_A",
            Some("P42212"),
            PARTNER_GLOB_140,
            1.9,
        )],
    );
    let sp_fasta = format!(">SP_CARGO\n{SIGNAL_PEPTIDE_20}{PARTNER_GLOB_140}\n");

    let mut q_sec = ConstructAuditQuery::new(&sp_fasta);
    q_sec.intent = ConstructCompartmentIntent::Secreted;
    let rep_sec = svc.audit_construct(&q_sec).expect("secreted audit");
    assert!(rep_sec.chains[0].has_signal_peptide);
    assert!(
        !rep_sec.has_issue_code(AuditDiagnosticCode::SignalPeptideInCytosolic),
        "Secreted intent must not emit SIGNAL_PEPTIDE_IN_CYTOSOLIC"
    );
    assert!(check_report_coherence(&rep_sec).is_empty());

    let mut q_cyto = ConstructAuditQuery::new(&sp_fasta);
    q_cyto.intent = ConstructCompartmentIntent::Cytosolic;
    let rep_cyto = svc.audit_construct(&q_cyto).expect("cytosolic audit");
    assert!(rep_cyto.chains[0].has_signal_peptide);
    assert!(
        rep_cyto.has_issue_code(AuditDiagnosticCode::SignalPeptideInCytosolic),
        "Cytosolic intent with signal peptide must emit SIGNAL_PEPTIDE_IN_CYTOSOLIC"
    );
    assert!(check_report_coherence(&rep_cyto).is_empty());
}

#[test]
fn canary_fragment_centroid_guard_preserves_intact_homolog_cluster_and_wt_identity() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // Cluster 1: intact full-length ~85%-id homolog cluster (models UniRef30 cluster 8985048).
    let mut intact_homolog_bytes = CAH2_WT_259.as_bytes().to_vec();
    let alts = b"DEKRNQSTAVIL";
    for idx in (0..intact_homolog_bytes.len()).step_by(7) {
        if intact_homolog_bytes[idx] != b'C' {
            intact_homolog_bytes[idx] = alts[idx % alts.len()];
        }
    }
    let intact_homolog = String::from_utf8(intact_homolog_bytes).expect("ascii");
    let sto_intact = build_deep_stockholm_cluster("INTACT_HOM", "HOM_CAH2", &intact_homolog, &[]);

    // Cluster 2: truncated 135-aa (~52% cov, ~55% id) fragment centroid whose non-centroid member
    // is verbatim `CAH2_WT_259` (models UniRef30 cluster 8005399 containing `UniRef100_P00918`).
    let mut frag_bytes = CAH2_WT_259.as_bytes()[..135].to_vec();
    for idx in (0..frag_bytes.len()).step_by(2) {
        frag_bytes[idx] = alts[(idx + 3) % alts.len()];
    }
    let frag_centroid = String::from_utf8(frag_bytes).expect("ascii");
    let frag_pad = "-".repeat(CAH2_WT_259.len() - frag_centroid.len());
    let mut sto_frag = String::from("# STOCKHOLM 1.0\n#=GF ID FRAG_CLUSTER\n");
    let _ = writeln!(sto_frag, "FRAG_CENTROID {frag_centroid}{frag_pad}");
    let _ = writeln!(sto_frag, "EXACT_P00918  {CAH2_WT_259}");
    sto_frag.push_str("//\n");

    let sto = format!("{sto_intact}{sto_frag}");
    let svc = build_service(
        tmp.path(),
        &sto,
        vec![make_experimental_p3d_chain(
            "2FOU_A",
            Some("EXACT_P00918"),
            CAH2_WT_259,
            1.8,
        )],
    );

    let intact_cid = svc
        .reader()
        .metadata()
        .lookup_accession("HOM_CAH2")
        .and_then(|sid| svc.reader().index_view().cluster_id_for_seq(sid))
        .expect("intact cluster id");
    let frag_cid = svc
        .reader()
        .metadata()
        .lookup_accession("FRAG_CENTROID")
        .and_then(|sid| svc.reader().index_view().cluster_id_for_seq(sid))
        .expect("frag cluster id");
    assert_ne!(intact_cid, frag_cid);

    // Submit neutral-header verbatim WT CAH2: Fragment-Centroid Guard must preserve intact
    // cluster `intact_cid` (never downgrade to truncated `frag_cid`), while still certifying
    // exact wild-type accession `EXACT_P00918` via `CrossClusterFragmentGuarded`!
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">QUERY_WT\n{CAH2_WT_259}\n"
        )))
        .expect("fragment-guarded audit");
    let ch = &rep.chains[0];
    assert_eq!(
        ch.cluster_id,
        Some(intact_cid.get()),
        "Fragment-Centroid Guard must preserve intact homolog cluster {intact_cid:?} instead of downgrading to fragment cluster {frag_cid:?}"
    );
    assert_eq!(
        ch.matched_accession.as_deref(),
        Some("EXACT_P00918"),
        "CrossClusterFragmentGuarded anchor must still certify exact wild-type accession"
    );
    assert!(
        check_report_coherence(&rep).is_empty(),
        "Fragment-guarded report coherence failed: {:?}",
        check_report_coherence(&rep)
    );
}
