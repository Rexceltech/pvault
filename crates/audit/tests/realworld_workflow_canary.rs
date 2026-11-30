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
    AuditDetailLevel, AuditIssueCode, AuditIssueSeverity, ClusterPin, ConstructAuditQuery,
    ConstructNoveltyStatus, DnaEmitMode, VaultAuditExt, check_report_coherence,
    parse_audit_chains_tolerant,
};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructPreFlightStatus, ExpressionHost,
};
use pvault_core::dna::DnaInputMode;
use pvault_core::epistasis::parse_batch_fasta_constructs;
use pvault_core::types::{
    CanonicalSpan0, ClusterId, CofactorCode, ConstructSpan1, ExperimentalResolution,
    LIGAND_FLAG_COORD_VALENCE_VERIFIED, P3dLigandContactInput, RawLigandChemistryDesc, Residue,
    StructureSource, TaxId, TopologyMode,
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
    assert!(check_report_coherence(&rep_explicit).is_empty());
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
        !rep_sec.has_issue_code(AuditIssueCode::SignalPeptideInCytosolic),
        "Secreted intent must not emit SIGNAL_PEPTIDE_IN_CYTOSOLIC"
    );
    assert!(check_report_coherence(&rep_sec).is_empty());

    let mut q_cyto = ConstructAuditQuery::new(&sp_fasta);
    q_cyto.intent = ConstructCompartmentIntent::Cytosolic;
    let rep_cyto = svc.audit_construct(&q_cyto).expect("cytosolic audit");
    assert!(rep_cyto.chains[0].has_signal_peptide);
    assert!(
        rep_cyto.has_issue_code(AuditIssueCode::SignalPeptideInCytosolic),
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

// =============================================================================
// Permanent Stress-Test Regression Canaries (RW-1..RW-14, SYN-1..SYN-6)
// =============================================================================

fn build_service_with_ligands(
    dir: &Path,
    sto: &str,
    chains_with_ligs: Vec<(P3dChainInput, Vec<P3dLigandContactInput>)>,
) -> VaultService<LocalMmapStorage> {
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse stockholm");
    let vault_path = dir.join("lig_canary.pvault");
    writer.finish(&vault_path).expect("finish pv");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
            .expect("open reader"),
    );
    let p3d_path = dir.join("lig_canary.p3d");
    let mut p3d_writer = StructureVaultWriter::new();
    for (ch, ligs) in chains_with_ligs {
        p3d_writer
            .add_chain_with_ligand_contacts(ch, ligs)
            .expect("add p3d chain with ligs");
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

fn place_atom_cb(cb: [f32; 3]) -> BackboneResidueAtoms {
    BackboneResidueAtoms {
        n: [cb[0] - 1.2, cb[1] - 1.0, cb[2]],
        ca: [cb[0], cb[1] - 1.5, cb[2]],
        c: [cb[0] + 1.2, cb[1] - 1.0, cb[2]],
        o: [cb[0] + 1.6, cb[1] - 0.2, cb[2]],
        cb,
    }
}

/// `RW-1` (Trastuzumab secreted-monomer `IgG` hinge/CH1 Cys protection & `cys_scrubbed`),
/// `RW-2` (`eGFP–CAH2` mirror symmetry), and `RW-12` (`CladeEvalOutcome` finite `neff > 0`).
#[test]
fn canary_rw1_rw2_rw12_secreted_antibody_chimera_mirror_and_clade_neff() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Trastuzumab VH + CH1 + IgG1 core hinge (`EPKSCDKTHTCPPCP`) for RW-1 secreted monomer check.
    let trast_hc = concat!(
        "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAY",
        "LQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSSASTKGPSVFPLAPSSKSTSGGTAALGCLVKDYFPEPVTVS",
        "WNSGALTSGVHTFPAVLQSSGLYSLSSVVTVPSSSLGTQTYICNVNHKPSNTKVDKKVEPKSCDKTHTCPPCPAPELLGG"
    );
    let egfp = concat!(
        "MVSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHMK",
        "QHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKN",
        "GIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITLGMDELYK"
    );
    let sto = format!(
        "{}{}{}",
        build_deep_stockholm_cluster("CAH2_FAM", "P00918", CAH2_WT_259, &[89, 90]),
        build_deep_stockholm_cluster("GFP_FAM", "P42212", egfp, &[64, 65, 66]),
        build_deep_stockholm_cluster("IGG_HC_FAM", "P01857", trast_hc, &[21, 95, 143, 199]),
    );
    let svc = build_service(
        tmp.path(),
        &sto,
        vec![
            make_experimental_p3d_chain("2FOU_A", Some("P00918"), CAH2_WT_259, 1.8),
            make_experimental_p3d_chain("1GFL_A", Some("P42212"), egfp, 1.9),
            make_experimental_p3d_chain("1N8Z_B", Some("P01857"), trast_hc, 2.0),
        ],
    );

    // 1. RW-1: Secreted Trastuzumab HC monomer with rescue enabled passes coherence and never
    //    scrubs hinge (`C-x(2)-C`) or CH1 Cys in `cys_scrubbed`.
    let trast_fa = format!(">Trast_HC\n{trast_hc}\n");
    let mut q_hc = ConstructAuditQuery::new(&trast_fa);
    q_hc.intent = ConstructCompartmentIntent::Secreted;
    q_hc.include_rescue = true;
    let rep_hc = svc.audit_construct(&q_hc).expect("trast hc");
    assert!(
        check_report_coherence(&rep_hc).is_empty(),
        "RW-1 coherence failed: {:?}",
        check_report_coherence(&rep_hc)
    );
    let hinge_cys_1b: Vec<u16> = trast_hc
        .bytes()
        .enumerate()
        .filter_map(|(i, b)| (b == b'C' && i >= 215).then_some(u16::try_from(i + 1).expect("pos")))
        .collect();
    if let Some(scrub) = rep_hc.chains[0]
        .recommended_variants
        .iter()
        .find(|v| v.variant_id == "cys_scrubbed")
    {
        for m in &scrub.mutations_applied {
            assert!(
                !hinge_cys_1b.contains(&m.expressed_pos.get()),
                "RW-1: cys_scrubbed must never scrub IgG hinge/interchain Cys at {}",
                m.expressed_pos.get()
            );
        }
    }

    // 2. RW-2: eGFP-(GGGGS)3-CAH2 vs CAH2-(GGGGS)3-eGFP mirror symmetry.
    let fwd = format!(">EGFP_CAH2\n{egfp}GGGGSGGGGSGGGGS{CAH2_WT_259}\n");
    let rev = format!(">CAH2_EGFP\n{CAH2_WT_259}GGGGSGGGGSGGGGS{egfp}\n");
    let rep_fwd = svc
        .audit_construct(&ConstructAuditQuery::new(&fwd))
        .expect("fwd chimera");
    let rep_rev = svc
        .audit_construct(&ConstructAuditQuery::new(&rev))
        .expect("rev chimera");
    assert_eq!(
        rep_fwd.chains[0].domains.len(),
        rep_rev.chains[0].domains.len(),
        "RW-2: mirror chimeras must detect identical domain count"
    );
    assert!(rep_fwd.chains[0].domains.len() >= 2);
    assert!(check_report_coherence(&rep_fwd).is_empty());
    assert!(check_report_coherence(&rep_rev).is_empty());

    // 3. RW-12: Audited deep clade always surfaces finite `neff > 0.0` (verified on a diverse
    //    ~75%-id clade so Henikoff Meff > 1.5).
    let mut div_sto = format!("# STOCKHOLM 1.0\n#=GF ID DIV_IGG\nP01857 {trast_hc}\n");
    let alts = b"ASTNQDEKRV";
    for row in 1..=20usize {
        let mut s = trast_hc.as_bytes().to_vec();
        for (col, slot) in s.iter_mut().enumerate() {
            if *slot != b'C' && (col + row * 3) % 4 == 0 {
                let c = alts[(col + row) % alts.len()];
                if c != *slot {
                    *slot = c;
                }
            }
        }
        let _ = writeln!(
            div_sto,
            "IGG_DIV_{row:02} {}",
            std::str::from_utf8(&s).expect("ascii")
        );
    }
    div_sto.push_str("//\n");
    let tmp_div = tempfile::tempdir().expect("tmp div");
    let svc_div = build_service(tmp_div.path(), &div_sto, Vec::new());
    let rep_div = svc_div
        .audit_construct(&ConstructAuditQuery::new(&trast_fa))
        .expect("rw12 div");
    let neff = rep_div.chains[0].neff.expect("audited clade neff");
    assert!(
        neff.is_finite() && neff > 1.5,
        "RW-12: audited deep clade neff must be finite > 1.5, got {neff}"
    );
}

fn make_lig_p3d_chain(
    acc: &str,
    sec: &str,
    seq: &str,
    overrides: &[(usize, [f32; 3])],
    cofactors: Vec<CofactorCode>,
    contacts: Vec<u16>,
) -> P3dChainInput {
    let res = parse_res(seq);
    let mut atoms = synthesize_compact_globular_backbone(&res);
    for &(idx, cb) in overrides {
        atoms[idx] = place_atom_cb(cb);
    }
    let mut frame = AnchoredTorsionFrame::from_cartesian(&res, &atoms, None).expect("frame");
    frame.quality_q = vec![20u8; res.len()];
    let len_u16 = u16::try_from(res.len()).expect("len u16");
    P3dChainInput {
        accession: acc.to_owned(),
        secondary_accession: Some(sec.to_owned()),
        description: format!("{acc} ligand fixture"),
        tax_id: TaxId::new(9606),
        residues: res,
        span: CanonicalSpan0::from_raw(0, len_u16).expect("span"),
        resolution: ExperimentalResolution::from_angstroms(1.8),
        source: StructureSource::WwPdb,
        col0_quality_q: 20,
        col1_worst_quality_q: 20,
        states_3di: extract_3di_sequence(&atoms),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: cofactors,
        cofactor_contact_positions: contacts,
    }
}

/// `RW-3`: 3-Cys `[4Fe-4S]` Aconitase recovery & Cys masking via `PV3DCOF2`.
#[test]
fn canary_rw3_pv3dcof2_3cys_4fe4s_aconitase() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut acon_bytes = *b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    for idx in [10usize, 20, 30] {
        acon_bytes[idx] = b'C';
    }
    let acon_seq = std::str::from_utf8(&acon_bytes).expect("ascii");
    let acon_p3d = make_lig_p3d_chain(
        "7ACN_A",
        "ACON_WT",
        acon_seq,
        &[
            (10, [0.0, 0.0, 0.0]),
            (20, [12.5, 0.0, 0.0]),
            (30, [6.2, 11.2, 0.0]),
        ],
        vec![CofactorCode::from_ascii_const(b"SF4")],
        vec![10, 20, 30],
    );
    let acon_ligs = vec![P3dLigandContactInput {
        code: CofactorCode::from_ascii_const(b"SF4"),
        chemistry: RawLigandChemistryDesc {
            donor_atom_count: 3,
            cys_donors: 3,
            his_asp_glu_donors: 0,
            min_dist_tenth_a: 23,
            flags: LIGAND_FLAG_COORD_VALENCE_VERIFIED,
            reserved: 0,
        },
        contact_positions: vec![10, 20, 30],
    }];
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID AconFam\nACON_WT {acon_seq}\n//\n");
    let svc = build_service_with_ligands(tmp.path(), &sto, vec![(acon_p3d, acon_ligs)]);

    let rep_acon = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">ACON\n{acon_seq}\n")))
        .expect("acon audit");
    assert!(
        rep_acon.chains[0]
            .cofactors
            .iter()
            .any(|c| c.label.contains("4Fe-4S") || c.label.contains("SF4")),
        "RW-3: 3-Cys [4Fe-4S] must be recovered: {:?}",
        rep_acon.chains[0].cofactors
    );
    assert_eq!(
        rep_acon.chains[0]
            .surface_audit
            .as_ref()
            .expect("surface")
            .metal_coordinated_cysteines_count,
        3,
        "RW-3: all 3 coordinating Cys must be masked"
    );
    assert!(check_report_coherence(&rep_acon).is_empty());
}

fn make_lig_contact(
    code: CofactorCode,
    donors: (u8, u8, u8),
    min_dist_tenth_a: u8,
    flags: u16,
    contact_positions: Vec<u16>,
) -> P3dLigandContactInput {
    P3dLigandContactInput {
        code,
        chemistry: RawLigandChemistryDesc {
            donor_atom_count: donors.0,
            cys_donors: donors.1,
            his_asp_glu_donors: donors.2,
            min_dist_tenth_a,
            flags,
            reserved: 0,
        },
        contact_positions,
    }
}

/// `RW-7`: CAH2 separate `ZN`/`B22` spans & ABL1 1-donor crystal-salt `ZN` rejection.
#[test]
fn canary_rw7_pv3dcof2_cah2_separate_spans_and_abl1_crystal_salt() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut cah2_60 = *b"SHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILN";
    for idx in [20usize, 24, 30] {
        cah2_60[idx] = b'H';
    }
    let cah2_60_s = std::str::from_utf8(&cah2_60).expect("ascii");
    let (b22, zn_code) = (
        CofactorCode::from_ascii_const(b"B22"),
        CofactorCode::from_ascii_const(b"ZN"),
    );
    let cah2_p3d = make_lig_p3d_chain(
        "2FOU_A",
        "CAH2_60",
        cah2_60_s,
        &[
            (4, [0.5, 0.0, 0.0]),
            (20, [0.0, 0.0, 0.0]),
            (22, [1.5, 0.5, 0.0]),
            (24, [2.5, 0.0, 0.0]),
            (30, [1.2, 2.2, 0.0]),
            (32, [2.0, 1.5, 0.0]),
        ],
        vec![b22, zn_code],
        vec![4, 20, 22, 24, 30, 32],
    );
    let cah2_ligs = vec![
        make_lig_contact(b22, (4, 0, 1), 25, 0, vec![4, 22, 32]),
        make_lig_contact(
            zn_code,
            (3, 0, 3),
            21,
            LIGAND_FLAG_COORD_VALENCE_VERIFIED,
            vec![20, 24, 30],
        ),
    ];
    let abl1_seq = "GVEGQTYEVQKLGGGQYGEVYEGVWKKYSLTVAVKTLKEDTMEVEEFLKEAAVMKEIKHP";
    let abl1_p3d = make_lig_p3d_chain("2HYY_A", "ABL1_60", abl1_seq, &[], vec![zn_code], vec![15]);
    let abl1_ligs = vec![make_lig_contact(zn_code, (1, 0, 1), 22, 0, vec![15])];

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID Cah2Fam\nCAH2_60 {cah2_60_s}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID Abl1Fam\nABL1_60 {abl1_seq}\n//\n"
    );
    let svc = build_service_with_ligands(
        tmp.path(),
        &sto,
        vec![(cah2_p3d, cah2_ligs), (abl1_p3d, abl1_ligs)],
    );

    let rep_cah2 = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">CAH2\n{cah2_60_s}\n")))
        .expect("cah2 pv3dcof2");
    let zn = rep_cah2.chains[0]
        .cofactors
        .iter()
        .find(|c| c.label.contains("Zn") || c.label.contains("ZN"))
        .expect("CAH2 ZN cofactor");
    assert_eq!(
        zn.binding_span,
        ConstructSpan1::from_raw_1based(21, 31),
        "RW-7: CAH2 ZN binding_span must stay 21..=31 isolated from B22"
    );
    assert!(check_report_coherence(&rep_cah2).is_empty());

    let rep_abl1 = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">ABL1\n{abl1_seq}\n")))
        .expect("abl1 salt");
    assert!(
        !rep_abl1.chains[0]
            .cofactors
            .iter()
            .any(|c| c.label.contains("Zn") || c.label.contains("ZN")),
        "RW-7: 1-donor crystal-salt ZN on ABL1 must be rejected: {:?}",
        rep_abl1.chains[0].cofactors
    );
    assert!(check_report_coherence(&rep_abl1).is_empty());
}

/// `RW-4` (`P0DTC2` Spike palmitoylated C-tail `<= 60 aa` `K+R` 22 N-glyc),
/// `RW-6` (P53 single-pass `resolved_3d_mask` crop), and
/// `RW-11` (`ORPHAN_UNVERIFIED_NOVEL_FOLD`).
#[test]
fn canary_rw4_rw6_rw11_spike_ctail_p53_crop_and_orphan_novel_fold() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // RW-4: Secreted Type-I C-term TM spike-like ectodomain with 22 N-glyc motifs + palmitoylated <=60aa C-tail
    let mut ecto = String::from(SIGNAL_PEPTIDE_20);
    for i in 0..22 {
        ecto.push_str(if i % 2 == 0 {
            "NETVKLSDAGPQR"
        } else {
            "NGSVTLDEKGPQA"
        });
    }
    let tm_helix = "WYIWLGFIAGLIAIVMVTIML";
    let palmitoyl_ctail = "CCMTSCCSCLKGCCSCGSCCKFDEDDSEPVLKGVKLHYT"; // 39 aa <= 60 aa, Cys/K+R rich
    let spike_like = format!("{ecto}{tm_helix}{palmitoyl_ctail}");

    // RW-6: P53-like disordered N/C tails (pLDDT 32) flanking compact folded core (pLDDT 88)
    let idr_n = "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP"; // 60 aa
    let idr_c = "KLMFKTEGPDSDGEYFTLQIRGRERFEMFRELNEALELKDAQAGKEPGGSRAHSSHLKSK"; // 60 aa
    let p53_like = format!("{idr_n}{PARTNER_GLOB_140}{idr_c}");
    let p53_res = parse_res(&p53_like);
    let p53_atoms = synthesize_compact_globular_backbone(&p53_res);
    let mut p53_frame =
        AnchoredTorsionFrame::from_cartesian(&p53_res, &p53_atoms, None).expect("p53 frame");
    p53_frame.quality_q = (0..p53_res.len())
        .map(|i| if (60..200).contains(&i) { 88 } else { 32 })
        .collect();
    let p53_afdb = P3dChainInput {
        accession: "AF-P04637-F1".to_owned(),
        secondary_accession: Some("P04637".to_owned()),
        description: "P53 AFDB".to_owned(),
        tax_id: TaxId::new(9606),
        residues: p53_res,
        span: CanonicalSpan0::from_raw(0, 260).expect("span"),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 88,
        col1_worst_quality_q: 32,
        states_3di: extract_3di_sequence(&p53_atoms),
        state0_frame: p53_frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    };

    let sto = build_deep_stockholm_cluster("P53_FAM", "P04637", &p53_like, &[100, 101]);
    let svc = build_service(tmp.path(), &sto, vec![p53_afdb]);

    // 1. RW-4: Spike-like Type-I C-term TM secreted audit retains lumenal N-glycs & passes coherence
    let spike_fa = format!(">P0DTC2_LIKE\n{spike_like}\n");
    let mut q_spike = ConstructAuditQuery::new(&spike_fa);
    q_spike.intent = ConstructCompartmentIntent::Secreted;
    let rep_spike = svc.audit_construct(&q_spike).expect("spike");
    assert!(
        rep_spike.chains[0].putative_nglyc_positions.len() >= 18,
        "RW-4: secreted spike-like ectodomain must keep lumenal N-glyc sites (got {})",
        rep_spike.chains[0].putative_nglyc_positions.len()
    );
    assert!(check_report_coherence(&rep_spike).is_empty());

    // 2. RW-6: P53 single-pass crop trims disordered tails & keeps folded core intact
    let rep_p53 = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">P53\n{p53_like}\n")))
        .expect("p53");
    let crop = rep_p53.chains[0]
        .soluble_core_crop
        .as_ref()
        .expect("p53 crop");
    assert!(crop.crop_applied, "RW-6: P53 disordered tails must crop");
    let span = crop.recommended_span.expect("crop span");
    assert!(span.start_1based() >= 50 && span.end_1based() <= 215);
    assert!(check_report_coherence(&rep_p53).is_empty());

    // 3. RW-11: Long orphan emits ORPHAN_UNVERIFIED_NOVEL_FOLD, short peptide does not
    let rep_orphan = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">ORPHAN_CAH2\n{CAH2_WT_259}\n"
        )))
        .expect("orphan");
    assert!(
        rep_orphan.has_issue_code(AuditIssueCode::OrphanUnverifiedNovelFold),
        "RW-11: long orphan must emit ORPHAN_UNVERIFIED_NOVEL_FOLD"
    );
    let rep_short = svc
        .audit_construct(&ConstructAuditQuery::new(">SHORT7\nMDYKDDD\n"))
        .expect("short");
    assert!(
        !rep_short.has_issue_code(AuditIssueCode::OrphanUnverifiedNovelFold),
        "RW-11: short peptide must not emit ORPHAN_UNVERIFIED_NOVEL_FOLD"
    );
}

/// `RW-5a/b` (SpCas9-length zero direct repeats + joint cloning primers `|ΔTm| <= 2.5 °C`)
/// and `RW-14` (`Summary` DNA compaction).
#[test]
fn canary_rw5_rw14_spcas9_repeats_primers_and_summary_dna_compaction() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = build_deep_stockholm_cluster("CAH2_FAM", "P00918", CAH2_WT_259, &[89, 90, 91, 93]);
    let svc = build_service(
        tmp.path(),
        &sto,
        vec![make_experimental_p3d_chain(
            "2FOU_A",
            Some("P00918"),
            CAH2_WT_259,
            1.8,
        )],
    );

    let mut cas9_like = String::with_capacity(600);
    let aa = b"ACDEFGHIKLMNPQRSTVWY";
    let mut x = 0x9E37_79B9_7F4A_7C15_u64;
    cas9_like.push('M');
    for _ in 1..600 {
        x = x
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        cas9_like.push(char::from(aa[usize::try_from((x >> 33) % 20).expect("20")]));
    }
    let cas9_fa = format!(">SpCas9_like\n{cas9_like}\n");
    let mut q_dna = ConstructAuditQuery::new(&cas9_fa)
        .with_host(ExpressionHost::EColi)
        .with_emit_dna(true);
    q_dna.detail = AuditDetailLevel::Standard;
    let rep_dna = svc.audit_construct(&q_dna).expect("rw5 dna");
    let opt = rep_dna.dna.as_ref().expect("dna").chains[0]
        .optimization
        .as_ref()
        .expect("opt");
    assert_eq!(
        opt.after_qc.direct_repeat_hits, 0,
        "RW-5a: optimized non-repetitive CDS must have 0 direct repeat hits"
    );
    let fwd = opt.forward_primer.as_ref().expect("fwd primer");
    let rev = opt.reverse_primer.as_ref().expect("rev primer");
    assert!(
        (fwd.tm_c - rev.tm_c).abs() <= 2.51,
        "RW-5b: joint cloning primers must satisfy |ΔTm| <= 2.5 °C (fwd={}, rev={})",
        fwd.tm_c,
        rev.tm_c
    );

    let mut q_sum = ConstructAuditQuery::new(&cas9_fa).with_emit_dna(true);
    q_sum.detail = AuditDetailLevel::Summary;
    q_sum.dna_input_mode = DnaInputMode::Off;
    q_sum.emit_dna = DnaEmitMode::from_bool(true);
    let rep_sum = svc.audit_construct(&q_sum).expect("rw14 summary");
    let sum_opt = rep_sum.dna.as_ref().expect("sum dna").chains[0]
        .optimization
        .as_ref()
        .expect("sum opt");
    assert!(sum_opt.dna_spilled && sum_opt.optimized_dna.is_none() && sum_opt.edits.is_empty());
    assert_eq!(sum_opt.after_qc, opt.after_qc);
    assert!(check_report_coherence(&rep_sum).is_empty());
}

/// `RW-8` (explicit `--parent` hint suppression) and `SYN-1`/`SYN-2`/`SYN-3` (`BATCH06`)/`SYN-6`
/// ingress & warning escalation canaries.
#[test]
fn canary_rw8_syn1_syn2_syn3_syn6_ingress_batch06_and_parent_warnings() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = build_deep_stockholm_cluster("CAH2_FAM", "P00918", CAH2_WT_259, &[89, 90, 91, 93]);
    let svc = build_service(
        tmp.path(),
        &sto,
        vec![make_experimental_p3d_chain(
            "2FOU_A",
            Some("P00918"),
            CAH2_WT_259,
            1.8,
        )],
    );

    // 1. SYN-1: UTF-8 BOM FASTA matches plain FASTA identically
    let plain_fa = format!(">CAH2\n{CAH2_WT_259}\n");
    let bom_fa = format!("\u{feff}>CAH2\n{CAH2_WT_259}\n");
    let rep_plain = svc
        .audit_construct(&ConstructAuditQuery::new(&plain_fa))
        .expect("plain");
    let rep_bom = svc
        .audit_construct(&ConstructAuditQuery::new(&bom_fa))
        .expect("bom");
    assert_eq!(rep_bom.chains[0].header, rep_plain.chains[0].header);
    assert_eq!(rep_bom.chains[0].seq_len, rep_plain.chains[0].seq_len);
    assert_eq!(rep_bom.status, rep_plain.status);
    assert_eq!(rep_bom.issues, rep_plain.issues);

    // 2. SYN-2: 3-letter IUPAC fails closed with INVALID_SEQUENCE_INPUT Error
    let p_three = parse_audit_chains_tolerant("Met-Ser-His-His-Trp-Gly-Tyr-Gly");
    assert!(p_three.chains.is_empty());
    assert!(p_three.issues.iter().any(|i| {
        i.code == AuditIssueCode::InvalidSequenceInput && i.severity == AuditIssueSeverity::Error
    }));

    // 3. SYN-3 (`BATCH06`): mixed 6-entry batch ranks valid entries first, outliers last
    let cah2_mut = mutate_ascii(CAH2_WT_259, &[(90, b'R')]);
    let batch06 = format!(
        "\u{feff}>empty\n>prose\nhello world protein\n>acc\nP00918\n>three\nMet-Ser-His-His-Trp-Gly\n>cah2_wt\n{CAH2_WT_259}\n>cah2_i91r\n{cah2_mut}\n"
    );
    let entries = parse_batch_fasta_constructs(&batch06).expect("batch06");
    let mut q_b = ConstructAuditQuery::new("");
    q_b.batch_construct_seqs = Some(&entries);
    let rep_b = svc.audit_construct(&q_b).expect("batch06 audit");
    let lb = rep_b.batch_leaderboard.as_ref().expect("lb");
    assert_eq!(lb.len(), 6);
    assert!(
        lb[0].status == pvault_core::epistasis::BatchVariantStatus::Scored
            && lb[1].status == pvault_core::epistasis::BatchVariantStatus::Scored
    );
    assert!(
        lb[2..]
            .iter()
            .all(|r| r.status != pvault_core::epistasis::BatchVariantStatus::Scored)
    );
    assert!(check_report_coherence(&rep_b).is_empty());

    // 4. RW-8 & SYN-6: explicit homologous `--parent` suppresses contradictory pass-parent hint;
    //    explicit unrelated `--parent` and tag-only `--dms-window` escalate to Warning.
    let hom_p_fa = format!(">CAH2_I91R\n{cah2_mut}\n");
    let mut q_hom_p = ConstructAuditQuery::new(&hom_p_fa);
    q_hom_p.parent = Some(&plain_fa);
    let rep_hom_p = svc.audit_construct(&q_hom_p).expect("rw8 parent");
    assert!(
        !rep_hom_p.issues.iter().any(|i| i
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("--parent"))),
        "RW-8: explicit --parent must suppress contradictory 'pass --parent' hint"
    );
    assert!(check_report_coherence(&rep_hom_p).is_empty());

    let mut q_unrel_p = ConstructAuditQuery::new(&plain_fa);
    let unrel_p = format!(">PARTNER\n{PARTNER_GLOB_140}\n");
    q_unrel_p.parent = Some(&unrel_p);
    let rep_unrel_p = svc.audit_construct(&q_unrel_p).expect("syn6 unrel parent");
    assert_eq!(rep_unrel_p.status, ConstructPreFlightStatus::Warning);
    assert!(rep_unrel_p.issues.iter().any(|i| {
        i.code == AuditIssueCode::ParentHomologyMismatch
            && i.severity == AuditIssueSeverity::Warning
    }));

    let tag_dms_fa = format!(">TAGGED\n{HIS6_TEV_PREFIX}{CAH2_WT_259}\n");
    let mut q_tag_dms = ConstructAuditQuery::new(&tag_dms_fa);
    q_tag_dms.dms_span = ConstructSpan1::from_raw_1based(1, 20);
    let rep_tag_dms = svc.audit_construct(&q_tag_dms).expect("syn6 tag dms");
    assert!(rep_tag_dms.issues.iter().any(|i| {
        i.code == AuditIssueCode::DmsWindowUnaligned && i.severity == AuditIssueSeverity::Warning
    }));
    assert!(check_report_coherence(&rep_tag_dms).is_empty());
}
