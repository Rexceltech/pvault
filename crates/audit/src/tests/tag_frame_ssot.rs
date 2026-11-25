//! End-to-end regression suite for Seam 1: Tag & Coordinate-Frame SSOT
//! (`RW-6`, `RW-8`, `RW-10`, `RW-3`, `RW-13`, `COH-TAG-SOL-1`, `COH-CROP-FRAME-2`).

use super::super::*;
use super::fixtures::build_wave6_p3d_vault_chain;
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ProteinSolEvalOutcome, evaluate_protein_sol_with_seg_gate,
};
use pvault_core::epistasis::{BatchRankingMode, MutationalEffectClass};
use pvault_core::types::{Residue, TopologyMode};
use pvault_query::reader::VaultReader;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader, StructureVaultWriter};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::fmt::Write as _;
use std::io::Cursor;
use std::sync::Arc;

/// *Schistosoma japonicum* GST (`P08515`, 218 aa).
const CANONICAL_GST: &str = concat!(
    "MSPILGYWKIKGLVQPTRLLLEYLEEKYEEHLYERDEGDKWRNKKFELGLEFPNLPYYIDGDVKLTQSMAIIRYIADKHN",
    "MLGGCPKERAEISMLEGAVLDIRYGVSRIAYSKDFETLKVDFLSKLPEMLKMFEDRLCHKTYLNGDHVTHPDFMLYDALD",
    "VVLYMDPMCLDAFPKLVCFKKRIEAIPQIDKYLKSSKYIAWPLQGWQATFGGGDHPPK"
);

/// *E. coli* mature `MalE` / MBP (`P0AEX9` aa 27..396, 370 aa).
const CANONICAL_MBP: &str = concat!(
    "KIEEGKLVIWINGDKGYNGLAEVGKKFEKDTGIKVTVEHPDKLEEKFPQVAATGDGPDIIFWAHDRFGGYAQSGLLAEIT",
    "PDKAFQDKLYPFTWDAVRYNGKLIAYPIAVEALSLIYNKDLLPNPPKTWEEIPALDKELKAKGKSALMFNLQEPYFTWPL",
    "IAADGGYAFKYENGKYDIKDVGVDNAGAKAGLTFLVDLIKNKHMNADTDYSIAEAAFNKGETAMTINGPWAWSNIDTSKV",
    "NYGVTVLPTFKGQPSKPFVGVLSAGINAASPNKELAKEFLENYLLTDEGLEAVNKDKPLGAVALKSYEEELAKDPRIAAT",
    "MENAQKGEIMPNIPQMSAFWYAVRTAVINAASGRQTVDEALKDAQTRITK"
);

/// Canonical `eGFP` (238 aa).
const CANONICAL_EGFP: &str = concat!(
    "MVSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHMK",
    "QHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKN",
    "GIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITLGMDELYK"
);

/// Human p53 DNA-binding domain core (aa 94..293, 200 aa).
const P53_DBD_CORE: &str = concat!(
    "SSSVPSQKTYQGSYGFRLGFLHSGTAKSVTCTYSPALNKMFCQLAKTCPVQLWVDSTPPPGTRVRAMAIYKQSQHMTEVV",
    "RRCPHHERCSDSDGLAPPQHLIRVEGNLRVEYLDDRNTFRHSVVVPYEPPEVGSDCTTIHYNYMCNSSCMGGMNRRPILT",
    "IITLEDSSGNLLGRNSFEVRVCACPGRDRRTEEENLRKKG"
);

/// Disordered low-complexity acidic/proline/serine 56-aa terminal IDR tail that triggers 1D cropping.
const TERMINAL_IDR_OVERHANG_56: &str = "EPGSEPGSEPGSEPGSEPGSEPGSEPGSEPGSEPGSEPGSEPGSEPGSEPGSEPGS";

/// Human CDK2 (`P24941`, 298 aa): canonical low-Protein-Sol (`~0.27 < 0.35`, 0 TM helices) cytosolic cargo (`RW-8`).
const LOW_SOL_CARGO: &str = concat!(
    "MENFQKVEKIGEGTYGVVYKARNKLTGEVVALKKIRLDTETEGVPSTAIREISLLKELNHPNIVKLLDVIHTENKLYLVF",
    "EFLHQDLKKFMDASALTGIPLPLIKSYLFQLLQGLAFCHSHRVLHRDLKPQNLLINTEGAIKLADFGLARAFGVPVRTYT",
    "HEVVTLWYRAPEILLGCKYYSTAVDIWSLGCIFAEMVTRRALFPGDSEIDQLFRIFRTLGTPDEVVWPGVTSMPDYKPSF",
    "PKWARQDFSKVVPPLDEDGRSLLSQMLHYDPNKRISAKAALAHPFFQDVTKPVPHLRL"
);

fn build_test_service(
    dir: &std::path::Path,
    sto: &str,
    p3d_chains: Vec<pvault_storage::p3d::P3dChainInput>,
) -> VaultService<LocalMmapStorage> {
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse stockholm");
    let vault_path = dir.join("seam1.pvault");
    writer.finish(&vault_path).expect("finish pv");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
            .expect("open reader"),
    );
    if p3d_chains.is_empty() {
        return VaultService::new(reader);
    }
    let p3d_path = dir.join("seam1.p3d");
    let mut p3d_writer = StructureVaultWriter::new();
    for ch in p3d_chains {
        p3d_writer.add_chain(ch).expect("add p3d chain");
    }
    p3d_writer.finish(&p3d_path).expect("finish p3d");
    let p3d = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("open p3d"))
            .expect("open p3d reader"),
    );
    VaultService::new(reader).with_structure_vault(p3d)
}

#[test]
fn rw6_his6_tev_gfp_internal_enlyfqs_emits_endogenous_protease_site_not_cterm_tev() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID GFP_FAM\nGFP_WT {CANONICAL_EGFP}\n//\n");
    let svc = build_test_service(tmp.path(), &sto, Vec::new());

    // Place internal ENLYFQS 8 aa before native GFP C-term GMDELYK with NO downstream C-tag.
    let mut gfp_mod = CANONICAL_EGFP.to_owned();
    let splice_at = gfp_mod.len() - 14;
    gfp_mod.replace_range(splice_at..(splice_at + 7), "ENLYFQS");
    let construct = format!("MGSSHHHHHHSSGENLYFQS{}", &gfp_mod[1..]);

    let report = svc
        .audit_construct(&ConstructAuditQuery::new(&construct))
        .expect("audit");
    assert!(
        check_report_coherence(&report).is_empty(),
        "coherence violations: {:?}",
        check_report_coherence(&report)
    );
    let ch = &report.chains[0];
    let cp = ch.cleavage_profile.as_ref().expect("cleavage_profile");
    assert_eq!(cp.c_cleavage_pos, None);
    assert_eq!(cp.protease_site.as_deref(), Some("TEV (ENLYFQ↓X)"));
    assert!(
        report
            .issues
            .iter()
            .any(|i| i.code == AuditDiagnosticCode::EndogenousProteaseCleavageSite),
        "Internal ENLYFQS near untagged C-terminus MUST emit ENDOGENOUS_PROTEASE_CLEAVAGE_SITE: {:?}",
        report.issues
    );
}

#[test]
fn rw8_his6_mbp_low_sol_cargo_demotes_protein_sol_to_info_with_post_cleavage_remediation() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID LOWSOL_FAM\nLOWSOL_WT {LOW_SOL_CARGO}\n//\n");
    let svc = build_test_service(tmp.path(), &sto, Vec::new());

    let cargo_res: Vec<Residue> = LOW_SOL_CARGO
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let expected_psol = match evaluate_protein_sol_with_seg_gate(&cargo_res) {
        ProteinSolEvalOutcome::Scored(s) => s,
        other => panic!("expected scored Protein-Sol, got {other:?}"),
    };
    assert!(
        expected_psol < 0.35,
        "Fixture cargo must be low-solubility (<0.35), got {expected_psol}"
    );

    let untagged_rep = svc
        .audit_construct(&ConstructAuditQuery::new(LOW_SOL_CARGO))
        .expect("untagged");
    let tagged_seq = format!("MGSSHHHHHHSSG{CANONICAL_MBP}ENLYFQS{}", &LOW_SOL_CARGO[1..]);
    let tagged_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&tagged_seq))
        .expect("tagged");

    assert!(
        check_report_coherence(&tagged_rep).is_empty(),
        "RW-8 tagged report failed coherence: {:?}",
        check_report_coherence(&tagged_rep)
    );
    // Numeric Protein-Sol score stays strictly tag-invariant on the mature cargo.
    assert!(
        (tagged_rep.chains[0].protein_sol_score.expect("psol")
            - untagged_rep.chains[0].protein_sol_score.expect("psol"))
        .abs()
            < 0.02,
        "Protein-Sol numeric score must remain tag-invariant"
    );
    let untagged_issue = untagged_rep
        .issues
        .iter()
        .find(|i| i.code == AuditDiagnosticCode::CytosolicExpressionSolubilityLow)
        .expect("untagged must emit CYTOSOLIC_EXPRESSION_SOLUBILITY_LOW");
    assert_eq!(untagged_issue.severity, AuditIssueSeverity::Warning);

    let tagged_issue = tagged_rep
        .issues
        .iter()
        .find(|i| i.code == AuditDiagnosticCode::CytosolicExpressionSolubilityLow)
        .expect("MBP-tagged must emit CYTOSOLIC_EXPRESSION_SOLUBILITY_LOW at Info");
    assert_eq!(tagged_issue.severity, AuditIssueSeverity::Info);
    let rem = tagged_issue.remediation.as_deref().unwrap_or("");
    assert!(
        !rem.contains("Fuse to an N-terminal solubility enhancer"),
        "Must NOT advise fusing an already-attached enhancer: {rem}"
    );
    assert!(
        rem.contains("post-cleavage") && rem.contains("MBP"),
        "Remediation must discuss post-cleavage precipitation after MBP removal: {rem}"
    );
}

#[test]
fn rw10_cloneable_fusion_crops_preserve_healthy_n_and_c_tags() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // 1. Cargo with 24-aa C-terminal low-pLDDT disordered overhang modeled in AFDB `.p3d`.
    let tail24 = "EPGSEPGSEPGSEPGSEPGSEPGS";
    let p53_ctail_cargo = format!("{P53_DBD_CORE}{tail24}");
    let ntail_p53_cargo = format!("M{tail24}{P53_DBD_CORE}");
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID P53_CTAIL\nP53_CT {p53_ctail_cargo}\n//\n# STOCKHOLM 1.0\n#=GF ID P53_NTAIL\nP53_NT {ntail_p53_cargo}\n//\n"
    );
    let (_, p3d_ct) = build_wave6_p3d_vault_chain(
        "P53_CT",
        &p53_ctail_cargo,
        1..=P53_DBD_CORE.len(),
        (0, u16::try_from(p53_ctail_cargo.len()).expect("len")),
    );
    let (_, p3d_nt) = build_wave6_p3d_vault_chain(
        "P53_NT",
        &ntail_p53_cargo,
        (2 + tail24.len())..=ntail_p53_cargo.len(),
        (0, u16::try_from(ntail_p53_cargo.len()).expect("len")),
    );
    let svc = build_test_service(tmp.path(), &sto, vec![p3d_ct, p3d_nt]);

    // 1. GST-HRV3C-p53DBD + 24-aa disordered C-tail: preserves GST-HRV3C in cloneable crop!
    let gst_p53_ctail = format!("{CANONICAL_GST}LEVLFQGP{p53_ctail_cargo}");
    let mut q1 = ConstructAuditQuery::new(&gst_p53_ctail);
    q1.include_rescue = true;
    q1.detail = AuditDetailLevel::Full;
    let rep1 = svc.audit_construct(&q1).expect("gst-p53-ctail");
    assert!(
        check_report_coherence(&rep1).is_empty(),
        "GST-HRV3C-p53DBD coherence violations: {:?}",
        check_report_coherence(&rep1)
    );
    let ch1 = &rep1.chains[0];
    let crop1 = ch1.soluble_core_crop.as_ref().expect("crop");
    assert!(crop1.crop_applied, "C-tail overhang must trigger crop");
    let rec1 = crop1.recommended_span.expect("rec span");
    assert_eq!(rec1.start_1based(), 1);
    assert_eq!(crop1.trimmed_n_term_residues, 0);
    assert!(crop1.trimmed_c_term_residues > 0);
    assert_eq!(
        rec1.len()
            + usize::from(crop1.trimmed_n_term_residues)
            + usize::from(crop1.trimmed_c_term_residues),
        gst_p53_ctail.len()
    );
    let wt_crop1 = ch1
        .recommended_variants
        .iter()
        .find(|v| v.variant_id == "wt_cropped_core")
        .expect("wt_cropped_core");
    assert_eq!(wt_crop1.crop_span, rec1);
    assert!(
        wt_crop1
            .sequence
            .as_deref()
            .is_some_and(|s| s.starts_with(CANONICAL_GST))
    );
    let mat1 = wt_crop1
        .mature_span
        .expect("wt_cropped_core must report post-cleavage mature_span");
    assert!(
        mat1.start_1based() > u16::try_from(CANONICAL_GST.len()).unwrap()
            && mat1.end_1based() == rec1.end_1based()
    );
    if let Some(ref pc) = rep1.post_crop {
        assert!(
            !pc.issues
                .iter()
                .any(|i| i.code == AuditDiagnosticCode::MissingInitiatorMet),
            "Post-crop must NOT trigger MISSING_INITIATOR_MET when GST-HRV3C is retained"
        );
    }

    // 2. C-term fusion (`N-IDR overhang + p53DBD + TEV + GST`): preserves C-term TEV-GST!
    let ntail_p53_gst = format!("{ntail_p53_cargo}ENLYFQS{CANONICAL_GST}");
    let rep2 = svc
        .audit_construct(&ConstructAuditQuery::new(&ntail_p53_gst))
        .expect("ntail-p53-gst");
    assert!(
        check_report_coherence(&rep2).is_empty(),
        "C-term fusion crop coherence violations: {:?}",
        check_report_coherence(&rep2)
    );
    let crop2 = rep2.chains[0].soluble_core_crop.as_ref().expect("crop2");
    assert!(
        crop2.crop_applied,
        "N-IDR overhang before Cargo-TEV-GST must trigger crop"
    );
    let rec2 = crop2.recommended_span.expect("rec2");
    assert_eq!(usize::from(rec2.end_1based()), ntail_p53_gst.len());
    assert_eq!(crop2.trimmed_c_term_residues, 0);
    assert!(crop2.trimmed_n_term_residues > 0);
}

#[test]
fn rw10_cloneable_fusion_crops_drop_overhang_excised_and_misordered_n_tags() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let nidr_lowsol_cargo = format!("{TERMINAL_IDR_OVERHANG_56}{LOW_SOL_CARGO}");
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID P53_FAM\nP53_DBD {P53_DBD_CORE}\n//\n# STOCKHOLM 1.0\n#=GF ID LOWSOL_IDR\nLOWSOL_NT {nidr_lowsol_cargo}\n//\n"
    );
    let (_, p3d_lowsol) = build_wave6_p3d_vault_chain(
        "LOWSOL_NT",
        &nidr_lowsol_cargo,
        (TERMINAL_IDR_OVERHANG_56.len() + 1)..=nidr_lowsol_cargo.len(),
        (0, u16::try_from(nidr_lowsol_cargo.len()).expect("len")),
    );
    let svc = build_test_service(tmp.path(), &sto, vec![p3d_lowsol]);

    // 1. N-overhang enhancer-excising crop (`GST-HRV3C + 56-aa N-IDR + LowSolCargo`):
    //    Cargo N-trim drops GST cleanly; post_crop legitimately emits Warning without tripping COH-TAG-SOL-1!
    let gst_nidr_lowsol = format!("{CANONICAL_GST}LEVLFQGP{nidr_lowsol_cargo}");
    let rep3 = svc
        .audit_construct(&ConstructAuditQuery::new(&gst_nidr_lowsol))
        .expect("gst-nidr-lowsol");
    assert!(
        check_report_coherence(&rep3).is_empty(),
        "Enhancer-excising N-overhang crop failed coherence: {:?}",
        check_report_coherence(&rep3)
    );
    let crop3 = rep3.chains[0].soluble_core_crop.as_ref().expect("crop3");
    assert!(
        crop3.crop_applied,
        "56-aa N-IDR between GST-HRV3C and LowSolCargo must trigger crop"
    );
    let rec3 = crop3.recommended_span.expect("rec3");
    assert!(usize::from(rec3.start_1based()) > CANONICAL_GST.len());
    assert_eq!(crop3.trimmed_n_term_residues, rec3.start_1based() - 1);

    // 2. Misordered `MBP-TEV-SP-p53DBD`: misordered SP behind N-fusion MUST drop MBP-TEV!
    let sp20 = "MYRMQLLSCIALSLALVTNS";
    let sp_p53_ctail = format!("{sp20}{P53_DBD_CORE}{TERMINAL_IDR_OVERHANG_56}");
    let sto_sp = format!("# STOCKHOLM 1.0\n#=GF ID SP_P53\nSP_P53_WT {sp_p53_ctail}\n//\n");
    let (_, p3d_sp) = build_wave6_p3d_vault_chain(
        "SP_P53_WT",
        &sp_p53_ctail,
        (sp20.len() + 1)..=(sp20.len() + P53_DBD_CORE.len()),
        (0, u16::try_from(sp_p53_ctail.len()).expect("len")),
    );
    let tmp_sp = tempfile::tempdir().expect("tempdir");
    let svc_sp = build_test_service(tmp_sp.path(), &sto_sp, vec![p3d_sp]);
    let mbp_sp_p53 = format!("M{CANONICAL_MBP}ENLYFQS{sp_p53_ctail}");
    let mut q4 = ConstructAuditQuery::new(&mbp_sp_p53);
    q4.intent = ConstructCompartmentIntent::Secreted;
    let rep4 = svc_sp.audit_construct(&q4).expect("mbp-sp-p53");
    assert!(check_report_coherence(&rep4).is_empty());
    let crop4 = rep4.chains[0].soluble_core_crop.as_ref().expect("crop4");
    assert!(
        crop4.crop_applied,
        "Misordered SP + C-tail behind MBP-TEV must trigger crop"
    );
    let rec4 = crop4.recommended_span.expect("rec4");
    assert!(usize::from(rec4.start_1based()) > CANONICAL_MBP.len());
}

#[test]
fn rw3_audit_construct_batch_panel_with_tagged_primary_parent() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // 100-aa KRAS-like core (aa 1..80 folded + aa 81..100 C-terminal IDR tail)
    let kras_core =
        "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLC";
    let kras_tail = "GSGPSSGPSSGPSSGPSSGS";
    let wt_str = format!("{kras_core}{kras_tail}");
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID KRAS_TEST\nKRAS_WT {wt_str}\n");
    for i in 0..30 {
        let mut bytes = wt_str.as_bytes().to_vec();
        let pos = 30 + (i % 15);
        bytes[pos] = b"AILV"[i % 4];
        let s = String::from_utf8(bytes).expect("utf8");
        let _ = writeln!(sto, "HOM_{i} {s}");
    }
    sto.push_str("//\n");
    let svc = build_test_service(tmp.path(), &sto, Vec::new());

    // Submit a TAGGED primary parent (`His6-TEV-KRAS(2..100)`) alongside batch panel!
    let tagged_wt = format!("MGSSHHHHHHSSGENLYFQS{}", &wt_str[1..]);
    let mut g12d = wt_str.as_bytes().to_vec();
    g12d[11] = b'D';
    let g12d_str = String::from_utf8(g12d).expect("utf8");
    let batch = vec![
        format!(">wt\n{wt_str}"),
        format!(">his6_tev_wt\n{tagged_wt}"),
        format!(">idr_trunc\n{kras_core}"),
        format!(">g12d\n{g12d_str}"),
    ];
    let mut query = ConstructAuditQuery::new(&tagged_wt);
    query.batch_construct_seqs = Some(&batch);
    let report = svc.audit_construct(&query).expect("audit batch");
    assert!(
        check_report_coherence(&report).is_empty(),
        "coherence violations: {:?}",
        check_report_coherence(&report)
    );
    let lb = report
        .batch_leaderboard
        .as_ref()
        .expect("batch leaderboard");
    let by = |name: &str| {
        lb.iter()
            .find(|e| e.construct_label == name)
            .expect("batch entry")
    };
    let r_wt = by("wt");
    let r_tag = by("his6_tev_wt");
    let r_idr = by("idr_trunc");
    let r_g12d = by("g12d");

    assert_eq!(r_tag.ranking_mode, BatchRankingMode::ParentAnchored);
    assert!(
        (r_tag.composite_score - r_wt.composite_score).abs() < 1e-4,
        "Tagged primary parent ({}) must tie untagged WT ({})",
        r_tag.composite_score,
        r_wt.composite_score
    );
    assert_eq!(r_tag.top_defect, "WT");
    assert_eq!(
        r_idr.effect_class,
        Some(MutationalEffectClass::NearlyNeutral)
    );
    assert!(
        r_idr.composite_score > r_g12d.composite_score,
        "C-IDR truncation ({}) must outrank deleterious G12D ({})",
        r_idr.composite_score,
        r_g12d.composite_score
    );
}

#[test]
fn rw13_heterotagged_homodimer_permutation_invariance_and_true_paralog_separation() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut paralog = CANONICAL_EGFP.as_bytes().to_vec();
    for i in (10..200).step_by(8) {
        paralog[i] = if paralog[i] == b'A' { b'L' } else { b'A' };
    }
    let paralog_str = String::from_utf8(paralog).expect("utf8");
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID GFP_FAM\nGFP_WT {CANONICAL_EGFP}\nGFP_PARALOG {paralog_str}\n//\n"
    );
    // Single-copy experimental PDB template `1GFL_A` — would trigger PARALOGOUS_SUBUNIT_COMPETITION
    // if two heterotagged copies of the same cargo were mistakenly treated as distinct paralogs!
    let gfp_len_u16 = u16::try_from(CANONICAL_EGFP.len()).expect("len");
    let (_, mut p3d_chain) = build_wave6_p3d_vault_chain(
        "1GFL_A",
        CANONICAL_EGFP,
        1..=CANONICAL_EGFP.len(),
        (0, gfp_len_u16),
    );
    p3d_chain.source = pvault_core::types::StructureSource::WwPdb;
    let svc = build_test_service(tmp.path(), &sto, vec![p3d_chain]);

    // 1. 1-aa Met1-delta heterotagged homodimer (`His6-TEV-GFP(2..238)` + `StrepII-GFP(1..238)`),
    //    tested in BOTH `[A, B]` and `[B, A]` orders!
    let chain_a = format!("MGSSHHHHHHSSGENLYFQS{}", &CANONICAL_EGFP[1..]);
    let chain_b = format!("MWSHPQFEKGGGS{CANONICAL_EGFP}");
    let fasta_ab = format!(">ChainA_His6TEV\n{chain_a}\n>ChainB_StrepII\n{chain_b}\n");
    let fasta_ba = format!(">ChainB_StrepII\n{chain_b}\n>ChainA_His6TEV\n{chain_a}\n");

    let rep_ab = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_ab))
        .expect("ab");
    let rep_ba = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_ba))
        .expect("ba");

    for (label, rep) in [("AB", &rep_ab), ("BA", &rep_ba)] {
        assert!(
            check_report_coherence(rep).is_empty(),
            "{label} coherence violations: {:?}",
            check_report_coherence(rep)
        );
        assert_eq!(rep.chains.len(), 2);
        // Distinct expressed constructs MUST NOT collapse via `identical_to_chain_id`.
        assert_eq!(rep.chains[0].identical_to_chain_id, None);
        assert_eq!(rep.chains[1].identical_to_chain_id, None);
        assert_ne!(rep.chains[0].seq_len, rep.chains[1].seq_len);
        // Zero false `PARALOGOUS_SUBUNIT_COMPETITION`!
        assert!(
            !rep.issues
                .iter()
                .any(|i| i.code == AuditDiagnosticCode::ParalogousSubunitCompetition),
            "{label}: heterotagged homodimer must NOT emit PARALOGOUS_SUBUNIT_COMPETITION: {:?}",
            rep.issues
        );
        // Both subunits must resolve the same 3D primary template symmetrically.
        assert_eq!(
            rep.chains[0].primary_template, rep.chains[1].primary_template,
            "{label}: symmetric primary_template expected"
        );
    }
    assert_eq!(rep_ab.novelty_status, rep_ba.novelty_status);

    // 2. Equal-offset distinct N-tags (`StrepII-GFP` + `FLAG-GFP`) and C-tags (`GFP-His6` + `GFP-StrepII`):
    //    No eval-frame spine corruption and zero false PARALOGOUS_SUBUNIT_COMPETITION.
    let strep_gfp = format!("MWSHPQFEK{CANONICAL_EGFP}");
    let flag_gfp = format!("MDYKDDDDK{CANONICAL_EGFP}");
    let rep_eq_n = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">StrepGFP\n{strep_gfp}\n>FlagGFP\n{flag_gfp}\n"
        )))
        .expect("eq_n");
    assert!(check_report_coherence(&rep_eq_n).is_empty());
    assert_eq!(rep_eq_n.chains[0].identical_to_chain_id, None);
    assert_eq!(rep_eq_n.chains[1].identical_to_chain_id, None);
    assert!(
        !rep_eq_n
            .issues
            .iter()
            .any(|i| i.code == AuditDiagnosticCode::ParalogousSubunitCompetition)
    );

    let gfp_his = format!("{CANONICAL_EGFP}HHHHHH");
    let gfp_strep = format!("{CANONICAL_EGFP}WSHPQFEK");
    let rep_ctag = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">GFPHis\n{gfp_his}\n>GFPStrep\n{gfp_strep}\n"
        )))
        .expect("ctag");
    assert!(check_report_coherence(&rep_ctag).is_empty());
    assert_eq!(rep_ctag.chains[0].identical_to_chain_id, None);
    assert_eq!(rep_ctag.chains[1].identical_to_chain_id, None);
    assert!(
        !rep_ctag
            .issues
            .iter()
            .any(|i| i.code == AuditDiagnosticCode::ParalogousSubunitCompetition)
    );

    // 3. True competing paralogs (`GFP_WT` + `GFP_PARALOG`) on single-copy template `1GFL_A`
    //    MUST still emit `PARALOGOUS_SUBUNIT_COMPETITION`.
    let rep_paralog = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">GFP_WT\n{CANONICAL_EGFP}\n>GFP_PARALOG\n{paralog_str}\n"
        )))
        .expect("paralog");
    assert!(
        rep_paralog
            .issues
            .iter()
            .any(|i| i.code == AuditDiagnosticCode::ParalogousSubunitCompetition),
        "True competing paralogs on single-copy template MUST still emit PARALOGOUS_SUBUNIT_COMPETITION: {:?}",
        rep_paralog.issues
    );
}
