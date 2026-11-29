//! Regression tests for Wave 1B (`w1b-ingress-bom-3letter-batch`):
//! - `SYN-1`: Leading UTF-8 BOM (`\u{feff}`) stripping across FASTA/raw/parent/batch parsers.
//! - `SYN-2`: Fail-closed 3-letter IUPAC amino-acid notation detection without gapped 1-letter FP.
//! - `SYN-3`: Stage-0 batch FASTA record validation & unanchored rank-1 `divergent_ortholog` `"ANCHOR"`.
//! - `SYN-6`: Explicit `--parent` mismatch & 0-aligned/0-mutable `--dms-window` warning escalation.
//! - `RW-14`: `AuditDetailLevel::Summary` compaction of `report.dna` preserving QC & hazard spans.

use super::super::*;
use super::fixtures::cspan;
use pvault_core::biophysics::ConstructPreFlightStatus;
use pvault_core::dna::{DnaInputMode, DnaTranslTable};
use pvault_core::epistasis::{BatchRankingMode, parse_batch_fasta_constructs};
use pvault_core::types::{ClusterId, TopologyMode};
use pvault_query::reader::{ClusterSelector, VaultReader};
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::fmt::Write as _;
use std::io::Cursor;
use std::sync::Arc;

const CANONICAL_CAH2_260: &str = concat!(
    "MSHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRIL",
    "NNGHAFNVEFDDSQDKAVLKGGPLDGTYRLIQFHFHWGSLDGQGSEHTVDKKKYAAELHL",
    "VHWNTKYGDFGKAVQQPDGLAVLGIFLKVGSAKPGLQKVVDVLDSIKTKGKSADFTNFDP",
    "RGLLPESLDYWTYPGSLTTPPLLECVTWIVLKEPISVSSEQVLKFRKLNFNGEGEPEELM",
    "VDNWRPAQPLKNRQIKASFK"
);

const CANONICAL_KRAS_166: &str = concat!(
    "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAG",
    "QEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHQYREQIKRVKDSDDVPMVLVGNKCDL",
    "AARTVESRQAQDLARSYGIPYIETSAKTRQGVEDAFYTLVREIRQH"
);

const CANONICAL_GFP_238: &str = concat!(
    "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTL",
    "VTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLV",
    "NRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLAD",
    "HYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK"
);

const TRXA_108: &str = concat!(
    "SDKIIHLTDDSFDTDVLKADGAILVDFWAEWCGPCKMIAPILDEIADEYQGKLTVAKLNI",
    "DQNPGTAPKYGIRGIPTLLLFKNGEVAATKVGALSKGQLKEFLDANLA"
);

fn build_sto_vault_service(dir: &std::path::Path, sto: &str) -> VaultService<LocalMmapStorage> {
    let vault_path = dir.join("w1b_test.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse stockholm");
    writer.finish(&vault_path).expect("finish vault");
    let storage = LocalMmapStorage::open(&vault_path).expect("open storage");
    let reader = VaultReader::open(storage).expect("open reader");
    VaultService::new(Arc::new(reader))
}

fn build_deep_cluster_sto(
    fam_id: &str,
    acc: &str,
    centroid: &str,
    locked_cols0: &[usize],
    extra_rows: usize,
) -> String {
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID {fam_id}\n{acc} {centroid}\n");
    let bytes = centroid.as_bytes();
    let alts = *b"ASTNQDEKRV";
    for r in 0..extra_rows {
        let mut row = bytes.to_vec();
        for (i, slot) in row.iter_mut().enumerate() {
            if locked_cols0.contains(&i) {
                continue;
            }
            if (i + r * 3) % 4 == 0 {
                let pick = alts[(r + i) % alts.len()];
                if pick != *slot {
                    *slot = pick;
                }
            }
        }
        let s = std::str::from_utf8(&row).expect("ascii");
        let _ = writeln!(sto, "{fam_id}_M{r:03} {s}");
    }
    sto.push_str("//\n");
    sto
}

fn mutate_fraction(seq: &str, step: usize) -> String {
    let mut out = seq.as_bytes().to_vec();
    for (i, slot) in out.iter_mut().enumerate() {
        if i % step == 0 {
            *slot = if *slot == b'A' { b'S' } else { b'A' };
        }
    }
    String::from_utf8(out).expect("ascii")
}

#[test]
fn syn1_utf8_bom_fasta_and_parent_parity() {
    assert_eq!(CANONICAL_CAH2_260.len(), 260);
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = build_deep_cluster_sto("CAH2_FAM", "P00918", CANONICAL_CAH2_260, &[93, 95, 118], 24);
    let svc = build_sto_vault_service(tmp.path(), &sto);

    let plain_fasta = format!(">α-CAH2 🧪\n{CANONICAL_CAH2_260}\n");
    let bom_fasta = format!("\u{feff}>α-CAH2 🧪\n{CANONICAL_CAH2_260}\n");
    let after_gt_bom_fasta = format!(">\u{feff}α-CAH2 🧪\n{CANONICAL_CAH2_260}\n");
    let multi_bom_fasta = format!("  \u{feff}\u{feff} >α-CAH2 🧪\n\u{feff}{CANONICAL_CAH2_260}\n");

    let rep_plain = svc
        .audit_construct(&ConstructAuditQuery::new(&plain_fasta))
        .expect("plain CAH2 audit");
    let rep_bom = svc
        .audit_construct(&ConstructAuditQuery::new(&bom_fasta))
        .expect("BOM CAH2 audit");
    let rep_after_gt_bom = svc
        .audit_construct(&ConstructAuditQuery::new(&after_gt_bom_fasta))
        .expect("post-> BOM CAH2 audit");
    let rep_multi = svc
        .audit_construct(&ConstructAuditQuery::new(&multi_bom_fasta))
        .expect("multi-BOM CAH2 audit");

    for (tag, rep) in [
        ("single BOM", &rep_bom),
        ("post-> BOM", &rep_after_gt_bom),
        ("multi BOM", &rep_multi),
    ] {
        assert_eq!(rep.chains.len(), 1, "{tag}: expected 1 chain");
        assert_eq!(
            rep.chains[0].seq_len, 260,
            "{tag}: no header letters prepended"
        );
        assert_eq!(rep.chains[0].header, rep_plain.chains[0].header);
        assert_eq!(rep.chains[0].header, "α-CAH2");
        assert_eq!(rep.status, rep_plain.status);
        assert_eq!(rep.issues, rep_plain.issues);
        assert!(check_report_coherence(rep).is_empty());
    }

    // BOM-prefixed `--parent` FASTA resolves identically to plain `--parent` FASTA.
    let mut mut_cah2 = CANONICAL_CAH2_260.as_bytes().to_vec();
    mut_cah2[20] = b'A';
    let mut_fasta = format!(
        ">CAH2_mut\n{}\n",
        std::str::from_utf8(&mut_cah2).expect("utf8")
    );
    let bom_parent = format!("\u{feff}>WT_CAH2\n{CANONICAL_CAH2_260}\n");
    let mut q_parent = ConstructAuditQuery::new(&mut_fasta);
    q_parent.parent = Some(&bom_parent);
    q_parent.include_epistasis = true;
    let rep_parent = svc.audit_construct(&q_parent).expect("BOM parent audit");
    let fit = rep_parent.chains[0]
        .construct_fitness
        .as_ref()
        .expect("BOM parent fitness");
    assert_eq!(fit.mutated_positions, 1);
    assert_eq!(fit.reference_accession.as_deref(), Some("WT_CAH2"));
}

#[test]
fn syn2_three_letter_iupac_fail_closed_and_gapped_1letter_preserved() {
    let three_letter_cases = [
        "Met-Ser-His-His-Trp-Gly-Tyr-Gly-Lys-His-Asn-Gly-Pro-Glu-His-Trp-His-Lys-Asp-Phe",
        "MET-SER-HIS-HIS-TRP-GLY",
        "met-ser-his-his-trp-gly",
        "Met Ser His His Trp Gly",
        "Ala, Arg, Asn, Asp, Cys, Gln",
        "H-Ala-Gly-Ser-Val-OH",
        "Met-Ser-Sec-Pyl-Asx-Glx-Xaa-Ter",
        ">my_cah2\nMet-Ser-His-His-Trp-Gly-Pro-Glu-His-Trp",
        ">wrapped_three\nMet-Ser-His-His-\nTrp-Gly-Tyr-Gly",
    ];
    for raw in three_letter_cases {
        let parsed = parse_audit_chains_tolerant(raw);
        assert!(
            parsed.chains.is_empty(),
            "3-letter input must fail closed with 0 chains: {raw:?}"
        );
        let invalid_issue = parsed
            .issues
            .iter()
            .find(|i| i.code == AuditDiagnosticCode::InvalidSequenceInput)
            .unwrap_or_else(|| {
                panic!(
                    "expected INVALID_SEQUENCE_INPUT for {raw:?}, got {:?}",
                    parsed.issues
                )
            });
        assert_eq!(invalid_issue.severity, AuditIssueSeverity::Error);
        assert!(
            invalid_issue.message.contains("3-letter"),
            "expected 3-letter explanation in message: {}",
            invalid_issue.message
        );
        assert!(
            invalid_issue
                .remediation
                .as_deref()
                .is_some_and(|r| r.contains("1-letter")),
            "expected 1-letter remediation hint: {:?}",
            invalid_issue.remediation
        );
        assert!(
            !parsed.issues.iter().any(|i| matches!(
                i.code,
                AuditDiagnosticCode::PyrrolysineUagRecodingRisk
                    | AuditDiagnosticCode::SelenocysteineUgaStopRisk
            )),
            "3-letter input must never emit false Pyl/Sec warnings: {:?}",
            parsed.issues
        );
    }

    // Negative controls: gapped 1-letter alignments & short <4 token inputs must NOT be rejected.
    let valid_1letter_cases = [
        ("ACDEF---GHIKL", 10),
        ("MSHH---WGYGKH---NGPEHWH", 17),
        (">gapped_msa\nACDEF---GHIKL-MNPQR-STVWY", 20),
        ("ALA-GLY-SER", 9),
        ("ALA-GLY-SER-VAL-MKTAYIAKQRQISF", 26),
    ];
    for (raw, expected_len) in valid_1letter_cases {
        let parsed = parse_audit_chains_tolerant(raw);
        assert_eq!(
            parsed.chains.len(),
            1,
            "valid 1-letter input must parse cleanly: {raw:?}, issues={:?}",
            parsed.issues
        );
        assert_eq!(parsed.chains[0].residues.len(), expected_len);
        assert!(
            !parsed
                .issues
                .iter()
                .any(|i| i.code == AuditDiagnosticCode::InvalidSequenceInput),
            "valid 1-letter input must never emit INVALID_SEQUENCE_INPUT: {raw:?}"
        );
    }
}

#[test]
fn syn3_batch_stage0_validation_emits_warnings_and_ranks_outliers_last() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = build_deep_cluster_sto("KRAS_FAM", "P01116", CANONICAL_KRAS_166, &[11, 12, 15], 24);
    let svc = build_sto_vault_service(tmp.path(), &sto);

    let mut kras_g12d = CANONICAL_KRAS_166.as_bytes().to_vec();
    kras_g12d[11] = b'D';
    let kras_g12d = std::str::from_utf8(&kras_g12d).expect("ascii").to_owned();

    let batch_fasta = format!(
        "\u{feff}>empty_one\n>prose\nhello world protein\n>acc\nP00918\n>three\nMet-Ser-His-His-Trp-Gly\n>kras_wt\n{CANONICAL_KRAS_166}\n>kras_g12d\n{kras_g12d}\n"
    );
    let batch_entries = parse_batch_fasta_constructs(&batch_fasta).expect("parse batch fasta");
    assert_eq!(batch_entries.len(), 6, "empty_one must be preserved");

    let mut q_cold = ConstructAuditQuery::new("");
    q_cold.batch_construct_seqs = Some(&batch_entries);
    let rep_cold = svc
        .audit_construct(&q_cold)
        .expect("cold mixed batch audit");
    assert!(
        rep_cold.issues.iter().any(|i| {
            i.code == AuditDiagnosticCode::EmptySequence
                && i.severity == AuditIssueSeverity::Warning
        }),
        "cold batch must preserve EMPTY_SEQUENCE warning: {:?}",
        rep_cold.issues
    );
    let invalid_warnings = rep_cold
        .issues
        .iter()
        .filter(|i| {
            i.code == AuditDiagnosticCode::InvalidSequenceInput
                && i.severity == AuditIssueSeverity::Warning
        })
        .count();
    assert_eq!(
        invalid_warnings, 3,
        "prose + accession + 3-letter must emit 3 INVALID_SEQUENCE_INPUT warnings: {:?}",
        rep_cold.issues
    );
    assert!(
        !rep_cold
            .issues
            .iter()
            .any(|i| i.code == AuditDiagnosticCode::BatchHeterogeneousFamiliesWarn),
        "EMPTY_SEQUENCE and INVALID_SEQUENCE_INPUT must not trigger BATCH_HETEROGENEOUS_FAMILIES_WARN"
    );

    let lb = rep_cold
        .batch_leaderboard
        .as_ref()
        .expect("batch leaderboard");
    assert_eq!(lb.len(), 6);
    assert!(
        lb[0].construct_label == "kras_wt" || lb[0].construct_label == "kras_g12d",
        "rank 1 must be a valid protein, got {:?}",
        lb[0]
    );
    assert!(!lb[0].is_unaligned_outlier && !lb[1].is_unaligned_outlier);
    for bad_lbl in ["prose", "acc", "three"] {
        let row = lb
            .iter()
            .find(|e| e.construct_label == bad_lbl)
            .expect("invalid entry in leaderboard");
        assert!(row.is_unaligned_outlier);
        assert_eq!(row.top_defect, "INVALID_SEQUENCE_INPUT");
        assert_eq!(row.mutated_sites, 0);
        assert!(row.composite_score.abs() < 1e-6);
        assert!(row.rank >= 3);
    }
    let empty_row = lb
        .iter()
        .find(|e| e.construct_label == "empty_one")
        .expect("empty entry in leaderboard");
    assert!(empty_row.is_unaligned_outlier);
    assert_eq!(empty_row.top_defect, "EMPTY_SEQUENCE");
    assert!(check_report_coherence(&rep_cold).is_empty());
}

#[test]
fn syn3_unanchored_rank1_self_anchored_divergent_ortholog_shows_anchor() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = build_deep_cluster_sto("KRAS_FAM", "P01116", CANONICAL_KRAS_166, &[11, 12, 15], 24);
    let svc = build_sto_vault_service(tmp.path(), &sto);

    let mut kras_g12d = CANONICAL_KRAS_166.as_bytes().to_vec();
    kras_g12d[11] = b'D';
    let kras_g12d = std::str::from_utf8(&kras_g12d).expect("ascii").to_owned();

    let hetero_batch = vec![
        format!("unrelated_gfp:{CANONICAL_GFP_238}"),
        format!("kras_g12d:{kras_g12d}"),
    ];
    let mut q_hetero = ConstructAuditQuery::new("");
    q_hetero.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    q_hetero.batch_construct_seqs = Some(&hetero_batch);
    let rep_hetero = svc
        .audit_construct(&q_hetero)
        .expect("unanchored hetero batch");
    let h_lb = rep_hetero
        .batch_leaderboard
        .as_ref()
        .expect("hetero leaderboard");
    let rank1 = &h_lb[0];
    assert_eq!(rank1.construct_label, "kras_g12d");
    assert_eq!(rank1.rank, 1);
    assert_eq!(rank1.ranking_mode, BatchRankingMode::DivergentOrtholog);
    assert!(rank1.composite_score.abs() <= 1e-6);
    assert_eq!(
        rank1.top_defect, "ANCHOR",
        "self-anchored rank-1 divergent_ortholog must display ANCHOR, got '{}'",
        rank1.top_defect
    );
    assert!(
        rep_hetero
            .issues
            .iter()
            .any(|i| i.code == AuditDiagnosticCode::BatchHeterogeneousFamiliesWarn),
        "unrelated GFP outlier must still emit BATCH_HETEROGENEOUS_FAMILIES_WARN"
    );
    assert!(check_report_coherence(&rep_hetero).is_empty());
}

#[test]
fn syn6_explicit_parent_mismatch_escalates_monotonically_across_clade_depth() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto_deep = build_deep_cluster_sto("KRAS_FAM", "P01116", CANONICAL_KRAS_166, &[11, 12], 24);
    let svc_deep = build_sto_vault_service(tmp.path(), &sto_deep);

    let kras_fasta = format!(">KRAS_WT\n{CANONICAL_KRAS_166}\n");
    let gfp_parent = format!(">GFP_PARENT\n{CANONICAL_GFP_238}\n");
    let mut q_unrel = ConstructAuditQuery::new(&kras_fasta);
    q_unrel.parent = Some(&gfp_parent);
    q_unrel.include_epistasis = true;
    let rep_unrel = svc_deep
        .audit_construct(&q_unrel)
        .expect("unrelated parent audit");
    assert_eq!(rep_unrel.status, ConstructPreFlightStatus::Warning);
    let parent_warn = rep_unrel
        .issues
        .iter()
        .find(|i| {
            i.code == AuditDiagnosticCode::EpistasisFitnessSkipped
                && i.severity == AuditIssueSeverity::Warning
        })
        .expect("explicit unrelated --parent must emit Warning EpistasisFitnessSkipped");
    assert!(parent_warn.remediation.is_some());
    assert!(check_report_coherence(&rep_unrel).is_empty());

    // Homodimer with explicit unrelated `--parent`: single canonical Warning (no copy dup).
    let homodimer_fasta = format!(">K1\n{CANONICAL_KRAS_166}\n>K2\n{CANONICAL_KRAS_166}\n");
    let mut q_hom = ConstructAuditQuery::new(&homodimer_fasta);
    q_hom.parent = Some(&gfp_parent);
    q_hom.include_epistasis = true;
    let rep_hom = svc_deep.audit_construct(&q_hom).expect("homodimer parent");
    let hom_warns = rep_hom
        .issues
        .iter()
        .filter(|i| {
            i.code == AuditDiagnosticCode::EpistasisFitnessSkipped
                && i.severity == AuditIssueSeverity::Warning
        })
        .count();
    assert_eq!(hom_warns, 1, "homomer must emit 1 canonical parent warning");
    assert!(check_report_coherence(&rep_hom).is_empty());

    // Divergent-homolog `--parent` (~75% identity in [30%, 90%)) escalates monotonically across
    // deep cluster, singleton/shallow clade, AND orphan query.
    let div_kras_parent = format!(">KRAS_DIV75\n{}\n", mutate_fraction(CANONICAL_KRAS_166, 4));
    let mut q_div = ConstructAuditQuery::new(&kras_fasta);
    q_div.parent = Some(&div_kras_parent);
    q_div.include_epistasis = true;
    let rep_div_deep = svc_deep.audit_construct(&q_div).expect("div75 deep");
    assert!(rep_div_deep.issues.iter().any(|i| {
        i.code == AuditDiagnosticCode::EpistasisFitnessSkipped
            && i.severity == AuditIssueSeverity::Warning
    }));

    let tmp_shallow = tempfile::tempdir().expect("tempdir");
    let sto_singleton =
        format!("# STOCKHOLM 1.0\n#=GF ID KRAS_SOLO\nP01116 {CANONICAL_KRAS_166}\n//\n");
    let svc_shallow = build_sto_vault_service(tmp_shallow.path(), &sto_singleton);
    let rep_div_shallow = svc_shallow.audit_construct(&q_div).expect("div75 shallow");
    assert!(rep_div_shallow.issues.iter().any(|i| {
        i.code == AuditDiagnosticCode::EpistasisFitnessSkipped
            && i.severity == AuditIssueSeverity::Warning
    }));

    let hom_kras_parent = format!(">KRAS_WT_PARENT\n{CANONICAL_KRAS_166}\n");
    let mut q_hom_shallow = ConstructAuditQuery::new(&kras_fasta);
    q_hom_shallow.parent = Some(&hom_kras_parent);
    q_hom_shallow.include_epistasis = true;
    let rep_hom_shallow = svc_shallow
        .audit_construct(&q_hom_shallow)
        .expect("homologous shallow");
    assert!(
        !rep_hom_shallow
            .issues
            .iter()
            .any(|i| i.code == AuditDiagnosticCode::EpistasisFitnessSkipped)
    );

    let gfp_fasta = format!(">ORPHAN_GFP\n{CANONICAL_GFP_238}\n");
    let mut q_orphan = ConstructAuditQuery::new(&gfp_fasta);
    q_orphan.parent = Some(&hom_kras_parent);
    let rep_orphan = svc_deep.audit_construct(&q_orphan).expect("orphan parent");
    assert!(rep_orphan.issues.iter().any(|i| {
        i.code == AuditDiagnosticCode::EpistasisFitnessSkipped
            && i.severity == AuditIssueSeverity::Warning
    }));

    let div_kras_fasta = format!(">KRAS_ORTHO\n{}\n", mutate_fraction(CANONICAL_KRAS_166, 5));
    let rep_unanchored = svc_deep
        .audit_construct(&ConstructAuditQuery::new(&div_kras_fasta))
        .expect("unanchored ortho");
    assert!(
        !rep_unanchored
            .issues
            .iter()
            .any(|i| i.code == AuditDiagnosticCode::EpistasisFitnessSkipped)
    );
    assert!(
        rep_unanchored
            .checks
            .skipped
            .iter()
            .any(|s| s.code == AuditDiagnosticCode::EpistasisFitnessSkipped)
    );
}

#[test]
fn syn6_explicit_tag_dms_window_escalates_to_warning() {
    let tmp_trxa = tempfile::tempdir().expect("tempdir");
    let sto_trxa =
        build_deep_cluster_sto("TRXA_FAM", "P0AA25", TRXA_108, &[31, 32, 33, 34, 35], 24);
    let svc_trxa = build_sto_vault_service(tmp_trxa.path(), &sto_trxa);
    let tagged_trxa = format!(">His6_TEV_TrxA\nMGSSHHHHHHSSGENLYFQG{TRXA_108}\n");

    let mut q_tag_dms = ConstructAuditQuery::new(&tagged_trxa);
    q_tag_dms.dms_span = Some(cspan(1, 20));
    let rep_tag_dms = svc_trxa
        .audit_construct(&q_tag_dms)
        .expect("100%-in-tag DMS audit");
    assert_eq!(rep_tag_dms.status, ConstructPreFlightStatus::Warning);
    let dms_warn = rep_tag_dms
        .issues
        .iter()
        .find(|i| {
            i.code == AuditDiagnosticCode::DmsWindowUnaligned
                && i.severity == AuditIssueSeverity::Warning
        })
        .expect("100%-in-tag --dms-window must emit Warning DmsWindowUnaligned");
    assert!(dms_warn.remediation.is_some());
    assert!(check_report_coherence(&rep_tag_dms).is_empty());

    let mut q_core_dms = ConstructAuditQuery::new(&tagged_trxa);
    q_core_dms.dms_span = Some(cspan(25, 40));
    let rep_core_dms = svc_trxa
        .audit_construct(&q_core_dms)
        .expect("core DMS audit");
    assert!(
        !rep_core_dms
            .issues
            .iter()
            .any(|i| i.code == AuditDiagnosticCode::DmsWindowUnaligned)
    );
}

#[test]
fn syn6_short_motif_overlap_unrelated_parent_emits_truthful_overlap_warning() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Vault only contains TrxA so the GFP-motif chimera is an orphan (`NoCluster`).
    let sto_trxa =
        build_deep_cluster_sto("TRXA_FAM", "P0AA25", TRXA_108, &[31, 32, 33, 34, 35], 24);
    let svc = build_sto_vault_service(tmp.path(), &sto_trxa);

    // 15-aa identical shared epitope embedded between strongly negatively scoring flanks so
    // glocal/local alignment matches ONLY the 15-aa motif (`aligned == 15 < 25`, `pct_id == 100%`).
    let shared_motif = "WKHDPYFTNMGQRLV";
    let flank_q = "WWWWWWWWWW".repeat(8);
    let flank_p = "DDDDDDDDDD".repeat(9);
    let orphan_query = format!(">CHIMERA_Q\n{flank_q}{shared_motif}{flank_q}\n");
    let unrelated_parent = format!(">UNREL_P\n{flank_p}{shared_motif}{flank_p}\n");

    let mut q = ConstructAuditQuery::new(&orphan_query);
    q.parent = Some(&unrelated_parent);
    let rep = svc.audit_construct(&q).expect("short motif overlap audit");
    let warn = rep
        .issues
        .iter()
        .find(|i| {
            i.code == AuditDiagnosticCode::EpistasisFitnessSkipped
                && i.severity == AuditIssueSeverity::Warning
        })
        .expect("short-motif unrelated parent must emit Warning EpistasisFitnessSkipped");
    assert!(
        warn.message.contains("homologous alignment overlap"),
        "coverage-failure warning must report overlap insufficiency, got: {}",
        warn.message
    );
    assert!(
        !warn.message.contains("< 90.0%"),
        "coverage-failure warning must never emit contradictory '< 90.0%' when local identity >= 90%: {}",
        warn.message
    );
    assert!(check_report_coherence(&rep).is_empty());
}

#[test]
fn rw14_summary_detail_compacts_report_dna_preserving_qc_and_hazard_span() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = build_deep_cluster_sto("CAH2_FAM", "P00918", CANONICAL_CAH2_260, &[93, 95, 118], 24);
    let svc = build_sto_vault_service(tmp.path(), &sto);

    let fasta = format!(">CAH2_WT\n{CANONICAL_CAH2_260}\n");
    let mut q_std = ConstructAuditQuery::new(&fasta);
    q_std.detail = AuditDetailLevel::Standard;
    q_std.emit_dna = DnaEmitMode::from_bool(true);
    let rep_std = svc.audit_construct(&q_std).expect("Standard emit_dna");

    let mut q_sum = ConstructAuditQuery::new(&fasta);
    q_sum.detail = AuditDetailLevel::Summary;
    q_sum.emit_dna = DnaEmitMode::from_bool(true);
    let rep_sum = svc.audit_construct(&q_sum).expect("Summary emit_dna");

    let std_dna = rep_std.dna.as_ref().expect("standard dna");
    let sum_dna = rep_sum.dna.as_ref().expect("summary dna");
    let std_opt = std_dna.chains[0].optimization.as_ref().expect("std opt");
    let sum_opt = sum_dna.chains[0].optimization.as_ref().expect("sum opt");

    assert!(std_opt.optimized_dna.is_some());
    assert!(!std_opt.dna_spilled);
    assert!(
        sum_opt.optimized_dna.is_none(),
        "Summary must clear optimized_dna"
    );
    assert!(sum_opt.edits.is_empty(), "Summary must clear edits[]");
    assert!(sum_opt.dna_spilled, "Summary must set dna_spilled = true");
    assert_eq!(sum_opt.after_qc, std_opt.after_qc);
    assert_eq!(sum_opt.before_qc, std_opt.before_qc);
    assert_eq!(sum_opt.length_bp, std_opt.length_bp);
    assert_eq!(sum_opt.edits_total_count, std_opt.edits_total_count);
    assert_eq!(sum_opt.host, std_opt.host);
    assert_eq!(sum_opt.transl_table, std_opt.transl_table);
    assert_eq!(sum_opt.forward_primer, std_opt.forward_primer);
    assert_eq!(sum_opt.reverse_primer, std_opt.reverse_primer);

    let std_dna_repr = format!("{std_dna:?}");
    let sum_dna_repr = format!("{sum_dna:?}");
    assert!(
        sum_dna_repr.len() * 2 < std_dna_repr.len(),
        "Summary report.dna ({} B) must shrink dramatically vs Standard ({} B)",
        sum_dna_repr.len(),
        std_dna_repr.len()
    );

    // Also verify DNA input mode (`LongestOrf`) clears `original_cds_dna` while preserving `before_qc`.
    let input_cds = std_opt.optimized_dna.as_deref().expect("valid cds");
    let cds_fasta = format!(">CAH2_CDS\n{input_cds}\n");
    let mut q_cds_sum = ConstructAuditQuery::new(&cds_fasta);
    q_cds_sum.dna_input_mode = DnaInputMode::LongestOrf;
    q_cds_sum.detail = AuditDetailLevel::Summary;
    q_cds_sum.emit_dna = DnaEmitMode::from_bool(true);
    let rep_cds_sum = svc
        .audit_construct(&q_cds_sum)
        .expect("Summary DNA input + emit_dna");
    let cds_ch = &rep_cds_sum.dna.as_ref().expect("dna").chains[0];
    let tr = cds_ch.translation.as_ref().expect("translation metadata");
    assert_eq!(tr.transl_table, DnaTranslTable::Bacterial11);
    assert!(
        tr.original_cds_dna.is_none(),
        "Summary must clear original_cds_dna"
    );
    let cds_opt = cds_ch.optimization.as_ref().expect("opt");
    assert!(cds_opt.dna_spilled);
    assert!(cds_opt.optimized_dna.is_none());
    assert!(cds_opt.before_qc.is_some());
    assert!(check_report_coherence(&rep_cds_sum).is_empty());
}
