//! Domain 1: Ingress, Parsing, Sequence Validation & Native DNA I/O Tests.
//!
//! Consolidates FASTA/raw/BOM/3-letter/GenBank/UniProt ingress (`SYN-1`, `SYN-2`, `SYN-6`),
//! information-theoretic nucleotide & 3-layer `X`/UNK guards, Pyrrolysine/Selenocysteine/stop
//! parsing, Stage-0 batch validation (`SYN-3`), short-peptide & nucleotide short-circuits,
//! native DNA ORF translation/optimization/primers (`RM-143`), and `Summary` DNA compaction (`RW-14`).

use super::super::*;
use super::fixtures::{
    CANONICAL_CAH2_260, CANONICAL_EGFP, P04002_ANTIFREEZE, TestDiagFixtureSpec, TestVaultBuilder,
    assert_coherent, assert_has_code, assert_no_code, build_polymorphic_audit_test_service,
    build_wave6_p3d_vault_chain, cpos, cspan, has_issue_sev, make_minimal_chain_dto, make_pdb_hit,
    mutate_ascii, parse_res,
};
use pvault_core::biophysics::{
    ConstructDiagnosticCategory, ConstructDiagnosticSeverity, ConstructPreFlightStatus,
    CoreAnchorKind, ExpressionHost, ProtectedCoreAnchor, compute_soluble_core_crop_with_anchors,
};
use pvault_core::dna::{DnaCodonHost, DnaInputMode, DnaTranslTable};
use pvault_core::epistasis::{BatchRankingMode, parse_batch_fasta_constructs};
use pvault_core::types::{ClusterId, CofactorCode, Residue, TopologyMode};
use pvault_query::reader::ClusterSelector;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
use std::sync::Arc;

const CANONICAL_KRAS_166: &str = concat!(
    "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAG",
    "QEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHQYREQIKRVKDSDDVPMVLVGNKCDL",
    "AARTVESRQAQDLARSYGIPYIETSAKTRQGVEDAFYTLVREIRQH"
);
const TRXA_108: &str = concat!(
    "SDKIIHLTDDSFDTDVLKADGAILVDFWAEWCGPCKMIAPILDEIADEYQGKLTVAKLNI",
    "DQNPGTAPKYGIRGIPTLLLFKNGEVAATKVGALSKGQLKEFLDANLA"
);
const UBIQ_DNA_BAD_MOTIFS: &str = ">ubiq_cds\n\
     ATGCAGATCTTCGTGAAGACCCTAACCGGTCTCACCATAACCCTGGAAGTGGAGCCGAGCGATACCATCGAAAACGTGAAGGCGAAGATCTAA";

fn mutate_every_step(seq: &str, step: usize) -> String {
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
    let svc = TestVaultBuilder::new()
        .deep_cluster("CAH2_FAM", "P00918", CANONICAL_CAH2_260, &[93, 95, 118])
        .build();

    let plain = format!(">α-CAH2 🧪\n{CANONICAL_CAH2_260}\n");
    let rep_plain = svc
        .audit_construct(&ConstructAuditQuery::new(&plain))
        .expect("plain");
    for (tag, raw) in [
        (
            "single BOM",
            format!("\u{feff}>α-CAH2 🧪\n{CANONICAL_CAH2_260}\n"),
        ),
        (
            "post-> BOM",
            format!(">\u{feff}α-CAH2 🧪\n{CANONICAL_CAH2_260}\n"),
        ),
        (
            "multi BOM",
            format!("  \u{feff}\u{feff} >α-CAH2 🧪\n\u{feff}{CANONICAL_CAH2_260}\n"),
        ),
    ] {
        let rep = svc
            .audit_construct(&ConstructAuditQuery::new(&raw))
            .expect(tag);
        assert_eq!(rep.chains.len(), 1, "{tag}");
        assert_eq!(rep.chains[0].seq_len, 260, "{tag}");
        assert_eq!(rep.chains[0].header, rep_plain.chains[0].header);
        assert_eq!(rep.chains[0].header, "α-CAH2");
        assert_eq!(rep.status, rep_plain.status);
        assert_eq!(rep.issues, rep_plain.issues);
        assert_coherent(&rep, tag);
    }

    let mut_fasta = format!(
        ">CAH2_mut\n{}\n",
        mutate_ascii(CANONICAL_CAH2_260, &[(20, b'A')])
    );
    let bom_parent = format!("\u{feff}>WT_CAH2\n{CANONICAL_CAH2_260}\n");
    let mut q_parent = ConstructAuditQuery::new(&mut_fasta);
    q_parent.parent = Some(&bom_parent);
    q_parent.include_epistasis = true;
    let rep_parent = svc.audit_construct(&q_parent).expect("BOM parent");
    let fit = rep_parent.chains[0]
        .construct_fitness
        .as_ref()
        .expect("fitness");
    assert_eq!(fit.mutated_positions, 1);
    assert_eq!(fit.reference_accession.as_deref(), Some("WT_CAH2"));
}

#[test]
fn syn1_comments_escaped_whitespace_and_colon_parsing() {
    // Comment-only & escaped whitespace -> EmptySequence Error
    for raw in [
        "   ",
        "# just a comment\n   \n# another",
        "   \\n\\t  ",
        "\\r\\n\\t\\r",
        "  \\r  ",
    ] {
        let parsed = parse_audit_chains_tolerant(raw);
        assert!(parsed.chains.is_empty(), "raw={raw:?}");
        assert_eq!(parsed.issues.len(), 1, "raw={raw:?}");
        assert!(has_issue_sev(
            &parsed.issues,
            AuditIssueCode::EmptySequence,
            AuditIssueSeverity::Error
        ));
    }

    // Comment before/mid FASTA, bare literal \r, and gapped AF- FASTA
    let comment_fa = parse_audit_chains_tolerant("# note\n>chainA\nMKTAYIAKQR\n# mid\nQISFVKSHFS");
    assert_eq!(
        (
            comment_fa.chains.len(),
            comment_fa.chains[0].header.as_str(),
            comment_fa.chains[0].residues.len()
        ),
        (1, "chainA", 20)
    );

    let cr_fa = parse_audit_chains_tolerant(">hdr_cr\\rACDEFGHIKLMNPQRSTVWY");
    assert_eq!(
        (
            cr_fa.chains.len(),
            cr_fa.chains[0].header.as_str(),
            cr_fa.chains[0].residues.len()
        ),
        (1, "hdr_cr", 20)
    );
    assert!(cr_fa.issues.is_empty());

    let gapped_af =
        parse_audit_chains_tolerant(">aln\nAF-MKTAYIAKQRQISFVK-FHSRQLEERLGLIEVQAPILSRVGDGTQ");
    assert_eq!(gapped_af.chains.len(), 1);
    assert!(
        gapped_af
            .issues
            .iter()
            .any(|i| i.code == AuditIssueCode::AlignmentGapsStripped)
    );
    assert!(
        !gapped_af
            .issues
            .iter()
            .any(|i| i.code == AuditIssueCode::InvalidSequenceInput)
    );

    // Colon inside FASTA body warns without double-counting; raw colon splits 2 chains
    let mixed = parse_audit_chains_tolerant(">chainA\nACDEFGHIKLMNPQRSTVWY:MKTAYIAKQRQISFVKSHFS");
    assert_eq!(
        (mixed.chains.len(), mixed.chains[0].residues.len()),
        (1, 40)
    );
    assert!(
        mixed
            .issues
            .iter()
            .any(|d| d.code == AuditIssueCode::FastaColonSeparatorIgnored
                && d.severity == AuditIssueSeverity::Warning
                && d.category == ConstructDiagnosticCategory::InputValidation
                && d.message.contains("raw non-FASTA mode"))
    );
    assert!(
        !mixed
            .issues
            .iter()
            .any(|d| d.code == AuditIssueCode::NonIupacCharactersStripped)
    );
    let raw_pair = parse_audit_chains_tolerant("MKTAYIAKQR:QISFVKSHFS");
    assert_eq!(raw_pair.chains.len(), 2);
    assert!(raw_pair.issues.is_empty());
}

#[test]
fn syn1_accessions_prose_punctuation_and_valid_short_controls() {
    // Pasted accessions fail closed advising pvault_lookup_accession
    for acc in [
        "sp|P00533|EGFR_HUMAN",
        "tr|A0A024RBG1|NUDT4B_HUMAN",
        "UniRef100_P00533",
        "P00533",
        "1GFL_A",
        "6LU7",
        "AF-P00533-F1",
        "AF-P00533-F1-model_v4",
        "af-p00533-f1",
        "PF00062",
        "UPI0000123456",
        "EGFR_HUMAN",
        ">query\nsp|P00533|EGFR_HUMAN",
    ] {
        let p = parse_audit_chains_tolerant(acc);
        assert!(p.chains.is_empty(), "acc={acc}");
        let err = p
            .issues
            .iter()
            .find(|i| i.code == AuditIssueCode::InvalidSequenceInput)
            .expect(acc);
        assert_eq!(err.severity, AuditIssueSeverity::Error);
        assert!(
            err.remediation
                .as_deref()
                .is_some_and(|r| r.contains("accession lookup") && r.contains("`parent`"))
        );
    }

    // English prose & punctuation garbage fail closed
    for prose in [
        "hello world",
        "Hello world",
        "Please audit",
        "Please audit human EGFR",
        "Audit human EGFR",
        "Check human EGFR",
        "Protein fold",
        "Sequence check",
        "Insulin chain",
        "1 Hello world",
        "1 hello world",
        "hemoglobin alpha",
        "1 hemoglobin alpha",
        "hello world this is not a protein",
        "{\"seq\": \"MKTAY\"}",
    ] {
        let p = parse_audit_chains_tolerant(prose);
        assert!(p.chains.is_empty(), "prose={prose}");
        assert!(
            p.issues
                .iter()
                .any(|i| i.code == AuditIssueCode::InvalidSequenceInput)
        );
    }
    for bad in [
        "!@#$:^&*()",
        ":::",
        "---:---",
        "{\"seq\": \"MKTAY\"}",
        "!:?",
    ] {
        let p = parse_audit_chains_tolerant(bad);
        assert!(p.chains.is_empty() && p.issues.len() == 1, "bad={bad:?}");
    }

    // Valid short peptide, lowercase, numbered blocks
    assert_eq!(parse_audit_chains_tolerant("M").chains.len(), 1);
    assert_eq!(
        parse_audit_chains_tolerant("acdefghiklmnpqrstvwy")
            .chains
            .len(),
        1
    );
    assert_eq!(
        parse_audit_chains_tolerant("10 MKTAYIAKQR 20 QISFVKSHFS").chains[0]
            .residues
            .len(),
        20
    );
    assert_eq!(
        parse_audit_chains_tolerant("1 mktayiakqr 11 qisfvkshfs").chains[0]
            .residues
            .len(),
        20
    );
}

#[test]
fn syn2_three_letter_iupac_fail_closed_and_gapped_1letter_preserved() {
    for raw in [
        "Met-Ser-His-His-Trp-Gly-Tyr-Gly-Lys-His-Asn-Gly-Pro-Glu-His-Trp-His-Lys-Asp-Phe",
        "MET-SER-HIS-HIS-TRP-GLY",
        "met-ser-his-his-trp-gly",
        "Met Ser His His Trp Gly",
        "Ala, Arg, Asn, Asp, Cys, Gln",
        "H-Ala-Gly-Ser-Val-OH",
        "Met-Ser-Sec-Pyl-Asx-Glx-Xaa-Ter",
        ">my_cah2\nMet-Ser-His-His-Trp-Gly-Pro-Glu-His-Trp",
        ">wrapped_three\nMet-Ser-His-His-\nTrp-Gly-Tyr-Gly",
    ] {
        let parsed = parse_audit_chains_tolerant(raw);
        assert!(
            parsed.chains.is_empty(),
            "3-letter must fail closed: {raw:?}"
        );
        let err = parsed
            .issues
            .iter()
            .find(|i| i.code == AuditIssueCode::InvalidSequenceInput)
            .expect(raw);
        assert_eq!(err.severity, AuditIssueSeverity::Error);
        assert!(err.message.contains("3-letter"));
        assert!(
            err.remediation
                .as_deref()
                .is_some_and(|r| r.contains("1-letter"))
        );
        assert!(!parsed.issues.iter().any(|i| matches!(
            i.code,
            AuditIssueCode::PyrrolysineUagRecodingRisk | AuditIssueCode::SelenocysteineUgaStopRisk
        )));
    }
    for (raw, expected_len) in [
        ("ACDEF---GHIKL", 10),
        ("MSHH---WGYGKH---NGPEHWH", 17),
        (">gapped_msa\nACDEF---GHIKL-MNPQR-STVWY", 20),
        ("ALA-GLY-SER", 9),
        ("ALA-GLY-SER-VAL-MKTAYIAKQRQISF", 26),
    ] {
        let p = parse_audit_chains_tolerant(raw);
        assert_eq!(
            (p.chains.len(), p.chains[0].residues.len()),
            (1, expected_len),
            "{raw:?}"
        );
        assert!(
            !p.issues
                .iter()
                .any(|i| i.code == AuditIssueCode::InvalidSequenceInput)
        );
    }
}

#[test]
fn syn2_pyrrolysine_uag_recoding_warning() {
    // Pyrrolysine 'O' emits dedicated warning without AmbiguousResidueDetected duplicate
    let seq_o = "MKTAYIAKQRQISFVOKSHFSRQLEERLGLIEVQAPILSRV";
    let parsed_o = parse_audit_chains_tolerant(seq_o);
    assert_eq!(parsed_o.chains.len(), 1);
    assert!(
        !parsed_o
            .issues
            .iter()
            .any(|i| i.code == AuditIssueCode::AmbiguousResidueDetected)
    );

    let parsed_ox = parse_audit_chains_tolerant("MKTAYIAKQRXISFVOKSHFSRQLEERLGLIEVQAPILSRV");
    let ambig = parsed_ox
        .issues
        .iter()
        .find(|i| i.code == AuditIssueCode::AmbiguousResidueDetected)
        .expect("X");
    assert!(ambig.message.contains("(X)") && !ambig.message.contains('O'));

    let ch = make_minimal_chain_dto(&parse_res(seq_o));
    let diags = TestDiagFixtureSpec::new(&ch)
        .pyrrolysine(&[cpos(16)])
        .emit();
    let pyl: Vec<_> = diags
        .iter()
        .filter(|d| d.code == AuditIssueCode::PyrrolysineUagRecodingRisk)
        .collect();
    assert_eq!(
        (pyl.len(), pyl[0].severity, pyl[0].span),
        (1, ConstructDiagnosticSeverity::Warning, Some(cspan(16, 16)))
    );
    assert!(pyl[0].message.contains("pyrrolysine (O)") && pyl[0].message.contains("UAG"));
    assert!(
        pyl[0]
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("pylT") && r.contains("pylS"))
    );
    assert_no_code(&diags, AuditIssueCode::AmbiguousResidueDetected, "pyl");
}

#[test]
fn syn2_stops_ambiguous_unicode_and_empty_record_labels() {
    // Internal stop '*', trailing '*', X/B/Z vs U, alignment gaps, all-empty stops/gaps
    let parsed = parse_audit_chains_tolerant(">q1\n---MK*LXBZU***---");
    let ascii: String = parsed.chains[0]
        .residues
        .iter()
        .map(|r| char::from(r.to_ascii_upper()))
        .collect();
    assert_eq!(ascii, "MKLXBZU");
    let stop = parsed
        .issues
        .iter()
        .find(|d| d.code == AuditIssueCode::InternalStopCodon)
        .expect("stop");
    assert_eq!(
        (stop.severity, stop.span),
        (AuditIssueSeverity::Error, Some(cspan(3, 3)))
    );
    let amb = parsed
        .issues
        .iter()
        .find(|d| d.code == AuditIssueCode::AmbiguousResidueDetected)
        .expect("amb");
    assert_eq!(
        (amb.severity, amb.span),
        (AuditIssueSeverity::Warning, Some(cspan(4, 4)))
    );
    assert!(amb.message.contains("(X/B/Z)"));
    assert!(has_issue_sev(
        &parsed.issues,
        AuditIssueCode::AlignmentGapsStripped,
        AuditIssueSeverity::Info
    ));
    assert!(
        !parse_audit_chains_tolerant(">q2\nMKLAVW*")
            .issues
            .iter()
            .any(|d| d.code == AuditIssueCode::InternalStopCodon)
    );
    let all_empty = parse_audit_chains_tolerant(">empty\n***---...");
    assert!(
        all_empty.chains.is_empty()
            && has_issue_sev(
                &all_empty.issues,
                AuditIssueCode::EmptySequence,
                AuditIssueSeverity::Error
            )
    );

    // Unicode scalar count & mixed empty+valid record label
    let uni = parse_audit_chains_tolerant(">uni_chain\n123🧬MKLAFVGSTWY");
    let stripped = uni
        .issues
        .iter()
        .find(|d| d.code == AuditIssueCode::NonIupacCharactersStripped)
        .expect("stripped");
    assert!(
        stripped
            .message
            .contains("Ignored 4 non-canonical character(s)")
    );
    let mixed = parse_audit_chains_tolerant(">empty_first\n\n>valid_second\nMKLAFVGSTWY");
    assert_eq!(
        (
            mixed.chains.len(),
            mixed.chains[0].header.as_str(),
            mixed.chains[0].chain_id
        ),
        (1, "valid_second", 0)
    );
    let emp = mixed
        .issues
        .iter()
        .find(|d| d.code == AuditIssueCode::EmptySequence)
        .expect("emp");
    assert_eq!(emp.chain_id, None);
    assert_eq!(
        emp.message,
        "FASTA record #1 ('empty_first') contains zero canonical amino acid residues."
    );
}

#[test]
fn genbank_uniprot_numbered_blocks_and_default_headers() {
    let gb = "\
        1 mskgeelftg vvpilveldg dvnghkfsvs gegegdatyg kltlkfictt gklpvpwptl\n\
       61 vttfsygvqc fsrypdhmkq hdffksampe gyvqertiff kddgnyktra evkfegdtlv\n\
      121 nrielkgidf kedgnilghk leynynshnv yimadkqkng ikvnfkirhn iedgsvqlad";
    let uniprot_ruler = "\
        10         20         30         40         50         60\n\
MSKGEELFTG VVPILVELDG DVNGHKFSVS GEGEGDATYG KLTLKFICTT GKLPVPWPTL 60\n\
        70         80         90        100        110        120\n\
VTTFSYGVQC FSRYPDHMKQ HDFFKSAMPE GYVQERTIFF KDDGNYKTRA EVKFEGDTLV 120";
    let gb_101 = "\
      101 mskgeelftg vvpilveldg dvnghkfsvs gegegdatyg kltlkfictt gklpvpwptl\n\
      161 vttfsygvqc fsrypdhmkq hdffksampe gyvqertiff kddgnyktra evkfegdtlv";

    for (label, raw, exp_len, exp_hdr) in [
        ("raw genbank", gb, 180, "query_1"),
        (
            "fasta genbank",
            &format!(">GFP_genbank\n{gb}"),
            180,
            "GFP_genbank",
        ),
        ("uniprot ruler", uniprot_ruler, 120, "query_1"),
        (
            "5aa blocks",
            "1 mskge elftg vvpil veldg\n21 dvngh kfsvs gegeg datyg",
            40,
            "query_1",
        ),
        ("101-indexed", gb_101, 120, "query_1"),
    ] {
        let p = parse_audit_chains_tolerant(raw);
        assert_eq!(
            (
                p.chains.len(),
                p.chains[0].residues.len(),
                p.chains[0].header.as_str()
            ),
            (1, exp_len, exp_hdr),
            "{label}"
        );
        assert!(
            !p.issues
                .iter()
                .any(|i| i.severity >= AuditIssueSeverity::Warning),
            "{label}: {:?}",
            p.issues
        );
    }
    let p101 = parse_audit_chains_tolerant(gb_101);
    assert!(
        p101.issues
            .iter()
            .any(|i| i.code == AuditIssueCode::NonIupacCharactersStripped
                && i.severity == AuditIssueSeverity::Info
                && i.message.contains("from chain 'query_1'")
                && !i.message.contains("from chain '101'"))
    );

    let empty_fa = parse_audit_chains_tolerant(">\nMKTAYIAKQR\n>\nQISFVKSHFS");
    assert_eq!(
        (
            empty_fa.chains[0].header.as_str(),
            empty_fa.chains[1].header.as_str()
        ),
        ("query_1", "query_2")
    );
    assert_eq!(
        parse_audit_chains_tolerant(">101\nMKTAYIAKQR").chains[0].header,
        "101"
    );
    for idx in 1..=crate::MAX_AUDIT_CHAINS {
        assert_eq!(
            crate::chain_eval::HeaderTemplatePin::classify(&format!("query_{idx}")).0,
            crate::chain_eval::HeaderTemplatePin::Unpinned
        );
    }
}

#[test]
fn multiline_fastas_corrupted_controls_and_header_annotations() {
    for (label, fa) in [
        (
            "lowercase u/x",
            ">seleno\nmskgeelftguvvpilveldg\ndvnghkfsvsxgegegdatyg",
        ),
        ("short wrap", ">short_wrap\nmskgee\nlftgvv\npilvel\ndgdvng"),
        (
            "soft masked",
            ">soft_masked\nMskgeelftgvvpilveldg\nDvnghkfsvsgegegdatyg",
        ),
    ] {
        let p = parse_audit_chains_tolerant(fa);
        assert_eq!(p.chains.len(), 1, "{label}");
        assert!(
            !p.issues
                .iter()
                .any(|i| i.code == AuditIssueCode::InvalidSequenceInput)
        );
    }
    for bad in [
        ">bad1\nM5KGEELFTGVVPILVELDG",
        ">bad2\nMSKGEELFTG 42 VVPILVELDG",
        ">bad3\n42 MKLAFVGSTWY",
        ">bad4\nMSKGE@LFTGVVPIL#ELDG?",
    ] {
        let p = parse_audit_chains_tolerant(bad);
        assert!(
            has_issue_sev(
                &p.issues,
                AuditIssueCode::NonIupacCharactersStripped,
                AuditIssueSeverity::Warning
            ),
            "{bad}"
        );
    }

    let fasta = ">chain_A [SUBCELL=Cytoplasm] [COFACTOR=Zn(2+)] EC=3.2.1.17\nACDEFGHIKLMNPQRSTVWY";
    let parsed = parse_audit_chains_tolerant(fasta);
    assert!(parsed.issues.is_empty() && parsed.chains[0].header == "chain_A");
    let (mut comps, mut cofs) = (Vec::new(), Vec::new());
    assert_eq!(
        crate::linkers_orthologs::extract_chain_header_annotations(
            &parsed.chains[0],
            &mut comps,
            &mut cofs
        ),
        Some(3)
    );
    assert_eq!(comps, vec!["Cytoplasm".to_owned()]);
    assert!(cofs.contains(&"Zn(2+)".to_owned()) && cofs.contains(&"EC 3.2.1.17".to_owned()));
    let cf = pvault_query::colabfold::parse_colabfold_fasta(fasta).expect("colabfold");
    assert_eq!(
        (cf.len(), cf[0].header.as_str(), cf[0].raw_header.as_str()),
        (1, "chain_A", parsed.chains[0].raw_header.as_str())
    );
}

#[test]
fn defaults_vault_label_and_explicit_invalid_input_no_centroid_sub() {
    use crate::dto::{
        AuditDetailLevel, AuditTargetKind, ConstructAuditDefaults, EpistasisResolutionInput,
        VaultLabel,
    };

    assert!(!ConstructAuditDefaults::default_include_curves(
        AuditDetailLevel::Summary
    ));
    assert!(!ConstructAuditDefaults::default_include_curves(
        AuditDetailLevel::Standard
    ));
    assert!(ConstructAuditDefaults::default_include_curves(
        AuditDetailLevel::Full
    ));
    assert!(!ConstructAuditDefaults::resolve_include_curves(
        Some(false),
        AuditDetailLevel::Full
    ));
    assert!(ConstructAuditDefaults::resolve_include_curves(
        Some(true),
        AuditDetailLevel::Standard
    ));
    assert!(!ConstructAuditDefaults::resolve_include_epistasis(
        EpistasisResolutionInput {
            explicit_include_epistasis: None,
            target: AuditTargetKind::Empty,
            has_explicit_max_active_cols: false,
            has_explicit_parent: false,
        }
    ));
    assert!(!ConstructAuditDefaults::resolve_include_epistasis(
        EpistasisResolutionInput {
            explicit_include_epistasis: None,
            target: AuditTargetKind::Sequence,
            has_explicit_max_active_cols: false,
            has_explicit_parent: false,
        }
    ));
    assert!(ConstructAuditDefaults::resolve_include_epistasis(
        EpistasisResolutionInput {
            explicit_include_epistasis: None,
            target: AuditTargetKind::ClusterOrWhereOnly,
            has_explicit_max_active_cols: false,
            has_explicit_parent: false,
        }
    ));
    assert!(!ConstructAuditDefaults::resolve_include_epistasis(
        EpistasisResolutionInput {
            explicit_include_epistasis: Some(false),
            target: AuditTargetKind::ClusterOrWhereOnly,
            has_explicit_max_active_cols: true,
            has_explicit_parent: false,
        }
    ));

    for (raw, expected) in [
        ("/var/lib/pvault/data/sprot2503.pvault", Some("sprot2503")),
        ("C:\\data\\uniref30_2601.PVPACK", Some("uniref30_2601")),
        ("C:sprot2503.pvault", Some("sprot2503")),
        ("C:", None),
        ("///", None),
        (".pvault", None),
    ] {
        assert_eq!(VaultLabel::sanitize(raw).as_deref(), expected, "{raw}");
    }

    let (_tmp, svc, seqs) = build_polymorphic_audit_test_service();
    for invalid_raw in ["12345", "---"] {
        let mut q = ConstructAuditQuery::new(invalid_raw);
        q.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
        let rep = svc.audit_construct(&q).expect("error report");
        assert_eq!(rep.status, ConstructPreFlightStatus::Error);
        assert!(rep.chains.is_empty());
        assert_has_code(
            &rep.all_diagnostics(),
            AuditIssueCode::EmptySequence,
            invalid_raw,
        );

        let mut q_dms = ConstructAuditQuery::new(invalid_raw);
        q_dms.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
        q_dms.dms_span = Some(cspan(1, 4));
        assert!(svc.audit_construct(&q_dms).is_err());
    }
    let mut q_empty = ConstructAuditQuery::new("   ");
    q_empty.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let centroid_rep = svc.audit_construct(&q_empty).expect("centroid fallback");
    assert_eq!(
        (
            centroid_rep.chains.len(),
            centroid_rep.chains[0].header.as_str(),
            centroid_rep.chains[0].seq_len
        ),
        (1, "cluster_0_centroid", seqs[0].len())
    );
}

#[test]
fn nucleotide_detector_matrix() {
    let has_nt = |fa: &str| {
        has_issue_sev(
            &parse_audit_chains_tolerant(fa).issues,
            AuditIssueCode::NucleotideLikeSequence,
            AuditIssueSeverity::Error,
        )
    };
    for (label, fa, expect_nt) in [
        ("18bp DNA", ">dna18\nATGGCCATTGTAATGGGC".to_owned(), true),
        (
            "39bp DNA",
            ">dna39\nATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG".to_owned(),
            true,
        ),
        (
            "39bp RNA",
            ">rna39\nAUGGCCAUUGUAAUGGGCCGCUGAAAGGGUGCCCGAUAG".to_owned(),
            true,
        ),
        (
            "50bp DNA+N",
            ">dna50\nATGGCCATTGTAATGGGCCGCTGNAAAGGGTGCCCGATAGATGGCCATTG".to_owned(),
            true,
        ),
        (
            "M-prefixed long DNA",
            format!(">m_dna\nM{}", "AGTGCAATCCG".repeat(6)),
            true,
        ),
        ("poly-C", format!(">c\n{}", "C".repeat(100)), false),
        ("poly-G", format!(">g\n{}", "G".repeat(100)), false),
        ("2-letter AG", format!(">ag\n{}", "AG".repeat(50)), false),
        ("poly-N", format!(">n\n{}", "N".repeat(50)), false),
        (
            "P04002 antifreeze",
            format!(">afp\n{P04002_ANTIFREEZE}"),
            false,
        ),
        ("short Met", ">ms\nMAAAGTGCAATAAAGTGCAAT".to_owned(), false),
        (
            "long Met protein",
            format!(">mp\nM{}", "AGTGCAATCSG".repeat(6)),
            false,
        ),
        ("14bp short", ">s14\nATGGCCATTGTAAT".to_owned(), false),
    ] {
        assert_eq!(has_nt(&fa), expect_nt, "{label}");
    }
}

#[test]
fn three_layer_x_unk_guard_and_mixed_multimer() {
    let poly_x_60 = "X".repeat(60);
    let (_, mut unk_chain) = build_wave6_p3d_vault_chain("7VD5_1", &poly_x_60, 1..=60, (0, 60));
    unk_chain.bound_cofactors = vec![CofactorCode::from_ascii_const(b"CLA")];
    unk_chain.cofactor_contact_positions = (10..20).collect();

    let prot_100 = &CANONICAL_EGFP[..100];
    let (_, bad_21) = build_wave6_p3d_vault_chain(
        "9BAD_A",
        &format!("{}{}", "X".repeat(21), &prot_100[21..]),
        1..=100,
        (0, 100),
    );
    let (_, ok_20) = build_wave6_p3d_vault_chain(
        "9OK1_A",
        &format!("{}{}", "X".repeat(20), &prot_100[20..]),
        1..=100,
        (0, 100),
    );

    let svc = TestVaultBuilder::new()
        .single_seq_cluster("GFP_Dom", "P42212", prot_100)
        .single_seq_cluster("Unk_Trap", "7VD5_1", &poly_x_60)
        .p3d_chains([unk_chain, bad_21])
        .build();

    let poly_x_30 = "X".repeat(30);
    let x_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">poly_x\n{poly_x_30}")))
        .expect("30x X");
    assert_eq!(x_rep.status, ConstructPreFlightStatus::Error);
    assert_has_code(
        &x_rep.all_diagnostics(),
        AuditIssueCode::AmbiguousResidueSequence,
        "30x X",
    );
    let x_ch = &x_rep.chains[0];
    assert!(
        x_ch.matched_accession.is_none()
            && x_ch.surface_audit.is_none()
            && x_ch.cofactors.is_empty()
            && x_rep.cofactors.is_empty()
    );
    assert!(
        x_ch.cleavage_profile.is_none()
            && x_ch.buffer_audit.is_none()
            && x_ch.boundary_cap_audit.is_none()
            && x_ch.soluble_core_crop.is_none()
    );
    assert!(!format!("{x_rep:?}").contains('\0'));

    let p_err = parse_audit_chains_tolerant(&format!(">len15\n{}X", "A".repeat(14)));
    assert!(has_issue_sev(
        &p_err.issues,
        AuditIssueCode::AmbiguousResidueSequence,
        AuditIssueSeverity::Error
    ));
    let p_warn = parse_audit_chains_tolerant(&format!(">len16\n{}X", "A".repeat(15)));
    assert!(has_issue_sev(
        &p_warn.issues,
        AuditIssueCode::AmbiguousResidueDetected,
        AuditIssueSeverity::Warning
    ));
    assert!(
        !p_warn
            .issues
            .iter()
            .any(|d| d.code == AuditIssueCode::AmbiguousResidueSequence)
    );

    assert!(
        svc.audit_construct(&ConstructAuditQuery::new(&format!(">9BAD_A\n{prot_100}")))
            .expect("21% X")
            .chains[0]
            .surface_audit
            .is_none()
    );
    let svc_ok = TestVaultBuilder::new()
        .single_seq_cluster("GFP_Dom", "P42212", prot_100)
        .p3d_chain(ok_20)
        .build();
    assert!(
        svc_ok
            .audit_construct(&ConstructAuditQuery::new(&format!(">9OK1_A\n{prot_100}")))
            .expect("20% X")
            .chains[0]
            .surface_audit
            .is_some()
    );

    let mixed = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">valid_gfp\n{prot_100}\n>junk_x\n{poly_x_30}"
        )))
        .expect("mixed");
    assert_eq!(mixed.chains[0].matched_accession.as_deref(), Some("P42212"));
    assert!(mixed.chains[1].matched_accession.is_none() && mixed.chains[1].cofactors.is_empty());
}

#[test]
fn nucleotide_short_circuit_monomer_and_multimer() {
    let prot_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG";
    let prot_b = "HPHWFRKCLVNDYTWQSMPCVGHKLMNPQRTWYCFGHIKLMNPQRSTVWY";
    let dna = "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAGCCATTGTAATGGGCCGCTGAA";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID FamA\n#=GF AC PF81001.1\n\
         #=GS PA_0/1-50 DE TaxID=9606\n#=GS PA_1/1-50 DE TaxID=10090\n\
         PA_0/1-50 {prot_a}\nPA_1/1-50 {prot_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamB\n#=GF AC PF81002.1\n\
         #=GS PB_0/1-50 DE TaxID=9606\n#=GS PB_1/1-50 DE TaxID=10090\n\
         PB_0/1-50 {prot_b}\nPB_1/1-50 {prot_b}\n//\n"
    );
    let svc = TestVaultBuilder::new().stockholm(sto).build();

    // 1. Monomer DNA: ONLY InputValidation, zero sub-audits, zero NUL bytes
    let mono = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">cds\n{dna}")))
        .expect("mono dna");
    assert_eq!(
        (
            mono.status,
            mono.novelty_status,
            mono.pass_count,
            mono.info_count,
            mono.skipped_count
        ),
        (
            ConstructPreFlightStatus::Error,
            ConstructNoveltyStatus::None,
            0,
            0,
            0
        )
    );
    assert!(mono.cofactors.is_empty() && mono.chains[0].cofactors.is_empty());
    assert!(
        mono.chains[0].cleavage_profile.is_none()
            && mono.chains[0].buffer_audit.is_none()
            && mono.chains[0].boundary_cap_audit.is_none()
            && mono.chains[0].soluble_core_crop.is_none()
    );
    assert!(
        mono.all_diagnostics()
            .iter()
            .all(|d| d.category == ConstructDiagnosticCategory::InputValidation)
    );
    let dbg = format!("{mono:?}");
    assert!(
        !dbg.contains("\\u{0}")
            && !dbg.contains('\0')
            && !dbg.contains("Empty construct sequence.")
    );

    // 2. DNA + 1 protein -> monomer protein; DNA + homodimer -> Homomer; DNA + heterodimer -> 2 paired species
    let plus_one = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">cds\n{dna}\n>protA\n{prot_a}"
        )))
        .expect("dna+1");
    assert_eq!(
        (plus_one.chains[0].status, plus_one.chains[1].cluster_id),
        (ConstructPreFlightStatus::Error, Some(0))
    );
    assert!(
        plus_one
            .all_diagnostics()
            .into_iter()
            .filter(|d| d.chain_id == Some(1))
            .all(|d| d.category == ConstructDiagnosticCategory::InputValidation)
    );
    assert_no_code(
        &plus_one.all_diagnostics(),
        AuditIssueCode::MultimerZeroPairedSpecies,
        "dna+1",
    );
    assert_no_code(
        &plus_one.all_diagnostics(),
        AuditPassCode::ComplexBufferPhPass,
        "dna+1",
    );

    let plus_homo = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">cds\n{dna}\n>a1\n{prot_a}\n>a2\n{prot_a}"
        )))
        .expect("dna+homo");
    assert_has_code(
        &plus_homo.all_diagnostics(),
        AuditSkippedCode::HomomerCoevolutionSkipped,
        "dna+homo",
    );

    let plus_hetero = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">cds\n{dna}\n>a\n{prot_a}\n>b\n{prot_b}"
        )))
        .expect("dna+hetero");
    assert_eq!(plus_hetero.paired_species_count, 2);
}

#[test]
fn nucleotide_short_circuit_stage5_chain_id_preservation() {
    use pvault_query::service::colabfold::ChainStructuralHitCsr;

    let prot_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG";
    let prot_b = "HPHWFRKCLVNDYTWQSMPCVGHKLMNPQRTWYCFGHIKLMNPQRSTVWY";
    let dna = "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAGCCATTGTAATGGGCCGCTGAA";
    let parsed_mix =
        parse_audit_chains_tolerant(&format!(">cds\n{dna}\n>protA\n{prot_a}\n>protB\n{prot_b}"));
    let prepared = [
        crate::chain_eval::PreparedChainState::short_circuited(
            parsed_mix.chains[0].clone(),
            crate::chain_eval::ShortCircuitReason::NucleotideLikeSequence,
        ),
        crate::chain_eval::PreparedChainState::from_raw_full(parsed_mix.chains[1].clone()),
        crate::chain_eval::PreparedChainState::from_raw_full(parsed_mix.chains[2].clone()),
    ];
    let mut csr = ChainStructuralHitCsr::with_chain_capacity(3);
    csr.push_chain_hits(Vec::new());
    csr.push_chain_hits(vec![make_pdb_hit(1, "9XYZ_A", 50)]);
    csr.push_chain_hits(vec![make_pdb_hit(2, "9XYZ_B", 50)]);
    let nov = crate::AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty_for_valid_chains(
        &parsed_mix.chains,
        &csr,
        None,
        None,
        &prepared,
    );
    assert_eq!(nov.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    let cids: Vec<u32> = nov.shared_pdb_assemblies[0]
        .subunit_mappings
        .iter()
        .map(|m| m.query_chain_id)
        .collect();
    assert_eq!(cids, vec![2, 3]);

    let mut csr_para = ChainStructuralHitCsr::with_chain_capacity(3);
    csr_para.push_chain_hits(Vec::new());
    csr_para.push_chain_hits(vec![make_pdb_hit(1, "9XYZ_A", 50)]);
    csr_para.push_chain_hits(vec![make_pdb_hit(1, "9XYZ_A", 50)]);
    let nov_p = crate::AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty_for_valid_chains(
        &parsed_mix.chains,
        &csr_para,
        None,
        None,
        &prepared,
    );
    let mut sink = crate::diagnostics::DiagnosticSink::new();
    crate::diagnostics::multimer::emit_pdb_novelty_and_assembly_diagnostics(
        &nov_p, false, &mut sink,
    );
    let ems = sink.into_emissions();
    let para = ems
        .iter()
        .find_map(|d| {
            d.as_issue()
                .filter(|i| i.code == AuditIssueCode::ParalogousSubunitCompetition)
        })
        .expect("paralog");
    assert!(
        para.message.contains("Chain #2 ('protA')")
            && para.message.contains("Chain #3 ('protB')")
            && !para.message.contains("Chain #1")
    );

    assert_eq!(
        parse_audit_chains_tolerant(">tiny\nA\n>dna\nATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG")
            .chains
            .len(),
        2
    );
}

#[test]
fn short_peptide_skips_homology_on_large_vault() {
    use pvault_storage::syncmer_index::SYNCMER_SHORTLIST_GATE;

    const NUM_CLUSTERS: usize = SYNCMER_SHORTLIST_GATE + 32;
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let long_homolog = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG";
    let short_pep = "MKTAYIAKQR";

    let tmp = tempfile::tempdir().expect("tempdir");
    let v_path = tmp.path().join("large_short_pep.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    for cid in 0..NUM_CLUSTERS {
        let centroid: Vec<Residue> = match cid {
            0 => parse_res(long_homolog),
            1 => parse_res(short_pep),
            _ => {
                let mut x = (cid as u64)
                    .wrapping_mul(2_862_933_555_777_941_757)
                    .wrapping_add(3);
                (0..24)
                    .map(|_| {
                        x = x.wrapping_mul(2_862_933_555_777_941_757).wrapping_add(3);
                        Residue::from_ascii(alphabet[usize::try_from((x >> 33) % 20).expect("20")])
                            .expect("aa")
                    })
                    .collect()
            }
        };
        let c_len = u16::try_from(centroid.len()).expect("len");
        writer
            .add_cluster(IngestCluster {
                family_accession: format!("PF{cid:05}"),
                family_id_name: format!("C{cid:05}"),
                col_entropy_bins: vec![pvault_core::types::EntropyBin::Low; centroid.len()],
                centroid,
                members: vec![IngestMember::centroid(
                    format!("SEQ{cid:05}"),
                    String::new(),
                    None,
                    c_len,
                )],
            })
            .expect("add");
    }
    writer.finish(&v_path).expect("finish");
    let svc = VaultService::new(Arc::new(
        VaultReader::open(LocalMmapStorage::open(&v_path).expect("mmap")).expect("reader"),
    ));

    let mix = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">pep10\n{short_pep}\n>long50\n{long_homolog}"
        )))
        .expect("mix");
    assert!(
        mix.chains[0].cluster_id.is_none()
            && mix.chains[0].cp().expressed_len == 10
            && mix.chains[0].buf().active_pi > 0.0
    );
    assert_eq!(mix.chains[1].cluster_id, Some(0));
    assert!(mix.all_diagnostics().iter().any(|d| d.chain_id == Some(1)
        && d.code == AuditSkippedCode::ShortPeptideHomologySkipped
        && d.severity == ConstructDiagnosticSeverity::Skipped));

    let mut singleton_bm = RoaringBitmap::new();
    singleton_bm.insert(1);
    let mut q_s = ConstructAuditQuery::new("");
    q_s.candidate_seqs = Some(&singleton_bm);
    let seeded = svc.audit_construct(&q_s).expect("seeded");
    assert_eq!(seeded.chains[0].cluster_id, Some(1));
    assert_no_code(
        &seeded.all_diagnostics(),
        AuditSkippedCode::ShortPeptideHomologySkipped,
        "singleton",
    );
}

#[test]
fn ultra_short_peptide_precedence_pure_linker_and_uncropped_anchors() {
    let svc_gfp = TestVaultBuilder::new()
        .single_seq_cluster("GFP", "P42212", CANONICAL_EGFP)
        .build();
    let rep_short = svc_gfp
        .audit_construct(&ConstructAuditQuery::new(">PEPTIDE7\nMDYKDDD\n"))
        .expect("7aa");
    assert_has_code(
        &rep_short.all_diagnostics(),
        AuditIssueCode::TooShortPeptide,
        "7aa",
    );
    assert_no_code(
        &rep_short.all_diagnostics(),
        AuditIssueCode::TmInCytosolic,
        "7aa",
    );
    assert_no_code(
        &rep_short.all_diagnostics(),
        AuditPassCode::BufferSolubilityPh74Pass,
        "7aa",
    );

    let rep_amb = svc_gfp
        .audit_construct(&ConstructAuditQuery::new(">AMBIG7\nXXXXXXX\n"))
        .expect("amb7");
    assert_has_code(
        &rep_amb.all_diagnostics(),
        AuditIssueCode::AmbiguousResidueSequence,
        "amb7",
    );
    assert_no_code(
        &rep_amb.all_diagnostics(),
        AuditIssueCode::TooShortPeptide,
        "amb7",
    );

    let rep_link = svc_gfp
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">L\nM{}",
            "GGGGS".repeat(20)
        )))
        .expect("linker");
    assert_has_code(
        &rep_link.all_diagnostics(),
        AuditSkippedCode::InterDomainLinkerSkipped,
        "pure linker",
    );
    assert_no_code(
        &rep_link.all_diagnostics(),
        AuditIssueCode::InterDomainLinkerLiability,
        "pure linker",
    );

    let raw_gfp = parse_res(CANONICAL_EGFP);
    let len_u16 = u16::try_from(raw_gfp.len()).expect("len");
    let put = ProtectedCoreAnchor::putative_pocket(10, 40, len_u16);
    assert_eq!(put.kind, CoreAnchorKind::PutativePocketAnchor);
    for anchor in [put, ProtectedCoreAnchor::metal_cluster(10, 40, len_u16)] {
        let crop = compute_soluble_core_crop_with_anchors(
            pvault_core::types::PolypeptideSlice::full_length(&raw_gfp),
            &[anchor],
        );
        assert!(
            !crop.crop_applied
                && !crop
                    .rationale
                    .iter()
                    .any(|r| r.contains("structural metal-coordination core"))
        );
    }
}

#[test]
fn syn3_batch_stage0_validation_and_unanchored_divergent_anchor() {
    let svc = TestVaultBuilder::new()
        .deep_cluster("KRAS_FAM", "P01116", CANONICAL_KRAS_166, &[11, 12, 15])
        .build();
    let kras_g12d = mutate_ascii(CANONICAL_KRAS_166, &[(11, b'D')]);
    let batch_fasta = format!(
        "\u{feff}>empty_one\n>prose\nhello world protein\n>acc\nP00918\n>three\nMet-Ser-His-His-Trp-Gly\n>kras_wt\n{CANONICAL_KRAS_166}\n>kras_g12d\n{kras_g12d}\n"
    );
    let entries = parse_batch_fasta_constructs(&batch_fasta).expect("batch fasta");
    assert_eq!(entries.len(), 6);

    let mut q_cold = ConstructAuditQuery::new("");
    q_cold.batch_construct_seqs = Some(&entries);
    let rep = svc.audit_construct(&q_cold).expect("cold batch");
    assert!(has_issue_sev(
        &rep.issues,
        AuditIssueCode::EmptySequence,
        AuditIssueSeverity::Warning
    ));
    assert_eq!(
        rep.issues
            .iter()
            .filter(|i| i.code == AuditIssueCode::InvalidSequenceInput
                && i.severity == AuditIssueSeverity::Warning)
            .count(),
        3
    );
    assert!(
        !rep.issues
            .iter()
            .any(|i| i.code == AuditIssueCode::BatchHeterogeneousFamiliesWarn)
    );
    let lb = rep.batch_leaderboard.as_ref().expect("leaderboard");
    assert_eq!(lb.len(), 6);
    assert!(
        lb[0].status == pvault_core::epistasis::BatchVariantStatus::Scored
            && lb[1].status == pvault_core::epistasis::BatchVariantStatus::Scored
    );
    for bad_lbl in ["prose", "acc", "three"] {
        let row = lb
            .iter()
            .find(|e| e.construct_label == bad_lbl)
            .expect(bad_lbl);
        assert!(
            matches!(
                row.status,
                pvault_core::epistasis::BatchVariantStatus::Outlier(
                    pvault_core::epistasis::BatchOutlierKind::InvalidSequenceInput
                )
            ) && row.top_defect.is_none()
                && row.mutated_sites == 0
                && row.composite_score.is_none()
                && row.rank >= 3
        );
    }
    let emp = lb
        .iter()
        .find(|e| e.construct_label == "empty_one")
        .expect("empty");
    assert!(
        matches!(
            emp.status,
            pvault_core::epistasis::BatchVariantStatus::Outlier(
                pvault_core::epistasis::BatchOutlierKind::EmptySequence
            )
        ) && emp.top_defect.is_none()
    );
    assert_coherent(&rep, "syn3 cold batch");

    // Unanchored rank-1 divergent ortholog shows ANCHOR
    let hetero = vec![
        format!("unrelated_gfp:{CANONICAL_EGFP}"),
        format!("kras_g12d:{kras_g12d}"),
    ];
    let mut q_h = ConstructAuditQuery::new("");
    q_h.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    q_h.batch_construct_seqs = Some(&hetero);
    let rep_h = svc.audit_construct(&q_h).expect("hetero batch");
    let r1 = &rep_h.batch_leaderboard.as_ref().expect("lb")[0];
    assert_eq!(
        (
            r1.construct_label.as_str(),
            r1.rank,
            rep_h
                .batch_leaderboard_meta
                .as_ref()
                .map(|m| m.ranking_mode),
            r1.top_defect.as_deref()
        ),
        (
            "kras_g12d",
            1,
            Some(BatchRankingMode::DivergentOrtholog),
            Some("ANCHOR")
        )
    );
    assert!(r1.composite_score.is_some_and(|v| v.abs() <= 1e-6));
    assert!(
        rep_h
            .issues
            .iter()
            .any(|i| i.code == AuditIssueCode::BatchHeterogeneousFamiliesWarn)
    );
    assert_coherent(&rep_h, "syn3 hetero");
}

#[test]
fn syn6_explicit_parent_mismatch_and_divergent_escalation() {
    let svc_deep = TestVaultBuilder::new()
        .deep_cluster("KRAS_FAM", "P01116", CANONICAL_KRAS_166, &[11, 12])
        .build();
    let kras_fa = format!(">KRAS_WT\n{CANONICAL_KRAS_166}\n");
    let gfp_parent = format!(">GFP_PARENT\n{CANONICAL_EGFP}\n");

    // Unrelated --parent Warning + homodimer dedup to 1 warning
    let mut q_unrel = ConstructAuditQuery::new(&kras_fa);
    q_unrel.parent = Some(&gfp_parent);
    q_unrel.include_epistasis = true;
    let rep_unrel = svc_deep.audit_construct(&q_unrel).expect("unrel parent");
    assert_eq!(rep_unrel.status, ConstructPreFlightStatus::Warning);
    assert!(has_issue_sev(
        &rep_unrel.issues,
        AuditIssueCode::ParentHomologyMismatch,
        AuditIssueSeverity::Warning
    ));
    assert_coherent(&rep_unrel, "syn6 unrel");

    let hom_fa = format!(">K1\n{CANONICAL_KRAS_166}\n>K2\n{CANONICAL_KRAS_166}\n");
    let mut q_hom = ConstructAuditQuery::new(&hom_fa);
    q_hom.parent = Some(&gfp_parent);
    q_hom.include_epistasis = true;
    let rep_hom = svc_deep.audit_construct(&q_hom).expect("homodimer");
    assert_eq!(
        rep_hom
            .issues
            .iter()
            .filter(|i| i.code == AuditIssueCode::ParentHomologyMismatch
                && i.severity == AuditIssueSeverity::Warning)
            .count(),
        1
    );
    assert_coherent(&rep_hom, "syn6 hom");

    // Divergent ~75% parent escalates monotonically across deep, singleton, and orphan; homologous shallow & unanchored do not
    let div_parent = format!(
        ">KRAS_DIV75\n{}\n",
        mutate_every_step(CANONICAL_KRAS_166, 4)
    );
    let mut q_div = ConstructAuditQuery::new(&kras_fa);
    q_div.parent = Some(&div_parent);
    q_div.include_epistasis = true;
    assert!(has_issue_sev(
        &svc_deep.audit_construct(&q_div).expect("div deep").issues,
        AuditIssueCode::ParentHomologyMismatch,
        AuditIssueSeverity::Warning
    ));

    let svc_solo = TestVaultBuilder::new()
        .single_seq_cluster("KRAS_SOLO", "P01116", CANONICAL_KRAS_166)
        .build();
    assert!(has_issue_sev(
        &svc_solo.audit_construct(&q_div).expect("div solo").issues,
        AuditIssueCode::ParentHomologyMismatch,
        AuditIssueSeverity::Warning
    ));

    let hom_parent = format!(">KRAS_WT_PARENT\n{CANONICAL_KRAS_166}\n");
    let mut q_hom_solo = ConstructAuditQuery::new(&kras_fa);
    q_hom_solo.parent = Some(&hom_parent);
    q_hom_solo.include_epistasis = true;
    assert!(
        !svc_solo
            .audit_construct(&q_hom_solo)
            .expect("hom solo")
            .issues
            .iter()
            .any(|i| i.code == AuditIssueCode::ParentHomologyMismatch)
    );

    let orph_fa = format!(">ORPHAN\n{CANONICAL_EGFP}\n");
    let mut q_orph = ConstructAuditQuery::new(&orph_fa);
    q_orph.parent = Some(&hom_parent);
    assert!(has_issue_sev(
        &svc_deep.audit_construct(&q_orph).expect("orphan").issues,
        AuditIssueCode::ParentHomologyMismatch,
        AuditIssueSeverity::Warning
    ));

    let rep_un = svc_deep
        .audit_construct(&ConstructAuditQuery::new(&format!(
            ">ORTHO\n{}\n",
            mutate_every_step(CANONICAL_KRAS_166, 5)
        )))
        .expect("unanchored");
    assert!(
        !rep_un
            .issues
            .iter()
            .any(|i| i.code == AuditIssueCode::ParentHomologyMismatch)
    );
    assert!(
        rep_un
            .checks
            .skipped
            .iter()
            .any(|s| s.code == AuditSkippedCode::EpistasisFitnessSkipped)
    );
}

#[test]
fn syn6_tag_dms_window_and_short_motif_overlap() {
    let svc_trxa = TestVaultBuilder::new()
        .deep_cluster("TRXA_FAM", "P0AA25", TRXA_108, &[31, 32, 33, 34, 35])
        .build();
    let tagged = format!(">His6_TEV_TrxA\nMGSSHHHHHHSSGENLYFQG{TRXA_108}\n");
    let mut q_tag = ConstructAuditQuery::new(&tagged);
    q_tag.dms_span = Some(cspan(1, 20));
    let rep_tag = svc_trxa.audit_construct(&q_tag).expect("tag dms");
    assert_eq!(rep_tag.status, ConstructPreFlightStatus::Warning);
    assert!(has_issue_sev(
        &rep_tag.issues,
        AuditIssueCode::DmsWindowUnaligned,
        AuditIssueSeverity::Warning
    ));
    assert_coherent(&rep_tag, "syn6 tag dms");

    let mut q_core = ConstructAuditQuery::new(&tagged);
    q_core.dms_span = Some(cspan(25, 40));
    assert!(
        !svc_trxa
            .audit_construct(&q_core)
            .expect("core dms")
            .issues
            .iter()
            .any(|i| i.code == AuditIssueCode::DmsWindowUnaligned)
    );

    let shared_motif = "WKHDPYFTNMGQRLV";
    let (fq, fp) = ("WWWWWWWWWW".repeat(8), "DDDDDDDDDD".repeat(9));
    let ov_fa = format!(">CHIMERA_Q\n{fq}{shared_motif}{fq}\n");
    let mut q_ov = ConstructAuditQuery::new(&ov_fa);
    let p_ov = format!(">UNREL_P\n{fp}{shared_motif}{fp}\n");
    q_ov.parent = Some(&p_ov);
    let rep_ov = svc_trxa.audit_construct(&q_ov).expect("overlap");
    let warn = rep_ov
        .issues
        .iter()
        .find(|i| {
            i.code == AuditIssueCode::ParentHomologyMismatch
                && i.severity == AuditIssueSeverity::Warning
        })
        .expect("warn");
    assert!(
        warn.message.contains("homologous alignment overlap") && !warn.message.contains("< 90.0%")
    );
    assert_coherent(&rep_ov, "syn6 short motif");
}

#[test]
fn dna_io_orf_translation_codon_opt_and_edge_cases() {
    let (_tmp, svc_poly, _) = build_polymorphic_audit_test_service();

    // 1. Default dna_input_mode=Off preserves NucleotideLikeSequence & 0 B dna wire
    let def_rep = svc_poly
        .audit_construct(&ConstructAuditQuery::new(UBIQ_DNA_BAD_MOTIFS))
        .expect("default");
    assert!(
        def_rep.has_issue_code(AuditIssueCode::NucleotideLikeSequence) && def_rep.dna.is_none()
    );

    // 2. LongestOrf translates cleanly, removes BsaI/rare codons, emits primers & edits
    let q_dna = ConstructAuditQuery::new(UBIQ_DNA_BAD_MOTIFS)
        .with_host(ExpressionHost::EColi)
        .with_dna_input_mode(DnaInputMode::LongestOrf)
        .with_emit_dna(true);
    let rep_dna = svc_poly.audit_construct(&q_dna).expect("longest_orf");
    assert!(!rep_dna.has_issue_code(AuditIssueCode::NucleotideLikeSequence));
    assert_eq!((rep_dna.chains.len(), rep_dna.chains[0].seq_len), (1, 30));
    let dna_sec = rep_dna.dna.as_ref().expect("dna");
    let tr = dna_sec.chains[0].translation.as_ref().expect("translation");
    assert_eq!(
        (
            tr.frame,
            tr.transl_table,
            tr.cds_bp_span.start_bp1,
            tr.cds_bp_span.end_bp1,
            tr.alt_start_used
        ),
        (1, DnaTranslTable::Bacterial11, 1, 90, false)
    );
    let opt = dna_sec.chains[0].optimization.as_ref().expect("opt");
    let before = opt.before_qc.as_ref().expect("before_qc");
    assert_eq!(opt.host, DnaCodonHost::EColiK12);
    assert!(opt.optimized_dna.as_deref().is_some_and(|s| s.len() == 93));
    assert!(
        before.restriction_hits >= 1
            && opt.after_qc.restriction_hits == 0
            && opt.after_qc.rare_codon_stalls == 0
    );
    assert!(
        opt.after_qc.cai >= before.cai
            && opt.forward_primer.is_some()
            && opt.reverse_primer.is_some()
            && !opt.edits.is_empty()
    );
}

#[test]
fn dna_io_large_cds_rna_frame1_and_fail_closed_controls() {
    let (_tmp, svc_poly, _) = build_polymorphic_audit_test_service();
    let big_dna = format!(">big_cds\nATG{}TAA", "GCT".repeat(5_999));
    let p_big = parse_audit_chains_tolerant_with_dna(
        &big_dna,
        DnaInputMode::LongestOrf,
        DnaTranslTable::Standard1,
    );
    assert_eq!(
        (
            p_big.chains[0].residues.len(),
            p_big.dna_translations[0].metadata.cds_bp_span.end_bp1
        ),
        (6_000, 18_000)
    );

    let p_rna = parse_audit_chains_tolerant_with_dna(
        ">rna\nAUGCAGAUCUUCGUGAAGACCCUGACCGGCAAGACCAUCACCCUGGAAUAA",
        DnaInputMode::LongestOrf,
        DnaTranslTable::Standard1,
    );
    assert!(
        !p_rna.chains[0].residues.contains(&Residue::U)
            && p_rna.chains[0].residues[0] == Residue::M
            && p_rna.chains[0].residues.len() == 16
    );

    let p_f1 = parse_audit_chains_tolerant_with_dna(
        ">short\nATGGCTAAATAA",
        DnaInputMode::Frame1,
        DnaTranslTable::Standard1,
    );
    assert_eq!(
        p_f1.chains[0].residues,
        vec![Residue::M, Residue::A, Residue::K]
    );

    let protein =
        ">Ubiq\nMQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";
    let p_prot = parse_audit_chains_tolerant_with_dna(
        protein,
        DnaInputMode::LongestOrf,
        DnaTranslTable::Standard1,
    );
    assert!(p_prot.chains.is_empty() && p_prot.dna_translations.is_empty());
    assert!(
        p_prot
            .issues
            .iter()
            .any(|i| i.code == AuditIssueCode::InvalidSequenceInput && i.chain_id.is_none())
    );

    let bad_enz = vec!["NotARealEnzyme99".to_owned()];
    assert!(
        svc_poly
            .audit_construct(
                &ConstructAuditQuery::new(protein)
                    .with_emit_dna(true)
                    .with_avoid_enzymes(&bad_enz)
            )
            .expect_err("bad enzyme")
            .to_string()
            .contains("Unknown restriction enzyme")
    );
}

#[test]
fn rw14_summary_detail_compacts_report_dna_preserving_qc_primers_and_translation() {
    let svc_cah2 = TestVaultBuilder::new()
        .deep_cluster("CAH2_FAM", "P00918", CANONICAL_CAH2_260, &[93, 95, 118])
        .build();
    let fasta = format!(">CAH2_WT\n{CANONICAL_CAH2_260}\n");
    let mut q_std = ConstructAuditQuery::new(&fasta);
    q_std.detail = AuditDetailLevel::Standard;
    q_std.emit_dna = DnaEmitMode::from_bool(true);
    let rep_std = svc_cah2.audit_construct(&q_std).expect("std");
    let mut q_sum = ConstructAuditQuery::new(&fasta);
    q_sum.detail = AuditDetailLevel::Summary;
    q_sum.emit_dna = DnaEmitMode::from_bool(true);
    let rep_sum = svc_cah2.audit_construct(&q_sum).expect("sum");

    let (std_dna, sum_dna) = (
        rep_std.dna.as_ref().expect("std"),
        rep_sum.dna.as_ref().expect("sum"),
    );
    let (std_opt, sum_opt) = (
        std_dna.chains[0].optimization.as_ref().expect("std opt"),
        sum_dna.chains[0].optimization.as_ref().expect("sum opt"),
    );
    assert!(std_opt.optimized_dna.is_some() && !std_opt.dna_spilled);
    assert!(sum_opt.optimized_dna.is_none() && sum_opt.edits.is_empty() && sum_opt.dna_spilled);
    assert_eq!(
        (
            &sum_opt.after_qc,
            &sum_opt.before_qc,
            sum_opt.length_bp,
            sum_opt.edits_total_count,
            sum_opt.host,
            sum_opt.transl_table
        ),
        (
            &std_opt.after_qc,
            &std_opt.before_qc,
            std_opt.length_bp,
            std_opt.edits_total_count,
            std_opt.host,
            std_opt.transl_table
        )
    );
    assert_eq!(
        (&sum_opt.forward_primer, &sum_opt.reverse_primer),
        (&std_opt.forward_primer, &std_opt.reverse_primer)
    );
    assert!(format!("{sum_dna:?}").len() * 2 < format!("{std_dna:?}").len());

    let cds_fa = format!(
        ">CAH2_CDS\n{}\n",
        std_opt.optimized_dna.as_deref().expect("cds")
    );
    let mut q_cds = ConstructAuditQuery::new(&cds_fa);
    q_cds.dna_input_mode = DnaInputMode::LongestOrf;
    q_cds.detail = AuditDetailLevel::Summary;
    q_cds.emit_dna = DnaEmitMode::from_bool(true);
    let rep_cds = svc_cah2.audit_construct(&q_cds).expect("cds sum");
    let cds_ch = &rep_cds.dna.as_ref().expect("dna").chains[0];
    assert_eq!(
        cds_ch.translation.as_ref().expect("tr").transl_table,
        DnaTranslTable::Bacterial11
    );
    assert!(
        cds_ch
            .translation
            .as_ref()
            .expect("tr")
            .original_cds_dna
            .is_none()
    );
    let cds_opt = cds_ch.optimization.as_ref().expect("opt");
    assert!(cds_opt.dna_spilled && cds_opt.optimized_dna.is_none() && cds_opt.before_qc.is_some());
    assert_coherent(&rep_cds, "rw14 summary dna");
}

#[test]
fn audit_adt_trust_ingress_ensembl_glued_three_letter_pir_comments_and_monomer_truncation() {
    // 1. Ensembl IDs rejected fail-closed as pasted accessions
    for acc in ["ENSP00000269305", "ENSMUSP00000000001.2", "ENSG00000141510"] {
        let p = parse_audit_chains_tolerant(acc);
        assert!(p.chains.is_empty(), "{acc} must be rejected");
        assert!(
            p.issues
                .iter()
                .any(|i| i.code == AuditIssueCode::InvalidSequenceInput),
            "{acc} must emit INVALID_SEQUENCE_INPUT: {:?}",
            p.issues
        );
    }

    // 2. Glued TitleCase 3-letter AA rejected fail-closed (single-letter all-caps preserved)
    let glued = parse_audit_chains_tolerant("MetAsnIlePheGluMetLeuArg");
    assert!(
        glued.chains.is_empty(),
        "glued 3-letter AA must be rejected"
    );
    assert!(
        glued
            .issues
            .iter()
            .any(|i| i.code == AuditIssueCode::InvalidSequenceInput),
        "glued 3-letter AA must emit INVALID_SEQUENCE_INPUT: {:?}",
        glued.issues
    );
    let single_upper = parse_audit_chains_tolerant("MNIFEMLRIDEG");
    assert_eq!(single_upper.chains.len(), 1);

    // 3. PIR `;` comment lines stripped cleanly in FASTA mode
    let pir = parse_audit_chains_tolerant(
        "; PIR comment line\n>chainA\nMNIFEMLRIDEG\n; inline PIR note\nLRLKIYKDTEGY\n",
    );
    assert_eq!(pir.chains.len(), 1);
    assert_eq!(pir.chains[0].residues.len(), 24);
    assert!(
        pir.issues.is_empty(),
        "PIR `;` comments must not emit warnings: {:?}",
        pir.issues
    );

    // 4. Monomer vs Multimer `AUDIT_INPUT_TRUNCATED_WARN` remediation cardinality
    let giant_mono = "A".repeat(MAX_AUDIT_RESIDUES + 100);
    let p_mono = parse_audit_chains_tolerant(&giant_mono);
    let mono_warn = p_mono
        .issues
        .iter()
        .find(|i| i.code == AuditIssueCode::AuditInputTruncatedWarn)
        .expect("monomer truncation warn");
    let mono_rem = mono_warn.remediation.as_deref().unwrap_or("");
    assert!(
        !mono_rem.contains("hetero-oligomeric"),
        "monomer truncation must not advise splitting hetero-oligomeric assemblies: {mono_rem}"
    );
}

#[test]
fn new05_nucleotide_aware_ingress_handles_wrapped_lowercase_rna_dna_and_rejects_prose() {
    // 1. Raw wrapped & indented lowercase RNA (`a/c/g/u/n` with newlines/spaces) translates cleanly
    //    under both `LongestOrf` and `Frame1` instead of failing protein prose detection on `u`.
    let wrapped_rna = "augucuaaaggcgaagaacuguuuacuggcgugguuccgauucugguu\n  gaacuggauggcgauguuaacggccacaaauuuucuguuagcggc\n  gaaggcgaaggcgaugcuaccuauggcaaacugacccugaaauaa";
    for mode in [DnaInputMode::LongestOrf, DnaInputMode::Frame1] {
        let parsed =
            parse_audit_chains_tolerant_with_dna(wrapped_rna, mode, DnaTranslTable::Standard1);
        assert_eq!(
            parsed.chains.len(),
            1,
            "wrapped lowercase RNA must translate under {mode:?}: {:?}",
            parsed.issues
        );
        assert_eq!(parsed.dna_translations.len(), 1);
        assert_eq!(parsed.chains[0].residues[0], Residue::M);
        assert_eq!(parsed.chains[0].residues.len(), 45);
        assert!(
            !parsed
                .issues
                .iter()
                .any(|i| i.code == AuditIssueCode::InvalidSequenceInput),
            "wrapped lowercase RNA must not emit INVALID_SEQUENCE_INPUT: {:?}",
            parsed.issues
        );
    }

    // Wrapped lowercase RNA containing `n` + numbered GenBank 10-bp blocks also passes cleanly.
    let wrapped_rna_n = "augucuaaaggcgaagaacuguuuacuggcgugguuccgauucugguu\n  gaacuggauggcgauguuaacggcnnncccaaauuuucuguuagcggcuaa";
    let parsed_n = parse_audit_chains_tolerant_with_dna(
        wrapped_rna_n,
        DnaInputMode::LongestOrf,
        DnaTranslTable::Standard1,
    );
    assert_eq!(
        parsed_n.chains.len(),
        1,
        "wrapped lowercase RNA with `n` must translate cleanly: {:?}",
        parsed_n.issues
    );

    // 2. Raw wrapped & indented lowercase DNA translates cleanly under `LongestOrf`.
    let wrapped_dna = "atgtctaaaggcgaagaactgtttactggcgtggttccgattctggtt\n  gaactggatggcgatgttaacggccacaaattttctgttagcggc\n  gaaggcgaaggcgatgctacctatggcaaactgaccctgaaataa";
    let parsed_dna = parse_audit_chains_tolerant_with_dna(
        wrapped_dna,
        DnaInputMode::LongestOrf,
        DnaTranslTable::Standard1,
    );
    assert_eq!(
        parsed_dna.chains.len(),
        1,
        "wrapped lowercase DNA must translate cleanly: {:?}",
        parsed_dna.issues
    );
    assert_eq!(parsed_dna.chains[0].residues.len(), 45);

    // 3. Real English prose under `LongestOrf` is still rejected fail-closed with
    //    nucleotide-accurate error wording (never "amino acid sequence").
    for prose in [
        "Please audit this RNA construct for E. coli expression.",
        "this is not a valid rna sequence at all",
    ] {
        let parsed_prose = parse_audit_chains_tolerant_with_dna(
            prose,
            DnaInputMode::LongestOrf,
            DnaTranslTable::Standard1,
        );
        assert!(
            parsed_prose.chains.is_empty(),
            "prose must be rejected under LongestOrf: {prose}"
        );
        let issue = parsed_prose
            .issues
            .iter()
            .find(|i| i.code == AuditIssueCode::InvalidSequenceInput)
            .expect("INVALID_SEQUENCE_INPUT on prose");
        assert!(
            issue.message.contains("DNA/RNA nucleotide sequence"),
            "expected nucleotide-accurate error wording, got: {}",
            issue.message
        );
        assert!(
            !issue.message.contains("amino acid sequence"),
            "nucleotide prose error must not say 'amino acid sequence': {}",
            issue.message
        );
    }
}
