//! Unit & End-to-End Integration Tests for Wave 2 PR 6 (`RM-143` / `E36`):
//! Native DNA Sequence I/O, Pre-Residue ORF Translation, Codon Optimization, and Glass-Box QC.

use super::fixtures::build_polymorphic_audit_test_service;
use crate::{
    AuditDiagnosticCode, ConstructAuditQuery, VaultAuditExt, parse_audit_chains_tolerant_with_dna,
};
use pvault_core::biophysics::ExpressionHost;
use pvault_core::dna::{DnaCodonHost, DnaInputMode, DnaTranslTable};
use pvault_core::types::Residue;

fn ubiq_dna_with_bad_motifs() -> &'static str {
    // Translates cleanly to 30 aa Ubiquitin N-term fragment (MQIFVKTLTGKTITLEVEPSDTIENVKAKI)
    // Deliberately includes E. coli rare codons (ATA/CTA/AGG) and BsaI (GGTCTC -> G-L) + RBS (AGGAGG)
    ">ubiq_cds\n\
     ATGCAGATCTTCGTGAAGACCCTAACCGGTCTCACCATAACCCTGGAAGTGGAGCCGAGCGATACCATCGAAAACGTGAAGGCGAAGATCTAA"
}

#[test]
fn wave2_pr6_default_dna_mode_off_preserves_nucleotide_fail_closed_and_zero_dna_wire() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let report = svc
        .audit_construct(&ConstructAuditQuery::new(ubiq_dna_with_bad_motifs()))
        .expect("default audit");
    assert!(
        report.has_issue_code(AuditDiagnosticCode::NucleotideLikeSequence),
        "Default dna_input_mode=Off must preserve NUCLEOTIDE_LIKE_SEQUENCE fail-closed behavior"
    );
    assert!(
        report.dna.is_none(),
        "Default dna_input_mode=Off && emit_dna=Off must emit 0 B (dna: None)"
    );
}

#[test]
fn wave2_pr6_longest_orf_translates_and_emits_before_after_qc_and_primers() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let q = ConstructAuditQuery::new(ubiq_dna_with_bad_motifs())
        .with_host(ExpressionHost::EColi)
        .with_dna_input_mode(DnaInputMode::LongestOrf)
        .with_emit_dna(true);
    let report = svc.audit_construct(&q).expect("dna longest_orf audit");

    assert!(
        !report.has_issue_code(AuditDiagnosticCode::NucleotideLikeSequence),
        "Translated DNA ORF must NOT emit NUCLEOTIDE_LIKE_SEQUENCE"
    );
    assert_eq!(report.chains.len(), 1);
    assert_eq!(report.chains[0].seq_len, 30);

    let dna_sec = report.dna.as_ref().expect("dna section present");
    assert_eq!(dna_sec.input_mode, DnaInputMode::LongestOrf);
    assert_eq!(dna_sec.chains.len(), 1);
    let ch = &dna_sec.chains[0];
    let tr = ch.translation.as_ref().expect("translation metadata");
    assert_eq!(tr.frame, 1);
    assert_eq!(tr.transl_table, DnaTranslTable::Bacterial11);
    assert_eq!(tr.cds_bp_span.start_bp1, 1);
    assert_eq!(tr.cds_bp_span.end_bp1, 90);
    assert!(!tr.alt_start_used);

    let opt = ch.optimization.as_ref().expect("optimization result");
    assert_eq!(opt.host, DnaCodonHost::EColiK12);
    assert!(opt.optimized_dna.as_deref().is_some_and(|s| s.len() == 93));
    let before = opt.before_qc.as_ref().expect("before_qc for DNA input");
    assert!(
        before.restriction_hits >= 1,
        "BsaI site must be caught in before_qc"
    );
    assert_eq!(
        opt.after_qc.restriction_hits, 0,
        "BsaI must be removed in after_qc"
    );
    assert_eq!(opt.after_qc.rare_codon_stalls, 0);
    assert!(opt.after_qc.cai >= before.cai);
    assert!(opt.forward_primer.is_some());
    assert!(opt.reverse_primer.is_some());
    assert!(!opt.edits.is_empty());
}

#[test]
fn wave2_pr6_pre_residue_stage_handles_large_cds_rna_and_short_frame1() {
    // 1. > 16,384 bp CDS (6,000 aa = 18,000 bp) must NOT truncate at 16,384 characters!
    let mut big_dna = String::with_capacity(18_006);
    big_dna.push_str(">big_cds\nATG");
    for _ in 0..5_999 {
        big_dna.push_str("GCT"); // Ala
    }
    big_dna.push_str("TAA");
    let parsed_big = parse_audit_chains_tolerant_with_dna(
        &big_dna,
        DnaInputMode::LongestOrf,
        DnaTranslTable::Standard1,
    );
    assert_eq!(parsed_big.chains.len(), 1);
    assert_eq!(
        parsed_big.chains[0].residues.len(),
        6_000,
        "18,000 bp CDS must translate all 6,000 aa without truncating at 16,384 bp"
    );
    assert_eq!(parsed_big.dna_translations.len(), 1);
    assert_eq!(
        parsed_big.dna_translations[0].metadata.cds_bp_span.end_bp1,
        18_000
    );

    // 2. RNA U bases must translate cleanly (NOT misclassified as Selenocysteine Residue::U)
    let rna = ">rna_cds\nAUGCAGAUCUUCGUGAAGACCCUGACCGGCAAGACCAUCACCCUGGAAUAA";
    let parsed_rna = parse_audit_chains_tolerant_with_dna(
        rna,
        DnaInputMode::LongestOrf,
        DnaTranslTable::Standard1,
    );
    assert_eq!(parsed_rna.chains.len(), 1);
    assert!(!parsed_rna.chains[0].residues.contains(&Residue::U));
    assert_eq!(parsed_rna.chains[0].residues[0], Residue::M);
    assert_eq!(parsed_rna.chains[0].residues.len(), 16);

    // 3. Explicit Frame1 translates < 15 bp short DNA bypassing evaluate_nucleotide_like_sequence
    let short_dna = ">short\nATGGCTAAATAA";
    let parsed_f1 = parse_audit_chains_tolerant_with_dna(
        short_dna,
        DnaInputMode::Frame1,
        DnaTranslTable::Standard1,
    );
    assert_eq!(parsed_f1.chains.len(), 1);
    assert_eq!(
        parsed_f1.chains[0].residues,
        vec![Residue::M, Residue::A, Residue::K]
    );
    assert_eq!(parsed_f1.dna_translations.len(), 1);

    // 4. Real protein sequence under explicit LongestOrf fails closed with INVALID_SEQUENCE_INPUT
    //    (zero implicit fallback to protein mode; INV-DNA-FAIL-CLOSED-1).
    let protein = ">Ubiquitin_WT\nMQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";
    let parsed_prot = parse_audit_chains_tolerant_with_dna(
        protein,
        DnaInputMode::LongestOrf,
        DnaTranslTable::Standard1,
    );
    assert!(
        parsed_prot.chains.is_empty(),
        "Explicit LongestOrf must fail closed on protein amino-acid letters (got {} chains)",
        parsed_prot.chains.len()
    );
    assert!(parsed_prot.dna_translations.is_empty());
    assert!(
        parsed_prot.issues.iter().any(|i| {
            i.code == AuditDiagnosticCode::InvalidSequenceInput && i.chain_id.is_none()
        })
    );

    // 5. Invalid custom enzyme fails closed
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let bad_enz = vec!["NotARealEnzyme99".to_owned()];
    let err = svc
        .audit_construct(
            &ConstructAuditQuery::new(protein)
                .with_emit_dna(true)
                .with_avoid_enzymes(&bad_enz),
        )
        .expect_err("unknown enzyme must fail closed");
    assert!(err.to_string().contains("Unknown restriction enzyme"));
}
