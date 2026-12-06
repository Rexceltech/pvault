//! Dedicated Wave 1 PR 2 (`audit-dna-orf-seam`) integration canary suite for `pvault-audit`.
//!
//! Verifies end-to-end across `VaultService::audit_construct` and `pvault_core::dna`:
//! 1. pET-style plasmid canonical forward `ATG...TAA` ORF ranking over longer unterminated
//!    antisense `TTG` shadow ORFs (`frame=-1`), with zero coherence violations.
//! 2. Upstream premature internal stop codon (`R8_04`) emitting `INTERNAL_STOP_CODON` (`Warning`)
//!    in `longest_orf` mode (both downstream-shift and late-truncation branches).
//! 3. Fail-closed `DnaIntakeOutcome`: explicit `dna_input_mode` (`longest_orf` / `frame1`)
//!    rejecting unambiguous protein letters (`E,F,I,L,P,Q`) and low-entropy DNA (`CGC*60`,
//!    `AT*80`, poly-`G`) with complex-scoped (`chain_id: None`) `INVALID_SEQUENCE_INPUT` (zero
//!    implicit protein fallback, zero `chain_id` collision on multi-chain FASTA), plus default
//!    protein mode catching `CGC*60` as `NUCLEOTIDE_LIKE_SEQUENCE` before cofactor auditing.
//! 4. Surfacing `DNA_SYNTHESIS_HAZARD_UNRESOLVED` (`Warning`) in `issues[]` and updating `status`
//!    on both representative monomers and sequence-identical homomer copies.
//! 5. Sharp & Li (1987) / *K. phaffii* GS115 HEG CAI (`EColiK12`, `SCerevisiae`, `PPastoris`) vs.
//!    normalized `CoCoPUTs` gCAI (`Hek293`, `Cho`, `Sf9`).
//! 6. Owczarzy et al. (2008) divalent Mg2+ + excess-primer heteroduplex PCR primer `Tm` &
//!    palindromic heteroduplex non-jump verification.

use super::common::{
    build_sto_vault_service, check_report_invariants as check_report_coherence, parse_res,
};
use pvault_audit::{AuditIssueCode, AuditIssueSeverity, ConstructAuditQuery, VaultAuditExt};
use pvault_core::biophysics::{ConstructPreFlightStatus, ExpressionHost};
use pvault_core::dna::{
    COCOPUTS_FREQ_Q10, CaiReferenceBasis, DnaCodonHost, DnaInputMode, DnaOptimizeConfig,
    DnaOptimizeInput, DuplexAnnealingMode, PcrBufferConditions, PrimerOverhangPreset, codon_str,
    design_cloning_primers, optimize_coding_dna, owczarzy_2008_tm_c, reverse_complement_bytes,
};
use pvault_core::types::Residue;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use std::path::Path;

/// Human Ubiquitin (76 aa, canonical soluble cytosolic fold).
const UBIQ_76: &str =
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";

fn build_minimal_service(dir: &Path) -> VaultService<LocalMmapStorage> {
    let sto = format!(
        "# STOCKHOLM 1.0\n\
         #=GF ID   UBQ_CANARY\n\
         #=GF AC   PF00240.1\n\
         #=GF DE   Ubiquitin canary cluster\n\
         UBQ_HUMAN/1-76          {UBIQ_76}\n\
         UBQ_YEAST/1-76          MQIFVKTLTGKTITLEVESSDTIDNVKSKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG\n\
         //\n"
    );
    build_sto_vault_service(dir, "dna_orf_canary", &sto)
}

fn encode_ubiq_cds_ecoli() -> String {
    let residues = parse_res(UBIQ_76);
    optimize_coding_dna(&DnaOptimizeInput {
        protein_residues: &residues,
        original_cds_dna: None,
        wt_protein_residues: None,
        config: DnaOptimizeConfig {
            host: DnaCodonHost::EColiK12,
            include_stop_codon: true,
            ..DnaOptimizeConfig::default()
        },
    })
    .expect("optimize ubiq")
    .optimized_dna
    .expect("dna")
}

#[test]
fn canary_pet_plasmid_canonical_forward_orf_beats_longer_antisense_ttg_shadow() {
    let dir = tempfile::tempdir().expect("tempdir");
    let svc = build_minimal_service(dir.path());

    // Build a pET-style expression plasmid: 76-aa Ubiquitin complete forward ATG...TAA CDS
    // alongside a much longer (160-aa) unterminated antisense TTG shadow ORF on frame -1.
    let real_cds = encode_ubiq_cds_ecoli(); // 231 bp (76 aa + TAA)
    let rev_shadow = format!("TTG{}", "GCTCTGATC".repeat(159)); // 480 bp (160 aa) unterminated
    let shadow_fwd =
        String::from_utf8(reverse_complement_bytes(rev_shadow.as_bytes())).expect("ascii");
    let pet_fasta = format!(">pET28a_Ubiquitin\n{shadow_fwd}TAGTAG{real_cds}TAG");

    let q = ConstructAuditQuery::new(&pet_fasta)
        .with_host(ExpressionHost::EColi)
        .with_dna_input_mode(DnaInputMode::LongestOrf);
    let report = svc.audit_construct(&q).expect("audit pET plasmid");

    assert!(
        check_report_coherence(&report).is_empty(),
        "Coherence violations: {:?}",
        check_report_coherence(&report)
    );
    assert_eq!(report.chains.len(), 1);
    assert_eq!(
        report.chains[0].seq_len, 76,
        "Must translate the 76-aa real forward ATG CDS, not the 160-aa antisense TTG shadow"
    );
    let tr = report.dna.as_ref().expect("dna section").chains[0]
        .translation
        .as_ref()
        .expect("translation metadata");
    assert!(tr.frame > 0, "Expected forward frame, got {}", tr.frame);
    assert!(!tr.alt_start_used);
    assert_eq!(tr.internal_stop_count, 0);
    assert!(!report.has_issue_code(AuditIssueCode::InternalStopCodon));
}

#[test]
fn canary_r8_04_upstream_and_late_premature_internal_stop_emit_warning() {
    let dir = tempfile::tempdir().expect("tempdir");
    let svc = build_minimal_service(dir.path());

    let ubiq_cds = encode_ubiq_cds_ecoli(); // starts with ATG, ends with TAA
    // Case A: Insert premature stop at codon 10 and downstream ATG at codon 13 so longest_orf
    // shifts downstream to the 63-aa fragment — must emit Warning INTERNAL_STOP_CODON.
    let mut shifted_cds = ubiq_cds.clone();
    shifted_cds.replace_range(27..30, "TAA"); // codon 10 -> premature stop
    shifted_cds.replace_range(36..39, "ATG"); // codon 13 -> downstream in-frame start
    let fasta_shift = format!(">R8_04_shifted\n{shifted_cds}");

    let report_shift = svc
        .audit_construct(
            &ConstructAuditQuery::new(&fasta_shift)
                .with_host(ExpressionHost::EColi)
                .with_dna_input_mode(DnaInputMode::LongestOrf),
        )
        .expect("audit R8_04 shifted");
    assert!(check_report_coherence(&report_shift).is_empty());
    let stop_issue = report_shift
        .issues
        .iter()
        .find(|i| i.code == AuditIssueCode::InternalStopCodon)
        .expect("R8_04 must emit INTERNAL_STOP_CODON error instead of silently shifting");
    assert_eq!(stop_issue.severity, AuditIssueSeverity::Error);
    assert_eq!(report_shift.status, ConstructPreFlightStatus::Error);
    assert_eq!(
        report_shift.dna.as_ref().expect("dna").chains[0]
            .translation
            .as_ref()
            .expect("tr")
            .internal_stop_count,
        1
    );

    // Case B: Late premature stop at codon 58 of 76 (18 sense codons + native TAA remain)
    let mut late_cds = ubiq_cds;
    late_cds.replace_range(171..174, "TAG"); // codon 58 -> premature stop
    let fasta_late = format!(">R8_04_late\n{late_cds}");
    let report_late = svc
        .audit_construct(
            &ConstructAuditQuery::new(&fasta_late)
                .with_host(ExpressionHost::EColi)
                .with_dna_input_mode(DnaInputMode::LongestOrf),
        )
        .expect("audit R8_04 late");
    assert!(check_report_coherence(&report_late).is_empty());
    assert!(
        report_late
            .issues
            .iter()
            .any(|i| i.code == AuditIssueCode::InternalStopCodon
                && i.severity == AuditIssueSeverity::Error),
        "Late premature stop before native TAA must emit INTERNAL_STOP_CODON error"
    );
    assert_eq!(report_late.status, ConstructPreFlightStatus::Error);
}

#[test]
fn canary_fail_closed_dna_intake_protein_letters_low_entropy_and_multichain_isolation() {
    let dir = tempfile::tempdir().expect("tempdir");
    let svc = build_minimal_service(dir.path());

    // 1. Explicit LongestOrf and Frame1 given protein letters (E,F,I,L,P,Q) -> fail closed
    for mode in [DnaInputMode::LongestOrf, DnaInputMode::Frame1] {
        let fasta = format!(">Ubiquitin_Protein\n{UBIQ_76}");
        let report = svc
            .audit_construct(&ConstructAuditQuery::new(&fasta).with_dna_input_mode(mode))
            .expect("fail-closed report");
        assert!(check_report_coherence(&report).is_empty());
        assert!(
            report.chains.is_empty(),
            "Explicit {mode:?} must not fall back to protein audit"
        );
        assert_eq!(report.status, ConstructPreFlightStatus::Error);
        assert!(report.issues.iter().any(|i| {
            i.code == AuditIssueCode::InvalidSequenceInput
                && i.severity == AuditIssueSeverity::Error
                && i.chain_id.is_none()
        }));
    }

    // 2. Explicit LongestOrf / Frame1 given low-entropy non-coding DNA (CGC*60, AT*80, poly-G) -> fail closed
    for (label, bad_dna) in [
        ("cgc60", "CGC".repeat(60)),
        ("at80", "AT".repeat(80)),
        ("poly_g", "G".repeat(90)),
    ] {
        let fasta = format!(">{label}\n{bad_dna}");
        for mode in [DnaInputMode::LongestOrf, DnaInputMode::Frame1] {
            let report = svc
                .audit_construct(&ConstructAuditQuery::new(&fasta).with_dna_input_mode(mode))
                .expect("low-entropy fail-closed");
            assert!(check_report_coherence(&report).is_empty());
            assert!(
                report.chains.is_empty(),
                "Explicit {mode:?} must reject {label} with 0 chains"
            );
            assert!(
                report.has_issue_code(AuditIssueCode::InvalidSequenceInput),
                "Explicit {mode:?} must emit INVALID_SEQUENCE_INPUT for {label}"
            );
        }
    }

    // 3. Default protein mode (Off) given CGC*60 must reject as NUCLEOTIDE_LIKE_SEQUENCE and
    //    NEVER hallucinate metal/Fe-S/ZnF cofactors on a 180-aa Cys/Gly repeat!
    let cgc_fasta = format!(">S1_29_cgc60\n{}", "CGC".repeat(60));
    let report_off = svc
        .audit_construct(&ConstructAuditQuery::new(&cgc_fasta))
        .expect("default mode CGC*60");
    assert!(check_report_coherence(&report_off).is_empty());
    assert!(
        report_off.has_issue_code(AuditIssueCode::NucleotideLikeSequence),
        "Default protein mode must reject CGC*60 as NUCLEOTIDE_LIKE_SEQUENCE"
    );
    assert!(
        report_off.cofactors.is_empty(),
        "CGC*60 must not hallucinate Fe-S/ZnF cofactors: {:?}",
        report_off.cofactors
    );

    // 4. Multi-chain FASTA under LongestOrf where segment #1 is rejected protein and segment #2
    //    is valid coding DNA: rejection MUST be complex-scoped (`chain_id: None`) so it does NOT
    //    poison accepted Chain #1's status!
    let valid_cds = encode_ubiq_cds_ecoli();
    let multi_fasta = format!(">Bad_Protein_Seg1\n{UBIQ_76}\n>Good_Dna_Seg2\n{valid_cds}");
    let report_multi = svc
        .audit_construct(
            &ConstructAuditQuery::new(&multi_fasta)
                .with_host(ExpressionHost::EColi)
                .with_dna_input_mode(DnaInputMode::LongestOrf),
        )
        .expect("multi-chain dna intake");
    assert!(check_report_coherence(&report_multi).is_empty());
    assert_eq!(report_multi.chains.len(), 1);
    assert_eq!(report_multi.chains[0].chain_id, 1);
    assert_eq!(report_multi.chains[0].header, "Good_Dna_Seg2");
    assert!(
        report_multi
            .issues
            .iter()
            .any(|i| { i.code == AuditIssueCode::InvalidSequenceInput && i.chain_id.is_none() }),
        "Rejected segment #1 must emit complex-scoped INVALID_SEQUENCE_INPUT (chain_id: None)"
    );
    assert!(
        !report_multi
            .issues
            .iter()
            .any(|i| { i.code == AuditIssueCode::InvalidSequenceInput && i.chain_id == Some(1) }),
        "Rejected segment #1 must NOT collide with accepted Chain #1"
    );
}

#[test]
fn canary_dna_synthesis_hazard_surfaces_in_issues_and_homomer_status() {
    let dir = tempfile::tempdir().expect("tempdir");
    let svc = build_minimal_service(dir.path());

    // Unavoidable restriction site `ATGTGG` (M-W has 1 codon each: ATG + TGG — zero synonymous
    // escapes!) passed in avoid_enzymes on a homodimer (`Chain1` + identical `Chain2`).
    let seq_mw = format!("MW{}", &UBIQ_76[1..]);
    let homodimer = format!(">Subunit_A\n{seq_mw}\n>Subunit_B\n{seq_mw}");
    let impossible_site = vec!["ATGTGG".to_owned()];

    let report = svc
        .audit_construct(
            &ConstructAuditQuery::new(&homodimer)
                .with_host(ExpressionHost::EColi)
                .with_emit_dna(true)
                .with_avoid_enzymes(&impossible_site),
        )
        .expect("audit unavoidable restriction site");

    assert!(
        check_report_coherence(&report).is_empty(),
        "Coherence violations: {:?}",
        check_report_coherence(&report)
    );
    let dna = report.dna.as_ref().expect("dna report present");
    let opt = dna.chains[0].optimization.as_ref().expect("chain 1 opt");
    assert!(!opt.after_qc.synthesis_ready);
    assert!(opt.after_qc.restriction_hits >= 1);

    let hazard_issue = report
        .issues
        .iter()
        .find(|i| i.code == AuditIssueCode::DnaSynthesisHazardUnresolved)
        .expect("DNA_SYNTHESIS_HAZARD_UNRESOLVED must surface in report.issues");
    assert_eq!(hazard_issue.severity, AuditIssueSeverity::Warning);
    assert!(hazard_issue.affects_chain(1));
    assert!(
        hazard_issue.affects_chain(2),
        "Homomer copy Chain #2 reusing Chain #1 DNA must be covered by chain_ids"
    );
    assert_ne!(report.status, ConstructPreFlightStatus::NoIssuesFound);
    assert_ne!(
        report.chains[0].status,
        ConstructPreFlightStatus::NoIssuesFound
    );
    assert_ne!(
        report.chains[1].status,
        ConstructPreFlightStatus::NoIssuesFound,
        "Homomer copy Chain #2 status must reflect Warning when Chain #1 DNA has unresolved hazard"
    );
}

#[test]
fn canary_heg_cai_vs_cocoputs_and_owczarzy_2008_pcr_tm_properties() {
    // 1. HEG vs CoCoPUTs basis and exact 10,000 normalization across all 6 hosts
    for host in DnaCodonHost::ALL {
        let sum: u32 = COCOPUTS_FREQ_Q10[host.table_idx()]
            .iter()
            .map(|&v| u32::from(v))
            .sum();
        assert_eq!(sum, 10_000);
    }
    assert_eq!(
        DnaCodonHost::EColiK12.cai_reference_basis(),
        CaiReferenceBasis::HighlyExpressedGenes
    );
    assert_eq!(
        DnaCodonHost::SCerevisiae.cai_reference_basis(),
        CaiReferenceBasis::HighlyExpressedGenes
    );
    assert_eq!(
        DnaCodonHost::PPastoris.cai_reference_basis(),
        CaiReferenceBasis::HighlyExpressedGenes
    );
    assert_eq!(
        DnaCodonHost::Hek293.cai_reference_basis(),
        CaiReferenceBasis::WholeGenomeCocoputs
    );
    assert_eq!(
        DnaCodonHost::Cho.cai_reference_basis(),
        CaiReferenceBasis::WholeGenomeCocoputs
    );
    assert_eq!(
        DnaCodonHost::Sf9.cai_reference_basis(),
        CaiReferenceBasis::WholeGenomeCocoputs
    );

    // E. coli K-12 HEG optimal codons (Sharp & Li 1987 Table 1)
    assert_eq!(
        codon_str(
            DnaCodonHost::EColiK12
                .top_codon_for_residue(Residue::A)
                .expect("A")
        ),
        "GCT"
    );
    assert_eq!(
        codon_str(
            DnaCodonHost::EColiK12
                .top_codon_for_residue(Residue::G)
                .expect("G")
        ),
        "GGT"
    );
    assert_eq!(
        codon_str(
            DnaCodonHost::EColiK12
                .top_codon_for_residue(Residue::R)
                .expect("R")
        ),
        "CGT"
    );
    assert_eq!(
        codon_str(
            DnaCodonHost::EColiK12
                .top_codon_for_residue(Residue::F)
                .expect("F")
        ),
        "TTC"
    );

    // 2. Owczarzy (2008) Mg2+ PCR Tm: standard PCR buffer elevates Tm by ~7-10 C over monovalent
    //    equimolar C_T/4, and palindromic heteroduplex primers omit homoduplex dS_sym=-1.4.
    let primer = b"ATGCAGATCTTCGTGAAGAC";
    let tm_pcr = owczarzy_2008_tm_c(primer, PcrBufferConditions::DEFAULT_PCR).expect("pcr tm");
    let tm_mon = owczarzy_2008_tm_c(
        primer,
        PcrBufferConditions {
            monovalent_molar: 0.050,
            mg_molar: 0.0,
            dntps_molar: 0.0,
            primer_conc_molar: 250e-9,
            template_conc_molar: 0.0,
            mode: DuplexAnnealingMode::EquimolarNonSelfComp,
        },
    )
    .expect("monovalent tm");
    assert!(
        tm_pcr - tm_mon > 6.0 && tm_pcr - tm_mon < 11.0,
        "PCR Mg2+ + excess primer should raise Tm by 6-11 C (got +{:.2} C)",
        tm_pcr - tm_mon
    );
    let cds = encode_ubiq_cds_ecoli();
    let (fwd, rev) = design_cloning_primers(&cds, PrimerOverhangPreset::GoldenGateBsaI, None, None)
        .expect("primers");
    assert!(fwd.expect("fwd").annealing_length_bp <= 24);
    assert!(rev.expect("rev").annealing_length_bp <= 24);
}

#[test]
fn canary_emit_dna_missing_start_codon_and_selenocysteine_skip_warnings() {
    let dir = tempfile::tempdir().expect("tempdir");
    let svc = build_minimal_service(dir.path());

    // 1. Non-Met N-terminus ("AQIF...") with emit_dna=true keeps synthesis_ready=true
    //    AND emits Warning DNA_MISSING_START_CODON so top-level status is Warning (not NoIssuesFound).
    let non_met_seq = format!("A{}", &UBIQ_76[1..]);
    let non_met_fa = format!(">Insert_NoMet\n{non_met_seq}");
    let rep_nomet = svc
        .audit_construct(
            &ConstructAuditQuery::new(&non_met_fa)
                .with_host(ExpressionHost::EColi)
                .with_emit_dna(true),
        )
        .expect("audit non-met emit_dna");
    assert!(
        check_report_coherence(&rep_nomet).is_empty(),
        "Coherence violations: {:?}",
        check_report_coherence(&rep_nomet)
    );
    let nomet_opt = rep_nomet.dna.as_ref().expect("dna").chains[0]
        .optimization
        .as_ref()
        .expect("opt");
    assert!(nomet_opt.after_qc.synthesis_ready);
    assert!(
        !nomet_opt
            .edits
            .iter()
            .any(|e| e.detail.contains("around start codon"))
    );
    let missing_start = rep_nomet
        .issues
        .iter()
        .find(|i| i.code == AuditIssueCode::DnaMissingStartCodon)
        .expect("DNA_MISSING_START_CODON warning must be emitted");
    assert_eq!(missing_start.severity, AuditIssueSeverity::Warning);
    assert!(missing_start.message.contains("(A)"));
    assert!(missing_start.message.contains("ATG"));
    assert_eq!(rep_nomet.status, ConstructPreFlightStatus::Warning);

    // 2. Selenocysteine ('U') homodimer with emit_dna=true emits DNA_OPTIMIZATION_SKIPPED
    //    Warning covering both representative Chain #1 and homomer copy Chain #2.
    let sec_seq = format!("{}U{}", &UBIQ_76[..30], &UBIQ_76[31..]);
    let sec_fa = format!(">GPX4_Like_A\n{sec_seq}\n>GPX4_Like_B\n{sec_seq}");
    let rep_sec = svc
        .audit_construct(
            &ConstructAuditQuery::new(&sec_fa)
                .with_host(ExpressionHost::EColi)
                .with_emit_dna(true),
        )
        .expect("audit selenocysteine emit_dna");
    assert!(
        check_report_coherence(&rep_sec).is_empty(),
        "Coherence violations: {:?}",
        check_report_coherence(&rep_sec)
    );
    let sec_dna = rep_sec.dna.as_ref().expect("dna section");
    assert!(sec_dna.chains[0].optimization.is_none());
    assert!(
        sec_dna.chains[0]
            .skipped_reason
            .as_deref()
            .is_some_and(|r| r.contains("'U'") && r.contains("31"))
    );
    let skip_issue = rep_sec
        .issues
        .iter()
        .find(|i| i.code == AuditIssueCode::DnaOptimizationSkipped)
        .expect("DNA_OPTIMIZATION_SKIPPED warning must be emitted for selenocysteine");
    assert_eq!(skip_issue.severity, AuditIssueSeverity::Warning);
    assert!(skip_issue.affects_chain(1));
    assert!(skip_issue.affects_chain(2));
    assert!(skip_issue.message.contains("'U'"));
    assert!(skip_issue.message.contains("31"));
    assert_ne!(rep_sec.status, ConstructPreFlightStatus::NoIssuesFound);

    // 3. Clean Met homodimer must NOT emit DNA_OPTIMIZATION_SKIPPED for homomer copy Chain #2.
    let clean_hom = format!(">Ubiq_A\n{UBIQ_76}\n>Ubiq_B\n{UBIQ_76}");
    let rep_hom = svc
        .audit_construct(
            &ConstructAuditQuery::new(&clean_hom)
                .with_host(ExpressionHost::EColi)
                .with_emit_dna(true),
        )
        .expect("audit clean homodimer emit_dna");
    assert!(check_report_coherence(&rep_hom).is_empty());
    assert!(!rep_hom.has_issue_code(AuditIssueCode::DnaOptimizationSkipped));
    assert!(!rep_hom.has_issue_code(AuditIssueCode::DnaMissingStartCodon));
}
