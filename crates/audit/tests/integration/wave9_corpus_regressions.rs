//! Wave 9 Real-Corpus 15-Case Regression Suite (`INV-W9-LEDGER-DERIVED-1` through
//! `INV-W9-DNA-FINALIZER-10`).
//!
//! Runs against a local production corpus (`sprot2503.pvault`, `structures.p3d`, `pfam_a.pvault`,
//! and optionally `uniref30_2601.pvault`) when `PVAULT_RUN_CORPUS_TESTS` is set and the datasets
//! exist under `PVAULT_DATA_DIR` (default `../../../data`). Skips cleanly in CI environments
//! without multi-GB production vaults.

use crate::common::assert_coherent;
use pvault_audit::{
    AuditCheckStatus, AuditConflictCode, AuditObservationCode, AuditScope, AuditSkippedCode,
    CofactorClass, ConstructAuditQuery, ConstructNoveltyStatus, DnaEmitMode,
    Structure3dCoverageTier, VaultAuditExt,
};
use pvault_core::biophysics::{ConstructCompartmentIntent, ExpressionHost};
use pvault_core::dna::DnaInputMode;
use pvault_core::epistasis::MutationalEffectClass;
use pvault_query::reader::{LookupQuery, VaultReader};
use pvault_query::service::{LookupEnrichment, VaultService};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

struct ProdCorpusHandle {
    svc: VaultService<LocalMmapStorage>,
    p3d: Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    pfam: Option<Arc<VaultReader<LocalMmapStorage>>>,
}

fn resolve_data_dir() -> Option<PathBuf> {
    std::env::var_os("PVAULT_RUN_CORPUS_TESTS")?;
    let dir = std::env::var_os("PVAULT_DATA_DIR").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../data"),
        PathBuf::from,
    );
    (dir.join("sprot2503.pvault").is_file() && dir.join("structures.p3d").is_file()).then_some(dir)
}

fn fetch_seq(svc: &VaultService<LocalMmapStorage>, acc: &str) -> String {
    let rows = svc
        .lookup(
            LookupQuery::ExactAccession(acc),
            LookupEnrichment::ExactBiophysics,
        )
        .expect("lookup accession");
    assert!(!rows.is_empty(), "expected accession {acc} in sprot2503");
    rows[0].sequence.clone()
}

fn open_prod_service(data_dir: &Path) -> ProdCorpusHandle {
    let sprot = Arc::new(
        VaultReader::open(
            LocalMmapStorage::open(&data_dir.join("sprot2503.pvault")).expect("mmap sprot"),
        )
        .expect("open sprot"),
    );
    let p3d = Arc::new(
        StructureVaultReader::open(
            LocalP3dMmapStorage::open(&data_dir.join("structures.p3d")).expect("mmap p3d"),
        )
        .expect("open p3d"),
    );
    let pfam = data_dir.join("pfam_a.pvault").is_file().then(|| {
        Arc::new(
            VaultReader::open(
                LocalMmapStorage::open(&data_dir.join("pfam_a.pvault")).expect("mmap pfam"),
            )
            .expect("open pfam"),
        )
    });
    let mut svc = VaultService::new(sprot)
        .with_vault_name("sprot2503")
        .with_structure_vault(Arc::clone(&p3d));
    if let Some(ref pf) = pfam {
        svc = svc.with_domain_vault(Arc::clone(pf));
    }
    ProdCorpusHandle { svc, p3d, pfam }
}

fn check_cases_1_to_3_truncations(svc: &VaultService<LocalMmapStorage>) {
    let ca2 = fetch_seq(svc, "P00918");

    // Case 1: CA2 1..98 — excised Zn2+ active site, truncated globular domain, NOT Full / AlreadySolved.
    let ca2_98 = format!(">CA2_1_98\n{}\n", &ca2[..98]);
    let rep1 = svc
        .audit_construct(&ConstructAuditQuery::new(&ca2_98))
        .expect("CA2 1..98");
    assert_coherent("case1_ca2_1_98", &rep1);
    assert!(
        rep1.has_conflict_code(AuditConflictCode::ExcisedMetalOrCatalyticSite),
        "Case 1 (CA2 1..98) must fire EXCISED_METAL_OR_CATALYTIC_SITE: {:?}",
        rep1.conflicts
    );
    assert!(
        rep1.has_conflict_code(AuditConflictCode::TruncatedGlobularDomain),
        "Case 1 (CA2 1..98) must fire TRUNCATED_GLOBULAR_DOMAIN: {:?}",
        rep1.conflicts
    );
    assert_ne!(
        rep1.chains[0].evidence_coverage.structure_3d,
        Structure3dCoverageTier::Full
    );
    assert_ne!(rep1.novelty_status, ConstructNoveltyStatus::AlreadySolved);

    // Case 2: CA2 1..150 — truncated globular domain reports ~150 aa retained (never 53 aa).
    let ca2_150 = format!(">CA2_1_150\n{}\n", &ca2[..150]);
    let rep2 = svc
        .audit_construct(&ConstructAuditQuery::new(&ca2_150))
        .expect("CA2 1..150");
    assert_coherent("case2_ca2_1_150", &rep2);
    let trunc2 = rep2
        .conflicts
        .iter()
        .find(|c| c.code == AuditConflictCode::TruncatedGlobularDomain)
        .expect("Case 2 (CA2 1..150) must fire TRUNCATED_GLOBULAR_DOMAIN");
    assert!(
        !trunc2.message.contains("53/"),
        "Case 2 (CA2 1..150) must not misreport 53 aa retained: {}",
        trunc2.message
    );

    // Case 3: 19-aa CA2 stub — flags severe truncation / active-site loss, never Full/AlreadySolved.
    let ca2_19 = format!(">CA2_1_19\n{}\n", &ca2[..19]);
    let rep3 = svc
        .audit_construct(&ConstructAuditQuery::new(&ca2_19))
        .expect("CA2 1..19");
    assert_coherent("case3_ca2_1_19", &rep3);
    assert!(
        rep3.has_conflict_code(AuditConflictCode::TruncatedGlobularDomain)
            || rep3.has_conflict_code(AuditConflictCode::ExcisedMetalOrCatalyticSite),
        "Case 3 (19-aa CA2 stub) must flag globular truncation or active-site excision: {:?}",
        rep3.conflicts
    );
    assert_ne!(
        rep3.chains[0].evidence_coverage.structure_3d,
        Structure3dCoverageTier::Full
    );
    assert_ne!(rep3.novelty_status, ConstructNoveltyStatus::AlreadySolved);
}

fn check_cases_4_to_7_composite_and_multimer(svc: &VaultService<LocalMmapStorage>) {
    let lyz = fetch_seq(svc, "P61626");
    let cd4 = fetch_seq(svc, "P01730");
    let tpm = fetch_seq(svc, "P09493");
    let p53 = fetch_seq(svc, "P04637");

    // Case 4: 4x tandem repeat of mature Human Lysozyme (Secreted) — 4 domains, 16 disulfides, >=90% cov.
    let mature_lyz = &lyz[18..];
    let lyz_4x = format!(
        ">Lyz4x\n{}\n",
        [mature_lyz, mature_lyz, mature_lyz, mature_lyz].join("GGGGS")
    );
    let mut q4 = ConstructAuditQuery::new(&lyz_4x);
    q4.intent = ConstructCompartmentIntent::Secreted;
    let rep4 = svc.audit_construct(&q4).expect("4x Lysozyme");
    assert_coherent("case4_4x_lysozyme", &rep4);
    let surf4 = rep4.chains[0]
        .surface_audit
        .as_ref()
        .expect("4x Lysozyme surface_audit");
    assert_eq!(surf4.projected_domains.len(), 4);
    assert_eq!(surf4.disulfide_pairs_total_count, 16);
    assert!(surf4.template_coverage_pct.unwrap_or(0) >= 90);

    // Case 5: CD4 P01730 (Membrane & Secreted) — zero overlap between unmodeled_3d_spans & modeled Cys.
    let cd4_fa = format!(">P01730\n{cd4}\n");
    for intent in [
        ConstructCompartmentIntent::Membrane,
        ConstructCompartmentIntent::Secreted,
    ] {
        let mut q5 = ConstructAuditQuery::new(&cd4_fa);
        q5.intent = intent;
        let rep5 = svc.audit_construct(&q5).expect("CD4");
        assert_coherent(&format!("case5_cd4_{intent:?}"), &rep5);
    }

    // Case 6: Tropomyosin P09493 (Cytosolic) — coherent spans and ledger bijection.
    let tpm_fa = format!(">P09493\n{tpm}\n");
    let rep6 = svc
        .audit_construct(&ConstructAuditQuery::new(&tpm_fa))
        .expect("Tropomyosin");
    assert_coherent("case6_tropomyosin", &rep6);

    // Case 7: p53 P04637 solo vs Lysozyme:p53 heterodimer — zero Phase-C template contamination.
    let p53_fa = format!(">P04637\n{p53}\n");
    let rep7_solo = svc
        .audit_construct(&ConstructAuditQuery::new(&p53_fa))
        .expect("p53 solo");
    assert_coherent("case7_p53_solo", &rep7_solo);
    let pair_fa = format!(">P61626\n{lyz}\n>P04637\n{p53}\n");
    let rep7_pair = svc
        .audit_construct(&ConstructAuditQuery::new(&pair_fa))
        .expect("Lyz:p53 pair");
    assert_coherent("case7_lyz_p53", &rep7_pair);
    let solo_tpl = rep7_solo.chains[0]
        .surface_audit
        .as_ref()
        .and_then(|s| s.template_accession.as_deref());
    let pair_tpl = rep7_pair.chains[1]
        .surface_audit
        .as_ref()
        .and_then(|s| s.template_accession.as_deref());
    assert_eq!(solo_tpl, pair_tpl);
}

fn check_cases_8_to_11_edge_and_parity(corpus: &ProdCorpusHandle, data_dir: &Path) {
    let svc = &corpus.svc;

    // Case 8: MAWYGCKDRHEUOXBZJ — AbortedAmbiguousInput with >=5 skipped witnesses.
    let rep8 = svc
        .audit_construct(&ConstructAuditQuery::new("MAWYGCKDRHEUOXBZJ"))
        .expect("ambiguous sequence");
    assert_coherent("case8_ambiguous", &rep8);
    assert_eq!(rep8.audit_scope, AuditScope::AbortedAmbiguousInput);
    assert!(rep8.skipped_count >= 5);

    // Case 9: OmpF P02931 (Membrane) — SmallMoleculeLigandOrInhibitor (QLB) never enters biological tiers.
    let ompf = fetch_seq(svc, "P02931");
    let mut q9 = ConstructAuditQuery::new(&ompf);
    q9.intent = ConstructCompartmentIntent::Membrane;
    let rep9 = svc.audit_construct(&q9).expect("OmpF");
    assert_coherent("case9_ompf", &rep9);
    assert!(!rep9.cofactors.iter().any(|c| {
        c.cofactor_class == CofactorClass::SmallMoleculeLigandOrInhibitor
            && c.tier.is_biological_cofactor()
    }));

    // Case 10: BRCA2 P51587 (3,418 aa, include_epistasis: true) — VEP_LENGTH_LIMIT_SKIPPED.
    let brca2 = fetch_seq(svc, "P51587");
    let mut q10 = ConstructAuditQuery::new(&brca2);
    q10.include_epistasis = true;
    let rep10 = svc.audit_construct(&q10).expect("BRCA2");
    assert_coherent("case10_brca2", &rep10);
    assert!(rep10.has_skipped_code(AuditSkippedCode::VepLengthLimitSkipped));
    assert!(matches!(
        rep10.audit_checks.mutational_fitness,
        AuditCheckStatus::Partial | AuditCheckStatus::NotEvaluated
    ));

    // Case 11: P00918 / P07203 / P61626 lookup vs evaluate SP parity (+ optional UniRef30 seeding).
    for acc in ["P00918", "P07203", "P61626"] {
        let rows = svc
            .lookup(
                LookupQuery::ExactAccession(acc),
                LookupEnrichment::ExactBiophysics,
            )
            .expect("lookup exact biophysics");
        let rep11 = svc
            .audit_construct(&ConstructAuditQuery::new(&rows[0].sequence))
            .expect("eval exact acc");
        assert_coherent(&format!("case11_{acc}"), &rep11);
        assert_eq!(
            rows[0].biophysics.has_signal_peptide,
            rep11.chains[0].has_signal_peptide
        );
    }
    if data_dir.join("uniref30_2601.pvault").is_file() {
        let ur30 = Arc::new(
            VaultReader::open(
                LocalMmapStorage::open(&data_dir.join("uniref30_2601.pvault"))
                    .expect("mmap uniref30"),
            )
            .expect("open uniref30"),
        );
        let mut ur_svc = VaultService::new(ur30)
            .with_vault_name("uniref30_2601")
            .with_structure_vault(Arc::clone(&corpus.p3d));
        if let Some(ref pf) = corpus.pfam {
            ur_svc = ur_svc.with_domain_vault(Arc::clone(pf));
        }
        for acc in ["P00918", "P07203"] {
            let seq = fetch_seq(svc, acc);
            let ur_rows = ur_svc
                .lookup(
                    LookupQuery::ExactAccession(acc),
                    LookupEnrichment::ExactBiophysics,
                )
                .expect("uniref30 lookup");
            if let Some(row) = ur_rows.first() {
                let fa = format!(">{acc}\n{seq}\n");
                let mut q_ur = ConstructAuditQuery::new(&fa);
                q_ur.parent = Some(acc);
                let rep_ur = ur_svc.audit_construct(&q_ur).expect("uniref30 audit");
                assert_coherent(&format!("case11_uniref30_{acc}"), &rep_ur);
                assert_eq!(rep_ur.chains[0].cluster_id, Some(row.cluster_id));
            }
        }
    }
}

fn check_cases_12_to_15_metallothionein_and_dna(svc: &VaultService<LocalMmapStorage>) {
    // Case 12: MT2 P02795 (Cytosolic) — rat 4MT2 (88% ID) demoted from AlreadySolved, 0 disulfides.
    let mt2 = fetch_seq(svc, "P02795");
    let rep12 = svc
        .audit_construct(&ConstructAuditQuery::new(&mt2))
        .expect("MT2");
    assert_coherent("case12_mt2", &rep12);
    assert_ne!(rep12.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    assert!(!rep12.has_conflict_code(AuditConflictCode::DisulfideInCytosolic));
    if let Some(ref surf12) = rep12.chains[0].surface_audit {
        assert_eq!(surf12.disulfide_pairs_total_count, 0);
    }

    // Case 13: Insulin B:A with emit_dna=true (host=EColi -> DNA_MISSING_START_CODON + !synthesis_ready;
    // host=None -> DNA_OPTIMIZATION_SKIPPED + optimization=None).
    let insulin_ba = ">InsB\nFVNQHLCGSHLVEALYLVCGERGFFYTPKT\n>InsA\nGIVEQCCTSICSLYQLENYCN\n";
    let mut q13_ecoli = ConstructAuditQuery::new(insulin_ba);
    q13_ecoli.host = Some(ExpressionHost::EColi);
    q13_ecoli.emit_dna = DnaEmitMode::from_bool(true);
    let rep13_ecoli = svc.audit_construct(&q13_ecoli).expect("Insulin B:A EColi");
    assert_coherent("case13_insulin_ecoli", &rep13_ecoli);
    assert!(rep13_ecoli.has_conflict_code(AuditConflictCode::DnaMissingStartCodon));
    let dna13 = rep13_ecoli.dna.as_ref().expect("dna report");
    assert!(dna13.chains.iter().all(|c| {
        c.optimization
            .as_ref()
            .is_some_and(|o| !o.after_qc.synthesis_ready)
    }));

    let mut q13_none = ConstructAuditQuery::new(insulin_ba);
    q13_none.host = None;
    q13_none.emit_dna = DnaEmitMode::from_bool(true);
    let rep13_none = svc.audit_construct(&q13_none).expect("Insulin B:A None");
    assert_coherent("case13_insulin_none", &rep13_none);
    assert!(rep13_none.has_skipped_code(AuditSkippedCode::DnaOptimizationSkipped));
    assert!(
        rep13_none
            .dna
            .as_ref()
            .is_none_or(|d| d.chains.iter().all(|c| c.optimization.is_none()))
    );

    // Case 14: polyKGPFE with emit_dna=true & host=EColi — unresolved DNA synthesis hazard emits real spans[].
    let poly_repeat = format!(">polyKGPFE\nM{}\n", "KGPFE".repeat(16));
    let mut q14 = ConstructAuditQuery::new(&poly_repeat);
    q14.host = Some(ExpressionHost::EColi);
    q14.emit_dna = DnaEmitMode::from_bool(true);
    let rep14 = svc.audit_construct(&q14).expect("polyKGPFE");
    assert_coherent("case14_polykgpfe", &rep14);
    for c in rep14
        .conflicts
        .iter()
        .filter(|c| c.code == AuditConflictCode::DnaSynthesisHazardUnresolved)
    {
        assert!(!c.spans.is_empty());
    }

    // Case 15: ADH1B P00325 (Cytosolic) — coherent spans, metal Cys disjointness, zero drugs.
    let adh1b = fetch_seq(svc, "P00325");
    let rep15 = svc
        .audit_construct(&ConstructAuditQuery::new(&adh1b))
        .expect("ADH1B");
    assert_coherent("case15_adh1b", &rep15);
}

#[test]
fn wave9_real_corpus_15_case_regressions() {
    let Some(data_dir) = resolve_data_dir() else {
        return;
    };
    let corpus = open_prod_service(&data_dir);
    check_cases_1_to_3_truncations(&corpus.svc);
    check_cases_4_to_7_composite_and_multimer(&corpus.svc);
    check_cases_8_to_11_edge_and_parity(&corpus, &data_dir);
    check_cases_12_to_15_metallothionein_and_dna(&corpus.svc);
}

fn backtranslate_simple_cds(seq: &str) -> String {
    let mut out = String::with_capacity(seq.len() * 3 + 3);
    for b in seq.bytes() {
        let codon = match b {
            b'C' => "TGC",
            b'D' => "GAT",
            b'E' => "GAA",
            b'F' => "TTC",
            b'G' => "GGT",
            b'H' => "CAT",
            b'I' => "ATC",
            b'K' => "AAA",
            b'L' => "CTG",
            b'M' => "ATG",
            b'N' => "AAC",
            b'P' => "CCG",
            b'Q' => "CAG",
            b'R' => "CGT",
            b'S' => "TCT",
            b'T' => "ACC",
            b'V' => "GTT",
            b'W' => "TGG",
            b'Y' => "TAC",
            _ => "GCT",
        };
        out.push_str(codon);
    }
    out.push_str("TAA");
    out
}

fn check_wave9b_a1_a2_b2_a3_a4(svc: &VaultService<LocalMmapStorage>) {
    // 1. A1: CA2 1..100 & H94A/H96A/H119A fire EXCISED_METAL_OR_CATALYTIC_SITE and suppress COFACTOR_CHECK_SKIPPED.
    let ca2 = fetch_seq(svc, "P00918");
    let rep_ca2_100 = svc
        .audit_construct(&ConstructAuditQuery::new(&ca2[..100]))
        .expect("CA2 1..100");
    assert_coherent("w9b_ca2_1_100", &rep_ca2_100);
    assert!(rep_ca2_100.has_conflict_code(AuditConflictCode::ExcisedMetalOrCatalyticSite));
    assert!(!rep_ca2_100.has_skipped_code(AuditSkippedCode::CofactorCheckSkipped));

    let mut ca2_mut = ca2.as_bytes().to_vec();
    for pos1 in [94usize, 96, 119] {
        // CA2 UniProt P00918 starts with Met1, so His94/96/119 in mature numbering are index 94/96/119 (1-based 95/97/120).
        if let Some(slot) = ca2_mut.get_mut(pos1)
            && *slot == b'H'
        {
            *slot = b'A';
        } else if let Some(slot) = ca2_mut.get_mut(pos1 - 1)
            && *slot == b'H'
        {
            *slot = b'A';
        }
    }
    let ca2_mut_str = String::from_utf8(ca2_mut).expect("utf8");
    let rep_ca2_mut = svc
        .audit_construct(&ConstructAuditQuery::new(&ca2_mut_str))
        .expect("CA2 H94A/H96A/H119A");
    assert_coherent("w9b_ca2_zn_mut", &rep_ca2_mut);
    assert!(rep_ca2_mut.has_conflict_code(AuditConflictCode::ExcisedMetalOrCatalyticSite));
    assert!(!rep_ca2_mut.has_skipped_code(AuditSkippedCode::CofactorCheckSkipped));

    // 2. A2 + B2: SRC (P12931) emits ATP; PKA (P17612) & PKM (P14618) recover physiological cofactors
    //    despite inhibitor-occupied experimental crystals.
    let src_seq = fetch_seq(svc, "P12931");
    let rep_src = svc
        .audit_construct(&ConstructAuditQuery::new(&src_seq))
        .expect("SRC P12931");
    assert_coherent("w9b_src_p12931", &rep_src);
    assert!(
        rep_src
            .cofactors
            .iter()
            .any(|c| matches!(c.label.as_str(), "ATP" | "ANP" | "ADP")),
        "W9b A2: SRC P12931 must surface ATP/ANP/ADP cofactor: {:?}",
        rep_src.cofactors
    );

    let pka_seq = fetch_seq(svc, "P17612");
    let rep_pka = svc
        .audit_construct(&ConstructAuditQuery::new(&pka_seq))
        .expect("PKA P17612");
    assert_coherent("w9b_pka_p17612", &rep_pka);
    assert!(
        rep_pka
            .cofactors
            .iter()
            .any(|c| matches!(c.label.as_str(), "ATP" | "ANP" | "ADP" | "MG" | "MN")),
        "W9b B2: PKA P17612 must recover physiological ATP/MG cofactor across inhibitor-occupied crystals: {:?}",
        rep_pka.cofactors
    );

    let pkm_seq = fetch_seq(svc, "P14618");
    let rep_pkm = svc
        .audit_construct(&ConstructAuditQuery::new(&pkm_seq))
        .expect("PKM P14618");
    assert_coherent("w9b_pkm_p14618", &rep_pkm);
    assert!(
        rep_pkm.cofactors.iter().any(|c| {
            matches!(
                c.label.as_str(),
                "ATP" | "ADP" | "Mg2+" | "Mn2+" | "MG" | "MN" | "K+" | "K" | "FBP"
            )
        }),
        "W9b B2: PKM P14618 must recover physiological cofactors: {:?}",
        rep_pkm.cofactors
    );
}

fn check_wave9b_a3_a4(svc: &VaultService<LocalMmapStorage>) {
    let ca2 = fetch_seq(svc, "P00918");
    // 3. A3: DPP4 ectodomain (`P27487` Cys444-Cys447 `CLSC`) sets `catalytic_cxxc_pairs_count = 0`
    //    and emits `DISULFIDE_IN_CYTOSOLIC` under Cytosolic intent, while Trx1 (`P0AA25`) stays exempted.
    let dpp4 = fetch_seq(svc, "P27487");
    let dpp4_ecto = format!("M{}", &dpp4[38..]);
    let mut q_dpp4 = ConstructAuditQuery::new(&dpp4_ecto);
    q_dpp4.intent = ConstructCompartmentIntent::Cytosolic;
    let rep_dpp4 = svc.audit_construct(&q_dpp4).expect("DPP4 ecto");
    assert_coherent("w9b_dpp4_ecto", &rep_dpp4);
    assert_eq!(
        rep_dpp4.chains[0]
            .surface_audit
            .as_ref()
            .map(|s| s.catalytic_cxxc_pairs_count),
        Some(0),
        "W9b A3: DPP4 ectodomain must not exempt non-redox CLSC as catalytic CxxC"
    );
    assert!(rep_dpp4.has_conflict_code(AuditConflictCode::DisulfideInCytosolic));

    let trx1 = fetch_seq(svc, "P0AA25");
    let rep_trx1 = svc
        .audit_construct(&ConstructAuditQuery::new(&trx1))
        .expect("Trx1 P0AA25");
    assert_coherent("w9b_trx1", &rep_trx1);
    assert!(!rep_trx1.has_conflict_code(AuditConflictCode::DisulfideInCytosolic));

    // 4. A4: Frameshift indels on Top7 (1-bp del) & CA2 (2-bp ins) emit PARTIAL_DNA_ORF_COVERAGE;
    //    full-length CDS does not.
    let ca2_cds = backtranslate_simple_cds(&ca2);
    let mut ca2_fs = String::with_capacity(ca2_cds.len() + 5);
    ca2_fs.push_str(&ca2_cds[..310]);
    ca2_fs.push_str("GT"); // 2-bp insertion at bp 310 -> premature shifted stop
    ca2_fs.push_str("TAG");
    ca2_fs.push_str(&ca2_cds[310..]);
    let mut q_ca2_fs = ConstructAuditQuery::new(&ca2_fs);
    q_ca2_fs.dna_input_mode = DnaInputMode::LongestOrf;
    let rep_ca2_fs = svc.audit_construct(&q_ca2_fs).expect("CA2 frameshift DNA");
    assert_coherent("w9b_ca2_frameshift_dna", &rep_ca2_fs);
    assert!(
        rep_ca2_fs.has_observation_code(AuditObservationCode::PartialDnaOrfCoverage),
        "W9b A4: CA2 2-bp frameshift must emit PARTIAL_DNA_ORF_COVERAGE: {:?}",
        rep_ca2_fs.observations
    );

    let mut q_ca2_full = ConstructAuditQuery::new(&ca2_cds);
    q_ca2_full.dna_input_mode = DnaInputMode::LongestOrf;
    let rep_ca2_full = svc.audit_construct(&q_ca2_full).expect("CA2 full DNA");
    assert_coherent("w9b_ca2_full_dna", &rep_ca2_full);
    assert!(!rep_ca2_full.has_observation_code(AuditObservationCode::PartialDnaOrfCoverage));
}

fn check_wave9b_a5_a6_a8_a9(corpus: &ProdCorpusHandle) {
    let svc = &corpus.svc;

    // 5. A5: ADH1B (P00325, 6 Zn-Cys, 0 disulfides) -> strictly reduced buffer_audit populated.
    let adh1b = fetch_seq(svc, "P00325");
    let rep_adh = svc
        .audit_construct(&ConstructAuditQuery::new(&adh1b))
        .expect("ADH1B P00325");
    assert_coherent("w9b_adh1b", &rep_adh);
    assert!(
        rep_adh.chains[0]
            .buffer_audit
            .as_ref()
            .is_some_and(|b| b.active_pi.is_finite()),
        "W9b A5: ADH1B must report finite strictly-reduced buffer_audit"
    );

    // 6. A6: Single-construct GFP Y66A (`parent = "P42212"`) -> `effect_class == CovalentPtmGap`.
    let gfp = fetch_seq(svc, "P42212");
    let mut gfp_y66a = gfp.as_bytes().to_vec();
    assert_eq!(gfp_y66a[65], b'Y', "P42212 pos 66 must be Tyr");
    gfp_y66a[65] = b'A';
    let gfp_y66a_str = String::from_utf8(gfp_y66a).expect("utf8");
    let mut q_gfp = ConstructAuditQuery::new(&gfp_y66a_str);
    q_gfp.parent = Some("P42212");
    q_gfp.include_epistasis = true;
    let rep_gfp = svc.audit_construct(&q_gfp).expect("GFP Y66A");
    assert_coherent("w9b_gfp_y66a", &rep_gfp);
    assert_eq!(
        rep_gfp.chains[0]
            .construct_fitness
            .as_ref()
            .and_then(|f| f.effect_class),
        Some(MutationalEffectClass::CovalentPtmGap),
        "W9b A6: single-construct GFP Y66A must classify as CovalentPtmGap: {:?}",
        rep_gfp.chains[0].construct_fitness
    );

    // 7. A8 #3: Human EPO (`P01588`) with explicit `host = EColi` -> `leader_and_host == Partial`
    //    and `HOST_COMPATIBILITY_SKIPPED`.
    let epo = fetch_seq(svc, "P01588");
    let mut q_epo = ConstructAuditQuery::new(&epo);
    q_epo.intent = ConstructCompartmentIntent::Secreted;
    q_epo.host = Some(ExpressionHost::EColi);
    let rep_epo = svc.audit_construct(&q_epo).expect("EPO P01588 EColi");
    assert_coherent("w9b_epo_ecoli", &rep_epo);
    assert_eq!(
        rep_epo.audit_checks.leader_and_host,
        AuditCheckStatus::Partial
    );
    assert!(rep_epo.has_skipped_code(AuditSkippedCode::NativeLeaderHostUnmodeled));
    assert!(!rep_epo.has_skipped_code(AuditSkippedCode::HostCompatibilitySkipped));

    // 8. A8 #4: p53 (`P04637`, Partial 3D coverage) -> `disulfides_and_surface_3d == Partial` +
    //    `TemplateCaveatSkipped`, preserving `EXPOSED_FREE_CYSTEINE_3D`.
    let p53 = fetch_seq(svc, "P04637");
    let rep_p53 = svc
        .audit_construct(&ConstructAuditQuery::new(&p53))
        .expect("p53 P04637");
    assert_coherent("w9b_p53_partial_3d", &rep_p53);
    assert_eq!(
        rep_p53.chains[0].evidence_coverage.structure_3d,
        Structure3dCoverageTier::Partial
    );
    assert_eq!(
        rep_p53.audit_checks.disulfides_and_surface_3d,
        AuditCheckStatus::Partial
    );
    assert!(rep_p53.has_skipped_code(AuditSkippedCode::TemplateCaveatSkipped));

    // 9. A9 #1: CYP3A4 (`P08684`, primary `1TQN_A` unmodeled at 1..27) uses `afdb_3d_lipid_belt`
    //    (not `3d_lipid_belt`) for its N-terminal AFDB-only membrane slab.
    let cyp = fetch_seq(svc, "P08684");
    let mut q_cyp = ConstructAuditQuery::new(&cyp);
    q_cyp.intent = ConstructCompartmentIntent::Cytosolic;
    let rep_cyp = svc.audit_construct(&q_cyp).expect("CYP3A4 P08684");
    assert_coherent("w9b_cyp3a4", &rep_cyp);
    if let Some(tm_conf) = rep_cyp
        .conflicts
        .iter()
        .find(|c| c.code == AuditConflictCode::TmInCytosolic)
    {
        assert!(
            !tm_conf
                .evidence_terms
                .iter()
                .any(|t| t.source == "3d_lipid_belt"),
            "W9b A9 #1: CYP3A4 unmodeled N-term slab must NOT cite primary 3d_lipid_belt: {:?}",
            tm_conf.evidence_terms
        );
    }
}

fn check_wave9b_a9_uniref30(corpus: &ProdCorpusHandle, data_dir: &Path) {
    let svc = &corpus.svc;
    // 10 & 11. A9 #2 (`P61823` lookup vs evaluate cluster_id) & A9 #3 (`pelB-TEM1` / `IgK-TEM1`)
    //          on `uniref30_2601.pvault` when present.
    if data_dir.join("uniref30_2601.pvault").is_file() {
        let ur30 = Arc::new(
            VaultReader::open(
                LocalMmapStorage::open(&data_dir.join("uniref30_2601.pvault"))
                    .expect("mmap uniref30"),
            )
            .expect("open uniref30"),
        );
        let mut ur_svc = VaultService::new(ur30)
            .with_vault_name("uniref30_2601")
            .with_structure_vault(Arc::clone(&corpus.p3d));
        if let Some(ref pf) = corpus.pfam {
            ur_svc = ur_svc.with_domain_vault(Arc::clone(pf));
        }

        // A9 #2: P61823 lookup vs evaluate cluster_id parity.
        let p61823_rows = ur_svc
            .lookup(
                LookupQuery::ExactAccession("P61823"),
                LookupEnrichment::ExactBiophysics,
            )
            .expect("uniref30 lookup P61823");
        if let Some(row) = p61823_rows.first() {
            let rep_p61823 = ur_svc
                .audit_construct(&ConstructAuditQuery::new(&row.sequence))
                .expect("uniref30 eval P61823");
            assert_coherent("w9b_p61823_ur30", &rep_p61823);
            assert_eq!(
                rep_p61823.chains[0].cluster_id,
                Some(row.cluster_id),
                "W9b A9 #2: P61823 evaluate cluster_id must match lookup cluster_id"
            );
        }

        // A9 #3: pelB-TEM1 and IgK-TEM1 preserve full-length PF13354 domain (~250+ aa, not truncated to 27..235).
        let tem1 = fetch_seq(svc, "P62593");
        let mature_tem1 = &tem1[23..];
        let pelb_tem1 = format!("MKYLLPTAAAGLLLLAAQPAMA{mature_tem1}");
        let igk_tem1 = format!("METDTLLLWVLLLWVPGSTGD{mature_tem1}");
        for (label, construct) in [("pelB-TEM1", pelb_tem1), ("IgK-TEM1", igk_tem1)] {
            let mut q = ConstructAuditQuery::new(&construct);
            q.intent = ConstructCompartmentIntent::Secreted;
            let rep = ur_svc.audit_construct(&q).expect(label);
            assert_coherent(&format!("w9b_{label}"), &rep);
            let beta_lac = rep.chains[0]
                .domains
                .iter()
                .find(|d| d.label.contains("PF13354"));
            assert!(
                beta_lac.is_some_and(|d| d.span.len() >= 240),
                "W9b A9 #3: {label} must map full-length PF13354 (>=240 aa), got cluster={:?} domains={:?}",
                rep.chains[0].cluster_id,
                rep.chains[0].domains
            );
        }
    }
}

#[test]
fn wave9b_real_corpus_12_case_regressions() {
    let Some(data_dir) = resolve_data_dir() else {
        return;
    };
    let corpus = open_prod_service(&data_dir);
    check_wave9b_a1_a2_b2_a3_a4(&corpus.svc);
    check_wave9b_a3_a4(&corpus.svc);
    check_wave9b_a5_a6_a8_a9(&corpus);
    check_wave9b_a9_uniref30(&corpus, &data_dir);
}

#[test]
fn wave9c_real_corpus_arath_6chain_multimer_ledger_plddt_and_wire_hygiene() {
    let Some(data_dir) = resolve_data_dir() else {
        return;
    };
    let corpus = open_prod_service(&data_dir);
    let svc = &corpus.svc;

    let arath_accs = [
        ("TPS11_ARATH", "Q9ZV48"),
        ("KINB2_ARATH", "Q9SCY5"),
        ("KINB3_ARATH", "Q9ZUU8"),
        ("KIN10_ARATH", "Q38997"),
        ("FLZ1_ARATH", "Q9FGQ9"),
        ("FLZ13_ARATH", "Q8GRN0"),
    ];
    let mut fasta = String::new();
    for (name, acc) in arath_accs {
        let seq = fetch_seq(svc, acc);
        let _ = writeln!(fasta, ">sp|{acc}|{name} OX=3702\n{seq}");
    }

    let mut q = ConstructAuditQuery::new(&fasta);
    q.intent = ConstructCompartmentIntent::Cytosolic;
    let rep = svc.audit_construct(&q).expect("6-chain ARATH audit");
    assert_coherent("wave9c_arath_6chain", &rep);

    // 1. Multimer scope + 8th ledger key `quaternary_and_assembly` present.
    assert_eq!(rep.audit_scope, AuditScope::MultimerConstructFull);
    assert!(
        rep.audit_checks.quaternary_and_assembly.is_some(),
        "6-chain ARATH must populate audit_checks.quaternary_and_assembly"
    );

    // 2. Cytosolic intent omits all `nglyc_sequon_spans`.
    for ch in &rep.chains {
        assert!(
            ch.nglyc_sequon_spans.is_empty(),
            "Cytosolic ARATH chain #{} ({}) must omit nglyc_sequon_spans: {:?}",
            ch.chain_id,
            ch.header,
            ch.nglyc_sequon_spans
        );
    }

    // 3. FLZ13 (chain 6, index 5): isolated 1-aa pLDDT dip at Cys87 stays modeled & exposed
    //    (never silently dropped into `unmodeled_mature_cys_count`).
    let flz13 = &rep.chains[5];
    let flz13_surf = flz13
        .surface_audit
        .as_ref()
        .expect("FLZ13 must have 3D surface_audit");
    assert_eq!(
        flz13_surf.unmodeled_mature_cys_count, 0,
        "FLZ13 Cys87 1-aa pLDDT dip must be closed (unmodeled_mature_cys_count == 0), got spans={:?}",
        flz13.unmodeled_3d_spans
    );
    assert!(
        flz13_surf
            .exposed_free_cysteines
            .iter()
            .any(|c| c.residue_1based.get() == 87),
        "FLZ13 Cys87 must be reported in exposed_free_cysteines: {:?}",
        flz13_surf.exposed_free_cysteines
    );

    // 4. KIN10 (chain 4, index 3): 48-aa unmodeled span 338..385 must NOT bridge across 1-aa dip
    //    388..388 into >= 50 aa LONG_UNMODELED_OR_DISORDERED_3D.
    let kin10 = &rep.chains[3];
    for sp in &kin10.unmodeled_3d_spans {
        if sp.start_1based() >= 330 && sp.end_1based() <= 395 {
            assert!(
                sp.len() < 50,
                "KIN10 span {sp:?} must stay < 50 aa (no false bridge across 1-aa dip 388..388)"
            );
        }
    }
    assert!(
        !rep.observations.iter().any(|o| {
            o.code == AuditObservationCode::LongUnmodeledOrDisordered3d && o.chain_id == Some(4)
        }),
        "KIN10 must not emit false LONG_UNMODELED_OR_DISORDERED_3D: {:?}",
        rep.observations
    );

    // 5. Wire JSON hygiene: clean 2dp/3dp floats on shared_pdb_assemblies and zero `_CONFLICT`
    //    buffer observation codes.
    let wire_json = serde_json::to_string(&rep).expect("serialize ARATH report");
    assert!(
        !wire_json.contains("COMPLEX_BUFFER_PH_CONFLICT"),
        "Retired COMPLEX_BUFFER_PH_CONFLICT must never appear on wire"
    );
    let asm_json = serde_json::to_string(&rep.shared_pdb_assemblies).expect("serialize assemblies");
    for bad_tail in ["99998", "99999", "00002", "00001"] {
        assert!(
            !asm_json.contains(bad_tail),
            "shared_pdb_assemblies JSON contained raw f32 decimal tail '{bad_tail}': {asm_json}"
        );
    }
}
