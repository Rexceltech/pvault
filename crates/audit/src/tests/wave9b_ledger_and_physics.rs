//! Wave 9b deterministic unit tests covering `A1`, `A8 #1–4`, `A4`, `B2`, `A2`, `A3`, `A5`,
//! `A6`, and `A9 #1` (`INV-W9B-1` through `INV-W9B-6`).

use crate::audit_ledger::{
    AuditCheckStatus, AuditScope, EpistemicLedgerContext, finalize_epistemic_ledger,
};
use crate::chain_eval::biology::IgBiologyClass;
use crate::chain_eval::motifs::{
    ContextualMotifContext, ExpPdbCoverageAuthority, partition_chain_motifs,
};
use crate::cys_partition::{
    Cysteine3dPartition, Cysteine3dPartitionInput, RedoxCxxcPolicy, RedoxCxxcScope,
};
use crate::diagnostics::multimer::{ChainCofactorAuditState, emit_complex_cofactor_diagnostics};
use crate::diagnostics::{AuditConflictCode, AuditObservationCode, AuditSkippedCode};
use crate::dto::{
    ChainSurfaceAuditDto, CofactorProvenance, ConstructAuditReportDto, ConstructDomainSource,
    ConstructDomainSpanDto, Structure3dCoverageTier,
};
use crate::structural_model::{Domain3dModality, ExpAtomicTier, PocketOccupancyAuthority};
use crate::tests::fixtures::{
    assert_coherent, cspan, default_surface_audit, make_minimal_chain_dto, parse_res,
};
use crate::{CofactorClass, ConstructAuditQuery, VaultAuditExt};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, EffectiveExpressionHost, ExpressionHost, MembraneNTermTopology,
    Tm3dSlabEvidence,
};
use pvault_core::dna::DnaInputMode;
use pvault_core::epistasis::{
    ConstructMutationEvent, PerResidue3dSiteTrack, Residue3dSiteEntry, Site1dFlags,
};
use pvault_core::prosite::{MatchedCatalogMotifDto, MotifCatalogSource, MotifCategory};
use pvault_core::types::{CofactorCode, ConstructPos1, PolypeptideSlice, TopologyMode};
use pvault_query::reader::VaultReader;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;
use std::sync::Arc;

fn make_domain(id: &str, name: &str, start: u16, end: u16) -> ConstructDomainSpanDto {
    ConstructDomainSpanDto {
        span: cspan(start, end),
        source: ConstructDomainSource::PfamPdom,
        label: format!("{id} ({name})"),
    }
}

fn make_tiny_vault_service(seq: &str) -> (tempfile::TempDir, VaultService<LocalMmapStorage>) {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID W9B_TEST\nW9B_CENT {seq}\n//\n");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse sto");
    let vault_path = tmp.path().join("w9b.pvault");
    writer.finish(&vault_path).expect("finish pv");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("open reader"),
    );
    (tmp, VaultService::new(reader))
}

#[test]
fn wave9b_a1_a8_epistemic_ledger_cofactor_authority_host_and_partial_3d() {
    // 1. A1 + A8 #2: `COFACTOR_CHECK_SKIPPED` wording distinguishes `ExperimentalHighResApo`
    //    vs. `UnverifiedOrPredicted`, and `ExcisedActiveSiteState::Disrupted` suppresses it.
    let mut sink_apo = crate::diagnostics::DiagnosticSink::new();
    emit_complex_cofactor_diagnostics(
        &[],
        &[(1, ChainCofactorAuditState::ExperimentalHighResApo)],
        &mut sink_apo,
    );
    let apo_skips: Vec<_> = sink_apo
        .into_emissions()
        .into_iter()
        .filter_map(|e| e.as_skipped().cloned())
        .collect();
    assert_eq!(apo_skips.len(), 1);
    assert_eq!(apo_skips[0].code, AuditSkippedCode::CofactorCheckSkipped);
    assert!(
        apo_skips[0]
            .reason
            .contains("Experimental high-resolution apo crystal"),
        "ExperimentalHighResApo must use distinct apo-crystal wording: {}",
        apo_skips[0].reason
    );

    let mut sink_unver = crate::diagnostics::DiagnosticSink::new();
    emit_complex_cofactor_diagnostics(
        &[],
        &[(1, ChainCofactorAuditState::PredictedOrNo3d)],
        &mut sink_unver,
    );
    let unver_skips: Vec<_> = sink_unver
        .into_emissions()
        .into_iter()
        .filter_map(|e| e.as_skipped().cloned())
        .collect();
    assert_eq!(unver_skips.len(), 1);
    assert!(
        unver_skips[0]
            .reason
            .contains("No experimental holo-3D ligand or prosthetic metal/redox motif detected"),
        "PredictedOrNo3d must use distinct unverified wording: {}",
        unver_skips[0].reason
    );

    // Disrupted active site suppresses COFACTOR_CHECK_SKIPPED (`A1`).
    let mut sink_disrupted = crate::diagnostics::DiagnosticSink::new();
    emit_complex_cofactor_diagnostics(
        &[],
        &[(1, ChainCofactorAuditState::ExcisedActiveSiteConflict)],
        &mut sink_disrupted,
    );
    assert!(
        sink_disrupted.into_emissions().is_empty(),
        "A1: disrupted active site must suppress COFACTOR_CHECK_SKIPPED"
    );
}

#[test]
fn wave9b_a8_native_sp_ecoli_and_partial_3d_ledger_coherence() {
    // 2. A8 #3: Explicit `host: Some(EColi)` + native non-canonical Sec/SPI SP (human EPO-like)
    //    sets `leader_and_host == Partial` + emits chain-scoped `HOST_COMPATIBILITY_SKIPPED`.
    let epo_like = "MGVHECPAWLWLLLSLLSLPLGLPVLGAPPRLICDSRVLERYLLEAKEAENITTGCAEHCSLNENITVPDTKVNFYAWKRMEVGQQAVEVWQGLALLSEAVLRGQALLVNSSQPWEPLQLHVDKAVSGLRSLTTLLRALGAQKEAISPPDAASAAPLRTITADTFRKLFRVYSNFLRGKLKLYTGEACRTGDR";
    let (_tmp, svc) = make_tiny_vault_service(epo_like);
    let mut q_epo = ConstructAuditQuery::new(epo_like);
    q_epo.intent = ConstructCompartmentIntent::Secreted;
    q_epo.host = Some(ExpressionHost::EColi);
    let rep_epo = svc.audit_construct(&q_epo).expect("epo-like audit");
    assert_coherent(&rep_epo, "wave9b_a8_3_native_sp_ecoli");
    assert!(
        rep_epo.chains[0].has_signal_peptide,
        "EPO-like sequence must have detected native SP"
    );
    assert_eq!(
        rep_epo.audit_checks.leader_and_host,
        AuditCheckStatus::Partial,
        "A8 #3: explicit host + native non-canonical SP must set leader_and_host = Partial"
    );
    assert!(
        rep_epo.skipped.iter().any(|s| {
            s.code == AuditSkippedCode::NativeLeaderHostUnmodeled && s.chain_id == Some(1)
        }),
        "A8 #3: explicit host + native non-canonical SP must emit chain-scoped NATIVE_LEADER_HOST_UNMODELED: {:?}",
        rep_epo.skipped
    );
    assert!(
        !rep_epo.has_skipped_code(AuditSkippedCode::HostCompatibilitySkipped),
        "A8 #3: explicit host must NOT emit omitted-host HOST_COMPATIBILITY_SKIPPED: {:?}",
        rep_epo.skipped
    );

    // 3. A8 #4: Partial 3D coverage upgrades `disulfides_and_surface_3d` to `Partial` + emits
    //    `TemplateCaveatSkipped` while preserving surface/disulfide observations (`NATIVE_CYTOSOLIC_DISULFIDE`).
    let p53_res = parse_res(&"A".repeat(200));
    let mut ch_p53 = make_minimal_chain_dto(&p53_res);
    ch_p53.evidence_coverage.structure_3d = Structure3dCoverageTier::Partial;
    ch_p53.surface_audit = Some(ChainSurfaceAuditDto {
        template_coverage_pct: Some(59),
        ..default_surface_audit()
    });
    let mut report = ConstructAuditReportDto::default();
    report.chains.push(ch_p53);
    report
        .observations
        .push(crate::AuditObservationDto::for_chain(
            0,
            vec![cspan(120, 120)],
            AuditObservationCode::NativeCytosolicDisulfide,
            "Native cytosolic disulfide observation".to_owned(),
        ));
    finalize_epistemic_ledger(
        &mut report,
        Vec::new(),
        EpistemicLedgerContext {
            scope: AuditScope::SingleConstructFull,
            valid_1d_chain_count: 1,
            any_experimental_cofactor_authority: false,
            apo_predicted_cofactor_authority:
                crate::audit_ledger::ApoPredictedCofactorAuthority::UnverifiedApoTemplate,
        },
    );
    assert_eq!(
        report.audit_checks.disulfides_and_surface_3d,
        AuditCheckStatus::Partial,
        "A8 #4: Partial 3D coverage must set disulfides_and_surface_3d = Partial"
    );
    assert!(
        report
            .skipped
            .iter()
            .any(|s| s.code == AuditSkippedCode::TemplateCaveatSkipped),
        "A8 #4: Partial 3D coverage must emit TemplateCaveatSkipped witness"
    );
    assert!(
        report
            .observations
            .iter()
            .any(|o| o.code == AuditObservationCode::NativeCytosolicDisulfide),
        "A8 #4: Partial 3D ledger must preserve surface_and_disulfide observations"
    );
    assert!(
        !report
            .skipped
            .iter()
            .any(|s| s.code == AuditSkippedCode::MultimerPairingSkipped),
        "A8 #1: Monomer must never emit MULTIMER_PAIRING_SKIPPED"
    );
    assert_coherent(&report, "wave9b_partial_3d_ledger");
}

#[test]
fn wave9b_a4_dna_partial_orf_coverage_frameshift_vs_negative_controls() {
    let mut cds = String::from("ATG");
    for i in 0..92 {
        cds.push_str(match i % 4 {
            0 => "GCT",
            1 => "CTG",
            2 => "GAA",
            _ => "AAA",
        });
    }
    cds.push_str("TAA");
    assert_eq!(cds.len(), 282);

    let (_tmp, svc) = make_tiny_vault_service(&"ALEK".repeat(23));

    // Positive control 1: true frameshift (1-bp deletion at bp 90 followed by multiple shifted stops
    // discarding >60% of >=150 bp DNA) under `LongestOrf` -> emits `PARTIAL_DNA_ORF_COVERAGE`
    // (when no premature-stop uninterrupted continuation triggers fail-closed rejection).
    let mut frameshifted = String::new();
    frameshifted.push_str(&cds[..90]);
    frameshifted.push_str("TAGGCTTAAGCTTGA"); // multiple shifted stops
    frameshifted.push_str(&"GCTTAAGCTGCT".repeat(14)); // 168 bp frameshifted junk with periodic stops
    let mut q_fs = ConstructAuditQuery::new(&frameshifted);
    q_fs.dna_input_mode = DnaInputMode::LongestOrf;
    let rep_fs = svc.audit_construct(&q_fs).expect("frameshift audit");
    assert_coherent(&rep_fs, "wave9b_a4_frameshift");
    assert!(
        rep_fs.has_observation_code(AuditObservationCode::PartialDnaOrfCoverage),
        "A4: frameshift discarding >35% of >=150 bp DNA must emit PARTIAL_DNA_ORF_COVERAGE: obs={:?} conf={:?}",
        rep_fs.observations,
        rep_fs.conflicts
    );
    assert!(
        !rep_fs.has_conflict_code(AuditConflictCode::InternalStopCodon),
        "A4: frameshift under LongestOrf must not simultaneously emit INTERNAL_STOP_CODON"
    );

    // Positive control 2 (`INV-W14B-DNA-FAIL-CLOSED-6`): in-frame single premature stop before
    // uninterrupted continuation now fails closed in `LongestOrf` (instead of silently continuing).
    let mut single_stop = String::new();
    single_stop.push_str(&cds[..90]);
    single_stop.push_str("TAG");
    single_stop.push_str(&"GCT".repeat(62));
    let mut q_stop = ConstructAuditQuery::new(&single_stop);
    q_stop.dna_input_mode = DnaInputMode::LongestOrf;
    let err_stop = svc
        .audit_construct(&q_stop)
        .expect_err("single premature stop must fail closed under Wave 14B")
        .to_string();
    assert!(
        err_stop.contains("premature internal stop codon") && err_stop.contains("TAG"),
        "expected crisp premature stop error, got: {err_stop}"
    );

    // Negative control 1: full-length CDS (100% retained).
    let mut q_full = ConstructAuditQuery::new(&cds);
    q_full.dna_input_mode = DnaInputMode::LongestOrf;
    let rep_full = svc.audit_construct(&q_full).expect("full cds audit");
    assert_coherent(&rep_full, "wave9b_a4_full_cds");
    assert!(!rep_full.has_observation_code(AuditObservationCode::PartialDnaOrfCoverage));

    // Negative control 2: short < 150 bp DNA.
    let short_dna = format!("ATG{}TAG{}", "GCT".repeat(15), "CCC".repeat(25));
    assert!(short_dna.len() < 150);
    let mut q_short = ConstructAuditQuery::new(&short_dna);
    q_short.dna_input_mode = DnaInputMode::LongestOrf;
    let err_short = svc
        .audit_construct(&q_short)
        .expect_err("premature stop before uninterrupted downstream codons must fail closed")
        .to_string();
    assert!(
        err_short.contains("premature internal stop codon"),
        "unexpected error for short_dna: {err_short}"
    );

    // Negative control 3 (`INV-W14B-DNA-FAIL-CLOSED-6`): strict `Frame1` rejects frameshifted DNA
    // with premature internal stops cleanly fail-closed.
    let mut q_f1 = ConstructAuditQuery::new(&frameshifted);
    q_f1.dna_input_mode = DnaInputMode::Frame1;
    let err_f1 = svc
        .audit_construct(&q_f1)
        .expect_err("frame1 must fail closed on premature stops")
        .to_string();
    assert!(
        err_f1.contains("premature internal stop codon"),
        "expected frame1 premature stop error, got: {err_f1}"
    );
}

#[test]
fn wave9b_b2_a2_pocket_occupancy_authority_and_ps00107_kinase_atp_gating() {
    assert_eq!(core::mem::size_of::<PocketOccupancyAuthority>(), 1);
    assert_eq!(core::mem::size_of::<ExpAtomicTier>(), 1);

    let drug = CofactorCode::from_ascii_const(b"STI");
    let sugar = CofactorCode::from_ascii_const(b"NAG");
    assert_eq!(
        PocketOccupancyAuthority::from_bound_cofactors(&[drug]),
        PocketOccupancyAuthority::InhibitorOccupied
    );
    assert_eq!(
        PocketOccupancyAuthority::from_bound_cofactors(&[sugar]),
        PocketOccupancyAuthority::ApoUnoccupied
    );
    let mod_drug = Domain3dModality::ExperimentalAtomic {
        tier: ExpAtomicTier::ApoNegativeCapable(PocketOccupancyAuthority::InhibitorOccupied),
        heteromeric: false,
    };
    let mod_apo = Domain3dModality::ExperimentalAtomic {
        tier: ExpAtomicTier::ApoNegativeCapable(PocketOccupancyAuthority::ApoUnoccupied),
        heteromeric: false,
    };
    assert!(
        !mod_drug.can_assert_apo_negative_cofactor(),
        "B2: inhibitor-occupied crystal must NOT assert apo-negative cofactor authority"
    );
    assert!(
        mod_apo.can_assert_apo_negative_cofactor(),
        "B2: truly unoccupied apo crystal must keep apo-negative cofactor authority"
    );
}

#[test]
fn wave9b_a2_ps00107_active_kinase_atp_gating_and_controls() {
    // A2: `PS00107` (`kinase_gly_loop`) requires kinase Pfam + active catalytic motif + no high-res apo veto.
    let seq = parse_res(&"ACDEFGHIKLMNPQRSTVWY".repeat(13));
    let poly = PolypeptideSlice::full_length(&seq);
    let matched_active = vec![
        MatchedCatalogMotifDto {
            handle: "kinase_gly_loop".to_owned(),
            id: "PS00107".to_owned(),
            secondary_id: None,
            name: "PROTEIN_KINASE_ATP".to_owned(),
            pattern: "[LIV]-G-{P}-G-{P}-[FYWMGSTNH]-[SGA]-{PW}-[LIVCAT]-{PD}-x-[GSTACLIVMFY]-x(5,18)-[LIVMFYWCSTAR]-[AIVP]-[LIVMFAGCKR]-K".to_owned(),
            category: MotifCategory::Catalytic,
            category_label: "Catalytic".to_owned(),
            source: MotifCatalogSource::Prosite,
            description: "Protein kinases ATP-binding region signature".to_owned(),
            is_3di: false,
            high_frequency: false,
            spans: vec![cspan(20, 45)],
        },
        MatchedCatalogMotifDto {
            handle: "kinase_tyr_hrd".to_owned(),
            id: "PS00109".to_owned(),
            secondary_id: None,
            name: "PROTEIN_KINASE_TYR".to_owned(),
            pattern: "[LIVMFYC]-x-[HY]-x-D-[LIVMFY]-K-x(2)-N-[LIVMFYCT](3)".to_owned(),
            category: MotifCategory::Catalytic,
            category_label: "Catalytic".to_owned(),
            source: MotifCatalogSource::Prosite,
            description: "Tyrosine protein kinases specific active-site signature".to_owned(),
            is_3di: false,
            high_frequency: false,
            spans: vec![cspan(130, 142)],
        },
    ];
    let ctx_active = ContextualMotifContext {
        construct_slice: poly,
        intent: ConstructCompartmentIntent::Cytosolic,
        effective_host: EffectiveExpressionHost::Unspecified,
        has_signal_peptide: false,
        sp_cleavage_pos: None,
        tm_helices: 0,
        raw_membrane_n_term_topology: MembraneNTermTopology::default(),
        target_core_bounds: None,
        mature_span: None,
        topology_spans: &[],
        atoms0: None,
        gap_runs: &[],
        projection: None,
        refuted_3d_metal_spans: &[],
        metal_coordinated_residues: &[],
        disulfide_bonded_residues: &[],
        redox_occupied_cys_1based: &[],
        exp_pdb_authority: ExpPdbCoverageAuthority::None,
        exp_pdb_cofactor_census:
            crate::chain_eval::holo_propagate::ExpPdbCofactorCensusSummary::default(),
        verified_3d_cofactors: &[],
        pdom_summary: crate::linkers_orthologs::PdomFamilySummary::default(),
        pdom_sea_spans: &[],
        pdom_znf_spans: &[],
        pdom_fad_oxidoreductase_spans: &[],
        pdom_cofactors: &[],
        has_cytochrome_c_pdom: false,
        has_kinase_domain_pdom: true,
        ig_class: IgBiologyClass::None,
        domains: &[],
    };
    let part_active = partition_chain_motifs(&matched_active, &ctx_active);
    assert!(
        part_active.cofactors.iter().any(|c| {
            c.label == "ATP"
                && c.cofactor_class == CofactorClass::ReversibleCatalyticSubstrate
                && c.provenance == CofactorProvenance::Motif1d
        }),
        "A2: active kinase (has_kinase_domain_pdom + PS00107 + PS00109) must emit Motif1d ATP: {:?}",
        part_active.cofactors
    );

    // Negative control A: catalytically dead pseudokinase (PS00107 only, NO HRD/DFG).
    let part_pseudo = partition_chain_motifs(&matched_active[..1], &ctx_active);
    assert!(
        !part_pseudo.cofactors.iter().any(|c| c.label == "ATP"),
        "A2: pseudokinase without HRD/DFG must NOT emit ATP"
    );

    // Negative control B: non-kinase Pfam.
    let ctx_non_kinase = ContextualMotifContext {
        has_kinase_domain_pdom: false,
        ..ctx_active
    };
    let part_non_kinase = partition_chain_motifs(&matched_active, &ctx_non_kinase);
    assert!(
        !part_non_kinase.cofactors.iter().any(|c| c.label == "ATP"),
        "A2: non-kinase Pfam must NOT emit ATP"
    );

    // Negative control C: high-res unoccupied apo crystal vetoes 1D ATP hint.
    let ctx_apo = ContextualMotifContext {
        exp_pdb_authority: ExpPdbCoverageAuthority::HighResApoAuthority,
        ..ctx_active
    };
    let part_apo = partition_chain_motifs(&matched_active, &ctx_apo);
    assert!(
        !part_apo.cofactors.iter().any(|c| c.label == "ATP"),
        "A2: HighResApoAuthority must veto 1D PS00107 ATP hint"
    );
}

#[test]
fn wave9b_a3_a5_redox_cxxc_policy_and_disulfide_only_non_titratable_cys() {
    assert_eq!(core::mem::size_of::<RedoxCxxcPolicy>(), 1);

    let trx_dom = [make_domain("PF00085", "Thioredoxin", 1, 108)];
    assert_eq!(
        RedoxCxxcPolicy::resolve(&trx_dom, &[], &[], &[]),
        RedoxCxxcPolicy::RedoxFoldAnnotated
    );
    let flavo_dom = [make_domain("PF00070", "Pyr_redox", 1, 200)];
    assert_eq!(
        RedoxCxxcPolicy::resolve(&flavo_dom, &[], &[], &[]),
        RedoxCxxcPolicy::FlavoproteinRedoxFold
    );
    let dpp4_dom = [
        make_domain("PF18811", "DPP_IV_N", 1, 200),
        make_domain("PF00930", "DPPIV_N", 201, 500),
        make_domain("PF00326", "Peptidase_S9", 501, 760),
    ];
    assert_eq!(
        RedoxCxxcPolicy::resolve(&dpp4_dom, &[], &[], &[]),
        RedoxCxxcPolicy::NonRedoxFold
    );
    let wcgpc = parse_res("AAAAWCGPCAAAA");
    let clsc = parse_res("AAAACLSCAAAA");
    assert_eq!(
        RedoxCxxcPolicy::resolve(&[], &[], &[], &wcgpc),
        RedoxCxxcPolicy::RedoxFoldAnnotated
    );
    assert_eq!(
        RedoxCxxcPolicy::resolve(&[], &[], &[], &clsc),
        RedoxCxxcPolicy::NonRedoxFold
    );

    let mut dpp4_seq = "A".repeat(40);
    dpp4_seq.replace_range(9..13, "CLSC");
    let dpp4_res = parse_res(&dpp4_seq);
    let modeled = vec![true; dpp4_res.len()];
    let not_abstained = vec![false; dpp4_res.len()];
    let no_inter = vec![false; dpp4_res.len()];
    let dpp4_pair = pvault_3d::DisulfideCysPairDto {
        res_i_1based: ConstructPos1::new(10).expect("10"),
        res_j_1based: ConstructPos1::new(13).expect("13"),
        cb_distance_a: 3.9,
        ca_distance_a: 5.5,
    };
    let part_dpp4 = Cysteine3dPartition::partition(&Cysteine3dPartitionInput {
        expressed_residues: &dpp4_res,
        mature_span: cspan(1, 40),
        modeled_mask: &modeled,
        abstained_low_res_mask: &not_abstained,
        metal_coordinated_positions: &[],
        interchain_disulfide_mask: &no_inter,
        raw_disulfide_pairs: &[dpp4_pair],
        ambiguous_cryoem_disulfide_pairs: &[],
        authoritative_ssbond_mask: &[],
        raw_exposed_free_cys: &[],
        redox_scope: &RedoxCxxcScope::chain_wide(RedoxCxxcPolicy::NonRedoxFold),
    });
    assert_eq!(part_dpp4.catalytic_cxxc_pairs_count, 0);
    assert_eq!(part_dpp4.disulfide_pairs.len(), 1);

    let part_trx = Cysteine3dPartition::partition(&Cysteine3dPartitionInput {
        expressed_residues: &dpp4_res,
        mature_span: cspan(1, 40),
        modeled_mask: &modeled,
        abstained_low_res_mask: &not_abstained,
        metal_coordinated_positions: &[],
        interchain_disulfide_mask: &no_inter,
        raw_disulfide_pairs: &[dpp4_pair],
        ambiguous_cryoem_disulfide_pairs: &[],
        authoritative_ssbond_mask: &[],
        raw_exposed_free_cys: &[],
        redox_scope: &RedoxCxxcScope::chain_wide(RedoxCxxcPolicy::RedoxFoldAnnotated),
    });
    assert_eq!(part_trx.catalytic_cxxc_pairs_count, 1);
}

#[test]
fn wave9b_a5_metal_thiolates_partition_cleanly_into_metal_bucket() {
    // 6 metal-coordinated Cys (`ADH1B`-like) stay exclusively in the metal-coordinated bucket.
    let adh_res = parse_res("ACAAACAAACAAACAAACAAACAAA");
    let adh_modeled = vec![true; adh_res.len()];
    let adh_false = vec![false; adh_res.len()];
    let metal_cys: Vec<ConstructPos1> = [2u16, 6, 10, 14, 18, 22]
        .into_iter()
        .map(|p| ConstructPos1::new(p).expect("pos"))
        .collect();
    let part_adh = Cysteine3dPartition::partition(&Cysteine3dPartitionInput {
        expressed_residues: &adh_res,
        mature_span: cspan(1, 25),
        modeled_mask: &adh_modeled,
        abstained_low_res_mask: &adh_false,
        metal_coordinated_positions: &metal_cys,
        interchain_disulfide_mask: &adh_false,
        raw_disulfide_pairs: &[],
        ambiguous_cryoem_disulfide_pairs: &[],
        authoritative_ssbond_mask: &[],
        raw_exposed_free_cys: &[],
        redox_scope: &RedoxCxxcScope::chain_wide(RedoxCxxcPolicy::NonRedoxFold),
    });
    assert_eq!(part_adh.metal_coordinated_cysteines_count, 6);
    assert_eq!(part_adh.disulfide_pairs_total_count, 0);
    assert_eq!(part_adh.exposed_free_cysteines_total_count, 0);
    assert_eq!(part_adh.buried_free_cysteines_count, 0);
}

#[test]
fn wave9b_a6_rebase_site_track_preserves_disulfide_partners_and_chromophore_flag() {
    let mut entries = vec![Residue3dSiteEntry::default(); 20];
    entries[4].flags = Site1dFlags::DISULFIDE;
    entries[4].disulfide_partner_pos1 = ConstructPos1::new(12);
    entries[11].flags = Site1dFlags::DISULFIDE;
    entries[11].disulfide_partner_pos1 = ConstructPos1::new(5);
    entries[18].flags = Site1dFlags::COVALENT_PTM_CHROMOPHORE;
    entries[18].disulfide_partner_pos1 = ConstructPos1::new(20);
    let mut track = PerResidue3dSiteTrack { entries };
    crate::structural_model::rebase_site_track(&mut track, 10, 29);
    assert_eq!(track.entries.len(), 29);
    assert_eq!(
        track.entries[14].disulfide_partner_pos1,
        ConstructPos1::new(22),
        "A6: partner pos 12 + offset 10 must shift to 22"
    );
    assert_eq!(
        track.entries[21].disulfide_partner_pos1,
        ConstructPos1::new(15),
        "A6: symmetric partner pos 5 + offset 10 must shift to 15"
    );
    assert_eq!(
        track.entries[28].disulfide_partner_pos1, None,
        "A6: partner pos 20 + offset 10 = 30 > max_len(29) must clear to None"
    );
    assert!(
        track.entries[28]
            .flags
            .contains(Site1dFlags::COVALENT_PTM_CHROMOPHORE)
    );

    let ev_y66a = [ConstructMutationEvent::Sub {
        pos1: ConstructPos1::new(29).expect("29"),
    }];
    assert!(track.all_events_hit_site_flag_aligned(
        &ev_y66a,
        29,
        0,
        29,
        Site1dFlags::COVALENT_PTM_CHROMOPHORE,
    ));
    let ev_mixed = [
        ev_y66a[0],
        ConstructMutationEvent::Sub {
            pos1: ConstructPos1::new(15).expect("15"),
        },
    ];
    assert!(!track.all_events_hit_site_flag_aligned(
        &ev_mixed,
        29,
        0,
        29,
        Site1dFlags::COVALENT_PTM_CHROMOPHORE,
    ));
    let ev_ins_only = [ConstructMutationEvent::InsJunction {
        after_pos1: 28,
        inserted_len: 1,
    }];
    assert!(!track.all_events_hit_site_flag_aligned(
        &ev_ins_only,
        29,
        0,
        29,
        Site1dFlags::COVALENT_PTM_CHROMOPHORE,
    ));
}

#[test]
fn wave9b_a9_1_afdb_auxiliary_membrane_slab_channel_label() {
    use pvault_core::biophysics::{
        DecisionCostProfile, TmHelixDomainContext, TmHelixEvidenceInput, TmInsertionContext,
        fuse_single_tm_helix_posterior, project_tm_helix_diagnostic_evidence,
    };

    let primary_eval = fuse_single_tm_helix_posterior(
        TmHelixEvidenceInput {
            hessa_dg_kcal: -1.5,
            domain_context: TmHelixDomainContext::default(),
            slab_3d: Tm3dSlabEvidence::CorroboratedByBundleSlab,
            insertion_context: TmInsertionContext::Standalone,
        },
        DecisionCostProfile::default(),
    );
    let afdb_eval = fuse_single_tm_helix_posterior(
        TmHelixEvidenceInput {
            hessa_dg_kcal: -1.5,
            domain_context: TmHelixDomainContext::default(),
            slab_3d: Tm3dSlabEvidence::CorroboratedByAfdbBundleSlab,
            insertion_context: TmInsertionContext::Standalone,
        },
        DecisionCostProfile::default(),
    );
    assert!((primary_eval.p_tm - afdb_eval.p_tm).abs() < 1e-6);
    let primary_dto = project_tm_helix_diagnostic_evidence(&primary_eval);
    let afdb_dto = project_tm_helix_diagnostic_evidence(&afdb_eval);
    assert!(
        primary_dto
            .evidence_terms
            .iter()
            .any(|t| t.source == "3d_lipid_belt")
    );
    assert!(
        afdb_dto
            .evidence_terms
            .iter()
            .any(|t| t.source == "afdb_3d_lipid_belt")
    );
    assert!(
        !afdb_dto
            .evidence_terms
            .iter()
            .any(|t| t.source == "3d_lipid_belt")
    );
    assert!(Tm3dSlabEvidence::CorroboratedByAfdbBundleSlab.is_corroborated());
    assert!(Tm3dSlabEvidence::CorroboratedByBundleSlab.is_corroborated());
    assert!(!Tm3dSlabEvidence::Unmodeled.is_corroborated());
}

#[test]
fn wave9b_a6_flanking_deletions_do_not_corrupt_chromophore_or_mpnn_delta_e() {
    use crate::chain_eval::outcomes::FitnessVerdict;
    use crate::chain_eval::reconcile_single_construct_covalent_ptm_gap_core;
    use pvault_core::epistasis::{ConstructFitnessSummary, FitnessSource, MutationalEffectClass};

    // 40-aa parent with intact `SYG` chromophore at 0-based 15..18 (`L15` immediately upstream).
    let parent = parse_res("MSKGEELFTGVVPILSYGLVQCFSRYPDHMKQHDFFKSAM");
    assert_eq!(parent.len(), 40);

    // Case 1: Deletion immediately flanking intact `SYG` (`L15del`, removing 0-based index 14)
    // must NOT hit `COVALENT_PTM_CHROMOPHORE` on retained `S` and must preserve `mpnn_3d_delta_e`
    // and `Destabilizing3d`.
    let mut del_flank = parent.clone();
    del_flank.remove(14);
    let mut track_del = PerResidue3dSiteTrack::empty(del_flank.len());
    for entry in &mut track_del.entries[14..17] {
        entry.flags = Site1dFlags::COVALENT_PTM_CHROMOPHORE;
    }
    let mut sum_del = ConstructFitnessSummary {
        mutated_positions: 1,
        delta_e_indep: -1.5,
        delta_e_total: -2.2,
        struct3d_delta_e: Some(-2.4),
        fitness_source: Some(FitnessSource::PvvepDual3dEvo),
        effect_class: Some(MutationalEffectClass::Destabilizing3d),
        ..ConstructFitnessSummary::default()
    };
    let mut verdict_del = FitnessVerdict::from_evaluated_summary(&sum_del);
    reconcile_single_construct_covalent_ptm_gap_core(
        &del_flank,
        &parent,
        &track_del,
        &mut sum_del,
        &mut verdict_del,
    );
    assert_eq!(sum_del.struct3d_delta_e, Some(-2.4));
    assert_eq!(
        sum_del.effect_class,
        Some(MutationalEffectClass::Destabilizing3d)
    );

    // Case 2: Mixed `Y17A` + flanking deletion (`L15del`): hits `COVALENT_PTM_CHROMOPHORE` on `Y17A`,
    // MUST NOT erase finite `mpnn_3d_delta_e`, so `Destabilizing3d` stays authoritative.
    let mut mixed_y_del = del_flank;
    mixed_y_del[15] = pvault_core::types::Residue::A;
    let mut sum_mixed = ConstructFitnessSummary {
        mutated_positions: 2,
        delta_e_indep: -1.5,
        delta_e_total: -2.2,
        struct3d_delta_e: Some(-2.4),
        fitness_source: Some(FitnessSource::PvvepDual3dEvo),
        effect_class: Some(MutationalEffectClass::Destabilizing3d),
        ..ConstructFitnessSummary::default()
    };
    let mut verdict_mixed = FitnessVerdict::from_evaluated_summary(&sum_mixed);
    reconcile_single_construct_covalent_ptm_gap_core(
        &mixed_y_del,
        &parent,
        &track_del,
        &mut sum_mixed,
        &mut verdict_mixed,
    );
    assert_eq!(
        sum_mixed.struct3d_delta_e,
        Some(-2.4),
        "Y66A + flanking deletion must NOT erase finite struct3d_delta_e"
    );
    assert_eq!(
        sum_mixed.effect_class,
        Some(MutationalEffectClass::Destabilizing3d)
    );
}

#[test]
fn wave9b_a6_disulfide_flanking_deletion_and_pure_chromophore_sub() {
    use crate::chain_eval::outcomes::FitnessVerdict;
    use crate::chain_eval::{
        emit_expressed_aligned_core_mutation_events,
        reconcile_single_construct_covalent_ptm_gap_core,
    };
    use pvault_core::epistasis::{ConstructFitnessSummary, FitnessSource, MutationalEffectClass};

    let parent = parse_res("MSKGEELFTGVVPILSYGLVQCFSRYPDHMKQHDFFKSAM");

    // Case 3: `Y17A` + internal deletion immediately adjacent to an intact disulfide Cys (`Q21del`
    // next to retained `C22`) must NOT set `guards.breaks_3d_disulfide()`.
    let mut y_plus_c_flank = parent.clone();
    y_plus_c_flank[16] = pvault_core::types::Residue::A;
    y_plus_c_flank.remove(20);
    let mut track_cys = PerResidue3dSiteTrack::empty(y_plus_c_flank.len());
    for entry in &mut track_cys.entries[15..18] {
        entry.flags = Site1dFlags::COVALENT_PTM_CHROMOPHORE;
    }
    track_cys.entries[20].flags = Site1dFlags::DISULFIDE;
    let core_muts = emit_expressed_aligned_core_mutation_events(&y_plus_c_flank, &parent);
    assert!(core_muts.has_internal_deletion);
    let guards = track_cys.extract_structural_guards_for_events(
        &core_muts.events,
        y_plus_c_flank.len(),
        0,
        y_plus_c_flank.len(),
    );
    assert!(guards.hits_covalent_ptm_gap());
    assert!(
        !guards.breaks_3d_disulfide(),
        "deletion flanking an intact disulfide Cys must NOT falsely trigger breaks_3d_disulfide"
    );

    // Case 4: Pure chromophore substitution (`Y17A`, no internal deletion) clears `mpnn_3d_delta_e`
    // and classifies as `CovalentPtmGap`.
    let mut pure_y = parent.clone();
    pure_y[16] = pvault_core::types::Residue::A;
    let mut track_pure = PerResidue3dSiteTrack::empty(pure_y.len());
    for entry in &mut track_pure.entries[15..18] {
        entry.flags = Site1dFlags::COVALENT_PTM_CHROMOPHORE;
    }
    let mut sum_pure = ConstructFitnessSummary {
        mutated_positions: 1,
        delta_e_indep: -0.2,
        delta_e_total: -0.2,
        struct3d_delta_e: Some(-0.1),
        fitness_source: Some(FitnessSource::PvvepDual3dEvo),
        effect_class: Some(MutationalEffectClass::NearlyNeutral),
        ..ConstructFitnessSummary::default()
    };
    let mut verdict_pure = FitnessVerdict::from_evaluated_summary(&sum_pure);
    reconcile_single_construct_covalent_ptm_gap_core(
        &pure_y,
        &parent,
        &track_pure,
        &mut sum_pure,
        &mut verdict_pure,
    );
    assert_eq!(
        sum_pure.effect_class,
        Some(MutationalEffectClass::CovalentPtmGap)
    );
}

#[test]
fn wave9c_multimer_ledger_bijection() {
    use crate::audit_ledger::{AuditCheckModality, TemplateCaveatKind};

    // 1. Multimer ledger: optional 8th key `quaternary_and_assembly` omitted on monomer, present
    //    on multimer, and included in `partial_checks` / `not_evaluated_checks` / `unchecked_modalities`.
    let seq_a = parse_res(&"ALEK".repeat(25));
    let mut monomer_rep = ConstructAuditReportDto::default();
    monomer_rep.chains.push(make_minimal_chain_dto(&seq_a));
    finalize_epistemic_ledger(
        &mut monomer_rep,
        Vec::new(),
        EpistemicLedgerContext {
            scope: AuditScope::SingleConstructFull,
            valid_1d_chain_count: 1,
            any_experimental_cofactor_authority: false,
            apo_predicted_cofactor_authority:
                crate::audit_ledger::ApoPredictedCofactorAuthority::UnverifiedApoTemplate,
        },
    );
    assert_coherent(&monomer_rep, "wave9c_monomer_ledger");
    assert_eq!(monomer_rep.audit_checks.quaternary_and_assembly, None);
    let monomer_json = serde_json::to_value(monomer_rep.audit_checks).expect("monomer json");
    assert!(monomer_json.get("quaternary_and_assembly").is_none());

    let mut ch1 = make_minimal_chain_dto(&seq_a);
    ch1.chain_id = 1;
    let mut ch2 = make_minimal_chain_dto(&seq_a);
    ch2.chain_id = 2;
    let mut multimer_rep = ConstructAuditReportDto::default();
    multimer_rep.chains.push(ch1);
    multimer_rep.chains.push(ch2);
    multimer_rep
        .observations
        .push(crate::AuditObservationDto::for_complex(
            AuditObservationCode::ComplexBufferPhMismatch,
            "No joint safe co-lysis pH window".to_owned(),
        ));
    finalize_epistemic_ledger(
        &mut multimer_rep,
        vec![TemplateCaveatKind::ApoPredictedTemplate],
        EpistemicLedgerContext {
            scope: AuditScope::MultimerConstructFull,
            valid_1d_chain_count: 2,
            any_experimental_cofactor_authority: false,
            apo_predicted_cofactor_authority:
                crate::audit_ledger::ApoPredictedCofactorAuthority::UnverifiedApoTemplate,
        },
    );
    assert_coherent(&multimer_rep, "wave9c_multimer_buffer_mismatch");
    assert_eq!(multimer_rep.audit_scope, AuditScope::MultimerConstructFull);
    assert_eq!(
        multimer_rep.audit_checks.buffer_and_pi,
        AuditCheckStatus::Observation
    );
    assert_eq!(
        multimer_rep.audit_checks.mutational_fitness,
        AuditCheckStatus::NoModeledFlags
    );
    assert_eq!(
        multimer_rep.audit_checks.quaternary_and_assembly,
        Some(AuditCheckStatus::NoModeledFlags)
    );
    let multimer_json = serde_json::to_value(multimer_rep.audit_checks).expect("multimer json");
    assert_eq!(multimer_json["buffer_and_pi"].as_str(), Some("observation"));
    assert_eq!(
        multimer_json["quaternary_and_assembly"].as_str(),
        Some("no_modeled_flags")
    );

    // Homomer skip on multimer rolls into `quaternary_and_assembly = Partial` and `unchecked_modalities`.
    let mut homomer_rep = ConstructAuditReportDto::default();
    homomer_rep.chains.push(make_minimal_chain_dto(&seq_a));
    let mut ch2_h = make_minimal_chain_dto(&seq_a);
    ch2_h.chain_id = 2;
    homomer_rep.chains.push(ch2_h);
    homomer_rep
        .skipped
        .push(crate::SkippedCheckDto::for_complex(
            AuditSkippedCode::HomomerCoevolutionSkipped,
            "Homodimer coevolution skipped.",
        ));
    finalize_epistemic_ledger(
        &mut homomer_rep,
        Vec::new(),
        EpistemicLedgerContext {
            scope: AuditScope::MultimerConstructFull,
            valid_1d_chain_count: 2,
            any_experimental_cofactor_authority: false,
            apo_predicted_cofactor_authority:
                crate::audit_ledger::ApoPredictedCofactorAuthority::UnverifiedApoTemplate,
        },
    );
    assert_coherent(&homomer_rep, "wave9c_homomer_partial_quaternary");
    assert_eq!(
        homomer_rep.audit_checks.quaternary_and_assembly,
        Some(AuditCheckStatus::Partial)
    );
    assert_eq!(homomer_rep.partial_checks, 1);
    assert!(
        homomer_rep
            .audit_checks
            .unchecked_modalities()
            .contains(&AuditCheckModality::QuaternaryAndAssembly)
    );
}

#[test]
fn wave9c_template_caveats_ssot_parity() {
    use crate::audit_ledger::TemplateCaveatKind;

    let seq_a = parse_res(&"ALEK".repeat(25));
    // `template_caveats` SSOT parity: `Partial3dCoverage` included before `ensure_template_caveat_skips`
    // and rendered verbatim via `c.as_str()`, while `LowResolutionSidechainsUnresolved` emits
    // `Surface3dSkipped` superseding `TEMPLATE_CAVEAT_SKIPPED`.
    let mut partial_rep = ConstructAuditReportDto::default();
    let mut ch_part = make_minimal_chain_dto(&seq_a);
    ch_part.evidence_coverage.structure_3d = Structure3dCoverageTier::Partial;
    ch_part.surface_audit = Some(ChainSurfaceAuditDto {
        template_coverage_pct: Some(60),
        ..default_surface_audit()
    });
    partial_rep.chains.push(ch_part);
    finalize_epistemic_ledger(
        &mut partial_rep,
        vec![TemplateCaveatKind::ApoPredictedTemplate],
        EpistemicLedgerContext {
            scope: AuditScope::SingleConstructFull,
            valid_1d_chain_count: 1,
            any_experimental_cofactor_authority: false,
            apo_predicted_cofactor_authority:
                crate::audit_ledger::ApoPredictedCofactorAuthority::UnverifiedApoTemplate,
        },
    );
    assert_coherent(&partial_rep, "wave9c_partial_caveats_ssot");
    assert_eq!(
        partial_rep.template_caveats,
        vec![
            TemplateCaveatKind::ApoPredictedTemplate,
            TemplateCaveatKind::Partial3dCoverage,
        ]
    );
    let caveat_skip = partial_rep
        .skipped
        .iter()
        .find(|s| s.code == AuditSkippedCode::TemplateCaveatSkipped)
        .expect("TemplateCaveatSkipped must exist");
    assert_eq!(
        caveat_skip.reason,
        "3D surface/disulfide evaluation is partial due to construct template caveat(s): apo_predicted_template, partial_3d_coverage."
    );

    let mut lowres_rep = ConstructAuditReportDto::default();
    let mut ch_lr = make_minimal_chain_dto(&seq_a);
    ch_lr.evidence_coverage.structure_3d = Structure3dCoverageTier::Partial;
    ch_lr.surface_audit = Some(ChainSurfaceAuditDto {
        template_coverage_pct: Some(70),
        ..default_surface_audit()
    });
    lowres_rep.chains.push(ch_lr);
    finalize_epistemic_ledger(
        &mut lowres_rep,
        vec![
            TemplateCaveatKind::ApoPredictedTemplate,
            TemplateCaveatKind::LowResolutionSidechainsUnresolved,
        ],
        EpistemicLedgerContext {
            scope: AuditScope::SingleConstructFull,
            valid_1d_chain_count: 1,
            any_experimental_cofactor_authority: false,
            apo_predicted_cofactor_authority:
                crate::audit_ledger::ApoPredictedCofactorAuthority::UnverifiedApoTemplate,
        },
    );
    assert_coherent(&lowres_rep, "wave9c_lowres_supersedes_template_caveat_skip");
    assert!(lowres_rep.has_skipped_code(AuditSkippedCode::Surface3dSkipped));
    assert!(!lowres_rep.has_skipped_code(AuditSkippedCode::TemplateCaveatSkipped));
}

#[test]
fn wave9c_cytosolic_nglyc_gating_and_assembly_f32_wire_rounding() {
    use crate::dto::{PdbSubunitMappingDto, SharedPdbAssemblyDto};

    // 3. `nglyc_sequon_spans` gated off under `Cytosolic`, preserved under `Secreted` & `Membrane`.
    let nglyc_seq = parse_res("MAAAAANATAAAAANSTAAAA");
    let slice = PolypeptideSlice::full_length(&nglyc_seq);
    for (intent, expected_len) in [
        (ConstructCompartmentIntent::Cytosolic, 0usize),
        (ConstructCompartmentIntent::Secreted, 2usize),
        (ConstructCompartmentIntent::Membrane, 2usize),
    ] {
        let ctx = ContextualMotifContext {
            construct_slice: slice,
            intent,
            ..ContextualMotifContext::default()
        };
        let part = partition_chain_motifs(&[], &ctx);
        assert_eq!(
            part.nglyc_sequon_spans.len(),
            expected_len,
            "intent={intent:?} expected {expected_len} nglyc_sequon_spans, got {:?}",
            part.nglyc_sequon_spans
        );
    }

    // 4. Clean 2dp / 3dp `f32` wire rounding on `SharedPdbAssemblyDto` & `PdbSubunitMappingDto`.
    let asm_a = SharedPdbAssemblyDto {
        pdb_id: "8BIK".to_owned(),
        subunit_mappings: vec![PdbSubunitMappingDto {
            query_chain_id: 1,
            pdb_chain: "A".to_owned(),
            template_accession: "8BIK_A".to_owned(),
            pct_id_1d: 99,
            cov_query: 95,
            cov_target: 95,
            tm_score: Some(0.466_000_02_f32),
        }],
        max_pct_id_1d: 99,
        max_cov_query: 95,
        max_tm_score: Some(0.466_000_02_f32),
        resolution_angstroms: Some(3.919_999_8_f32),
    };
    let asm_a_json = serde_json::to_string(&asm_a).expect("serialize asm_a");
    assert!(
        asm_a_json.contains("\"resolution_angstroms\":3.92"),
        "{asm_a_json}"
    );
    assert!(
        asm_a_json.contains("\"max_tm_score\":0.466"),
        "{asm_a_json}"
    );
    assert!(asm_a_json.contains("\"tm_score\":0.466"), "{asm_a_json}");
    assert!(
        !asm_a_json.contains("99998") && !asm_a_json.contains("00002"),
        "{asm_a_json}"
    );

    let asm_b = SharedPdbAssemblyDto {
        pdb_id: "7MYJ".to_owned(),
        subunit_mappings: Vec::new(),
        max_pct_id_1d: 90,
        max_cov_query: 90,
        max_tm_score: Some(-0.0_f32),
        resolution_angstroms: Some(2.649_999_9_f32),
    };
    let asm_b_json = serde_json::to_string(&asm_b).expect("serialize asm_b");
    assert!(
        asm_b_json.contains("\"resolution_angstroms\":2.65"),
        "{asm_b_json}"
    );
    assert!(asm_b_json.contains("\"max_tm_score\":0.0"), "{asm_b_json}");

    // Unsuperposed hits omit tm_score / max_tm_score completely (never fabricate 0.0).
    let asm_unsuperposed = SharedPdbAssemblyDto {
        pdb_id: "8BIK".to_owned(),
        subunit_mappings: vec![PdbSubunitMappingDto {
            query_chain_id: 1,
            pdb_chain: "A".to_owned(),
            template_accession: "8BIK_A".to_owned(),
            pct_id_1d: 55,
            cov_query: 85,
            cov_target: 85,
            tm_score: None,
        }],
        max_pct_id_1d: 55,
        max_cov_query: 85,
        max_tm_score: None,
        resolution_angstroms: Some(2.50),
    };
    let asm_unsup_json = serde_json::to_string(&asm_unsuperposed).expect("serialize unsup");
    assert!(
        !asm_unsup_json.contains("tm_score") && !asm_unsup_json.contains("max_tm_score"),
        "unsuperposed assembly must omit tm_score/max_tm_score: {asm_unsup_json}"
    );

    let asm_nan = SharedPdbAssemblyDto {
        pdb_id: "9NAN".to_owned(),
        subunit_mappings: Vec::new(),
        max_pct_id_1d: 50,
        max_cov_query: 50,
        max_tm_score: Some(f32::NAN),
        resolution_angstroms: Some(f32::INFINITY),
    };
    let asm_nan_val = serde_json::to_value(&asm_nan).expect("serialize non-finite asm");
    assert!(asm_nan_val["resolution_angstroms"].is_null());
    assert!(asm_nan_val["max_tm_score"].is_null());
}

#[test]
fn commit2_cytosolic_disulfide_scope_cut_and_aborted_buffer_check_skipped() {
    use crate::audit_ledger::{
        ApoPredictedCofactorAuthority, AuditCheckStatus, AuditScope, EpistemicLedgerContext,
        finalize_epistemic_ledger,
    };
    use crate::chain_eval::requires_interchain_disulfide_verification;
    use crate::dto::ConstructAuditReportDto;
    use pvault_core::biophysics::ConstructCompartmentIntent;

    assert!(!requires_interchain_disulfide_verification(
        ConstructCompartmentIntent::Cytosolic
    ));
    assert!(requires_interchain_disulfide_verification(
        ConstructCompartmentIntent::Secreted
    ));
    assert!(requires_interchain_disulfide_verification(
        ConstructCompartmentIntent::Membrane
    ));

    // AbortedAmbiguousInput emits BUFFER_CHECK_SKIPPED so buffer_and_pi == NotEvaluated.
    let mut aborted = ConstructAuditReportDto::default();
    finalize_epistemic_ledger(
        &mut aborted,
        Vec::new(),
        EpistemicLedgerContext {
            scope: AuditScope::AbortedAmbiguousInput,
            valid_1d_chain_count: 0,
            any_experimental_cofactor_authority: false,
            apo_predicted_cofactor_authority: ApoPredictedCofactorAuthority::UnverifiedApoTemplate,
        },
    );
    assert_coherent(&aborted, "commit2_aborted_buffer_check_skipped");
    assert_eq!(
        aborted.audit_checks.buffer_and_pi,
        AuditCheckStatus::NotEvaluated
    );
    assert!(aborted.has_skipped_code(AuditSkippedCode::BufferCheckSkipped));
}

#[test]
fn commit2_grouped_skipped_rollup_and_orthogonal_ledger_split() {
    use crate::audit_ledger::{
        ApoPredictedCofactorAuthority, AuditCheckModality, AuditCheckStatus, AuditScope,
        EpistemicLedgerContext, finalize_epistemic_ledger,
    };
    use crate::dto::{AuditObservationDto, ConstructAuditReportDto, SkippedCheckDto};

    let seq = parse_res(
        "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGGADEFGHIKLMNPQRSTVWY",
    );
    let mut rep = ConstructAuditReportDto::default();
    for cid in 1..=6u32 {
        let mut ch = make_minimal_chain_dto(&seq);
        ch.chain_id = cid;
        rep.chains.push(ch);
        rep.skipped.push(SkippedCheckDto::for_chain(
            cid,
            AuditSkippedCode::EpistasisFitnessSkipped,
            "Mutational ΔE fitness scoring abstained: unanchored.",
        ));
    }
    for cid in [1u32, 2, 3] {
        rep.skipped.push(SkippedCheckDto::for_chain(
            cid,
            AuditSkippedCode::CofactorCheckSkipped,
            "Apo template: holo cofactor check skipped.",
        ));
    }
    rep.skipped.push(SkippedCheckDto::for_chain(
        5,
        AuditSkippedCode::Surface3dSkipped,
        "No 3D template resolved for chain.",
    ));
    rep.observations.push(AuditObservationDto::for_chain(
        1,
        Vec::new(),
        AuditObservationCode::IsoelectricCrashPh74,
        "pI 7.35 near pH 7.40.".to_owned(),
    ));

    let ctx = EpistemicLedgerContext {
        scope: AuditScope::MultimerConstructFull,
        valid_1d_chain_count: 6,
        any_experimental_cofactor_authority: false,
        apo_predicted_cofactor_authority: ApoPredictedCofactorAuthority::UnverifiedApoTemplate,
    };
    finalize_epistemic_ledger(&mut rep, Vec::new(), ctx);
    assert_coherent(&rep, "commit2_grouped_skipped_round1");

    assert_eq!(
        rep.audit_checks.buffer_and_pi,
        AuditCheckStatus::Observation
    );
    assert_eq!(
        rep.audit_checks.mutational_fitness,
        AuditCheckStatus::NotEvaluated
    );
    assert_eq!(
        rep.audit_checks.get(AuditCheckModality::BufferAndPi),
        Some(AuditCheckStatus::Observation)
    );
    assert_eq!(
        rep.audit_checks.get(AuditCheckModality::MutationalFitness),
        Some(AuditCheckStatus::NotEvaluated)
    );
    assert_eq!(rep.skipped.len(), 3, "skipped: {:?}", rep.skipped);
    assert_eq!(rep.skipped_count, 3);

    let epi = rep
        .skipped
        .iter()
        .find(|s| s.code == AuditSkippedCode::EpistasisFitnessSkipped)
        .expect("grouped epistasis skip");
    assert_eq!(epi.chain_id, None);
    assert_eq!(epi.chain_ids, vec![1, 2, 3, 4, 5, 6]);
    assert!(epi.reason.starts_with("All 6 unique chains: "));

    let cof = rep
        .skipped
        .iter()
        .find(|s| s.code == AuditSkippedCode::CofactorCheckSkipped)
        .expect("grouped cofactor skip");
    assert_eq!(cof.chain_id, None);
    assert_eq!(cof.chain_ids, vec![1, 2, 3]);
    assert!(cof.reason.starts_with("Chains #1, #2, #3: "));
    assert!(rep.has_chain_skipped_code(2, AuditSkippedCode::CofactorCheckSkipped));
    assert!(!rep.has_chain_skipped_code(4, AuditSkippedCode::CofactorCheckSkipped));

    let surf = rep
        .skipped
        .iter()
        .find(|s| s.code == AuditSkippedCode::Surface3dSkipped)
        .expect("single-chain surface skip");
    assert_eq!(surf.chain_id, Some(5));
    assert!(surf.chain_ids.is_empty());

    let snapshot = rep.skipped.clone();
    finalize_epistemic_ledger(&mut rep, Vec::new(), ctx);
    assert_eq!(rep.skipped, snapshot);
}
