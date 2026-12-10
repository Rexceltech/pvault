//! Wave 6 Scientific Trust, Routing Seams & Polish Invariant Tests
//! (`P0-1..3`, `P1-4..6`, `B1..B4`, `P2-7..9`).

use super::fixtures::{
    TestVaultBuilder, build_wave6_p3d_vault_chain, make_minimal_chain_dto, open_sto_vault,
    parse_res, summary_from_test_chain,
};
use crate::chain_eval::biology::CompartmentHintFlags;
use crate::chain_eval::{ContextualMotifContext, partition_chain_motifs};
use crate::diagnostics::{AuditConflictCode, AuditObservationCode, AuditSkippedCode};
use crate::dto::{
    AuditPolicyContext, ConstructAuditQuery, ConstructNoveltyStatus, HomologyCoverageTier,
    PdbSubunitMappingDto, SharedPdbAssemblyDto,
};
use crate::multimer::{
    MonomerAssemblyOutcome, PdbNoveltyEvaluation, reconcile_post_stage2_novelty,
};
use crate::search_seed::{ClusterResolutionAnchor, ExactMemberMatchFrame, ExactProbeScarHints};
use crate::terminal_arch::{SignalPeptideOrderStatus, TerminalArchitecture};
use crate::{AuditSvc, ComplexStoichiometryKind, VaultAuditExt};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ExpressionHost, TopologySpanDto, TopologySpanKind,
};
use pvault_core::dna::{DnaInputMode, reverse_complement_bytes};
use pvault_core::types::{ClusterId, ConstructSpan1, PolypeptideSlice};
use pvault_storage::backend::LocalMmapStorage;
use std::collections::BTreeMap;

const TEM1_FULL_286: &str = concat!(
    "MSIQHFRVALIPFFAAFCLPVFAHPETLVKVKDAEDQLGARVGYIELDLNSGKILESFRPEERFPMMSTFKVLLCGAV",
    "LSRVDAGQEQLGRRIHYSQNDLVEYSPVTEKHLTDGMTVRELCSAAITMSDNTAANLLLTTIGGPKELTAFLHNMGDH",
    "VTRLDRWEPELNEAIPNDERDTTMPAAMATTLRKLLTGELLTLASRQQLIDWMEADKVAGPLLRSALPAGWFIADKSG",
    "AGERGSRGIIAALGPDGKPSRIVVIYTTGSQATMDERNRQIAEIGASLIKHW"
);

const TEM1_MATURE_263: &str = concat!(
    "HPETLVKVKDAEDQLGARVGYIELDLNSGKILESFRPEERFPMMSTFKVLLCGAVLSRVDAGQEQLGRRIHYSQNDLV",
    "EYSPVTEKHLTDGMTVRELCSAAITMSDNTAANLLLTTIGGPKELTAFLHNMGDHVTRLDRWEPELNEAIPNDERDTT",
    "MPAAMATTLRKLLTGELLTLASRQQLIDWMEADKVAGPLLRSALPAGWFIADKSGAGERGSRGIIAALGPDGKPSRIV",
    "VIYTTGSQATMDERNRQIAEIGASLIKHW"
);

const PELB_LEADER_22: &str = "MKYLLPTAAAGLLLLAAQPAMA";

#[test]
fn wave6_p0_1_subsequence_p1d_finds_full_length_pdb_for_severed_fragment() {
    // 93-aa severed TEM-1 fragment (24..116) against a .p3d vault containing full-length 263-aa
    // 1XPB_A (263 > homolog_centroid_len_bounds(93).1 == 186): cold-path subsequence `.p3d.p1d`
    // fallback MUST recover 1XPB_A so severed fragments never claim `novel_monomer`.
    let frag_93 = &TEM1_MATURE_263[..93];
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID FRAG_ONLY\nFRAG_CENT {frag_93}\n//\n");
    let (_res, p3d_chain) =
        build_wave6_p3d_vault_chain("1XPB_A", TEM1_MATURE_263, 1..=263, (0, 263));
    let h = TestVaultBuilder::new()
        .stockholm(&sto)
        .p3d_chains(vec![p3d_chain])
        .build();
    let fasta = format!(">TEM1_FRAG93\n{frag_93}\n");
    let q = ConstructAuditQuery::new(&fasta).with_vault_name("test");
    let rep = h.service.audit_construct(&q).expect("audit frag93");
    assert_ne!(
        rep.novelty_status,
        ConstructNoveltyStatus::NovelMonomer,
        "Severed fragment matching full-length 1XPB_A must never emit novel_monomer"
    );
    assert!(
        rep.shared_pdb_assemblies.iter().any(|a| a.pdb_id == "1XPB"),
        "Subsequence .p3d.p1d fallback must recover 1XPB: {:?}",
        rep.shared_pdb_assemblies
    );
}

#[test]
fn wave6_p0_2_reverse_strand_orf_observation_vs_no_forward_start_codon_conflict() {
    let h = open_sto_vault(
        "# STOCKHOLM 1.0\n#=GF ID DUMMY\nD1 MSHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILN\n//\n",
    );
    // 1. Clean reverse-complement plasmid insert -> REVERSE_STRAND_ORF_SELECTED only, ZERO conflicts.
    let fwd_cds = format!("ATG{}TAA", "GCTCTGATCCGTAAC".repeat(12));
    let rc_bytes = reverse_complement_bytes(fwd_cds.as_bytes());
    let rc_str = String::from_utf8(rc_bytes).expect("utf8");
    let rc_fasta = format!(">RC_INSERT\n{rc_str}\n");
    let mut q_rc = ConstructAuditQuery::new(&rc_fasta);
    q_rc.dna_input_mode = DnaInputMode::LongestOrf;
    q_rc.host = Some(ExpressionHost::Mammalian);
    let rep_rc = h.service.audit_construct(&q_rc).expect("audit rc");
    assert!(rep_rc.has_observation_code(AuditObservationCode::ReverseStrandOrfSelected));
    assert!(
        !rep_rc.has_conflict_code(AuditConflictCode::NoForwardStartCodon),
        "Clean revcomp insert must NOT emit NO_FORWARD_START_CODON: {:?}",
        rep_rc.conflicts
    );

    // 2. Mammalian GTG-start CDS lacking forward ATG -> BOTH ReverseStrandOrfSelected AND NoForwardStartCodon.
    let gtg_body = format!("{}GCTCTGATCCGTCAT", "GCTCTGATCCGTAACTCA".repeat(10));
    let gtg_cds = format!(">GTG_START\nGTG{gtg_body}TAA\n");
    let mut q_gtg = ConstructAuditQuery::new(&gtg_cds);
    q_gtg.dna_input_mode = DnaInputMode::LongestOrf;
    q_gtg.host = Some(ExpressionHost::Mammalian);
    let rep_gtg = h.service.audit_construct(&q_gtg).expect("audit gtg");
    assert!(rep_gtg.has_observation_code(AuditObservationCode::ReverseStrandOrfSelected));
    let no_fwd = rep_gtg
        .conflicts
        .iter()
        .find(|c| c.code == AuditConflictCode::NoForwardStartCodon)
        .expect(
            "Mammalian GTG-start CDS jumping to antisense ORF must emit NO_FORWARD_START_CODON",
        );
    assert!(
        no_fwd.message.contains("host=\"e_coli\""),
        "NO_FORWARD_START_CODON hint must suggest real parameter host=\"e_coli\": {}",
        no_fwd.message
    );
    assert!(
        !no_fwd.message.contains("transl_table="),
        "NO_FORWARD_START_CODON hint must never suggest nonexistent parameter transl_table=: {}",
        no_fwd.message
    );
}

#[test]
fn wave6_p0_3_cloning_scar_probes_and_explicit_parent_anchor() {
    type Svc<'a> = AuditSvc<'a, LocalMmapStorage>;
    let wt = parse_res(TEM1_FULL_286);
    let wt_no_m1 = &wt[1..];
    let hints = ExactProbeScarHints {
        n_p1_prime_scar: pvault_core::biophysics::NProteaseP1PrimeScar::None,
        n_term_cassette_stripped: true,
    };

    let s_scar = parse_res(&format!("S{TEM1_FULL_286}"));
    let hm_scar = parse_res(&format!("HM{TEM1_FULL_286}"));
    for cand in [&s_scar, &hm_scar, &wt_no_m1.to_vec()] {
        let variants = Svc::build_exact_probe_variants(cand, hints);
        assert_eq!(variants[0].0, ExactMemberMatchFrame::FullLengthVerbatim);
        assert!(
            variants
                .iter()
                .any(|(f, seq)| *f == ExactMemberMatchFrame::NTermCassetteShifted && *seq == wt),
            "Cloning-scar stripped cargo must emit exact WT TEM-1 probe"
        );
    }

    let c1 = ClusterId::new(1).expect("c1");
    assert_eq!(
        ClusterResolutionAnchor::UserExplicitPin(c1).search_forced_cid(),
        Some(c1)
    );
    assert_eq!(
        ClusterResolutionAnchor::SuiteAutoSeed(c1).search_forced_cid(),
        Some(c1)
    );
    assert_eq!(
        ClusterResolutionAnchor::ExplicitParentMember {
            cluster_id: c1,
            seq_id: None
        }
        .search_forced_cid(),
        None
    );
    assert_eq!(
        ClusterResolutionAnchor::ExplicitParentMember {
            cluster_id: c1,
            seq_id: None
        }
        .promote_primary_cid(),
        Some(c1)
    );

    let mut s68a_bytes = TEM1_FULL_286.as_bytes().to_vec();
    s68a_bytes[67] = b'A';
    let s68a = String::from_utf8(s68a_bytes).expect("utf8");
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID ALT_TEM1\nALT_S68A {s68a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID CANON_TEM1\nP62593 {TEM1_FULL_286}\n//\n"
    );
    let h = open_sto_vault(&sto);
    let canon_sid = h
        .service
        .reader()
        .metadata()
        .lookup_accession("P62593")
        .expect("P62593");
    let canon_cid = h
        .service
        .reader()
        .index_view()
        .cluster_id_for_seq(canon_sid)
        .expect("canon cid");

    let s68a_fasta = format!(">S68A\n{s68a}\n");
    let mut q_anchored = ConstructAuditQuery::new(&s68a_fasta);
    q_anchored.parent = Some("P62593");
    let rep = h.service.audit_construct(&q_anchored).expect("parent+seq");
    assert_eq!(
        rep.chains[0].cluster_id,
        Some(canon_cid.get()),
        "Homologous parent + mutant sequence must anchor to parent's canonical cluster"
    );
}

#[test]
fn wave6_p1_4_hydrophobic_patch_6_name_and_membrane_tm_suppression() {
    let seq = parse_res(&format!("{}LLLLLL{}", "AKDEQ".repeat(6), "AKDEQ".repeat(6)));
    let matched = pvault_query::prosite::scan_sequence_motifs(
        PolypeptideSlice::full_length(&seq),
        None,
        false,
    );
    assert!(
        matched.iter().any(|m| m.id == "hydrophobic_patch_6"),
        "Catalog scan must detect @hydrophobic_patch_6"
    );

    // 1. Globular unmodeled: retained with accurate display name "6-Residue Hydrophobic Tract".
    let ctx_glob = ContextualMotifContext {
        construct_slice: PolypeptideSlice::full_length(&seq),
        intent: ConstructCompartmentIntent::Cytosolic,
        ..ContextualMotifContext::default()
    };
    let part_glob = partition_chain_motifs(&matched, &ctx_glob);
    assert!(
        part_glob
            .liability_motifs
            .iter()
            .any(|m| m.display.contains("6-Residue Hydrophobic Tract")),
        "Expected updated display name '6-Residue Hydrophobic Tract': {:?}",
        part_glob.liability_motifs
    );

    // 2. Membrane intent overlapping TM helix: suppressed cleanly.
    let tm_spans = [TopologySpanDto {
        kind: TopologySpanKind::TransmembraneHelix,
        span: ConstructSpan1::from_raw_1based(26, 46).expect("tm span"),
        peak_score: 0.9,
        oligomer_state: None,
        heptad_stutters: None,
        provenance: None,
    }];
    let ctx_mem = ContextualMotifContext {
        construct_slice: PolypeptideSlice::full_length(&seq),
        intent: ConstructCompartmentIntent::Membrane,
        tm_helices: 1,
        topology_spans: &tm_spans,
        ..ContextualMotifContext::default()
    };
    let part_mem = partition_chain_motifs(&matched, &ctx_mem);
    assert!(
        !part_mem
            .liability_motifs
            .iter()
            .any(|m| m.display.contains("hydrophobic_patch_6")),
        "Membrane-intent TM helix must suppress @hydrophobic_patch_6: {:?}",
        part_mem.liability_motifs
    );
}

#[test]
fn wave6_p1_5_and_p1_6_novelty_ssot_composite_note_and_homology_tier() {
    assert_eq!(
        HomologyCoverageTier::from_stats(4, Some(1.0)),
        HomologyCoverageTier::None
    );
    assert_eq!(
        HomologyCoverageTier::from_stats(15, Some(1.05)),
        HomologyCoverageTier::None
    );
    assert_eq!(
        HomologyCoverageTier::from_stats(16, Some(1.0)),
        HomologyCoverageTier::Shallow
    );
    assert_eq!(
        HomologyCoverageTier::from_stats(4, Some(1.06)),
        HomologyCoverageTier::Shallow
    );
    assert_eq!(
        HomologyCoverageTier::from_stats(4, Some(30.0)),
        HomologyCoverageTier::Deep
    );

    let mut sum = summary_from_test_chain(&make_minimal_chain_dto(&parse_res(TEM1_MATURE_263)));
    sum.composite_pdb_domain_count = 2;
    sum.composite_pdb_coverage_pct = 93;
    let mut nov = PdbNoveltyEvaluation {
        novelty_status: ConstructNoveltyStatus::HomologTemplateKnown,
        novelty_note: "Experimental PDB template 1GFL covers partial domain (70% query coverage at 99% sequence identity; unmodeled domains/regions remain novel).".to_owned(),
        homolog_denom_clause: None,
        shared_pdb_assemblies: vec![SharedPdbAssemblyDto {
            pdb_id: "1GFL".to_owned(),
            subunit_mappings: vec![PdbSubunitMappingDto {
                query_chain_id: 1,
                pdb_chain: "A".to_owned(),
                template_accession: "1GFL_A".to_owned(),
                pct_id_1d: 99,
                cov_query: 70,
                cov_target: 70,
                tm_score: 0.98,
            }],
            max_pct_id_1d: 99,
            max_cov_query: 70,
            max_tm_score: 0.98,
            resolution_angstroms: Some(1.9),
        }],
        resolved_assembly_chains: BTreeMap::new(),
        paralog_competitions: Vec::new(),
        monomer_assembly_outcome: MonomerAssemblyOutcome::None,
    };
    reconcile_post_stage2_novelty(ComplexStoichiometryKind::Monomer, &[sum.clone()], &mut nov);
    assert_eq!(
        nov.novelty_status,
        ConstructNoveltyStatus::HomologTemplateKnown
    );
    assert!(nov.novelty_note.contains("93%"));
    assert!(
        !nov.novelty_note
            .contains("unmodeled domains/regions remain novel")
    );

    let mut sum_sev = sum;
    sum_sev.composite_pdb_domain_count = 0;
    sum_sev.composite_pdb_coverage_pct = 0;
    sum_sev.severed_pfam_domain_label = Some("PF13354".to_owned());
    let mut nov_sev = PdbNoveltyEvaluation {
        novelty_status: ConstructNoveltyStatus::NovelMonomer,
        novelty_note: "No close experimental PDB template found.".to_owned(),
        homolog_denom_clause: None,
        shared_pdb_assemblies: Vec::new(),
        resolved_assembly_chains: BTreeMap::new(),
        paralog_competitions: Vec::new(),
        monomer_assembly_outcome: MonomerAssemblyOutcome::None,
    };
    reconcile_post_stage2_novelty(ComplexStoichiometryKind::Monomer, &[sum_sev], &mut nov_sev);
    assert_eq!(nov_sev.novelty_status, ConstructNoveltyStatus::None);
    assert!(nov_sev.novelty_note.contains("PF13354"));
}

#[test]
fn wave6_p1_6_secreted_sp_deleted_single_and_batch_and_heterologous_swap_negative() {
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID TEM1\nP62593 {TEM1_FULL_286}\n//\n");
    let h = open_sto_vault(&sto);

    let mature_fasta = format!(">MATURE\n{TEM1_MATURE_263}\n");
    let mut q_del = ConstructAuditQuery::new(&mature_fasta);
    q_del.parent = Some("P62593");
    q_del.intent = ConstructCompartmentIntent::Secreted;
    let rep_del = h.service.audit_construct(&q_del).expect("single del");
    assert!(rep_del.has_conflict_code(AuditConflictCode::SecretedSignalPeptideDeleted));

    q_del.intent = ConstructCompartmentIntent::Cytosolic;
    let rep_cyto = h.service.audit_construct(&q_del).expect("cyto del");
    assert!(!rep_cyto.has_conflict_code(AuditConflictCode::SecretedSignalPeptideDeleted));

    let pelb_tem1 = format!("{PELB_LEADER_22}{TEM1_MATURE_263}");
    let swap_fasta = format!(">PELB_SWAP\n{pelb_tem1}\n");
    let mut q_swap = ConstructAuditQuery::new(&swap_fasta);
    q_swap.parent = Some("P62593");
    q_swap.intent = ConstructCompartmentIntent::Secreted;
    let rep_swap = h.service.audit_construct(&q_swap).expect("single swap");
    assert!(
        !rep_swap.has_conflict_code(AuditConflictCode::SecretedSignalPeptideDeleted),
        "Heterologous pelB SP swap must NOT fire SECRETED_SIGNAL_PEPTIDE_DELETED: {:?}",
        rep_swap.conflicts
    );

    let del_slice = [format!("V01_del1_23:{TEM1_MATURE_263}")];
    let swap_slice = [format!("V02_pelB:{pelb_tem1}")];
    let mut q_batch = ConstructAuditQuery::new("");
    q_batch.parent = Some("P62593");
    q_batch.intent = ConstructCompartmentIntent::Secreted;
    q_batch.batch_construct_seqs = Some(&del_slice);
    let rep_batch_del = h.service.audit_construct(&q_batch).expect("batch del");
    assert!(rep_batch_del.has_conflict_code(AuditConflictCode::SecretedSignalPeptideDeleted));

    q_batch.batch_construct_seqs = Some(&swap_slice);
    let rep_batch_swap = h.service.audit_construct(&q_batch).expect("batch swap");
    assert!(
        !rep_batch_swap.has_conflict_code(AuditConflictCode::SecretedSignalPeptideDeleted),
        "Batch heterologous pelB swap must NOT fire SECRETED_SIGNAL_PEPTIDE_DELETED"
    );
}

#[test]
fn wave6_b2_b3_b4_and_p2_9_host_skip_organelle_leader_wording_and_post_cleavage_gravy() {
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID TEM1\nP62593 {TEM1_FULL_286}\n//\n");
    let h = open_sto_vault(&sto);

    let tem_fasta = format!(">T\n{TEM1_FULL_286}\n");
    let q_auto = ConstructAuditQuery::new(&tem_fasta);
    let rep_auto = h.service.audit_construct(&q_auto).expect("omitted host");
    assert!(rep_auto.has_skipped_code(AuditSkippedCode::HostCompatibilitySkipped));
    if let Some(mp) = rep_auto
        .skipped
        .iter()
        .find(|s| s.code == AuditSkippedCode::MultimerPairingSkipped)
    {
        assert!(
            !mp.reason.contains("and compartment co-localization checks"),
            "MULTIMER_PAIRING_SKIPPED still mentions compartment co-localization: {}",
            mp.reason
        );
    }

    let mut q_yeast = ConstructAuditQuery::new(&tem_fasta);
    q_yeast.host = Some(ExpressionHost::Yeast);
    let rep_yeast = h.service.audit_construct(&q_yeast).expect("yeast");
    assert!(!rep_yeast.has_skipped_code(AuditSkippedCode::HostCompatibilitySkipped));

    let mut q_sec = ConstructAuditQuery::new(&tem_fasta);
    q_sec.intent = ConstructCompartmentIntent::Secreted;
    let rep_sec = h.service.audit_construct(&q_sec).expect("sec");
    let mut q_cyto = ConstructAuditQuery::new(&tem_fasta);
    q_cyto.intent = ConstructCompartmentIntent::Cytosolic;
    let rep_cyto = h.service.audit_construct(&q_cyto).expect("cyto");
    let sec_gravy = rep_sec.chains[0].gravy.expect("sec gravy");
    let cyto_gravy = rep_cyto.chains[0].gravy.expect("cyto gravy");
    assert!(
        sec_gravy < cyto_gravy - 0.1,
        "Secreted cleaved mature GRAVY ({sec_gravy}) must be lower than precursor GRAVY ({cyto_gravy})"
    );

    let mut ch_sod2 = make_minimal_chain_dto(&parse_res(TEM1_MATURE_263));
    ch_sod2.unmodeled_3d_spans = vec![ConstructSpan1::from_raw_1based(1, 24).expect("sp")];
    let arch = TerminalArchitecture {
        policy: AuditPolicyContext::for_intent(ConstructCompartmentIntent::Cytosolic),
        blocked_protease_sites: &[],
        signal_peptide: SignalPeptideOrderStatus::Absent,
    };

    let mut sink_sod2 = crate::diagnostics::DiagnosticSink::default();
    let mito_flags = CompartmentHintFlags::from_hint_strings(&["mitochondrion".to_owned()]);
    crate::diagnostics::append_signal_peptide_diagnostics(
        &ch_sod2,
        &arch,
        mito_flags,
        None,
        crate::diagnostics::PvTopoLeaderEvidence::Unavailable,
        &mut sink_sod2,
    );
    let (_, _, sod2_skipped) =
        crate::diagnostics::partition_check_emissions(sink_sod2.into_emissions());
    assert!(
        sod2_skipped
            .iter()
            .any(|s| s.code == AuditSkippedCode::NonSecSpiLeaderSkipped),
        "Mitochondrial unmodeled N-term must emit NON_SEC_SPI_LEADER_SKIPPED"
    );

    let mut sink_p53 = crate::diagnostics::DiagnosticSink::default();
    let p53_flags = CompartmentHintFlags::from_hint_strings(&[
        "cytoplasm".to_owned(),
        "nucleus".to_owned(),
        "mitochondrion".to_owned(),
        "endoplasmic_reticulum".to_owned(),
    ]);
    crate::diagnostics::append_signal_peptide_diagnostics(
        &ch_sod2,
        &arch,
        p53_flags,
        None,
        crate::diagnostics::PvTopoLeaderEvidence::Unavailable,
        &mut sink_p53,
    );
    let (_, _, p53_skipped) =
        crate::diagnostics::partition_check_emissions(sink_p53.into_emissions());
    assert!(
        !p53_skipped
            .iter()
            .any(|s| s.code == AuditSkippedCode::NonSecSpiLeaderSkipped),
        "Multi-compartment nuclear/ER IDR protein (P53) must NOT emit NON_SEC_SPI_LEADER_SKIPPED"
    );
}
