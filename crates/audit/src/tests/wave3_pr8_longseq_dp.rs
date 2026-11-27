//! Regression and invariant tests for Wave 3 PR 8:
//! - `INV-SIMD-DP-I32-LONG-1`: Cross-ISA SIMD `i32` score-only Gotoh DP for `> 1,024 aa`
//! - `INV-GIANT-QUERY-CAP-4`: Giant-query (`> 2,048 aa`) Pass-1 / Pass-2 DP shortlist caps
//! - `INV-GIANT-PASS2-ZERO-HIT-GUARD-5`: Giant-query Pass-2 uncovered-segment zero-hit guard

use super::super::*;
use pvault_core::search::HomologSearchPassMode;
use pvault_core::types::{
    CentroidColSpan1, ClusterId, ConstructSpan1, Residue, SeqId, SequenceDelta, TopologyMode,
};
use pvault_query::reader::VaultReader;
use pvault_query::reader::search::{GiantQueryBudgetTier, TransitiveClusterHit};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::fmt::Write as _;
use std::io::Cursor;
use std::sync::Arc;

fn deterministic_protein_seq(len: usize, mut rng: u64) -> String {
    const AA: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";
    let mut out = String::with_capacity(len);
    for _ in 0..len {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let idx = usize::try_from(rng % 20).expect("mod 20 fits usize");
        out.push(char::from(AA[idx]));
    }
    out
}

fn synthetic_hit(
    cid: u32,
    start_1b: u16,
    end_1b: u16,
    bit_score: f32,
    e_value: f64,
) -> TransitiveClusterHit {
    let aln_len = u32::from(end_1b.saturating_sub(start_1b).saturating_add(1));
    TransitiveClusterHit {
        cluster_id: ClusterId::new(cid).expect("cid"),
        centroid_seq_id: SeqId::new(cid).expect("sid"),
        alignment_score: 100,
        bit_score,
        e_value,
        pct_id_to_query: 50,
        pct_id_aligned: 80,
        core_pct_id: 80,
        cov_query: 20,
        cov_target: 80,
        query_span: ConstructSpan1::from_raw_1based(start_1b, end_1b).expect("qspan"),
        centroid_span: CentroidColSpan1::from_raw_1based(1, end_1b - start_1b + 1).expect("cspan"),
        centroid_len: end_1b - start_1b + 1,
        member_count: 10,
        aln_len,
        matches_1d: u16::try_from(aln_len).unwrap_or(u16::MAX),
        mismatches_1d: 0,
        gap_opens: 0,
        cigar: format!("{aln_len}M"),
        query_to_centroid: SequenceDelta {
            start_pos: 0,
            ops: Vec::new(),
        },
    }
}

fn build_synthetic_vault(
    families: &[(&str, &str)],
) -> (tempfile::TempDir, VaultService<LocalMmapStorage>) {
    let dir = tempfile::tempdir().expect("tempdir");
    let vpath = dir.path().join("wave3_pr8_test.pvault");
    let mut sto = String::new();
    for (idx, &(acc, seq)) in families.iter().enumerate() {
        let _ = writeln!(sto, "# STOCKHOLM 1.0");
        let _ = writeln!(sto, "#=GF ID FAM_{idx}");
        let _ = writeln!(sto, "#=GF AC PF99{idx:03}.1");
        let _ = writeln!(sto, "{acc} {seq}");
        let _ = writeln!(sto, "//");
    }
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse stockholm");
    writer.finish(&vpath).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vpath).expect("open storage"))
            .expect("open reader"),
    );
    (dir, VaultService::new(reader))
}

#[test]
fn giant_query_budget_tier_preserves_standard_and_caps_giant_shortlists() {
    // <= 2,048 aa unchanged (Cas9-GFP ~1,610 aa, EGFR 1,210 aa, 2RH1 ~470 aa)
    for len in [1usize, 384, 1_024, 1_610, 2_048] {
        let tier = GiantQueryBudgetTier::from_query_len(len);
        assert_eq!(tier, GiantQueryBudgetTier::StandardLe2048);
        assert_eq!(tier.pass1_cap(HomologSearchPassMode::SinglePassFast), 256);
        assert_eq!(
            tier.pass1_cap(HomologSearchPassMode::TwoPassAdaptive),
            4_096
        );
        assert_eq!(
            tier.pass2_sparse_cap(HomologSearchPassMode::TwoPassAdaptive),
            8_192
        );
    }

    // 2,049..=4,096 aa (Huntingtin 3,142 aa, rnd_2081)
    for len in [2_049usize, 2_081, 3_142, 4_096] {
        let tier = GiantQueryBudgetTier::from_query_len(len);
        assert_eq!(tier, GiantQueryBudgetTier::Long2049To4096);
        assert_eq!(tier.pass1_cap(HomologSearchPassMode::SinglePassFast), 256);
        assert_eq!(tier.pass1_cap(HomologSearchPassMode::TwoPassAdaptive), 512);
        assert_eq!(
            tier.pass2_sparse_cap(HomologSearchPassMode::TwoPassAdaptive),
            1_024
        );
    }

    // > 4,096 aa (syn11 16,384 aa)
    for len in [4_097usize, 8_192, 16_384] {
        let tier = GiantQueryBudgetTier::from_query_len(len);
        assert_eq!(tier, GiantQueryBudgetTier::UltraLongGt4096);
        assert_eq!(tier.pass1_cap(HomologSearchPassMode::SinglePassFast), 256);
        assert_eq!(tier.pass1_cap(HomologSearchPassMode::TwoPassAdaptive), 256);
        assert_eq!(
            tier.pass2_sparse_cap(HomologSearchPassMode::TwoPassAdaptive),
            512
        );
    }
}

#[test]
fn audit_pass2_flank_policy_and_zero_significant_hit_guard_invariants() {
    let std_pol = AuditPass2FlankPolicy::from_query_len(2_048);
    assert!(!std_pol.requires_significant_pass1_hit());
    assert_eq!(std_pol.max_secondary_flanks(), 3);
    assert_eq!(
        std_pol.effective_segment_pass_mode(2_500, HomologSearchPassMode::TwoPassAdaptive),
        HomologSearchPassMode::TwoPassAdaptive
    );

    let giant_pol = AuditPass2FlankPolicy::from_query_len(3_142);
    assert!(giant_pol.requires_significant_pass1_hit());
    assert_eq!(giant_pol.max_secondary_flanks(), 2);
    assert_eq!(
        giant_pol.effective_segment_pass_mode(300, HomologSearchPassMode::TwoPassAdaptive),
        HomologSearchPassMode::TwoPassAdaptive,
        "Normal uncovered <= 2,048 aa domain flank on a giant construct must retain TwoPassAdaptive"
    );
    assert_eq!(
        giant_pol.effective_segment_pass_mode(2_500, HomologSearchPassMode::TwoPassAdaptive),
        HomologSearchPassMode::SinglePassFast,
        "Giant uncovered > 2,048 aa flank must downgrade TwoPassAdaptive to SinglePassFast"
    );

    let ultra_pol = AuditPass2FlankPolicy::from_query_len(16_384);
    assert!(ultra_pol.requires_significant_pass1_hit());
    assert_eq!(ultra_pol.max_secondary_flanks(), 1);

    // Zero-significant-hit guard rejects empty, weak, and non-finite (NaN/Inf) Pass-1 hits
    assert!(!has_significant_pass1_hit(&[]));
    assert!(!has_significant_pass1_hit(&[synthetic_hit(
        0, 1, 100, 29.9, 1e-6
    )]));
    assert!(!has_significant_pass1_hit(&[synthetic_hit(
        0, 1, 100, 45.0, 2e-3
    )]));
    assert!(!has_significant_pass1_hit(&[synthetic_hit(
        0,
        1,
        100,
        f32::NAN,
        1e-9
    )]));
    assert!(!has_significant_pass1_hit(&[synthetic_hit(
        0,
        1,
        100,
        80.0,
        f64::INFINITY
    )]));
    assert!(has_significant_pass1_hit(&[synthetic_hit(
        0, 1, 100, 30.0, 1e-3
    )]));
}

#[test]
fn giant_3144aa_homolog_and_uncovered_16384aa_and_chimera_recall_end_to_end() {
    let htt_like_3144 = deterministic_protein_seq(3_144, 0x1122_3344_5566_7788);
    let dom_a_2100 = deterministic_protein_seq(2_100, 0xCAFE_BABE_1234_5678);
    let dom_b_240 = deterministic_protein_seq(240, 0xDEAD_BEEF_9988_7766);

    let (_dir, svc) = build_synthetic_vault(&[
        ("P42858_SYNTH", &htt_like_3144),
        ("GIANT_DOM_A", &dom_a_2100),
        ("CARGO_DOM_B", &dom_b_240),
    ]);

    // 1. Giant 3,144 aa homolog with a point mutation retains 100% recall through SIMD i32 DP
    let mut htt_mut = htt_like_3144.clone().into_bytes();
    htt_mut[500] = if htt_mut[500] == b'A' { b'G' } else { b'A' };
    let htt_mut_fasta = format!(">HTT_MUT\n{}\n", String::from_utf8(htt_mut).expect("utf8"));
    let htt_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&htt_mut_fasta).with_vault_name("test"))
        .expect("3144aa homolog audit");
    assert_eq!(htt_rep.chains.len(), 1);
    assert_eq!(
        htt_rep.chains[0].matched_accession.as_deref(),
        Some("P42858_SYNTH"),
        "3,144 aa giant homolog must be discovered via SIMD i32 DP"
    );

    // 2. Giant uncovered 2,081 aa and 16,384 aa de-novo sequences complete cleanly with zero hits
    let rnd_2081 = deterministic_protein_seq(2_081, 0x9E37_79B9_7F4A_7C15);
    let rnd_fasta = format!(">RND_2081\n{rnd_2081}\n");
    let rnd_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&rnd_fasta).with_vault_name("test"))
        .expect("rnd_2081 audit");
    assert!(rnd_rep.chains[0].matched_accession.is_none());

    let syn_16384 = deterministic_protein_seq(16_384, 0x517C_C1B7_2722_0A95);
    let syn_fasta = format!(">SYN_16384\n{syn_16384}\n");
    let syn_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&syn_fasta).with_vault_name("test"))
        .expect("16,384 aa uncovered audit");
    assert_eq!(syn_rep.chains[0].seq_len, 16_384);
    assert!(syn_rep.chains[0].matched_accession.is_none());

    // 3. Giant 2,360 aa multi-domain chimera (2,100 aa + linker + 240 aa) discovers BOTH domains
    let chimera_seq = format!("{dom_a_2100}GGGGSGGGGSGGGGSGGGGS{dom_b_240}");
    let chimera_res: Vec<Residue> = chimera_seq
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let (hits, _) = AuditSvc(&svc).search_single_audit_chain_clusters(
        &chimera_res,
        false,
        None,
        None,
        HomologSearchPassMode::TwoPassAdaptive,
        None,
    );
    assert!(
        hits.iter()
            .any(|h| h.cluster_id == ClusterId::new(1).expect("c1")),
        "Giant chimera must recover primary 2,100 aa domain"
    );
    assert!(
        hits.iter()
            .any(|h| h.cluster_id == ClusterId::new(2).expect("c2")),
        "Giant chimera must recover secondary 240 aa uncovered domain via Pass 2"
    );
}
