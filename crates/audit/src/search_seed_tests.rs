use super::*;
use crate::tests::fixtures::parse_res as parse_res_test;
use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::types::{
    CanonicalSpan0, ExperimentalResolution, StructureSource, TaxId, TopologyMode,
};
use pvault_query::reader::VaultReader;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;
use std::sync::Arc;

#[test]
fn stage1c_seqhash_p3djoin_bridge_verifies_bytes_and_enforces_tenant_mask() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let target_seq = concat!(
        "SHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDDSQDKAVLK",
        "GGPLDGTYRLIQFHFHWGSLDGQGSEHTVDKKKYAAELHLVHWNTKYGDFGKAVQQPDGLAVLGIFLKVGSAKPGLQKV"
    );
    let centroid_seq = concat!(
        "AHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDDSQDKAVLK",
        "GGPLDGTYRLIQFHFHWGSLDGQGSEHTVDKKKYAAELHLVHWNTKYGDFGKAVQQPDGLAVLGIFLKVGSAKPGLQKA"
    );
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID STAGE1C_FAM\nCENT_01 {centroid_seq}\nEXACT_M {target_seq}\n//\n"
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse sto");
    let vault_path = tmp.path().join("s1c.pvault");
    writer.finish(&vault_path).expect("finish pv");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("open reader"),
    );
    let residues: Vec<Residue> = target_seq.bytes().filter_map(Residue::from_ascii).collect();
    let pi = std::f32::consts::PI;
    let angles = vec![(-58.0_f32.to_radians(), -47.0_f32.to_radians(), pi); residues.len()];
    let atoms = synthesize_ideal_backbone(&residues, &angles);
    let frame = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("frame");
    let len_u16 = u16::try_from(residues.len()).expect("len u16");
    let p3d_path = tmp.path().join("s1c.p3d");
    let mut p3d_w = StructureVaultWriter::new();
    p3d_w
        .add_chain(P3dChainInput {
            accession: "2FOU_A".to_owned(),
            secondary_accession: Some("EXACT_M".to_owned()),
            description: "Stage 1c test".to_owned(),
            tax_id: TaxId::new(9606),
            residues: residues.clone(),
            span: CanonicalSpan0::from_raw(0, len_u16).expect("span"),
            resolution: ExperimentalResolution::from_angstroms(1.8),
            source: StructureSource::WwPdb,
            col0_quality_q: 20,
            col1_worst_quality_q: 20,
            states_3di: extract_3di_sequence(&atoms),
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })
        .expect("add p3d");
    p3d_w.finish(&p3d_path).expect("finish p3d");
    let p3d = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("open p3d"),
    );
    let svc = VaultService::new(reader).with_structure_vault(p3d);
    svc.prewarm_p3d_join_index();

    let expected_sid = svc
        .reader()
        .metadata()
        .lookup_accession("EXACT_M")
        .expect("exact sid");
    let expected_cid = svc
        .reader()
        .index_view()
        .cluster_id_for_seq(expected_sid)
        .expect("exact cid");
    let variants = vec![(ExactMemberMatchFrame::FullLengthVerbatim, residues.clone())];

    // 1. Unfiltered Stage 1c resolves `EXACT_M` directly via SeqHash64 + .p3djoin + byte verify.
    let found = AuditSvc(&svc).probe_exact_member_stage1c_p3d_bridge(&variants, None);
    assert_eq!(
        found,
        Some((
            expected_cid,
            ExactMemberAnchor {
                seq_id: expected_sid,
                match_frame: ExactMemberMatchFrame::FullLengthVerbatim,
                scope: ExactAnchorClusterScope::InPrimaryCluster,
            },
        ))
    );

    // 2. Tenant mask excluding `expected_sid` MUST reject the Stage 1c match.
    let mut excl_bm = RoaringBitmap::new();
    let cent_sid = svc
        .reader()
        .metadata()
        .lookup_accession("CENT_01")
        .expect("cent sid");
    excl_bm.insert(cent_sid.get());
    assert!(
        AuditSvc(&svc)
            .probe_exact_member_stage1c_p3d_bridge(&variants, Some(&excl_bm))
            .is_none(),
        "Stage 1c must strictly honor candidate_seqs tenant isolation"
    );

    // 3. Single-residue mismatch fails byte-exact verification.
    let mut mutated = residues;
    mutated[10] = Residue::W;
    let mut_variants = vec![(ExactMemberMatchFrame::FullLengthVerbatim, mutated)];
    assert!(
        AuditSvc(&svc)
            .probe_exact_member_stage1c_p3d_bridge(&mut_variants, None)
            .is_none()
    );
}

fn make_synthetic_hit(
    cluster_id: u32,
    ops: Vec<DeltaOp>,
    bit_score: f32,
    e_value: f64,
    pct_id_aligned: u8,
    centroid_len: u16,
) -> pvault_query::reader::TransitiveClusterHit {
    pvault_query::reader::TransitiveClusterHit {
        cluster_id: ClusterId::new(cluster_id).expect("cid"),
        centroid_seq_id: SeqId::new(1).expect("sid"),
        centroid_len,
        member_count: 10,
        alignment_score: 100,
        bit_score,
        e_value,
        aln_len: u32::from(centroid_len),
        matches_1d: centroid_len / 3,
        mismatches_1d: centroid_len / 2,
        gap_opens: 0,
        cigar: String::new(),
        cov_query: 80,
        cov_target: 80,
        pct_id_aligned,
        pct_id_to_query: pct_id_aligned,
        core_pct_id: pct_id_aligned,
        query_span: ConstructSpan1::from_raw_1based(1, centroid_len.max(1)).expect("span"),
        centroid_span: pvault_core::types::CentroidColSpan1::from_raw_1based(
            1,
            centroid_len.max(1),
        )
        .expect("cspan"),
        query_to_centroid: pvault_core::types::SequenceDelta { start_pos: 0, ops },
    }
}

#[test]
fn cbs_half_bit_mu_bg_exact_and_db_evalue_target_length_invariant() {
    assert!(
        (BLOSUM62_BG_PAIR_MU - (-0.9521)).abs() < 0.01,
        "BLOSUM62 half-bit Robinson & Robinson (1991) background expectation must be ~ -0.9521, got {BLOSUM62_BG_PAIR_MU}"
    );
    let e_short = compute_cbs_database_e_value(32.0, 120, 60, 50_000_000, 150_000);
    let e_long = compute_cbs_database_e_value(32.0, 120, 1_500, 50_000_000, 150_000);
    assert!(
        (e_short - e_long).abs() <= 1.0e-12 * e_short.max(1.0),
        "Database-wide CBS E-value must be invariant to target_len: short={e_short} long={e_long}"
    );
}

#[test]
fn cbs_indel_invariance_and_score_monotonicity() {
    use core::num::NonZeroU16;
    use pvault_core::types::SubRank;

    let de_novo_helix = parse_res_test(&"ELEAKLAEKEAKLAEKEAKL".repeat(4));
    let unrelated_cc = parse_res_test(&"EAELKAAKELEKAAKELEKA".repeat(4));
    let mut comp_bias = Vec::new();
    compute_local_composition_bias(&de_novo_helix, &mut comp_bias);

    let sub_ops = vec![DeltaOp::Substitute {
        ranks: vec![SubRank::from_u8(1).expect("rank"); 80],
    }];
    let hit_no_gap = make_synthetic_hit(1, sub_ops, 33.0, 1.0e-4, 25, 80);
    let eval_no_gap = evaluate_alignment_cbs(
        &de_novo_helix,
        &comp_bias,
        &unrelated_cc,
        &hit_no_gap,
        80,
        (50_000_000, 150_000),
    )
    .expect("cbs eval");
    assert_eq!(eval_no_gap.aligned_sub_cols, 80);
    assert!(eval_no_gap.query_entropy_bits < 2.2);
    assert!(eval_no_gap.query_top4_frac > 0.99);
    assert!(
        classify_cbs_rejection(&eval_no_gap).is_some(),
        "Composition-inflated de novo helical hit must be rejected: {eval_no_gap:?}"
    );

    let mut gapped_q = Vec::new();
    gapped_q.extend_from_slice(&de_novo_helix[..40]);
    gapped_q.extend_from_slice(&parse_res_test("WWWWWW"));
    gapped_q.extend_from_slice(&de_novo_helix[40..]);
    let mut gapped_t = Vec::new();
    gapped_t.extend_from_slice(&unrelated_cc[..40]);
    gapped_t.extend_from_slice(&parse_res_test("CCCCCC"));
    gapped_t.extend_from_slice(&unrelated_cc[40..]);
    let mut gapped_bias = Vec::new();
    gapped_bias.extend_from_slice(&comp_bias[..40]);
    gapped_bias.extend_from_slice(&[-6i8; 6]);
    gapped_bias.extend_from_slice(&comp_bias[40..]);
    let gapped_ops = vec![
        DeltaOp::Substitute {
            ranks: vec![SubRank::from_u8(1).expect("rank"); 40],
        },
        DeltaOp::Delete {
            len: NonZeroU16::new(6).expect("6"),
        },
        DeltaOp::Insert {
            residues: parse_res_test("CCCCCC"),
        },
        DeltaOp::Substitute {
            ranks: vec![SubRank::from_u8(1).expect("rank"); 40],
        },
    ];
    let hit_gapped = make_synthetic_hit(1, gapped_ops, 33.0, 1.0e-4, 25, 86);
    let eval_gapped = evaluate_alignment_cbs(
        &gapped_q,
        &gapped_bias,
        &gapped_t,
        &hit_gapped,
        80,
        (50_000_000, 150_000),
    )
    .expect("gapped cbs eval");
    assert_eq!(eval_gapped.aligned_sub_cols, eval_no_gap.aligned_sub_cols);
    assert!(
        (eval_gapped.mu_comp - eval_no_gap.mu_comp).abs() < 1e-12
            && (eval_gapped.local_bias_deducted_mean - eval_no_gap.local_bias_deducted_mean).abs()
                < 1e-12
            && (eval_gapped.cbs_bit_score - eval_no_gap.cbs_bit_score).abs() < 1e-12,
        "Indel insertion must leave CBS aligned-column quantities invariant"
    );

    let hit_higher = make_synthetic_hit(
        1,
        vec![DeltaOp::Substitute {
            ranks: vec![SubRank::from_u8(1).expect("rank"); 80],
        }],
        45.0,
        1.0e-8,
        25,
        80,
    );
    let eval_higher = evaluate_alignment_cbs(
        &de_novo_helix,
        &comp_bias,
        &unrelated_cc,
        &hit_higher,
        80,
        (50_000_000, 150_000),
    )
    .expect("higher eval");
    // Pure 4-AA `{E,L,A,K}` composition has positive random pair expectation (`mu_comp > 0`), so
    // exact Altschul (2001) MGF has no positive root (`lambda_u == 0.0`) and collapses both to 0 bits.
    assert_eq!(eval_no_gap.lambda_u, 0.0);
    assert_eq!(eval_no_gap.cbs_bit_score, 0.0);
    assert_eq!(eval_higher.cbs_bit_score, 0.0);
    assert_eq!(
        classify_cbs_rejection(&eval_higher),
        Some(CbsRejectionReason::CompositionInflatedScore)
    );
}

#[test]
fn cbs_exact_altschul_2001_lambda_u_rescaling_globular_parity() {
    use core::num::NonZeroU16;

    use pvault_core::blosum::BLOSUM62_BG_PROBS;

    // Canonical Robinson-Robinson (1991) BLOSUM62 background composition:
    // exact MGF root == BLOSUM62_UNGAPPED_LAMBDA, ratio == 1.0 (< 1e-12).
    let sum_bg: f64 = BLOSUM62_BG_PROBS[..20].iter().map(|&p| f64::from(p)).sum();
    let mut p_bg = [0.0_f64; 20];
    for a in 0..20 {
        p_bg[a] = f64::from(BLOSUM62_BG_PROBS[a]) / sum_bg;
    }
    let (lam_bg, mu_bg, _) = solve_blosum62_composition_lambda_u(&p_bg, &p_bg);
    assert!(
        (lam_bg - BLOSUM62_UNGAPPED_LAMBDA).abs() < 1.0e-12,
        "Exact background MGF root mismatch: {lam_bg} vs {BLOSUM62_UNGAPPED_LAMBDA}"
    );
    assert!((mu_bg - BLOSUM62_BG_PAIR_MU).abs() < 1.0e-12);
    let mut mgf_check = 0.0_f64;
    for a in 0..20 {
        for b in 0..20 {
            mgf_check += p_bg[a] * p_bg[b] * (lam_bg * f64::from(BLOSUM62_SCORES[a][b])).exp();
        }
    }
    assert!(
        (mgf_check - 1.0).abs() < 1.0e-12,
        "20x20 MGF residual must vanish: {mgf_check}"
    );

    // Construct a canonical Robinson-Robinson globular sequence matching BLOSUM62_BG_PROBS
    // (1000-aa discretization: |p_emp - p_bg| <= 0.0005), verifying ratio == 1.000 within 1%
    // AND exact bit-score conservation when lambda_u >= BLOSUM62_BG_EXACT_LAMBDA_U.
    let mut rr_seq = Vec::with_capacity(1000);
    for (idx, &p) in BLOSUM62_BG_PROBS[..20].iter().enumerate() {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "BLOSUM62_BG_PROBS entries are in (0, 0.12), so round(p * 1000) is in 1..=120"
        )]
        let count = (f64::from(p) * 1000.0).round() as usize;
        let res = Residue::from_u8(u8::try_from(idx).expect("idx < 20")).expect("canonical AA");
        for _ in 0..count {
            rr_seq.push(res);
        }
    }
    let rr_len = u16::try_from(rr_seq.len()).expect("len");
    let zero_bias = vec![0i8; rr_seq.len()];
    let glob_hit = make_synthetic_hit(
        10,
        vec![DeltaOp::Match {
            len: NonZeroU16::new(rr_len).expect("nz"),
        }],
        120.0,
        1.0e-25,
        55,
        rr_len,
    );
    let glob_eval = evaluate_alignment_cbs(
        &rr_seq,
        &zero_bias,
        &rr_seq,
        &glob_hit,
        rr_len,
        (50_000_000, 150_000),
    )
    .expect("glob eval");
    assert!(
        (glob_eval.lambda_scale_ratio - 1.0).abs() < 0.005
            && (glob_eval.cbs_bit_score - 120.0).abs() < 0.6,
        "Robinson-Robinson globular alignment must preserve bit score within 0.5%: {glob_eval:?}"
    );

    // Complementary query vs. target compositions (polar/acidic -> hydrophobic under R&R:
    // lambda_u > BLOSUM62_UNGAPPED_LAMBDA, zero score inflation) must clamp lambda_scale_ratio
    // to 1.0 and preserve bit score to 1e-10.
    let mut anti_target = rr_seq.clone();
    for r in &mut anti_target {
        *r = match *r {
            Residue::D => Residue::L,
            Residue::E => Residue::I,
            Residue::S => Residue::V,
            other => other,
        };
    }
    let ni_eval = evaluate_alignment_cbs(
        &rr_seq,
        &zero_bias,
        &anti_target,
        &glob_hit,
        rr_len,
        (50_000_000, 150_000),
    )
    .expect("no-inflation eval");
    assert!(
        ni_eval.lambda_u > BLOSUM62_UNGAPPED_LAMBDA
            && (ni_eval.lambda_scale_ratio - 1.0).abs() < 1.0e-12
            && (ni_eval.cbs_bit_score - 120.0).abs() < 1.0e-10,
        "Uninflated alignment (lambda_u >= lambda_bg) must clamp ratio=1.0 and preserve exact bit score: {ni_eval:?}"
    );
}

#[test]
fn cbs_exact_altschul_2001_lambda_u_rescaling_coiled_coil_parity() {
    use core::num::NonZeroU16;

    // Coiled-coil composition (`mu_comp < 0`, `0 < lambda_u < lambda_u_bg`):
    // verify exact Altschul (2001) Eq. 2 bit score AND strict monotonicity in hit.bit_score.
    let nat_cc = parse_res_test(concat!(
        "MDAIKKKMQMLKLDKENALDRAEQAEADKKAAEDRSKQLEDELVSLQKKLKGTEDELDKYSEALKDAQEKLELAEKKATD",
        "AEADVASLNRRIQLVEEELDRAQERLATALQKLEEAEKAADESERGMKVIESRAQKDEEKMEIQEIQLKEAKHIAEDADR"
    ));
    let zero_cc_bias = vec![0i8; nat_cc.len()];
    let len_u16 = u16::try_from(nat_cc.len()).expect("len");
    let cc_lo = make_synthetic_hit(
        11,
        vec![DeltaOp::Match {
            len: NonZeroU16::new(len_u16).expect("nz"),
        }],
        120.0,
        1.0e-25,
        45,
        len_u16,
    );
    let cc_hi = make_synthetic_hit(
        11,
        vec![DeltaOp::Match {
            len: NonZeroU16::new(len_u16).expect("nz"),
        }],
        180.0,
        1.0e-45,
        45,
        len_u16,
    );
    let eval_lo = evaluate_alignment_cbs(
        &nat_cc,
        &zero_cc_bias,
        &nat_cc,
        &cc_lo,
        len_u16,
        (50_000_000, 150_000),
    )
    .expect("cc_lo");
    let eval_hi = evaluate_alignment_cbs(
        &nat_cc,
        &zero_cc_bias,
        &nat_cc,
        &cc_hi,
        len_u16,
        (50_000_000, 150_000),
    )
    .expect("cc_hi");
    assert!(
        eval_lo.lambda_u > 0.05 && eval_lo.lambda_u < 0.12,
        "Coiled-coil lambda_u must be ~0.0758, got {}",
        eval_lo.lambda_u
    );
    let ka = KarlinAltschulParams::BLOSUM62_GAPPED;
    let s_180 = (180.0_f64 * core::f64::consts::LN_2 + ka.k.ln()) / ka.lambda;
    let expected_bits_180 = (ka.lambda * s_180 * (eval_hi.lambda_u / BLOSUM62_UNGAPPED_LAMBDA)
        - ka.k.ln())
        / core::f64::consts::LN_2;
    assert!(
        (eval_hi.cbs_bit_score - expected_bits_180).abs() < 1.0e-10,
        "Coiled-coil Altschul (2001) Eq. 2 bit score mismatch: got {}, expected {expected_bits_180}",
        eval_hi.cbs_bit_score
    );
    assert!(
        eval_hi.cbs_bit_score > eval_lo.cbs_bit_score && eval_hi.cbs_e_value < eval_lo.cbs_e_value,
        "CBS bit score and E-value must be strictly monotone for mu_comp < 0"
    );
}

#[test]
fn cbs_admits_natural_coiled_coil_without_double_penalization() {
    use core::num::NonZeroU16;

    let nat_cc = parse_res_test(concat!(
        "MDAIKKKMQMLKLDKENALDRAEQAEADKKAAEDRSKQLEDELVSLQKKLKGTEDELDKYSEALKDAQEKLELAEKKATD",
        "AEADVASLNRRIQLVEEELDRAQERLATALQKLEEAEKAADESERGMKVIESRAQKDEEKMEIQEIQLKEAKHIAEDADR"
    ));
    let mut nat_bias = Vec::new();
    compute_local_composition_bias(&nat_cc, &mut nat_bias);
    let nat_hit = make_synthetic_hit(
        2,
        vec![DeltaOp::Match {
            len: NonZeroU16::new(u16::try_from(nat_cc.len()).expect("len")).expect("nz"),
        }],
        180.0,
        1.0e-45,
        65,
        u16::try_from(nat_cc.len()).expect("len"),
    );
    let nat_eval = evaluate_alignment_cbs(
        &nat_cc,
        &nat_bias,
        &nat_cc,
        &nat_hit,
        u16::try_from(nat_cc.len()).expect("len"),
        (50_000_000, 150_000),
    )
    .expect("nat eval");
    assert!(
        classify_cbs_rejection(&nat_eval).is_none(),
        "Natural coiled-coil homolog must remain admitted: {nat_eval:?}"
    );
}

#[test]
fn build_exact_probe_variants_keeps_verbatim_first_and_tags_leader_stripped_shifted() {
    let cargo = "SHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDDSQDKAVLK";
    let gp67_cargo = format!("MLLVNQSHQGFNKEHTSKMVSAIVLYVLLAAAAHSAFA{cargo}");
    let res = parse_res_test(&gp67_cargo);
    let variants = AuditSvc::<LocalMmapStorage>::build_exact_probe_variants(
        &res,
        ExactProbeScarHints::default(),
    );
    assert_eq!(variants[0].0, ExactMemberMatchFrame::FullLengthVerbatim);
    assert_eq!(variants[0].1, res);
    let expected_cargo = parse_res_test(cargo);
    assert!(
        variants.iter().any(|(frame, seq)| {
            *frame == ExactMemberMatchFrame::NTermCassetteShifted && *seq == expected_cargo
        }),
        "Leader-stripped cargo probe must be tagged strictly as NTermCassetteShifted"
    );
}

#[test]
fn wave5a_req1_parent_vs_sequence_fragment_centroid_guard_parity() {
    // Full 147-aa P00698-like sequence lives as a member of a truncated 85-aa fragment cluster
    // (`FRAG_FAM`, centroid < 80% of query length) while a canonical full-length 147-aa cluster
    // (`FULL_FAM`) holds the full-domain centroid. Both `promote_primary_cid = Some(frag_cid)`
    // (`parent="P00698_MEM"`) and `promote_primary_cid = None` (`sequence=<exact 147 aa>`) MUST
    // resolve identically to `FULL_FAM` with `CrossClusterFragmentGuarded`, whereas a full-length
    // cluster (`>= 80%` centroid length) still promotes with `InPrimaryCluster`.
    let member_147 = concat!(
        "MRSLLILVLCFLPLAALGKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSR",
        "WWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL"
    );
    assert_eq!(member_147.len(), 147);
    let mut full_centroid_bytes = member_147.as_bytes().to_vec();
    full_centroid_bytes[25] = b'V';
    full_centroid_bytes[70] = b'A';
    full_centroid_bytes[115] = b'L';
    let full_centroid = String::from_utf8(full_centroid_bytes).expect("utf8");
    let frag_centroid_85 = &member_147[..85];
    let frag_pad = "-".repeat(member_147.len() - frag_centroid_85.len());

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID FULL_FAM\nFULL_CENT {full_centroid}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FRAG_FAM\nFRAG_CENT {frag_centroid_85}{frag_pad}\nP00698_MEM {member_147}\n//\n"
    );
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse sto");
    let vault_path = tmp.path().join("req1_parity.pvault");
    writer.finish(&vault_path).expect("finish pv");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("open reader"),
    );
    let svc = VaultService::new(reader);

    let mem_sid = svc
        .reader()
        .metadata()
        .lookup_accession("P00698_MEM")
        .expect("P00698_MEM sid");
    let frag_cid = svc
        .reader()
        .index_view()
        .cluster_id_for_seq(mem_sid)
        .expect("frag cid");
    let full_sid = svc
        .reader()
        .metadata()
        .lookup_accession("FULL_CENT")
        .expect("FULL_CENT sid");
    let full_cid = svc
        .reader()
        .index_view()
        .cluster_id_for_seq(full_sid)
        .expect("full cid");
    assert_ne!(frag_cid, full_cid);

    let res_147 = parse_res_test(member_147);
    let (hits_parent, anchor_parent, _) = AuditSvc(&svc).search_single_audit_chain_clusters(
        &res_147,
        ExactProbeScarHints::default(),
        ClusterResolutionAnchor::ExplicitParentMember {
            cluster_id: frag_cid,
            seq_id: Some(mem_sid),
        },
        HomologSearchPassMode::TwoPassAdaptive,
        None,
    );
    let (hits_seq, anchor_seq, _) = AuditSvc(&svc).search_single_audit_chain_clusters(
        &res_147,
        ExactProbeScarHints::default(),
        ClusterResolutionAnchor::Unanchored,
        HomologSearchPassMode::TwoPassAdaptive,
        None,
    );

    assert_eq!(hits_parent.first().map(|h| h.cluster_id), Some(full_cid));
    assert_eq!(hits_seq.first().map(|h| h.cluster_id), Some(full_cid));
    assert_eq!(
        anchor_parent, anchor_seq,
        "parent= and sequence= must resolve identical ExactMemberAnchor"
    );
    assert_eq!(
        anchor_parent,
        Some(ExactMemberAnchor {
            seq_id: mem_sid,
            match_frame: ExactMemberMatchFrame::FullLengthVerbatim,
            scope: ExactAnchorClusterScope::CrossClusterFragmentGuarded,
        })
    );

    // Positive control: querying FULL_CENT with `promote_primary_cid = Some(full_cid)` keeps
    // `full_cid` promoted with `ExactAnchorClusterScope::InPrimaryCluster`.
    let res_full = parse_res_test(&full_centroid);
    let (hits_ctrl, anchor_ctrl, _) = AuditSvc(&svc).search_single_audit_chain_clusters(
        &res_full,
        ExactProbeScarHints::default(),
        ClusterResolutionAnchor::ExplicitParentMember {
            cluster_id: full_cid,
            seq_id: Some(full_sid),
        },
        HomologSearchPassMode::TwoPassAdaptive,
        None,
    );
    assert_eq!(hits_ctrl.first().map(|h| h.cluster_id), Some(full_cid));
    assert_eq!(
        anchor_ctrl.map(|a| a.scope),
        Some(ExactAnchorClusterScope::InPrimaryCluster)
    );
}

#[test]
fn wave9b_a9_2_sp_bearing_exact_member_retains_canonical_cluster_id() {
    // Full 150-aa pre-protein (26-aa N-terminal Sec/SPI signal peptide + 124-aa mature RNase-like
    // cargo) lives in canonical cluster `CANON_FAM` whose centroid is the 124-aa mature form
    // (82.7% of full-length query, 100% of mature span), alongside an alternate full-length
    // diverged cluster `ALT_FAM`. SP-aware `is_fragment_or_degraded_centroid_relative_to` must
    // recognize `CANON_FAM` as full-mature-domain coverage and retain `CANON_FAM` (`InPrimaryCluster`).
    let sp26 = "MALKSLVLLSLLVLVLLLVRVQPSLG";
    let mature124 = concat!(
        "KETAAAKFERQHMDSSTSAASSSNYCNQMMKSRNLTKDRCKPVNTFVHESLADVQAVCSQKNVACKNGQTNCYQSYSTMSITDCRE",
        "TGSSKYPNCAYKTTQANKHIIVACEGNPYVPVHFDASV"
    );
    let full150 = format!("{sp26}{mature124}");
    assert_eq!(full150.len(), 150);
    let mut alt_bytes = full150.as_bytes().to_vec();
    alt_bytes[40] = b'V';
    alt_bytes[80] = b'I';
    alt_bytes[120] = b'L';
    let alt_cent = String::from_utf8(alt_bytes).expect("utf8");
    let sp_pad = "-".repeat(sp26.len());

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID ALT_FAM\nALT_CENT {alt_cent}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID CANON_FAM\nCANON_CENT {sp_pad}{mature124}\nRNASE_MEM {full150}\n//\n"
    );
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse sto");
    let vault_path = tmp.path().join("a9_2_sp_parity.pvault");
    writer.finish(&vault_path).expect("finish pv");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("open reader"),
    );
    let svc = VaultService::new(reader);

    let mem_sid = svc
        .reader()
        .metadata()
        .lookup_accession("RNASE_MEM")
        .expect("RNASE_MEM sid");
    let canon_cid = svc
        .reader()
        .index_view()
        .cluster_id_for_seq(mem_sid)
        .expect("canon cid");

    let res = parse_res_test(&full150);
    let (hits, anchor, _) = AuditSvc(&svc).search_single_audit_chain_clusters(
        &res,
        ExactProbeScarHints::default(),
        ClusterResolutionAnchor::Unanchored,
        HomologSearchPassMode::TwoPassAdaptive,
        None,
    );
    assert_eq!(
        hits.first().map(|h| h.cluster_id),
        Some(canon_cid),
        "A9 #2: SP-bearing exact member must retain its canonical vault cluster_id"
    );
    assert_eq!(
        anchor,
        Some(ExactMemberAnchor {
            seq_id: mem_sid,
            match_frame: ExactMemberMatchFrame::FullLengthVerbatim,
            scope: ExactAnchorClusterScope::InPrimaryCluster,
        })
    );
}

#[test]
fn wave9b_a9_3_chimeric_leader_swap_promotes_full_length_cargo_and_honors_tenant_mask() {
    // `pelB` (22 aa) + 200-aa mature TEM-1-like beta-lactamase cargo.
    // `FRAG_FAM` is a 160-aa C-terminally truncated fragment cluster (80% of cargo);
    // `FULL_FAM` contains a full-length 223-aa native-SP member (`NATIVE_TEM`) with identical
    // 200-aa mature cargo suffix. The bounded mature-cargo suffix pass must promote `FULL_FAM`
    // cleanly while respecting `candidate_seqs` tenant isolation.
    let pelb = "MKYLLPTAAAGLLLLAAQPAMA";
    let native_sp = "MSIQHFRVALIPFFAAFCLPVFA";
    let cargo200 = concat!(
        "HPETLVKVKDAEDQLGARVGYIELDLNSGKILESFRPEERFPMMSTFKVLLCGAVLSRVDAGQEQLGRRIHYSQNDLVEYSPVTEK",
        "HLTDGMTVRELCSAAITMSDNTAANLLLTTIGGPKELTAFLHNMGDHVTRLDRWEPELNEAIPNDERDTTMPAAMATTLRKLLTGE",
        "LLTLASRQQLIDWMEADKVAGPLLRSAL"
    );
    assert_eq!(cargo200.len(), 200);
    let pelb_query = format!("{pelb}{cargo200}");
    let native_full = format!("{native_sp}{cargo200}");
    let mut full_cent_bytes = native_full.as_bytes().to_vec();
    full_cent_bytes[50] = b'V';
    full_cent_bytes[110] = b'I';
    full_cent_bytes[170] = b'L';
    let full_cent = String::from_utf8(full_cent_bytes).expect("utf8");
    let frag_cent = &cargo200[..155];

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID FRAG_FAM\nFRAG_CENT {frag_cent}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FULL_FAM\nFULL_CENT {full_cent}\nNATIVE_TEM {native_full}\n//\n"
    );
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse sto");
    let vault_path = tmp.path().join("a9_3_pelb_swap.pvault");
    writer.finish(&vault_path).expect("finish pv");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("open reader"),
    );
    let svc = VaultService::new(reader);

    let full_sid = svc
        .reader()
        .metadata()
        .lookup_accession("NATIVE_TEM")
        .expect("NATIVE_TEM sid");
    let full_cid = svc
        .reader()
        .index_view()
        .cluster_id_for_seq(full_sid)
        .expect("full cid");
    let frag_sid = svc
        .reader()
        .metadata()
        .lookup_accession("FRAG_CENT")
        .expect("FRAG_CENT sid");
    let frag_cid = svc
        .reader()
        .index_view()
        .cluster_id_for_seq(frag_sid)
        .expect("frag cid");

    let query_res = parse_res_test(&pelb_query);
    let (hits, _, _) = AuditSvc(&svc).search_single_audit_chain_clusters(
        &query_res,
        ExactProbeScarHints::default(),
        ClusterResolutionAnchor::Unanchored,
        HomologSearchPassMode::TwoPassAdaptive,
        None,
    );
    assert_eq!(
        hits.first().map(|h| h.cluster_id),
        Some(full_cid),
        "A9 #3: pelB leader-swapped construct must promote full-length cargo cluster over truncated fragment"
    );

    // Tenant mask excluding `FULL_FAM` must never leak `full_cid`.
    let mut frag_only = RoaringBitmap::new();
    frag_only.insert(frag_sid.get());
    let (hits_masked, _, _) = AuditSvc(&svc).search_single_audit_chain_clusters(
        &query_res,
        ExactProbeScarHints::default(),
        ClusterResolutionAnchor::Unanchored,
        HomologSearchPassMode::TwoPassAdaptive,
        Some(&frag_only),
    );
    assert!(
        hits_masked.iter().all(|h| h.cluster_id == frag_cid),
        "A9 #3: mature-cargo suffix promotion must strictly honor candidate_seqs tenant mask"
    );
}
