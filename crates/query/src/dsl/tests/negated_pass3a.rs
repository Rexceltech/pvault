use std::sync::Arc;

use pvault_core::biophysics::{BiophysicsMetric, CompiledBiophysPredicate, TopologyComponentMask};
use pvault_core::types::{
    EntropyBin, Residue, SeqLenInterval, SequenceTermini, TaxId, TopologyMode,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::config::QueryBudgetScope;
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
use roaring::RoaringBitmap;

use crate::dsl::eval::fused::motif_eval::active_exact_scan_candidate_budgets;
use crate::dsl::eval::fused::negated_pass3a::{
    COMPLEMENT_MAX_SURVIVAL_PERMILLE, COMPLEMENT_MIN_CANDIDATES, COMPLEMENT_MIN_DELTA_CANDIDATES,
    CandidateBudgetSnapshot, NegatedPass3APlanDecision, NegatedPass3APred, NegatedPass3AStrategy,
    Pass3AOuterContext, PositivePrefilterProfile, aggregate_sharp_pruning_allowed,
    build_positive_prefilter_profile, choose_negated_pass3a_strategy,
    classify_negated_pass3a_decision,
};
use crate::dsl::eval::{ClusterCountSource, DslEval, EvalContext};
use crate::dsl::{FilterExpr, FilterFloatPrecision};
use crate::prosite::PrositePattern;
use crate::reader::TerminiScanFilter;
use crate::service::VaultService;

fn residues(ascii: &str) -> Vec<Residue> {
    ascii
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("valid residue"))
        .collect()
}

fn delete_all_delta(centroid_len: usize) -> pvault_core::types::SequenceDelta {
    pvault_core::types::SequenceDelta {
        start_pos: 0,
        ops: vec![pvault_core::types::DeltaOp::Delete {
            len: std::num::NonZeroU16::new(u16::try_from(centroid_len).expect("len"))
                .expect("non-zero"),
        }],
    }
}

fn make_delta_member(
    acc: &str,
    centroid: &[Residue],
    member_seq: &[Residue],
    tax: Option<TaxId>,
    termini: SequenceTermini,
) -> IngestMember {
    let mut m = IngestMember::aligned_member(
        acc.to_owned(),
        acc.to_owned(),
        tax,
        u16::try_from(member_seq.len()).expect("len"),
        90,
        100,
        delete_all_delta(centroid.len()),
    )
    .with_termini(termini);
    m.n_prefix = member_seq.to_vec();
    m
}

fn push_multi_member_cluster(
    w: &mut VaultWriter,
    fam_name: &str,
    fam_acc: &str,
    tax: Option<TaxId>,
    rows: &[(&str, &str, SequenceTermini)],
) {
    let centroid = residues(rows[0].1);
    let mut members = vec![
        IngestMember::centroid(
            rows[0].0.to_owned(),
            rows[0].0.to_owned(),
            tax,
            u16::try_from(centroid.len()).expect("len"),
        )
        .with_termini(rows[0].2),
    ];
    for &(acc, seq_s, term) in &rows[1..] {
        let m_res = residues(seq_s);
        members.push(make_delta_member(acc, &centroid, &m_res, tax, term));
    }
    w.add_cluster(IngestCluster {
        family_id_name: fam_name.to_owned(),
        family_accession: fam_acc.to_owned(),
        col_entropy_bins: vec![EntropyBin::Conserved; centroid.len()],
        centroid,
        members,
    })
    .expect("add cluster");
}

const MIXED_C0_ROWS: &[(&str, &str, SequenceTermini)] = &[
    (
        "C0_INTACT",
        "MACDEFGHIKLMNPQRSTVWYACDEFKDEL",
        SequenceTermini::BOTH_INTACT,
    ),
    (
        "C0_TRUNC_N",
        "MACDEFGHIKLMNPQRSTVWYACDEFKDEL",
        SequenceTermini::from_flags(false, true),
    ),
    (
        "C0_TRUNC_C",
        "MACDEFGHIKLMNPQRSTVWYACDEFKDEL",
        SequenceTermini::from_flags(true, false),
    ),
    (
        "C0_TRUNC_BOTH",
        "MACDEFGHIKLMNPQRSTVWYACDEFKDEL",
        SequenceTermini::NONE,
    ),
    (
        "C0_LCYS_INTACT",
        "LACDEFGHIKLMNPQRSTVWYCCDEFGHIK",
        SequenceTermini::BOTH_INTACT,
    ),
];

const MIXED_C1_ROWS: &[(&str, &str, SequenceTermini)] = &[
    (
        "C1_CENTROID",
        "LGGGGGGGGGGGGGGGGGGGGCWWCGGGGG",
        SequenceTermini::BOTH_INTACT,
    ),
    (
        "C1_HYDRO_INTACT",
        "MIIIIIIIIIIIIIIIIIIIICWWCKDELG",
        SequenceTermini::BOTH_INTACT,
    ),
    (
        "C1_ACID_INTACT",
        "MDDDDDDDDDDDDDDDDDDDDCWWCKDELG",
        SequenceTermini::from_flags(true, false),
    ),
    (
        "C1_HYDRO_NTRUNC",
        "MIIIIIIIIIIIIIIIIIIIICWWCKDELG",
        SequenceTermini::from_flags(false, true),
    ),
];

const MIXED_SINGLETONS: &[(&str, &str, SequenceTermini)] = &[
    (
        "S_INTACT_M",
        "MAAAAAAAAAAAAAAAAAAAAAAAAAKDEL",
        SequenceTermini::BOTH_INTACT,
    ),
    (
        "S_NTRUNC_M",
        "MAAAAAAAAAAAAAAAAAAAAAAAAAKDEL",
        SequenceTermini::from_flags(false, true),
    ),
    (
        "S_CTRUNC_L",
        "LAAAAAAAAAAAAAAAAAAAAAAAAAKDEL",
        SequenceTermini::from_flags(true, false),
    ),
    (
        "S_NONE",
        "MAAAAAAAAAAAAAAAAAAAAAAAAAKDEL",
        SequenceTermini::NONE,
    ),
    ("S_SINGLE_M", "M", SequenceTermini::BOTH_INTACT),
    (
        "S_SINGLE_M_TRUNC",
        "M",
        SequenceTermini::from_flags(true, false),
    ),
];

fn build_mixed_termini_and_delta_vault(dir: &std::path::Path) -> VaultService<LocalMmapStorage> {
    let vpath = dir.join("neg3a_mixed.pvault");
    let mut w = VaultWriter::new(TopologyMode::Monolithic);
    push_multi_member_cluster(&mut w, "F0", "PF00001", TaxId::new(9606), MIXED_C0_ROWS);
    push_multi_member_cluster(&mut w, "F1", "PF00002", TaxId::new(10090), MIXED_C1_ROWS);
    for (idx, &row) in MIXED_SINGLETONS.iter().enumerate() {
        push_multi_member_cluster(&mut w, &format!("S{idx}"), "", TaxId::new(9606), &[row]);
    }
    w.finish(&vpath).expect("finish");
    let reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&vpath).expect("open")).expect("reader"));
    VaultService::new(reader)
}

fn push_synthetic_delta_cluster(
    w: &mut VaultWriter,
    fam_name: &str,
    fam_acc: &str,
    count: usize,
    intact_n_count: usize,
    seq_even: &[Residue],
    seq_odd: &[Residue],
) {
    let delta = delete_all_delta(seq_even.len());
    let len_u16 = u16::try_from(seq_even.len()).expect("len");
    let mut members = Vec::with_capacity(count);
    members.push(
        IngestMember::centroid(
            format!("{fam_name}_0"),
            String::new(),
            TaxId::new(9606),
            len_u16,
        )
        .with_termini(if intact_n_count > 0 {
            SequenceTermini::BOTH_INTACT
        } else {
            SequenceTermini::NONE
        }),
    );
    for i in 1..count {
        let term = if i < intact_n_count {
            SequenceTermini::BOTH_INTACT
        } else {
            SequenceTermini::from_flags(false, true)
        };
        let mut m = IngestMember::aligned_member(
            format!("{fam_name}_{i}"),
            String::new(),
            TaxId::new(9606),
            len_u16,
            95,
            100,
            delta.clone(),
        )
        .with_termini(term);
        m.n_prefix = if i % 2 == 0 {
            seq_even.to_vec()
        } else {
            seq_odd.to_vec()
        };
        members.push(m);
    }
    w.add_cluster(IngestCluster {
        family_id_name: fam_name.to_owned(),
        family_accession: fam_acc.to_owned(),
        col_entropy_bins: vec![EntropyBin::Conserved; seq_even.len()],
        centroid: seq_even.to_vec(),
        members,
    })
    .expect("add cluster");
}

fn build_large_delta_budget_vault(
    dir: &std::path::Path,
    name: &str,
    total_members: usize,
    intact_n_count: usize,
) -> VaultService<LocalMmapStorage> {
    let vpath = dir.join(name);
    let mut w = VaultWriter::new(TopologyMode::Monolithic);
    let seq_m = residues("MAAAAAAAAAAAAAAAAAAAAAAAAAAAAL");
    let seq_l = residues("LAAAAAAAAAAAAAAAAAAAAAAAAAAAAL");
    push_synthetic_delta_cluster(
        &mut w,
        "BIG_DELTA",
        "PF99999",
        total_members,
        intact_n_count,
        &seq_m,
        &seq_l,
    );
    w.finish(&vpath).expect("finish");
    let reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&vpath).expect("open")).expect("reader"));
    VaultService::new(reader)
}

#[test]
fn test_negated_pass3a_strategy_cost_policy_and_aggregate_cap() {
    assert_eq!(core::mem::size_of::<Option<NegatedPass3AStrategy>>(), 1);
    assert_eq!(core::mem::size_of::<Option<NegatedPass3APlanDecision>>(), 1);

    let sharp_profile = PositivePrefilterProfile {
        compiled_biophys: Vec::new(),
        seq_len_bounds: None,
        has_net_new_len_bound: false,
        is_positive_impossible: false,
        has_non_trivial_prefilter: true,
        est_survival_permille: 22,
    };
    let weak_profile = PositivePrefilterProfile {
        est_survival_permille: 600,
        ..sharp_profile.clone()
    };
    let trivial_profile = PositivePrefilterProfile {
        has_non_trivial_prefilter: false,
        est_survival_permille: 1000,
        ..sharp_profile.clone()
    };

    let over_delta = CandidateBudgetSnapshot {
        cand_total: 39_939_109,
        cand_delta: 30_000_000,
        cand_singletons: 9_939_109,
        spent_total: 0,
        spent_delta: 0,
        max_total: pvault_storage::config::DEFAULT_MAX_EXACT_SCAN_CANDIDATES,
        max_delta: pvault_storage::config::DEFAULT_MAX_EXACT_DELTA_CANDIDATES,
    };
    assert_eq!(
        choose_negated_pass3a_strategy(&sharp_profile, over_delta),
        NegatedPass3AStrategy::ComplementPositive
    );
    assert_eq!(
        choose_negated_pass3a_strategy(&weak_profile, over_delta),
        NegatedPass3AStrategy::ComplementPositive
    );
    assert_eq!(
        choose_negated_pass3a_strategy(&trivial_profile, over_delta),
        NegatedPass3AStrategy::InlineFilter
    );

    let small_tax = CandidateBudgetSnapshot {
        cand_total: 20_000,
        cand_delta: 10_000,
        cand_singletons: 10_000,
        spent_total: 0,
        spent_delta: 0,
        max_total: pvault_storage::config::DEFAULT_MAX_EXACT_SCAN_CANDIDATES,
        max_delta: pvault_storage::config::DEFAULT_MAX_EXACT_DELTA_CANDIDATES,
    };
    assert_eq!(
        choose_negated_pass3a_strategy(&sharp_profile, small_tax),
        NegatedPass3AStrategy::InlineFilter
    );

    let mid_size = CandidateBudgetSnapshot {
        cand_total: COMPLEMENT_MIN_CANDIDATES,
        cand_delta: COMPLEMENT_MIN_DELTA_CANDIDATES,
        cand_singletons: COMPLEMENT_MIN_CANDIDATES - COMPLEMENT_MIN_DELTA_CANDIDATES,
        spent_total: 0,
        spent_delta: 0,
        max_total: pvault_storage::config::DEFAULT_MAX_EXACT_SCAN_CANDIDATES,
        max_delta: pvault_storage::config::DEFAULT_MAX_EXACT_DELTA_CANDIDATES,
    };
    assert_eq!(
        choose_negated_pass3a_strategy(&sharp_profile, mid_size),
        NegatedPass3AStrategy::ComplementPositive
    );
    let boundary_250 = PositivePrefilterProfile {
        est_survival_permille: COMPLEMENT_MAX_SURVIVAL_PERMILLE,
        ..sharp_profile.clone()
    };
    let boundary_251 = PositivePrefilterProfile {
        est_survival_permille: COMPLEMENT_MAX_SURVIVAL_PERMILLE + 1,
        ..sharp_profile
    };
    assert_eq!(
        choose_negated_pass3a_strategy(&boundary_250, mid_size),
        NegatedPass3AStrategy::ComplementPositive
    );
    assert_eq!(
        choose_negated_pass3a_strategy(&boundary_251, mid_size),
        NegatedPass3AStrategy::InlineFilter
    );

    assert!(aggregate_sharp_pruning_allowed(&[100, 100], mid_size));
    assert!(!aggregate_sharp_pruning_allowed(&[100, 100, 100], mid_size));
    assert!(aggregate_sharp_pruning_allowed(
        &[200, 200, 200],
        over_delta
    ));
}

const LARGE_TEST_SNAP: CandidateBudgetSnapshot = CandidateBudgetSnapshot {
    cand_total: 100_000,
    cand_delta: 50_000,
    cand_singletons: 50_000,
    spent_total: 0,
    spent_delta: 0,
    max_total: pvault_storage::config::DEFAULT_MAX_EXACT_SCAN_CANDIDATES,
    max_delta: pvault_storage::config::DEFAULT_MAX_EXACT_DELTA_CANDIDATES,
};

#[test]
fn test_negated_pass3a_profile_outer_biophys_and_tautologies() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_mixed_termini_and_delta_vault(tmp.path());
    let reader = svc.reader();
    let view = reader.index_view();
    let stats = reader.column_stats();
    let eval_prof = |pat: &PrositePattern, ctx: Pass3AOuterContext<'_>| {
        build_positive_prefilter_profile(
            NegatedPass3APred::Motif(pat),
            &view,
            stats,
            false,
            ctx,
            LARGE_TEST_SNAP,
        )
    };

    // 1. `tm_helices >= 4 AND motif != 'A'` MUST NOT echo outer topology mask.
    let pat_a = PrositePattern::compile("A").expect("compile A");
    let tm_mask = TopologyComponentMask {
        tm_mask16: !0b1111,
        ..TopologyComponentMask::ALL
    };
    let outer_tm_preds = [CompiledBiophysPredicate::from_topology_mask(tm_mask)];
    let prof_a = eval_prof(
        &pat_a,
        Pass3AOuterContext {
            topology_mask: Some(tm_mask),
            compiled_biophys: &outer_tm_preds,
            ..Pass3AOuterContext::EMPTY
        },
    );
    assert!(!prof_a.has_non_trivial_prefilter);

    // 2. `cys >= 6 AND motif != 'C-x(2)-C'` drops redundant `CysCount >= 2`.
    let pat_c2c = PrositePattern::compile("C-x(2)-C").expect("compile C-x(2)-C");
    let outer_cys6 = [CompiledBiophysPredicate::from_min_quantized_u8(
        BiophysicsMetric::CysCount,
        6,
    )];
    let prof_c2c = eval_prof(
        &pat_c2c,
        Pass3AOuterContext {
            compiled_biophys: &outer_cys6,
            ..Pass3AOuterContext::EMPTY
        },
    );
    assert!(
        !prof_c2c
            .compiled_biophys
            .iter()
            .any(|cp| cp.metric() == BiophysicsMetric::CysCount)
    );

    // 3. `cys = 0 AND motif != 'C-x(2)-C'` and `has_intact_n_term = false AND motif != '^M'` -> tautologies.
    let outer_cys0 = [CompiledBiophysPredicate::from_u8_interval(
        BiophysicsMetric::CysCount,
        Some((0, 0)),
        false,
    )];
    let prof_cys0 = eval_prof(
        &pat_c2c,
        Pass3AOuterContext {
            compiled_biophys: &outer_cys0,
            ..Pass3AOuterContext::EMPTY
        },
    );
    assert_eq!(
        classify_negated_pass3a_decision(&prof_cys0, LARGE_TEST_SNAP),
        NegatedPass3APlanDecision::TautologyEmptyPositive
    );

    let pat_m = PrositePattern::compile("^M").expect("compile ^M");
    let prof_m_ntrunc = eval_prof(
        &pat_m,
        Pass3AOuterContext {
            termini: TerminiScanFilter::FULL.require_n_intact(false),
            ..Pass3AOuterContext::EMPTY
        },
    );
    assert_eq!(
        classify_negated_pass3a_decision(&prof_m_ntrunc, LARGE_TEST_SNAP),
        NegatedPass3APlanDecision::TautologyEmptyPositive
    );

    // 4. `has_intact_n_term = true AND motif != '^M'` -> zero net-new termini credit.
    let prof_m_nintact = eval_prof(
        &pat_m,
        Pass3AOuterContext {
            termini: TerminiScanFilter::FULL.require_n_intact(true),
            ..Pass3AOuterContext::EMPTY
        },
    );
    assert!(!prof_m_nintact.has_non_trivial_prefilter);
}

#[test]
fn test_negated_pass3a_profile_selectivity_and_syncmer_gates() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_mixed_termini_and_delta_vault(tmp.path());
    let reader = svc.reader();
    let view = reader.index_view();
    let stats = reader.column_stats();
    let large_snap = CandidateBudgetSnapshot {
        cand_total: 100_000,
        cand_delta: 50_000,
        cand_singletons: 50_000,
        spent_total: 0,
        spent_delta: 0,
        max_total: pvault_storage::config::DEFAULT_MAX_EXACT_SCAN_CANDIDATES,
        max_delta: pvault_storage::config::DEFAULT_MAX_EXACT_DELTA_CANDIDATES,
    };

    // 1. Broad `min_len = 2` motif `'A-A'` gated out by 850‰ selectivity threshold.
    let pat_aa = PrositePattern::compile("A-A").expect("compile A-A");
    let prof_aa = build_positive_prefilter_profile(
        NegatedPass3APred::Motif(&pat_aa),
        &view,
        stats,
        false,
        Pass3AOuterContext::EMPTY,
        large_snap,
    );
    assert!(!prof_aa.has_non_trivial_prefilter);

    // 2. Conditional length survival `P(L >= 4 | L <= 40)` avoids double-counting outer `L <= 40`.
    let pat_ax2a = PrositePattern::compile("A-x(2)-A").expect("compile A-x(2)-A");
    let prof_ax2a = build_positive_prefilter_profile(
        NegatedPass3APred::Motif(&pat_ax2a),
        &view,
        stats,
        false,
        Pass3AOuterContext {
            len_bounds: SeqLenInterval::try_new(0, 40),
            ..Pass3AOuterContext::EMPTY
        },
        large_snap,
    );
    assert!(!prof_ax2a.has_non_trivial_prefilter);

    // 3. Weak terminal whole-chain Gravy bound (> 850‰) gated out by unified 850‰ cutoff.
    let weak_term_expr =
        FilterExpr::parse("n_term_gravy(20) NOT BETWEEN -3.0 AND 3.0").expect("parse");
    let crate::dsl::ast::FilterExpr::Pred(crate::dsl::ast::FieldPredicate::TerminalBiophysics(
        weak_tp,
    )) = &weak_term_expr
    else {
        panic!("expected TerminalBiophysics");
    };
    let prof_weak_term = build_positive_prefilter_profile(
        NegatedPass3APred::Terminal(weak_tp),
        &view,
        stats,
        false,
        Pass3AOuterContext {
            termini: TerminiScanFilter::FULL.require_n_intact(true),
            len_bounds: SeqLenInterval::try_new(0, 40),
            ..Pass3AOuterContext::EMPTY
        },
        large_snap,
    );
    assert!(!prof_weak_term.has_non_trivial_prefilter);

    // 4. Syncmer-only negated motif blocked when Range-A delta budget is already exceeded.
    let pat_sync = PrositePattern::compile("GADEQKRSTNQ").expect("compile long literal");
    let delta_over_snap = CandidateBudgetSnapshot {
        cand_total: 40_000_000,
        cand_delta: 30_000_000,
        cand_singletons: 10_000_000,
        spent_total: 0,
        spent_delta: 0,
        max_total: pvault_storage::config::DEFAULT_MAX_EXACT_SCAN_CANDIDATES,
        max_delta: pvault_storage::config::DEFAULT_MAX_EXACT_DELTA_CANDIDATES,
    };
    let prof_sync_over = build_positive_prefilter_profile(
        NegatedPass3APred::Motif(&pat_sync),
        &view,
        stats,
        false,
        Pass3AOuterContext::EMPTY,
        delta_over_snap,
    );
    assert!(!prof_sync_over.has_non_trivial_prefilter);
}

#[test]
fn test_negated_pass3a_option_a_parity_motifs_and_terminals() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_mixed_termini_and_delta_vault(tmp.path());
    let full = DslEval::new(&svc, EvalContext::quantized()).full_universe_bitmap();

    let pairs: &[(&str, &str)] = &[
        ("motif != '^M'", "motif = '^M'"),
        ("NOT (motif = '^M')", "motif = '^M'"),
        ("motif != 'KDEL$'", "motif = 'KDEL$'"),
        ("motif != '^M$'", "motif = '^M$'"),
        ("motif != '^M|^L'", "motif = '^M|^L'"),
        ("motif != '^M|KDEL$'", "motif = '^M|KDEL$'"),
        ("motif != 'C-x(2)-C'", "motif = 'C-x(2)-C'"),
        ("n_term_gravy(20) != 0.0", "n_term_gravy(20) = 0.0"),
        ("NOT (n_term_gravy(20) = 0.0)", "n_term_gravy(20) = 0.0"),
        (
            "n_term_gravy(20) NOT BETWEEN -1.0 AND 1.0",
            "n_term_gravy(20) BETWEEN -1.0 AND 1.0",
        ),
        (
            "n_term_gravy(20) NOT IN (0.0, 1.0)",
            "n_term_gravy(20) IN (0.0, 1.0)",
        ),
        ("c_term_charge(16) != 0.0", "c_term_charge(16) = 0.0"),
        (
            "c_term_gravy(16) NOT BETWEEN -0.5 AND 0.5",
            "c_term_gravy(16) BETWEEN -0.5 AND 0.5",
        ),
    ];

    for &(neg_q, pos_q) in pairs {
        let neg_bm = svc
            .evaluate_filter_expr(&FilterExpr::parse(neg_q).expect(neg_q))
            .expect(neg_q);
        let pos_bm = svc
            .evaluate_filter_expr(&FilterExpr::parse(pos_q).expect(pos_q))
            .expect(pos_q);
        assert_eq!(neg_bm, &full - &pos_bm, "mismatch for `{neg_q}`");
    }

    let pos_m = svc
        .evaluate_filter_expr(&FilterExpr::parse("motif = '^M'").expect("parse"))
        .expect("eval");
    let pos_ntg = svc
        .evaluate_filter_expr(&FilterExpr::parse("n_term_gravy(20) = 0.0").expect("parse"))
        .expect("eval");
    let pos_c2c = svc
        .evaluate_filter_expr(&FilterExpr::parse("motif = 'C-x(2)-C'").expect("parse"))
        .expect("eval");
    let multi_neg = svc
        .evaluate_filter_expr(
            &FilterExpr::parse("motif != '^M' AND n_term_gravy(20) != 0.0").expect("parse"),
        )
        .expect("multi_neg");
    assert_eq!(multi_neg, (&full - &pos_m) - &pos_ntg);

    let mixed_pos_neg = svc
        .evaluate_filter_expr(
            &FilterExpr::parse("motif = 'C-x(2)-C' AND motif != '^M'").expect("parse"),
        )
        .expect("mixed");
    assert_eq!(mixed_pos_neg, &pos_c2c - &pos_m);
}

#[test]
fn test_negated_pass3a_centroids_masked_vault_exact_precision_and_cluster_count() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_mixed_termini_and_delta_vault(tmp.path());
    let total_seqs = u64::from(svc.reader().metadata().num_seqs());
    let pos_m = svc
        .evaluate_filter_expr(&FilterExpr::parse("motif = '^M'").expect("parse"))
        .expect("eval");
    let centroids = svc
        .evaluate_filter_expr(&FilterExpr::parse("is_centroid = true").expect("parse"))
        .expect("centroids");

    let centroid_neg_m = svc
        .evaluate_filter_expr(
            &FilterExpr::parse("is_centroid = true AND motif != '^M'").expect("parse"),
        )
        .expect("centroid neg m");
    assert_eq!(centroid_neg_m, &centroids - &pos_m);
    assert!(centroid_neg_m.is_subset(&centroids));

    // Masked virtual-tier vault invoked directly via `eval_expr_with_candidates(..., None)`
    let mut masked_svc = VaultService::new(Arc::clone(svc.reader()));
    let mut tier_mask = RoaringBitmap::new();
    for id in [0u32, 1, 2, 5, 9] {
        tier_mask.insert(id);
    }
    masked_svc.universe_mask_len = Some(tier_mask.len());
    masked_svc.universe_mask = Some(Arc::new(tier_mask.clone()));
    let masked_centroid_neg_m = DslEval::new(&masked_svc, EvalContext::quantized())
        .eval_expr_with_candidates(
            &FilterExpr::parse("is_centroid = true AND motif != '^M'").expect("parse"),
            None,
        )
        .expect("masked centroid neg m");
    assert_eq!(masked_centroid_neg_m, (&centroids & &tier_mask) - &pos_m);

    // Exact float precision + negated motif (`partition_decode_candidates` parity)
    let exact_gravy = svc
        .evaluate_filter_expr_with_precision(
            &FilterExpr::parse("gravy > 0.0").expect("parse"),
            FilterFloatPrecision::Exact,
        )
        .expect("exact gravy");
    let exact_gravy_neg_m = svc
        .evaluate_filter_expr_with_precision(
            &FilterExpr::parse("gravy > 0.0 AND motif != '^M'").expect("parse"),
            FilterFloatPrecision::Exact,
        )
        .expect("exact gravy neg m");
    assert_eq!(exact_gravy_neg_m, &exact_gravy - &pos_m);

    // Empty `pos_hits` MUST NEVER poison `precomputed_cluster_count` to `Some(0)`.
    let (bm_no_hit, cc_src) = svc
        .evaluate_filter_expr_with_cluster_count(
            &FilterExpr::parse("motif != '^WWWWWWW'").expect("parse"),
        )
        .expect("no-hit negated motif");
    assert_eq!(bm_no_hit.len(), total_seqs);
    assert!(!matches!(cc_src, ClusterCountSource::Precomputed(0)));
}

#[test]
fn test_negated_pass3a_budget_rescue_and_fail_closed_enforcement() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let (max_total, max_delta) = active_exact_scan_candidate_budgets();

    let rescue_svc = build_large_delta_budget_vault(tmp.path(), "rescue.pvault", 100, 4);
    let expected_not_m = rescue_svc
        .evaluate_filter_expr(&FilterExpr::parse("motif != '^M'").expect("parse"))
        .expect("oracle ^M");
    let expected_not_ntg = rescue_svc
        .evaluate_filter_expr(&FilterExpr::parse("n_term_gravy(20) != 0.0").expect("parse"))
        .expect("oracle ntg");
    let expected_both = rescue_svc
        .evaluate_filter_expr(
            &FilterExpr::parse("motif != '^M' AND n_term_gravy(20) != 0.0").expect("parse"),
        )
        .expect("oracle both");

    for (q, expected) in [
        ("motif != '^M'", &expected_not_m),
        ("NOT (motif = '^M')", &expected_not_m),
        ("n_term_gravy(20) != 0.0", &expected_not_ntg),
        ("motif != '^M' AND n_term_gravy(20) != 0.0", &expected_both),
    ] {
        let _scope = QueryBudgetScope::enter();
        let _ = QueryBudgetScope::accumulate_exact_scan_candidates(0, max_delta - 10);
        let actual = rescue_svc
            .evaluate_filter_expr(&FilterExpr::parse(q).expect(q))
            .unwrap_or_else(|e| panic!("expected budget rescue for `{q}`, got: {e:#}"));
        assert_eq!(&actual, expected, "mismatch for `{q}`");
    }

    for q in ["motif != 'A'", "motif != 'A-A'"] {
        let _scope = QueryBudgetScope::enter();
        let _ = QueryBudgetScope::accumulate_exact_scan_candidates(0, max_delta - 10);
        let err = rescue_svc
            .evaluate_filter_expr(&FilterExpr::parse(q).expect(q))
            .expect_err(&format!("`{q}` must fail closed"));
        assert!(format!("{err:#}").contains("budget"));
    }

    let all_intact_svc = build_large_delta_budget_vault(tmp.path(), "all_intact.pvault", 100, 100);
    {
        let _scope = QueryBudgetScope::enter();
        let _ = QueryBudgetScope::accumulate_exact_scan_candidates(0, max_delta - 10);
        let err = all_intact_svc
            .evaluate_filter_expr(&FilterExpr::parse("motif != '^M'").expect("parse"))
            .expect_err("must fail closed when C_pos exceeds remaining budget");
        assert!(format!("{err:#}").contains("budget"));
    }

    // `is_centroid = true AND motif != 'A-x(50)-A'` rescued via inner `FullInterval`.
    let vpath = tmp.path().join("centroid_len_rescue.pvault");
    let mut w = VaultWriter::new(TopologyMode::Monolithic);
    let short_s = "ACDEFGHIKLMNPQRSTVWY";
    let long_s = format!("A{}A", "G".repeat(50));
    for i in 0..40usize {
        let seq = if i < 2 { long_s.as_str() } else { short_s };
        push_multi_member_cluster(
            &mut w,
            &format!("C{i}"),
            "",
            TaxId::new(9606),
            &[(&format!("C{i}"), seq, SequenceTermini::BOTH_INTACT)],
        );
    }
    w.finish(&vpath).expect("finish");
    let centroid_svc = VaultService::new(Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vpath).expect("open")).expect("reader"),
    ));
    let expected_long = centroid_svc
        .evaluate_filter_expr(
            &FilterExpr::parse("is_centroid = true AND motif != 'A-x(50)-A'").expect("parse"),
        )
        .expect("oracle");
    assert_eq!(expected_long.len(), 38);
    {
        let _scope = QueryBudgetScope::enter();
        let _ = QueryBudgetScope::accumulate_exact_scan_candidates(max_total - 5, 0);
        let rescued = centroid_svc
            .evaluate_filter_expr(
                &FilterExpr::parse("is_centroid = true AND motif != 'A-x(50)-A'").expect("parse"),
            )
            .expect("inner FullInterval must rescue centroid length-gated motif");
        assert_eq!(rescued, expected_long);
    }
}

#[test]
fn test_negated_pass3a_correlated_subset_and_guarded_multi_peel() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let vpath = tmp.path().join("correlated_guard.pvault");
    let mut w = VaultWriter::new(TopologyMode::Monolithic);

    let bg_even = residues("LAAAAAAAAAAAAAAAAAAAA");
    let bg_odd = residues("LAAAAAAAAAAAAAAAAAAAG");
    let corr_m = residues("MAAAAAAAAAAAAAAAAAAAA");
    let corr_l = residues("LAAAAAAAAAAAAAAAAAAAA");

    push_synthetic_delta_cluster(&mut w, "F_BG", "PF00010", 170_000, 0, &bg_even, &bg_odd);
    push_synthetic_delta_cluster(
        &mut w, "F_CORR", "PF00020", 16_500, 16_500, &corr_m, &corr_l,
    );
    push_synthetic_delta_cluster(&mut w, "F_SPARSE", "PF00030", 16_500, 64, &corr_m, &corr_l);
    w.finish(&vpath).expect("finish");

    let svc = VaultService::new(Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vpath).expect("open")).expect("reader"),
    ));
    let (_, max_delta) = active_exact_scan_candidate_budgets();

    // 1. Correlated `F_CORR`: 16,500 delta members, 100% intact-N despite ~8.2% global intact-N.
    // Remaining delta headroom = EXACTLY 16,500 -> Pre-Decode Guard aborts peel #0 and falls back cleanly.
    let q_corr = "family = 'F_CORR' AND motif != '^M' AND n_term_gravy(20) != 0.0";
    let expected_corr = svc
        .evaluate_filter_expr(&FilterExpr::parse(q_corr).expect("parse"))
        .expect("oracle corr");
    {
        let _scope = QueryBudgetScope::enter();
        let _ = QueryBudgetScope::accumulate_exact_scan_candidates(0, max_delta - 16_500);
        let actual_corr = svc
            .evaluate_filter_expr(&FilterExpr::parse(q_corr).expect("parse"))
            .expect("correlated multi-predicate query within single-pass budget must never fail");
        assert_eq!(actual_corr, expected_corr);
    }

    // 2. Sparse `F_SPARSE`: 16,500 delta members, ONLY 64 intact-N.
    // Guarded multi-predicate peel succeeds and decodes <= 128 sequences instead of 16,500!
    let q_sparse = "family = 'F_SPARSE' AND motif != '^M' AND n_term_gravy(20) != 0.0";
    let expected_sparse = svc
        .evaluate_filter_expr(&FilterExpr::parse(q_sparse).expect("parse"))
        .expect("oracle sparse");
    {
        let _scope = QueryBudgetScope::enter();
        let actual_sparse = svc
            .evaluate_filter_expr(&FilterExpr::parse(q_sparse).expect("parse"))
            .expect("guarded sparse multi-peel");
        let (spent_total, spent_delta) = QueryBudgetScope::accumulate_exact_scan_candidates(0, 0);
        assert_eq!(actual_sparse, expected_sparse);
        assert!(
            spent_total <= 128 && spent_delta <= 128,
            "expected guarded ComplementPositive to decode <= 128 intact-N seqs, got ({spent_total}, {spent_delta})"
        );
    }
}

#[test]
fn test_negated_pass3a_pro_pct_and_pro_count_never_alias_lut_domains() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let vpath = tmp.path().join("pro_pct_vs_count.pvault");
    let mut w = VaultWriter::new(TopologyMode::Monolithic);

    let long_p11 = format!("{}{}", "P".repeat(11), "A".repeat(239));
    let long_p0 = "A".repeat(250);
    let short_p2 = format!("PP{}", "A".repeat(28));
    let short_p2_split = format!("PAAAP{}", "A".repeat(25));
    for (idx, seq) in [
        long_p11.as_str(),
        long_p0.as_str(),
        short_p2.as_str(),
        short_p2_split.as_str(),
    ]
    .into_iter()
    .enumerate()
    {
        push_multi_member_cluster(
            &mut w,
            &format!("P{idx}"),
            "",
            TaxId::new(9606),
            &[(&format!("P{idx}"), seq, SequenceTermini::BOTH_INTACT)],
        );
    }
    w.finish(&vpath).expect("finish");
    let svc = VaultService::new(Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vpath).expect("open")).expect("reader"),
    ));
    let (view, stats) = (svc.reader().index_view(), svc.reader().column_stats());

    // 1. `ProPct <= 5.0` (bits 0..=10) + `ProCount >= 11` (bits 11..=255) must NOT contradict.
    let pat_p11 = PrositePattern::compile("P-P-P-P-P-P-P-P-P-P-P").expect("compile p11");
    let outer_le5 = [CompiledBiophysPredicate::from_u8_interval(
        BiophysicsMetric::ProPct,
        Some((0, 10)),
        false,
    )];
    let prof_p11 = build_positive_prefilter_profile(
        NegatedPass3APred::Motif(&pat_p11),
        &view,
        stats,
        false,
        Pass3AOuterContext {
            compiled_biophys: &outer_le5,
            ..Pass3AOuterContext::EMPTY
        },
        LARGE_TEST_SNAP,
    );
    assert!(!prof_p11.is_positive_impossible);

    // 2. `ProPct >= 5.0` (bits 10..=200) + `motif != 'P-P'` (`ProCount >= 2`) must keep min bin = 2.
    let pat_p2 = PrositePattern::compile("P-P").expect("compile p2");
    let outer_ge5 = [CompiledBiophysPredicate::from_u8_interval(
        BiophysicsMetric::ProPct,
        Some((10, 200)),
        false,
    )];
    let prof_p2 = build_positive_prefilter_profile(
        NegatedPass3APred::Motif(&pat_p2),
        &view,
        stats,
        false,
        Pass3AOuterContext {
            compiled_biophys: &outer_ge5,
            ..Pass3AOuterContext::EMPTY
        },
        LARGE_TEST_SNAP,
    );
    for cp in &prof_p2.compiled_biophys {
        if cp.metric() == BiophysicsMetric::ProCount {
            assert_eq!(cp.min_active_u8_bin(), Some(2));
        }
    }

    // 3. End-to-end Option-A parity (normal + forced ComplementPositive via tight budget).
    let (max_total, _) = active_exact_scan_candidate_budgets();
    for (outer_q, pat) in [
        ("pro_pct <= 5.0", "P-P-P-P-P-P-P-P-P-P-P"),
        ("pro_pct >= 5.0", "P-P"),
    ] {
        let base = svc
            .evaluate_filter_expr(&FilterExpr::parse(outer_q).expect("parse"))
            .expect("base");
        let pos = svc
            .evaluate_filter_expr(
                &FilterExpr::parse(&format!("{outer_q} AND motif = '{pat}'")).expect("parse"),
            )
            .expect("pos");
        let neg_expr =
            FilterExpr::parse(&format!("{outer_q} AND motif != '{pat}'")).expect("parse");
        assert_eq!(
            svc.evaluate_filter_expr(&neg_expr).expect("neg"),
            &base - &pos
        );

        let _scope = QueryBudgetScope::enter();
        let _ = QueryBudgetScope::accumulate_exact_scan_candidates(max_total - 2, 0);
        let comp = svc.evaluate_filter_expr(&neg_expr).expect("complement");
        assert_eq!(
            comp,
            &base - &pos,
            "ComplementPositive mismatch for `{outer_q}`"
        );
    }
}
