//! Pillar 3: String-DSL parser-through-eval proptest, universal metamorphic algebraic laws
//! (optimizer invariance, De Morgan, Excluded Middle, Union Bound & Identity, Double Negation),
//! `QueryStatement::parse` proptest, and arbitrary UTF-8 no-panic fuzzing (`INV-DSL-UTF8-SAFE-3`).

use std::sync::{Arc, LazyLock};

use proptest::prelude::*;
use pvault_storage::backend::LocalMmapStorage;
use pvault_test_utils::extremes_fixture::{
    build_biological_extremes_corpus, build_federated_pdom_pair,
};
use pvault_test_utils::p3d_oracle_fixture::build_multi_conformer_p3d_corpus;
use pvault_test_utils::proptest_strategies::arb_adversarial_utf8_string;
use roaring::RoaringBitmap;
use tempfile::TempDir;

use crate::dsl::eval::{DslEval, EvalContext};
use crate::dsl::{
    FilterExpr, FilterFloatPrecision, MetadataFilterSpec, OptimizerConfig, QueryStatement,
    optimize_filter_expr_with_config,
};
use crate::service::{
    QueryStatementExecOptions, QueryStatementOutcome, VaultCatalog, VaultService,
    eval_p3d_chain_filter_expr, eval_p3d_chain_filter_expr_with_precision,
};

struct MetamorphicFixtures {
    _tmp: TempDir,
    extremes_svc: VaultService<LocalMmapStorage>,
    extremes_u: RoaringBitmap,
    p3d_svc: VaultService<LocalMmapStorage>,
    p3d_u: RoaringBitmap,
    pdom_svc: VaultService<LocalMmapStorage>,
    pdom_u: RoaringBitmap,
    p3d_reader:
        Arc<pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>>,
}

impl MetamorphicFixtures {
    fn build() -> Self {
        let tmp = TempDir::new().expect("tempdir for metamorphic fixtures");
        let bio = build_biological_extremes_corpus(tmp.path()).expect("bio extremes");
        let extremes_u =
            RoaringBitmap::from_sorted_iter(0..bio.pvovf1_reader.metadata().num_seqs())
                .expect("sorted");
        let extremes_svc = VaultService::new(bio.pvovf1_reader);

        let p3d_corpus = build_multi_conformer_p3d_corpus(tmp.path()).expect("p3d corpus");
        let p3d_u =
            RoaringBitmap::from_sorted_iter(0..p3d_corpus.full_length_reader.metadata().num_seqs())
                .expect("sorted");
        let p3d_svc = VaultService::new(p3d_corpus.full_length_reader)
            .with_structure_vault(Arc::clone(&p3d_corpus.p3d_reader));
        p3d_svc
            .rebuild_and_save_p3d_join_sidecar()
            .expect("p3djoin");

        let pair = build_federated_pdom_pair(tmp.path()).expect("pdom pair");
        let pdom_u = RoaringBitmap::from_sorted_iter(0..pair.pfam_reader.metadata().num_seqs())
            .expect("sorted");
        let pdom_svc = VaultService::new(pair.pfam_reader);

        Self {
            _tmp: tmp,
            extremes_svc,
            extremes_u,
            p3d_svc,
            p3d_u,
            pdom_svc,
            pdom_u,
            p3d_reader: p3d_corpus.p3d_reader,
        }
    }
}

static METAMORPHIC_FIXTURES: LazyLock<MetamorphicFixtures> =
    LazyLock::new(MetamorphicFixtures::build);

fn arb_1d_dsl_leaf() -> impl Strategy<Value = String> {
    proptest::sample::select(&[
        "ABS(gravy - 0.0) < 0.5",
        "ABS(gravy - 0.0) <= 1.2",
        "ABS(gravy) < 0.5",
        "ABS(charge - 0) >= 10",
        "ABS(charge) <= 2",
        "ABS(charge - 0) > 100",
        "ABS(charge - 0) = 0",
        "ABS(charge - 0) != 0",
        "ABS(charge - 0) < -1e-2",
        "ABS(pi - 7.0) <= 2.5",
        "(pi < 6.50995 OR pi = 6.50995)",
        "n_term_gravy(20) != 0.0",
        "c_term_charge(16) != 0.0",
        "tax_id NOT IN 1..20000",
        "len NOT IN 10..200",
        "pe != 1",
        "gene LIKE 'KIN%'",
        "gene ILIKE 'fmn%'",
        "gene ENDS_WITH '1'",
        "gene IN ('*')",
        "accession = 'sp|P91*'",
        "description ^= 'Multi'",
        "description ~= 'α-subunit'",
        "description !~= '€'",
        "ec = '2.*.*'",
        "ec IN ('*')",
        "ec ^= '2.7'",
        "ec = '1.1.1.1'",
        "species = 'sapiens'",
        "species = 'HUMAN'",
        "species ^= 'HUM'",
        "species ENDS_WITH 'MAN'",
        "species ~= 'HUMAN'",
        "species IN ('HUMAN*')",
        "species ^= 'Homo'",
        "species ~= 'musculus'",
        "motif = '(CK){2}'",
        "motif = 'C-x-.'",
        "motif = 'K-D-E-L>'",
        "motif != 'W-W-W'",
        "!FALSE",
        "FALSE",
        "gravy >= -1e-2",
        "mw > 655350",
        "pro_pct >= 17.5",
        "NOT (centroid_len < 200)",
        "clusters_of(len >= 200)",
    ])
    .prop_map(str::to_owned)
}

fn arb_1d_dsl_expr() -> impl Strategy<Value = String> {
    arb_1d_dsl_leaf().prop_recursive(2, 8, 3, |inner| {
        prop_oneof![
            1 => inner.clone().prop_map(|e| format!("!({e})")),
            1 => inner.clone().prop_map(|e| format!("NOT ({e})")),
            2 => (inner.clone(), inner.clone()).prop_map(|(a, b)| format!("({a} AND {b})")),
            2 => (inner.clone(), inner).prop_map(|(a, b)| format!("({a} OR {b})")),
        ]
    })
}

fn arb_p3d_dsl_leaf() -> impl Strategy<Value = String> {
    proptest::sample::select(&[
        "has_3d = true",
        "chain_count = 0",
        "chain_count >= 2",
        "source = 'pdb'",
        "cofactor != '*'",
        "cofactor IN ('*')",
        "cofactor = 'ZN'",
        "plddt >= 85",
        "resolution <= 2.0",
        "ABS(resolution - 2.0) < 0.5",
        "ABS(resolution - 2.0) <= 0.5",
        "ABS(resolution - 2.5) != 0",
        "ABS(helix_pct - 50.0) < 20.0",
        "ABS(b_factor - 20.0) != 5.0",
        "triad = 'C#1-C#2:1.0..25.0'",
        "triad = 'Ser1-His2:1.0..25.0'",
        "triad != 'C#1-C#2:1.0..25.0'",
        "chain(source = 'pdb' AND resolution <= 2.0 AND len <= 350)",
        "chain(motif = '(CK){2}' AND cofactor = 'ZN')",
        "chain(plddt >= 90)",
        "chain(pi >= 4.0 AND pi <= 9.0)",
        "len >= 1000",
        "FALSE",
    ])
    .prop_map(str::to_owned)
}

fn arb_pdom_dsl_leaf() -> impl Strategy<Value = String> {
    proptest::sample::select(&[
        "arch IN ('PF00017', 'PF00018~PF00017')",
        "arch NOT IN ('PF00017~PF00069', 'PF00999')",
        "arch = 'SH2~Pkinase'",
        "motif = '(CK){2}'",
        "motif = 'C-x-.'",
        "tax_id = 9606",
        "len >= 25",
        "!FALSE",
    ])
    .prop_map(str::to_owned)
}

fn assert_metamorphic_laws(
    svc: &VaultService<LocalMmapStorage>,
    universe: &RoaringBitmap,
    a_str: &str,
    b_str: &str,
) -> Result<(), TestCaseError> {
    for fp in [FilterFloatPrecision::Quantized, FilterFloatPrecision::Exact] {
        assert_metamorphic_laws_with_precision(svc, universe, a_str, b_str, fp)?;
    }
    Ok(())
}

fn assert_metamorphic_laws_with_precision(
    svc: &VaultService<LocalMmapStorage>,
    universe: &RoaringBitmap,
    a_str: &str,
    b_str: &str,
    float_precision: FilterFloatPrecision,
) -> Result<(), TestCaseError> {
    let curated_sp = svc.reader().has_curated_signal_peptide();
    let eval_ctx = EvalContext::new(float_precision);
    let opt_cfg = OptimizerConfig::for_vault(curated_sp, float_precision);
    let eval_checked = |raw: &str| -> Result<RoaringBitmap, TestCaseError> {
        let expr = FilterExpr::parse(raw)
            .unwrap_or_else(|e| panic!("generated DSL must parse `{raw}`: {e}"));
        let unopt = DslEval::new(svc, eval_ctx)
            .evaluate_filter_expr_unoptimized(&expr)
            .unwrap_or_else(|e| {
                panic!("unoptimized eval `{raw}` ({float_precision:?}) failed: {e}")
            });
        let opt_plan = optimize_filter_expr_with_config(&expr, opt_cfg);
        let opt = DslEval::new(svc, eval_ctx)
            .evaluate_filter_expr(&opt_plan.expr)
            .unwrap_or_else(|e| panic!("optimized eval `{raw}` ({float_precision:?}) failed: {e}"));
        prop_assert_eq!(
            &unopt,
            &opt,
            "optimizer invariance violated for `{}` under {:?} (opt={:?})",
            raw,
            float_precision,
            opt_plan.expr
        );
        Ok(opt)
    };

    let bm_a = eval_checked(a_str)?;
    let bm_b = eval_checked(b_str)?;
    let bm_not_a = eval_checked(&format!("NOT ({a_str})"))?;
    let bm_not_not_a = eval_checked(&format!("NOT (NOT ({a_str}))"))?;

    // 1. Excluded Middle: A U NOT A == U and A & NOT A == empty
    prop_assert_eq!(
        &(&bm_a | &bm_not_a),
        universe,
        "Excluded Middle union failed for `{}` under {:?}",
        a_str,
        float_precision
    );
    prop_assert!(
        (&bm_a & &bm_not_a).is_empty(),
        "Excluded Middle intersection failed for `{}` under {:?}",
        a_str,
        float_precision
    );

    // 2. Double Negation: NOT (NOT A) == A
    prop_assert_eq!(
        &bm_not_not_a,
        &bm_a,
        "Double Negation failed for `{}` under {:?}",
        a_str,
        float_precision
    );

    // 3. De Morgan: NOT (A AND B) == NOT A OR NOT B, and NOT (A OR B) == NOT A AND NOT B
    let dm_and_lhs = eval_checked(&format!("NOT (({a_str}) AND ({b_str}))"))?;
    let dm_and_rhs = eval_checked(&format!("(NOT ({a_str})) OR (NOT ({b_str}))"))?;
    prop_assert_eq!(
        dm_and_lhs,
        dm_and_rhs,
        "De Morgan AND failed for A=`{}`, B=`{}` under {:?}",
        a_str,
        b_str,
        float_precision
    );
    let dm_or_lhs = eval_checked(&format!("NOT (({a_str}) OR ({b_str}))"))?;
    let dm_or_rhs = eval_checked(&format!("(NOT ({a_str})) AND (NOT ({b_str}))"))?;
    prop_assert_eq!(
        dm_or_lhs,
        dm_or_rhs,
        "De Morgan OR failed for A=`{}`, B=`{}` under {:?}",
        a_str,
        b_str,
        float_precision
    );

    // 4. Union Monotonicity, Bound & Identity: A ⊆ (A OR B), B ⊆ (A OR B), |A OR B| <= |A| + |B|
    let bm_or = eval_checked(&format!("({a_str}) OR ({b_str})"))?;
    prop_assert!(
        bm_a.is_subset(&bm_or) && bm_b.is_subset(&bm_or),
        "Disjunction monotonicity violated for A=`{}`, B=`{}` under {:?}",
        a_str,
        b_str,
        float_precision
    );
    prop_assert!(
        bm_or.len() <= bm_a.len() + bm_b.len(),
        "Union bound violated for A=`{}`, B=`{}` under {:?}",
        a_str,
        b_str,
        float_precision
    );
    let bm_and = eval_checked(&format!("({a_str}) AND ({b_str})"))?;
    let bm_and_id = eval_checked(&format!("({a_str}) AND (({b_str}) OR seq_id = 999999999)"))?;
    prop_assert_eq!(
        bm_and_id,
        bm_and,
        "OR-identity violated for A=`{}`, B=`{}` under {:?}",
        a_str,
        b_str,
        float_precision
    );
    Ok(())
}

fn arb_query_statement_string() -> impl Strategy<Value = String> {
    let from = proptest::sample::select(&[
        "FROM sprot",
        "FROM sprot UNION pfam_a",
        "FROM all",
        "FROM structures",
        "FROM p3d",
    ]);
    let order = proptest::sample::select(&[
        "",
        " ORDER BY mw_desc",
        " ORDER BY longest_idr_desc, len_asc",
        " ORDER BY plddt_desc, len_asc",
        " ORDER BY resolution_asc",
        " ORDER BY centroid_len_asc, cov_asc",
    ]);
    let lim = proptest::sample::select(&["", " LIMIT 10", " LIMIT 50 OFFSET 5"]);
    let prec = proptest::sample::select(&["", " PRECISION QUANTIZED", " PRECISION EXACT"]);
    let sel = proptest::sample::select(&[
        "",
        " SELECT *",
        " SELECT accession, len",
        " SELECT accession, biophysics, description",
    ]);
    (from, arb_1d_dsl_leaf(), order, lim, prec, sel).prop_map(|(f, w, o, l, p, s)| {
        let is_structures = f.contains("structures") || f.contains("p3d");
        let where_clause = if is_structures {
            "protein(len >= 50) AND source = 'pdb'".to_owned()
        } else {
            w
        };
        let order_clause = if is_structures && (o.contains("centroid_len") || o.contains("cov")) {
            " ORDER BY plddt_desc, len_asc"
        } else {
            o
        };
        format!("{f} WHERE {where_clause}{order_clause}{l}{p}{s}")
    })
}

fn assert_dsl_hardening_r2_wildcards_query_stmt_and_prosite_modes(fx: &MetamorphicFixtures) {
    use crate::reader::PrositeScanMode;

    // 4. All-wildcard '*' / LIKE '%' non-empty semantics + Excluded Middle across string fields
    for field in [
        "ec",
        "gene",
        "species",
        "family",
        "accession",
        "description",
    ] {
        let star = fx
            .extremes_svc
            .evaluate_filter_expr(&FilterExpr::parse(&format!("{field} = '*'")).expect("star"))
            .expect("star");
        let pct = fx
            .extremes_svc
            .evaluate_filter_expr(&FilterExpr::parse(&format!("{field} LIKE '%'")).expect("pct"))
            .expect("pct");
        let ne_star = fx
            .extremes_svc
            .evaluate_filter_expr(&FilterExpr::parse(&format!("{field} != '*'")).expect("ne"))
            .expect("ne");
        assert_eq!(star, pct, "{field} = '*' must equal {field} LIKE '%'");
        assert!((&star & &ne_star).is_empty());
        assert_eq!(&star | &ne_star, fx.extremes_u);
    }

    // 5. Quoted clause keywords as RHS values succeed; unquoted reserved keywords are rejected
    for q in [
        "FROM sprot2503 WHERE gene = 'limit' LIMIT 5",
        "FROM sprot2503 WHERE gene = 'order' ORDER BY len_asc LIMIT 5",
        "FROM sprot2503 WHERE gene = 'precision' PRECISION EXACT LIMIT 5",
        "FROM sprot2503 WHERE gene = 'select' SELECT accession, len",
    ] {
        let stmt = QueryStatement::parse(q).unwrap_or_else(|e| panic!("failed `{q}`: {e}"));
        assert_eq!(stmt.limit.or(Some(5)), Some(5));
    }
    for bad in [
        "FROM sprot2503 WHERE gene = limit LIMIT 5",
        "FROM sprot2503 WHERE gene = order ORDER BY len_asc LIMIT 5",
        "FROM sprot2503 WHERE gene = precision PRECISION EXACT LIMIT 5",
        "FROM sprot2503 WHERE gene = select SELECT accession, len",
    ] {
        assert!(
            QueryStatement::parse(bad).is_err(),
            "unquoted reserved keyword RHS must be rejected: `{bad}`"
        );
    }

    // 6. PrositeScanMode::default() == DeepClusterMembers & strict centroid-only CentroidFast
    assert_eq!(
        PrositeScanMode::default(),
        PrositeScanMode::DeepClusterMembers
    );
    let centroids = fx
        .extremes_svc
        .evaluate_filter_expr(&FilterExpr::parse("is_centroid = true").expect("centroid"))
        .expect("centroid");
    let fast_hits = fx
        .extremes_svc
        .search_prosite_with_mode(
            "C-x(2)-C",
            &MetadataFilterSpec::new(FilterExpr::All),
            std::num::NonZeroU32::new(64).expect("nz"),
            PrositeScanMode::CentroidFast,
        )
        .expect("centroid_fast");
    assert!(
        fast_hits.matched_bitmap.is_subset(&centroids),
        "CentroidFast must strictly return centroid sequences without member expansion"
    );
}

#[test]
fn test_dsl_hardening_r2_set_algebra_pe_species_wildcards_query_stmt_and_prosite_modes() {
    use crate::dsl::FilterFloatPrecision;

    let fx = &*METAMORPHIC_FIXTURES;

    // 1. Set-algebra conjunction homomorphism in BOTH Quantized & Exact
    for fp in [FilterFloatPrecision::Quantized, FilterFloatPrecision::Exact] {
        let a = fx
            .extremes_svc
            .evaluate_filter_expr_with_precision(
                &FilterExpr::parse("gravy > 0.123").expect("a"),
                fp,
            )
            .expect("eval a");
        let b = fx
            .extremes_svc
            .evaluate_filter_expr_with_precision(
                &FilterExpr::parse("seq_id IN 0..15").expect("b"),
                fp,
            )
            .expect("eval b");
        let ab = fx
            .extremes_svc
            .evaluate_filter_expr_with_precision(
                &FilterExpr::parse("gravy > 0.123 AND seq_id IN 0..15").expect("ab"),
                fp,
            )
            .expect("eval ab");
        assert_eq!(ab, &a & &b, "conjunction homomorphism failed under {fp:?}");
    }

    // 2. ABS(pe - 0) <= 0 includes pe = 0 sequences
    let pe0 = fx
        .extremes_svc
        .evaluate_filter_expr(&FilterExpr::parse("pe = 0").expect("pe=0"))
        .expect("pe=0");
    let abs_pe0 = fx
        .extremes_svc
        .evaluate_filter_expr(&FilterExpr::parse("ABS(pe - 0) <= 0").expect("abs pe"))
        .expect("abs pe");
    assert_eq!(pe0, abs_pe0);

    // 3. species = 'v' == species IN ('v') exact match (not substring)
    assert_eq!(
        fx.extremes_svc
            .evaluate_filter_expr(&FilterExpr::parse("species = 'sapiens'").expect("sp="))
            .expect("sp="),
        fx.extremes_svc
            .evaluate_filter_expr(&FilterExpr::parse("species IN ('sapiens')").expect("sp in"))
            .expect("sp in")
    );
    assert!(
        fx.extremes_svc
            .evaluate_filter_expr(&FilterExpr::parse("species = 'sapiens'").expect("sp="))
            .expect("sp=")
            .is_empty(),
        "species = 'sapiens' must not substring-match Homo sapiens"
    );

    assert_dsl_hardening_r2_wildcards_query_stmt_and_prosite_modes(fx);
}

#[test]
fn test_dsl_algebra_bugs_1_2_3_p3d_abs_and_chain_exact() {
    let fx = &*METAMORPHIC_FIXTURES;
    let eval_p3d = |q: &str, fp: FilterFloatPrecision| {
        fx.p3d_svc
            .evaluate_filter_expr_with_precision(&FilterExpr::parse(q).expect(q), fp)
            .expect(q)
    };

    // Bug #1: Atomic open Interval for ABS(<3d_metric> - c) < d preserves `< ⊆ <=` on multi-chain .p3d
    for (lt_q, le_q) in [
        (
            "ABS(resolution - 2.0) < 0.5",
            "ABS(resolution - 2.0) <= 0.5",
        ),
        (
            "ABS(b_factor - 25.0) < 10.0",
            "ABS(b_factor - 25.0) <= 10.0",
        ),
        (
            "ABS(helix_pct - 50.0) < 25.0",
            "ABS(helix_pct - 50.0) <= 25.0",
        ),
        ("ABS(plddt - 80.0) < 15.0", "ABS(plddt - 80.0) <= 15.0"),
    ] {
        let lt_bm = eval_p3d(lt_q, FilterFloatPrecision::Quantized);
        let le_bm = eval_p3d(le_q, FilterFloatPrecision::Quantized);
        assert!(
            lt_bm.is_subset(&le_bm),
            "Bug #1 violated: `{lt_q}` ({lt_bm:?}) not subset of `{le_q}` ({le_bm:?})"
        );
    }

    // Bug #2: ABS(<3d_metric> - c) != 0 <=> m != c and ABS(m - c) != d <=> NOT (ABS(m - c) = d)
    for (m, c, d) in [
        ("resolution", "2.5", "0.5"),
        ("b_factor", "20.0", "5.0"),
        ("plddt", "90.0", "5.0"),
    ] {
        let abs_ne0 = eval_p3d(
            &format!("ABS({m} - {c}) != 0"),
            FilterFloatPrecision::Quantized,
        );
        let direct_ne = eval_p3d(&format!("{m} != {c}"), FilterFloatPrecision::Quantized);
        assert_eq!(abs_ne0, direct_ne, "Bug #2 failed for ABS({m} - {c}) != 0");

        let abs_ned = eval_p3d(
            &format!("ABS({m} - {c}) != {d}"),
            FilterFloatPrecision::Quantized,
        );
        let not_abs_eqd = eval_p3d(
            &format!("NOT (ABS({m} - {c}) = {d})"),
            FilterFloatPrecision::Quantized,
        );
        assert_eq!(
            abs_ned, not_abs_eqd,
            "Bug #2 failed for ABS({m} - {c}) != {d}"
        );
    }

    // Bug #3: chain(...) propagates PRECISION EXACT identically to FROM structures
    let first_chain_sid = pvault_core::types::SeqId::new(0).expect("sid0");
    let first_chain_res = fx
        .p3d_reader
        .companion_p1d()
        .decode_sequence(first_chain_sid)
        .expect("decode chain 0");
    let exact_pi = pvault_core::biophysics::BiophysicsSummaryDto::from_polypeptide(
        pvault_core::types::PolypeptideSlice::full_length(&first_chain_res),
    )
    .pi;
    let narrow_q = format!(
        "chain(pi >= {:.5} AND pi <= {:.5})",
        exact_pi - 0.002,
        exact_pi + 0.002
    );
    let from_vault = eval_p3d(&narrow_q, FilterFloatPrecision::Exact);
    let from_structures_chains = eval_p3d_chain_filter_expr_with_precision(
        &fx.p3d_reader,
        &[&fx.p3d_svc],
        &FilterExpr::parse(&narrow_q).expect("narrow"),
        FilterFloatPrecision::Exact,
    )
    .expect("structures exact");
    let expected_vault_seqs = crate::service::collect_service_seq_ids_for_chains(
        &fx.p3d_svc,
        &fx.p3d_reader,
        &from_structures_chains,
        None,
    );
    assert!(
        !from_vault.is_empty(),
        "narrow exact chain(pi) query `{narrow_q}` should match at least chain 0's protein"
    );
    assert_eq!(
        from_vault, expected_vault_seqs,
        "Bug #3: PRECISION EXACT chain(pi) diverged between FROM <vault> and FROM structures"
    );
}

#[test]
fn test_dsl_algebra_bugs_4_and_7_epsilon_and_terminal_window_demorgan() {
    let fx = &*METAMORPHIC_FIXTURES;
    let eval_ext = |q: &str, fp: FilterFloatPrecision| {
        fx.extremes_svc
            .evaluate_filter_expr_with_precision(&FilterExpr::parse(q).expect(q), fp)
            .expect(q)
    };

    // Bug #4: Unified 1e-5 epsilon + Disjunction Monotonicity within [1e-5, 1e-4]
    let seq0_res = fx
        .extremes_svc
        .reader()
        .decode_sequence(pvault_core::types::SeqId::new(0).expect("sid0"))
        .expect("seq0");
    let seq0_pi = pvault_core::biophysics::BiophysicsSummaryDto::from_polypeptide(
        pvault_core::types::PolypeptideSlice::full_length(&seq0_res),
    )
    .pi;
    for delta in [-5e-5_f32, -5e-6_f32, 0.0_f32, 5e-6_f32, 5e-5_f32] {
        let v = seq0_pi + delta;
        let q_lt_or_eq = format!("(pi < {v:.7} OR pi = {v:.7})");
        let q_le = format!("pi <= {v:.7}");
        let q_gt_or_eq = format!("(pi > {v:.7} OR pi = {v:.7})");
        let q_ge = format!("pi >= {v:.7}");
        let q_eq = format!("pi = {v:.7}");
        assert_eq!(
            eval_ext(&q_lt_or_eq, FilterFloatPrecision::Exact),
            eval_ext(&q_le, FilterFloatPrecision::Exact),
            "Bug #4: (pi < v OR pi = v) != (pi <= v) at v={v}"
        );
        assert_eq!(
            eval_ext(&q_gt_or_eq, FilterFloatPrecision::Exact),
            eval_ext(&q_ge, FilterFloatPrecision::Exact),
            "Bug #4: (pi > v OR pi = v) != (pi >= v) at v={v}"
        );
        assert!(
            eval_ext(&q_eq, FilterFloatPrecision::Exact)
                .is_subset(&eval_ext(&q_lt_or_eq, FilterFloatPrecision::Exact)),
            "Bug #4: disjunction monotonicity violated at v={v}"
        );
    }

    // Bug #7: TerminalWindowPredicate pre-polarity intactness gating on truncated fragments
    verify_bug7_terminal_window_demorgan();
}

fn verify_bug7_terminal_window_demorgan() {
    use pvault_core::types::{EntropyBin, SequenceTermini, TopologyMode};
    use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};

    let tmp = TempDir::new().expect("tmp");
    let vpath = tmp.path().join("trunc_term.pvault");
    let mut w = VaultWriter::new(TopologyMode::Monolithic);
    let aa: Vec<pvault_core::types::Residue> = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKL"
        .iter()
        .filter_map(|&b| pvault_core::types::Residue::from_ascii(b))
        .collect();
    let terms = [
        ("INTACT_BOTH", SequenceTermini::BOTH_INTACT),
        ("TRUNC_N", SequenceTermini::from_flags(false, true)),
        ("TRUNC_C", SequenceTermini::from_flags(true, false)),
        ("TRUNC_BOTH", SequenceTermini::NONE),
    ];
    for (idx, (acc, term)) in terms.into_iter().enumerate() {
        let mut m = IngestMember::centroid(
            acc.to_owned(),
            acc.to_owned(),
            None,
            u16::try_from(aa.len()).expect("len"),
        );
        m.termini = term;
        w.add_cluster(IngestCluster {
            family_id_name: format!("F{idx}"),
            family_accession: String::new(),
            col_entropy_bins: vec![EntropyBin::Conserved; aa.len()],
            centroid: aa.clone(),
            members: vec![m],
        })
        .expect("add cluster");
    }
    w.finish(&vpath).expect("finish");
    let reader = Arc::new(
        pvault_storage::reader::VaultReader::open(LocalMmapStorage::open(&vpath).expect("open"))
            .expect("reader"),
    );
    let svc = VaultService::new(reader);
    for (ne_q, not_eq_q, trunc_q) in [
        (
            "n_term_gravy(20) != 0.0",
            "NOT (n_term_gravy(20) = 0.0)",
            "has_intact_n_term = false AND n_term_gravy(20) != 0.0",
        ),
        (
            "c_term_charge(16) != 0.0",
            "NOT (c_term_charge(16) = 0.0)",
            "has_intact_c_term = false AND c_term_charge(16) != 0.0",
        ),
    ] {
        let bm_ne = svc
            .evaluate_filter_expr(&FilterExpr::parse(ne_q).expect(ne_q))
            .expect(ne_q);
        let bm_not_eq = svc
            .evaluate_filter_expr(&FilterExpr::parse(not_eq_q).expect(not_eq_q))
            .expect(not_eq_q);
        assert_eq!(bm_ne, bm_not_eq, "Bug #7 De Morgan failed for `{ne_q}`");
        let bm_trunc = svc
            .evaluate_filter_expr(&FilterExpr::parse(trunc_q).expect(trunc_q))
            .expect(trunc_q);
        assert_eq!(
            bm_trunc.len(),
            2,
            "Bug #7: truncated fragments must satisfy `{trunc_q}`"
        );
    }
}

#[test]
fn test_dsl_algebra_bug_9_species_mnemonic_unified() {
    let fx = &*METAMORPHIC_FIXTURES;
    let eval_ext = |q: &str, fp: FilterFloatPrecision| {
        fx.extremes_svc
            .evaluate_filter_expr_with_precision(&FilterExpr::parse(q).expect(q), fp)
            .expect(q)
    };

    // Bug #9: Unified species mnemonic resolution (`=` ⊆ `^=` ⊆ `~=` and `=` ⊆ `ENDS_WITH` ⊆ `~=`)
    for tok in ["HUMAN", "9606", "Homo sapiens"] {
        let eq = eval_ext(
            &format!("species = '{tok}'"),
            FilterFloatPrecision::Quantized,
        );
        let pfx = eval_ext(
            &format!("species ^= '{tok}'"),
            FilterFloatPrecision::Quantized,
        );
        let sfx = eval_ext(
            &format!("species ENDS_WITH '{tok}'"),
            FilterFloatPrecision::Quantized,
        );
        let sub = eval_ext(
            &format!("species ~= '{tok}'"),
            FilterFloatPrecision::Quantized,
        );
        assert!(!eq.is_empty(), "expected non-empty species = '{tok}'");
        assert!(eq.is_subset(&pfx), "species = '{tok}' must be ⊆ ^= '{tok}'");
        assert!(
            pfx.is_subset(&sub),
            "species ^= '{tok}' must be ⊆ ~= '{tok}'"
        );
        assert!(
            eq.is_subset(&sfx),
            "species = '{tok}' must be ⊆ ENDS_WITH '{tok}'"
        );
        assert!(
            sfx.is_subset(&sub),
            "species ENDS_WITH '{tok}' must be ⊆ ~= '{tok}'"
        );
    }
    let eq_human = eval_ext("species = 'HUMAN'", FilterFloatPrecision::Quantized);
    assert!(eq_human.is_subset(&eval_ext(
        "species ^= 'HUM'",
        FilterFloatPrecision::Quantized
    )));
    assert!(eq_human.is_subset(&eval_ext(
        "species ENDS_WITH 'MAN'",
        FilterFloatPrecision::Quantized
    )));
    assert!(eq_human.is_subset(&eval_ext(
        "species ~= 'HUMAN'",
        FilterFloatPrecision::Quantized
    )));
}

#[test]
fn test_from_structures_tax_authority_and_clusters_of_metamorphic_laws() {
    let fx = &*METAMORPHIC_FIXTURES;
    let eval_s = |q: &str| {
        eval_p3d_chain_filter_expr(
            &fx.p3d_reader,
            &[&fx.p3d_svc],
            &FilterExpr::parse(q).expect(q),
        )
        .expect(q)
    };
    assert!(
        eval_s("tax_id = 9606 AND species = 'MOUSE'").is_empty(),
        "FROM structures tax_id = 9606 AND species = 'MOUSE' must be empty"
    );
    assert_eq!(
        eval_s("species != 'HUMAN'"),
        eval_s("NOT (species = 'HUMAN')"),
        "FROM structures species inline negation must equal NOT"
    );
    let pdb = eval_s("source = 'pdb'");
    for pred in ["len >= 1000", "species = 'HUMAN' AND len >= 50"] {
        let p_bm = eval_s(&format!("protein({pred})"));
        let cl_bm = eval_s(&format!("protein(clusters_of({pred}))"));
        assert!(
            p_bm.is_subset(&cl_bm),
            "FROM structures protein monotonicity violated for `{pred}`"
        );
        let root_p = eval_s(pred);
        let root_cl = eval_s(&format!("clusters_of({pred})"));
        assert!(
            root_p.is_subset(&root_cl),
            "FROM structures root clusters_of monotonicity violated for `{pred}`"
        );
        assert_eq!(
            eval_s(&format!("source = 'pdb' AND clusters_of({pred})")),
            &root_cl & &pdb,
            "FROM structures root clusters_of scope invariance violated for `{pred}`"
        );
    }
}

#[test]
fn test_dsl_algebra_bug_10_string_inset_wildcard_parity() {
    let fx = &*METAMORPHIC_FIXTURES;
    let eval_p3d = |q: &str, fp: FilterFloatPrecision| {
        fx.p3d_svc
            .evaluate_filter_expr_with_precision(&FilterExpr::parse(q).expect(q), fp)
            .expect(q)
    };
    let eval_ext = |q: &str, fp: FilterFloatPrecision| {
        fx.extremes_svc
            .evaluate_filter_expr_with_precision(&FilterExpr::parse(q).expect(q), fp)
            .expect(q)
    };

    // Bug #10: Singleton `IN` / `NOT IN` parity with `=` / `!=` across all string/wildcard fields
    for (field, val) in [
        ("ec", "*"),
        ("ec", "2.*"),
        ("gene", "*"),
        ("gene", "KIN%"),
        ("species", "*"),
        ("species", "HUMAN*"),
        ("accession", "*"),
        ("accession", "sp|P91*"),
        ("family", "*"),
        ("description", "*"),
    ] {
        let eq = eval_ext(
            &format!("{field} = '{val}'"),
            FilterFloatPrecision::Quantized,
        );
        let in1 = eval_ext(
            &format!("{field} IN ('{val}')"),
            FilterFloatPrecision::Quantized,
        );
        assert_eq!(
            eq, in1,
            "Bug #10: {field} IN ('{val}') != {field} = '{val}'"
        );

        let ne = eval_ext(
            &format!("{field} != '{val}'"),
            FilterFloatPrecision::Quantized,
        );
        let not_in1 = eval_ext(
            &format!("{field} NOT IN ('{val}')"),
            FilterFloatPrecision::Quantized,
        );
        assert_eq!(
            ne, not_in1,
            "Bug #10: {field} NOT IN ('{val}') != {field} != '{val}'"
        );
    }
    assert_eq!(
        eval_p3d("cofactor IN ('*')", FilterFloatPrecision::Quantized),
        eval_p3d("cofactor = '*'", FilterFloatPrecision::Quantized)
    );
    assert_eq!(
        eval_p3d("cofactor NOT IN ('*')", FilterFloatPrecision::Quantized),
        eval_p3d("cofactor != '*'", FilterFloatPrecision::Quantized)
    );
}

#[test]
fn test_dsl_ergonomics_abs_single_arg_and_select_hinge_demand_gating() {
    let fx = &*METAMORPHIC_FIXTURES;
    let eval_ext = |q: &str, fp: FilterFloatPrecision| {
        fx.extremes_svc
            .evaluate_filter_expr_with_precision(&FilterExpr::parse(q).expect(q), fp)
            .expect(q)
    };

    assert_eq!(
        eval_ext("ABS(charge) <= 2", FilterFloatPrecision::Quantized),
        eval_ext("ABS(charge - 0) <= 2", FilterFloatPrecision::Quantized)
    );
    assert_eq!(
        eval_ext("ABS(gravy) < 0.5", FilterFloatPrecision::Exact),
        eval_ext("ABS(gravy - 0.0) < 0.5", FilterFloatPrecision::Exact)
    );

    let catalog = VaultCatalog::new("p3d_fl", fx.p3d_svc.clone());
    let default_out = catalog
        .execute_query_statement(
            "FROM structures WHERE conformations >= 2 LIMIT 5",
            QueryStatementExecOptions::default(),
        )
        .expect("default structures query");
    let QueryStatementOutcome::Structures(default_rep) = default_out else {
        panic!("expected Structures");
    };
    assert!(!default_rep.chains.is_empty());
    assert!(
        default_rep
            .chains
            .iter()
            .all(|c| c.hinge_residues.is_none() && c.hinge_rmsd.is_none()),
        "default SELECT * without ORDER BY hinge_rmsd_desc must keep hinge fields None (zero cold pack I/O)"
    );

    let hinge_out = catalog
        .execute_query_statement(
            "FROM structures WHERE conformations >= 2 SELECT accession, hinge_residues, hinge_rmsd, conformations, helix_pct, sheet_pct, coil_pct",
            QueryStatementExecOptions::default(),
        )
        .expect("select hinge query");
    let QueryStatementOutcome::Structures(hinge_rep) = hinge_out else {
        panic!("expected Structures");
    };
    assert!(!hinge_rep.chains.is_empty());
    assert!(
        hinge_rep
            .chains
            .iter()
            .all(|c| c.hinge_residues.is_some() && c.hinge_rmsd.is_some()),
        "explicit SELECT hinge_residues, hinge_rmsd must populate both fields"
    );
    assert!(
        hinge_rep
            .chains
            .iter()
            .any(|c| c.hinge_rmsd.is_some_and(|r| r > 0.0)),
        "multi-conformer hinge chain should report positive hinge_rmsd"
    );

    // Single-conformer chains (conf_count < 2) MUST yield None for hinge_residues and hinge_rmsd
    // under both explicit SELECT and ORDER BY hinge_rmsd_desc (matching NULLS LAST semantics).
    for stmt in [
        "FROM structures WHERE conformations = 1 SELECT accession, hinge_residues, hinge_rmsd",
        "FROM structures WHERE conformations = 1 ORDER BY hinge_rmsd_desc LIMIT 5",
    ] {
        let out = catalog
            .execute_query_statement(stmt, QueryStatementExecOptions::default())
            .expect(stmt);
        let QueryStatementOutcome::Structures(rep) = out else {
            panic!("expected Structures for `{stmt}`");
        };
        assert!(!rep.chains.is_empty(), "expected single-conformer chains");
        assert!(
            rep.chains
                .iter()
                .all(|c| c.hinge_residues.is_none() && c.hinge_rmsd.is_none()),
            "single-conformer chains must have hinge_residues=None and hinge_rmsd=None for `{stmt}`"
        );
    }
}

#[test]
fn test_dsl_p3d_u16_scaled_inset_disjoint_and_de_morgan() {
    let fx = &*METAMORPHIC_FIXTURES;
    // Disjoint multi-value IN / NOT IN on u16-scaled 3D metrics (resolution, conformations)
    for (in_q, or_q, not_in_q, not_q) in [
        (
            "resolution IN (1.5, 3.0)",
            "resolution = 1.5 OR resolution = 3.0",
            "resolution NOT IN (1.5, 3.0)",
            "NOT (resolution IN (1.5, 3.0))",
        ),
        (
            "conformations IN (1, 3)",
            "conformations = 1 OR conformations = 3",
            "conformations NOT IN (1, 3)",
            "NOT (conformations IN (1, 3))",
        ),
    ] {
        let eval_c = |q: &str| {
            eval_p3d_chain_filter_expr(
                &fx.p3d_reader,
                &[&fx.p3d_svc],
                &FilterExpr::parse(q).expect(q),
            )
            .expect(q)
        };
        let bm_in = eval_c(in_q);
        let bm_or = eval_c(or_q);
        let bm_not_in = eval_c(not_in_q);
        let bm_not = eval_c(not_q);
        assert_eq!(bm_in, bm_or, "`{in_q}` must equal `{or_q}`");
        assert_eq!(bm_not_in, bm_not, "`{not_in_q}` must equal `{not_q}`");
        assert!(
            (&bm_in & &bm_not_in).is_empty(),
            "`{in_q}` AND `{not_in_q}` must be disjoint"
        );
    }
}

#[test]
fn test_zero_epsilon_f32_trichotomy_and_hinge_null_semantics() {
    let fx = &*METAMORPHIC_FIXTURES;

    // 1. Strict IEEE-754 total-order trichotomy (`INV-DSL-F32-EXACT-ORDER-4`) in both Quantized & Exact
    for fp in [FilterFloatPrecision::Quantized, FilterFloatPrecision::Exact] {
        let opt_cfg =
            OptimizerConfig::for_vault(fx.extremes_svc.reader().has_curated_signal_peptide(), fp);
        let eval_fp = |q: &str| {
            let expr = FilterExpr::parse(q).unwrap();
            let opt = optimize_filter_expr_with_config(&expr, opt_cfg);
            let bm = DslEval::new(&fx.extremes_svc, EvalContext::new(fp))
                .evaluate_filter_expr(&opt.expr)
                .unwrap();
            (opt.expr, bm)
        };

        for c in ["0.000005", "0.877005", "0.0", "-0.48"] {
            let (opt_disjoint, bm_disjoint) = eval_fp(&format!("gravy < {c} AND gravy >= {c}"));
            assert_eq!(
                opt_disjoint,
                FilterExpr::Empty,
                "gravy < {c} AND gravy >= {c} must fold to Empty under {fp:?}"
            );
            assert!(bm_disjoint.is_empty());

            let (opt_lt_eq, bm_lt_eq) = eval_fp(&format!("gravy < {c} AND gravy = {c}"));
            assert_eq!(opt_lt_eq, FilterExpr::Empty);
            assert!(bm_lt_eq.is_empty());

            let (_, bm_not_lt) = eval_fp(&format!("NOT (gravy < {c})"));
            let (_, bm_ge) = eval_fp(&format!("gravy >= {c}"));
            assert_eq!(
                bm_not_lt, bm_ge,
                "NOT (gravy < {c}) == gravy >= {c} ({fp:?})"
            );

            let (_, bm_union) = eval_fp(&format!("gravy < {c} OR gravy = {c}"));
            let (_, bm_le) = eval_fp(&format!("gravy <= {c}"));
            assert_eq!(
                bm_union, bm_le,
                "(gravy < {c} OR gravy = {c}) == gravy <= {c} ({fp:?})"
            );
        }
    }

    // 2. `hinge_rmsd` / `hinge_residues` NULL-vs-0 filter parity & optimizer NULL safety (`INV-P3D-HINGE-NULL-PARITY-7`)
    let p3d = &fx.p3d_reader;
    let svcs = [&fx.p3d_svc];
    let eval_c =
        |q: &str| eval_p3d_chain_filter_expr(p3d, &svcs, &FilterExpr::parse(q).unwrap()).unwrap();

    let multi_conf = eval_c("conformations >= 2");
    let single_conf = eval_c("conformations = 1");
    assert!(
        !single_conf.is_empty(),
        "fixture must include single-conformer chains"
    );

    // `hinge_rmsd = 0` must NEVER match single-conformer chains
    let h_zero = eval_c("hinge_rmsd = 0");
    assert!((&h_zero & &single_conf).is_empty());
    assert!(h_zero.is_subset(&multi_conf));

    // `ABS(hinge_rmsd) >= 0` == `conformations >= 2`
    assert_eq!(eval_c("ABS(hinge_rmsd) >= 0"), multi_conf);
    assert_eq!(eval_c("ABS(hinge_residues) >= 0"), multi_conf);

    // Inline negation matches outer NOT (and includes single-conformer NULL chains)
    assert_eq!(eval_c("hinge_rmsd != 0"), eval_c("NOT (hinge_rmsd = 0)"));
    assert!(single_conf.is_subset(&eval_c("hinge_rmsd != 0")));

    // Optimizer must NOT fold `hinge_rmsd NOT BETWEEN 0 AND 1000` to Empty!
    let not_between_expr = FilterExpr::parse("hinge_rmsd NOT BETWEEN 0 AND 1000").unwrap();
    let p3d_opt = optimize_filter_expr_with_config(
        &not_between_expr,
        OptimizerConfig::for_p3d_chain(FilterFloatPrecision::Quantized),
    );
    assert_ne!(
        p3d_opt.expr,
        FilterExpr::Empty,
        "hinge_rmsd NOT BETWEEN 0 AND 1000 must never fold to Empty"
    );
    assert_eq!(
        eval_c("hinge_rmsd NOT BETWEEN 0 AND 1000"),
        eval_c("NOT (hinge_rmsd BETWEEN 0 AND 1000)")
    );
    assert!(single_conf.is_subset(&eval_c("hinge_rmsd NOT BETWEEN 0 AND 1000")));

    // Positive `hinge_rmsd = 0 AND conformations = 1` folds to Empty in P3dChain scope
    let contra_expr = FilterExpr::parse("hinge_rmsd = 0 AND conformations = 1").unwrap();
    let contra_opt = optimize_filter_expr_with_config(
        &contra_expr,
        OptimizerConfig::for_p3d_chain(FilterFloatPrecision::Quantized),
    );
    assert_eq!(contra_opt.expr, FilterExpr::Empty);
}

fn make_unassigned_singleton_cluster(
    acc: &str,
    desc: &str,
    tax_id: Option<u32>,
    seq: &str,
    termini: pvault_core::types::SequenceTermini,
) -> pvault_storage::writer::IngestCluster {
    use pvault_core::types::{EntropyBin, Residue, TaxId};
    use pvault_storage::writer::{IngestCluster, IngestMember};

    let residues: Vec<Residue> = seq.bytes().filter_map(Residue::from_ascii).collect();
    let len = u16::try_from(residues.len()).expect("len fits u16");
    let member = IngestMember::centroid(
        acc.to_owned(),
        desc.to_owned(),
        tax_id.and_then(TaxId::new),
        len,
    )
    .with_termini(termini);
    IngestCluster {
        family_accession: String::new(),
        family_id_name: String::new(),
        col_entropy_bins: vec![EntropyBin::Conserved; residues.len()],
        centroid: residues,
        members: vec![member],
    }
}

fn build_audit_local_vault(
    dir: &std::path::Path,
) -> anyhow::Result<(
    Arc<pvault_storage::reader::VaultReader<pvault_storage::backend::LocalMmapStorage>>,
    VaultService<pvault_storage::backend::LocalMmapStorage>,
)> {
    use pvault_core::types::{SequenceTermini, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;

    let vpath = dir.join("audit_local.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    for (acc, desc, seq, term) in [
        (
            "CC21_TEST",
            "protein kinase A coiled coil",
            "LEELKEKLEELKEKLEELKEK",
            SequenceTermini::BOTH_INTACT,
        ),
        (
            "CC25_TEST",
            "tyrosinekinase short coil",
            "LEELKEKLEELKEKLEELKEKAAAA",
            SequenceTermini::BOTH_INTACT,
        ),
        (
            "CC43_TEST",
            "double_coil_43",
            "LEELKEKLEELKEKLEELKEKPLEELKEKLEELKEKLEELKEK",
            SequenceTermini::BOTH_INTACT,
        ),
        (
            "CC50_TEST",
            "double_coil_50",
            "LEELKEKLEELKEKLEELKEKPLEELKEKLEELKEKLEELKEKAAAAAAA",
            SequenceTermini::BOTH_INTACT,
        ),
        (
            "GLOB25_TEST",
            "globular_no_spaces",
            "ACDEFGHIKLMNPQRSTVWYACDEF",
            SequenceTermini::BOTH_INTACT,
        ),
        (
            "CTRUNC19_TEST",
            "Short C-truncated (Fragment)",
            "MAAAAAAAAAAAAAAAAAA",
            SequenceTermini::INTACT_N,
        ),
        (
            "NTRUNC19_TEST",
            "Short N-truncated (Fragment)",
            "AAAAAAAAAAAAAAAAAAA",
            SequenceTermini::INTACT_C,
        ),
        (
            "NTRUNC19_HIS_TEST",
            "Short_Ntrunc_His",
            "HHHHHHAAAAAAAAAAAAA",
            SequenceTermini::INTACT_C,
        ),
    ] {
        vw.add_cluster(make_unassigned_singleton_cluster(
            acc,
            desc,
            Some(9606),
            seq,
            term,
        ))?;
    }
    vw.finish(&vpath)?;
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vpath)?)?);
    let svc = VaultService::new(Arc::clone(&reader));
    Ok((reader, svc))
}

#[test]
fn test_dsl_audit_h1_coiled_coils_and_h3_vault_family_nullability() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let (reader, svc) = build_audit_local_vault(tmp.path())?;
    let total_seqs = reader.index_view().header().num_seqs;
    assert_eq!(total_seqs, 8);

    let eval_v = |q: &str| -> RoaringBitmap {
        svc.evaluate_filter_expr(&FilterExpr::parse(q).expect(q))
            .expect(q)
    };

    // --- H1: Coiled-coil lower bound `22*k - 1` ---
    let cc_zero = eval_v("coiled_coils = 0");
    let cc_ge1 = eval_v("coiled_coils >= 1");
    assert_eq!(
        cc_zero.len() + cc_ge1.len(),
        total_seqs,
        "eval(coiled_coils = 0) + eval(coiled_coils >= 1) must partition full vault"
    );
    assert!(cc_zero.is_disjoint(&cc_ge1));

    let cc_short_k1 = eval_v("len BETWEEN 21 AND 27 AND coiled_coils >= 1");
    assert_eq!(
        cc_short_k1.len(),
        2,
        "both 21-aa and 25-aa coiled coils must match under len BETWEEN 21 AND 27 AND coiled_coils >= 1"
    );
    let cc_short_k2 = eval_v("len BETWEEN 43 AND 55 AND coiled_coils >= 2");
    assert_eq!(
        cc_short_k2.len(),
        2,
        "both 43-aa and 50-aa double coiled coils must match under len BETWEEN 43 AND 55 AND coiled_coils >= 2"
    );

    // --- H3 (VaultSeq): Out-of-band `family_id` nullability ---
    // FASTA vault has zero family assignments (`family_id == NULL` for all 7 rows).
    for q in [
        "family_id NOT BETWEEN 0 AND 4294967294",
        "family_id NOT BETWEEN 0 AND 4294967295",
        "family_id != 4294967295 AND family_id NOT BETWEEN 0 AND 4294967294",
    ] {
        let parsed = FilterExpr::parse(q)?;
        let opt = optimize_filter_expr_with_config(
            &parsed,
            OptimizerConfig::for_vault(false, FilterFloatPrecision::Quantized),
        );
        assert_ne!(
            opt.expr,
            FilterExpr::Empty,
            "`{q}` must never fold to Empty on nullable family_id"
        );
        assert_eq!(
            eval_v(q).len(),
            total_seqs,
            "`{q}` must match all unassigned-family rows"
        );
    }
    for contra in [
        "family_id = 4294967295",
        "family_id = 0 AND family_id NOT BETWEEN 0 AND 4294967294",
        "family_id NOT BETWEEN 0 AND 4294967294 AND family_id = 0",
    ] {
        let parsed = FilterExpr::parse(contra)?;
        let opt = optimize_filter_expr_with_config(
            &parsed,
            OptimizerConfig::for_vault(false, FilterFloatPrecision::Quantized),
        );
        assert_eq!(
            opt.expr,
            FilterExpr::Empty,
            "positive-contradictory `{contra}` must fold to Empty"
        );
        assert!(eval_v(contra).is_empty());
    }
    Ok(())
}

#[test]
fn test_dsl_audit_h5_termini_and_h7_quoted_whitespace() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let (_reader, svc) = build_audit_local_vault(tmp.path())?;
    let eval_v = |q: &str| -> RoaringBitmap {
        svc.evaluate_filter_expr(&FilterExpr::parse(q).expect(q))
            .expect(q)
    };

    // --- H5: Terminus-intactness gating in n_term_charge & c_term_charge on truncated 19-aa fragments ---
    let ctrunc_bm = eval_v("accession = 'CTRUNC19_TEST'");
    assert_eq!(ctrunc_bm.len(), 1);
    assert_eq!(
        eval_v(
            "accession = 'CTRUNC19_TEST' AND has_intact_n_term = true AND has_intact_c_term = false"
        ),
        ctrunc_bm
    );
    // Under BjellqvistPi-v2 (`Met1` pKa_N = 7.00), intact N-term without C-term yields +0.2847
    // (>= 0.25), whereas intact C-term would drop it to -0.715 and missing N-term would be 0.0.
    assert_eq!(
        eval_v("accession = 'CTRUNC19_TEST' AND n_term_charge(18) >= 0.25"),
        ctrunc_bm
    );
    assert_eq!(
        eval_v("accession = 'CTRUNC19_TEST' AND n_term_charge(19) >= 0.25"),
        ctrunc_bm
    );

    let ntrunc_bm = eval_v("accession = 'NTRUNC19_TEST'");
    assert_eq!(ntrunc_bm.len(), 1);
    assert_eq!(
        eval_v(
            "accession = 'NTRUNC19_TEST' AND has_intact_n_term = false AND has_intact_c_term = true"
        ),
        ntrunc_bm
    );
    assert_eq!(
        eval_v("accession = 'NTRUNC19_TEST' AND c_term_charge(18) <= -0.9"),
        ntrunc_bm
    );
    assert_eq!(
        eval_v("accession = 'NTRUNC19_TEST' AND c_term_charge(19) <= -0.9"),
        ntrunc_bm
    );

    // SoA prefilter soundness (`push_terminal_window_soa_bounds`) with `len <= 19` in both
    // `Quantized` and `Exact` precision modes on short truncated fragments where `W >= max_l`.
    let ntrunc_his_bm = eval_v("accession = 'NTRUNC19_HIS_TEST'");
    assert_eq!(ntrunc_his_bm.len(), 1);
    for fp in [FilterFloatPrecision::Quantized, FilterFloatPrecision::Exact] {
        let eval_fp = |q: &str| -> RoaringBitmap {
            svc.evaluate_filter_expr_with_precision(&FilterExpr::parse(q).expect(q), fp)
                .expect(q)
        };
        let len_le19 = eval_fp("len <= 19");
        let nterm_fused = eval_fp("len <= 19 AND n_term_charge(19) >= 0.25");
        let nterm_unfused = &len_le19 & &eval_fp("n_term_charge(19) >= 0.25");
        assert_eq!(nterm_fused, nterm_unfused, "NTerm SoA parity ({fp:?})");
        assert!(
            ctrunc_bm.is_subset(&nterm_fused),
            "CTRUNC19_TEST must not be pruned by SoA charge bound ({fp:?})"
        );
        let cterm_fused = eval_fp("len <= 19 AND c_term_charge(19) <= -0.75");
        let cterm_unfused = &len_le19 & &eval_fp("c_term_charge(19) <= -0.75");
        assert_eq!(cterm_fused, cterm_unfused, "CTerm SoA parity ({fp:?})");
        assert!(
            ntrunc_his_bm.is_subset(&cterm_fused),
            "NTRUNC19_HIS_TEST must not be pruned by SoA charge bound ({fp:?})"
        );
    }

    // --- H7: Whitespace preservation in quoted string literals ---
    let kinase_broad = eval_v("description ~= 'kinase'");
    let kinase_spaced = eval_v("description ~= ' kinase '");
    assert_eq!(kinase_broad.len(), 2);
    assert_eq!(kinase_spaced.len(), 1);
    assert!(kinase_spaced.is_subset(&kinase_broad));
    let has_space = eval_v("description ~= ' '");
    assert!(has_space.contains(kinase_spaced.min().expect("hit")));
    let no_space = eval_v("accession = 'GLOB25_TEST'");
    assert!(has_space.is_disjoint(&no_space));
    Ok(())
}

#[test]
fn test_dsl_audit_h3_p3d_orphan_negated_relational() -> anyhow::Result<()> {
    use pvault_core::types::{CanonicalSpan0, Residue, StructureSource, TaxId};
    use pvault_storage::p3d::{P3dChainInput, StructureVaultReader, StructureVaultWriter};

    let tmp = tempfile::tempdir()?;
    let (reader, _svc) = build_audit_local_vault(tmp.path())?;

    // H3 (P3dChain): Negated relational predicates on FROM structures with orphan chains
    let p3d_path = tmp.path().join("orphan_h3.p3d");
    let mut pw = StructureVaultWriter::new().with_spool_dir(tmp.path());
    let residues: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()];
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&residues, &angles);
    let states_3di = pvault_3d::state3di::extract_3di_sequence(&atoms);
    let state0_frame =
        pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None)?;
    for acc in ["ORPHAN_CHAIN_1", "CC21_TEST"] {
        pw.add_chain(P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: None,
            description: format!("Chain {acc}"),
            tax_id: TaxId::new(9606),
            span: CanonicalSpan0::from_raw(0, 20).expect("span"),
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            col0_quality_q: 90,
            col1_worst_quality_q: 85,
            residues: residues.clone(),
            states_3di: states_3di.clone(),
            state0_frame: state0_frame.clone(),
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })?;
    }
    pw.finish(&p3d_path)?;
    let p3d = Arc::new(StructureVaultReader::open_path(&p3d_path)?);
    let svc_joined = VaultService::new(Arc::clone(&reader)).with_structure_vault(Arc::clone(&p3d));
    svc_joined.rebuild_and_save_p3d_join_sidecar()?;
    svc_joined.load_prebuilt_p3d_join_sidecar()?;
    let rel = [&svc_joined];
    for (neg_between, not_between) in [
        (
            "centroid_len NOT BETWEEN 0 AND 65535",
            "NOT (centroid_len BETWEEN 0 AND 65535)",
        ),
        (
            "cluster_size NOT BETWEEN 1 AND 4294967295",
            "NOT (cluster_size BETWEEN 1 AND 4294967295)",
        ),
        (
            "cluster_id NOT BETWEEN 0 AND 4294967294",
            "NOT (cluster_id BETWEEN 0 AND 4294967294)",
        ),
        (
            "seq_id NOT BETWEEN 0 AND 4294967294",
            "NOT (seq_id BETWEEN 0 AND 4294967294)",
        ),
        (
            "family_id NOT BETWEEN 0 AND 4294967294",
            "NOT (family_id BETWEEN 0 AND 4294967294)",
        ),
        (
            "conserved_pct NOT BETWEEN 0 AND 100",
            "NOT (conserved_pct BETWEEN 0 AND 100)",
        ),
    ] {
        let a = eval_p3d_chain_filter_expr(&p3d, &rel, &FilterExpr::parse(neg_between)?)?;
        let b = eval_p3d_chain_filter_expr(&p3d, &rel, &FilterExpr::parse(not_between)?)?;
        assert_eq!(a, b, "P3dChain De Morgan mismatch for `{neg_between}`");
        assert!(
            !a.is_empty(),
            "orphan chain must match `{neg_between}` on FROM structures"
        );
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::default())]

    #[test]
    fn proptest_string_dsl_metamorphic_laws_1d_extremes(
        a in arb_1d_dsl_expr(),
        b in arb_1d_dsl_leaf(),
    ) {
        let fx = &*METAMORPHIC_FIXTURES;
        assert_metamorphic_laws(&fx.extremes_svc, &fx.extremes_u, &a, &b)?;
    }

    #[test]
    fn proptest_string_dsl_metamorphic_laws_p3d_and_pdom(
        a_p3d in arb_p3d_dsl_leaf(),
        b_p3d in arb_p3d_dsl_leaf(),
        a_pdom in arb_pdom_dsl_leaf(),
        b_pdom in arb_pdom_dsl_leaf(),
    ) {
        let fx = &*METAMORPHIC_FIXTURES;
        assert_metamorphic_laws(&fx.p3d_svc, &fx.p3d_u, &a_p3d, &b_p3d)?;
        assert_metamorphic_laws(&fx.pdom_svc, &fx.pdom_u, &a_pdom, &b_pdom)?;
    }

    #[test]
    fn proptest_query_statement_roundtrip_parse(stmt_str in arb_query_statement_string()) {
        let parsed = QueryStatement::parse(&stmt_str)
            .unwrap_or_else(|e| panic!("QueryStatement::parse failed on `{stmt_str}`: {e}"));
        if matches!(parsed.from, crate::dsl::QueryFromTarget::Structures) {
            let fx = &*METAMORPHIC_FIXTURES;
            let _ = eval_p3d_chain_filter_expr(&fx.p3d_reader, &[&fx.p3d_svc], &parsed.where_expr)
                .expect("structures QueryStatement where_expr must evaluate cleanly");
        }
    }

    #[test]
    fn proptest_arbitrary_utf8_no_panic_parser_and_eval(raw in arb_adversarial_utf8_string(48)) {
        // 1. Raw arbitrary UTF-8 into FilterExpr::parse and QueryStatement::parse must never panic
        let _ = FilterExpr::parse(&raw);
        let _ = QueryStatement::parse(&raw);

        // 2. Quoted/escaped arbitrary UTF-8 across every string/motif/triad/arch field -> full eval must never panic
        let escaped = raw.replace('\\', "\\\\").replace('\'', "\\'");
        let fx = &*METAMORPHIC_FIXTURES;
        for field in [
            "gene",
            "species",
            "ec",
            "description",
            "family",
            "accession",
            "motif",
            "motif_3di",
            "triad",
            "arch",
            "cofactor",
            "source",
            "license",
            "clade",
            "location",
            "tier",
        ] {
            for op in ["=", "^=", "~=", "LIKE"] {
                let q = format!("{field} {op} '{escaped}'");
                if let Ok(expr) = FilterExpr::parse(&q) {
                    let spec = MetadataFilterSpec::new(expr);
                    let _ = fx.extremes_svc.filter_metadata(&spec);
                    let _ = fx.p3d_svc.filter_metadata(&spec);
                    let _ = fx.pdom_svc.filter_metadata(&spec);
                }
            }
        }
    }
}
