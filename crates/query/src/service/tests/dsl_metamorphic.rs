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

use crate::dsl::eval::DslEval;
use crate::dsl::{
    FilterExpr, MetadataFilterSpec, QueryStatement, optimize_filter_expr_with_curated_sp,
};
use crate::service::{VaultService, eval_p3d_chain_filter_expr};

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
        "ABS(charge - 0) >= 10",
        "ABS(charge - 0) > 100",
        "ABS(charge - 0) = 0",
        "ABS(charge - 0) != 0",
        "ABS(charge - 0) < -1e-2",
        "ABS(pi - 7.0) <= 2.5",
        "tax_id NOT IN 1..20000",
        "len NOT IN 10..200",
        "pe != 1",
        "gene LIKE 'KIN%'",
        "gene ILIKE 'fmn%'",
        "gene ENDS_WITH '1'",
        "accession = 'sp|P91*'",
        "description ^= 'Multi'",
        "description ~= 'α-subunit'",
        "description !~= '€'",
        "ec = '2.*.*'",
        "ec ^= '2.7'",
        "ec = '1.1.1.1'",
        "species = 'sapiens'",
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
        "cofactor = 'ZN'",
        "plddt >= 85",
        "resolution <= 2.0",
        "triad = 'C#1-C#2:1.0..25.0'",
        "triad = 'Ser1-His2:1.0..25.0'",
        "triad != 'C#1-C#2:1.0..25.0'",
        "chain(source = 'pdb' AND resolution <= 2.0 AND len <= 350)",
        "chain(motif = '(CK){2}' AND cofactor = 'ZN')",
        "chain(plddt >= 90)",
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
    let curated_sp = svc.reader().has_curated_signal_peptide();
    let eval_checked = |raw: &str| -> Result<RoaringBitmap, TestCaseError> {
        let expr = FilterExpr::parse(raw)
            .unwrap_or_else(|e| panic!("generated DSL must parse `{raw}`: {e}"));
        let unopt = DslEval::new(svc)
            .evaluate_filter_expr_unoptimized(&expr)
            .unwrap_or_else(|e| panic!("unoptimized eval `{raw}` failed: {e}"));
        let opt_plan = optimize_filter_expr_with_curated_sp(&expr, curated_sp);
        let opt = DslEval::new(svc)
            .evaluate_filter_expr(&opt_plan.expr)
            .unwrap_or_else(|e| panic!("optimized eval `{raw}` failed: {e}"));
        prop_assert_eq!(
            &unopt,
            &opt,
            "optimizer invariance violated for `{}` (opt={:?})",
            raw,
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
        "Excluded Middle union failed for `{}`",
        a_str
    );
    prop_assert!(
        (&bm_a & &bm_not_a).is_empty(),
        "Excluded Middle intersection failed for `{}`",
        a_str
    );

    // 2. Double Negation: NOT (NOT A) == A
    prop_assert_eq!(
        &bm_not_not_a,
        &bm_a,
        "Double Negation failed for `{}`",
        a_str
    );

    // 3. De Morgan: NOT (A AND B) == NOT A OR NOT B, and NOT (A OR B) == NOT A AND NOT B
    let dm_and_lhs = eval_checked(&format!("NOT (({a_str}) AND ({b_str}))"))?;
    let dm_and_rhs = eval_checked(&format!("(NOT ({a_str})) OR (NOT ({b_str}))"))?;
    prop_assert_eq!(
        dm_and_lhs,
        dm_and_rhs,
        "De Morgan AND failed for A=`{}`, B=`{}`",
        a_str,
        b_str
    );
    let dm_or_lhs = eval_checked(&format!("NOT (({a_str}) OR ({b_str}))"))?;
    let dm_or_rhs = eval_checked(&format!("(NOT ({a_str})) AND (NOT ({b_str}))"))?;
    prop_assert_eq!(
        dm_or_lhs,
        dm_or_rhs,
        "De Morgan OR failed for A=`{}`, B=`{}`",
        a_str,
        b_str
    );

    // 4. Union Bound & Identity: |A OR B| <= |A| + |B| and A AND (B OR seq_id = 999999999) == A AND B
    let bm_or = eval_checked(&format!("({a_str}) OR ({b_str})"))?;
    prop_assert!(
        bm_or.len() <= bm_a.len() + bm_b.len(),
        "Union bound violated for A=`{}`, B=`{}`",
        a_str,
        b_str
    );
    let bm_and = eval_checked(&format!("({a_str}) AND ({b_str})"))?;
    let bm_and_id = eval_checked(&format!("({a_str}) AND (({b_str}) OR seq_id = 999999999)"))?;
    prop_assert_eq!(
        bm_and_id,
        bm_and,
        "OR-identity violated for A=`{}`, B=`{}`",
        a_str,
        b_str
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
        let where_clause = if f.contains("structures") || f.contains("p3d") {
            "protein(len >= 50) AND source = 'pdb'".to_owned()
        } else {
            w
        };
        format!("{f} WHERE {where_clause}{o}{l}{p}{s}")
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

    // 5. Unquoted clause keywords as RHS values in QueryStatement
    for q in [
        "FROM sprot2503 WHERE gene = limit LIMIT 5",
        "FROM sprot2503 WHERE gene = order ORDER BY len_asc LIMIT 5",
        "FROM sprot2503 WHERE gene = precision PRECISION EXACT LIMIT 5",
        "FROM sprot2503 WHERE gene = select SELECT accession, len",
    ] {
        let stmt = QueryStatement::parse(q).unwrap_or_else(|e| panic!("failed `{q}`: {e}"));
        assert_eq!(stmt.limit.or(Some(5)), Some(5));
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
