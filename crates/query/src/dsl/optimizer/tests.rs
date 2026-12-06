use super::*;
use crate::dsl::ast::{
    CompOp, ConformationFilter, NumericPredicate, PredicatePolarity, Structure3dMetric,
};
use pvault_core::biophysics::BiophysicsMetric;

#[test]
fn test_optimizer_contradictions_and_interval_merging() {
    for q in [
        "len >= 300 AND len <= 200",
        "len = 150 AND len != 150",
        "len != 150 AND len = 150",
        "len NOT BETWEEN 100 AND 200 AND len = 150",
        "is_centroid = true AND len != 100 AND centroid_len = 100",
        "cluster_size >= 10 AND cluster_size < 5",
        "tax_id = 9606 AND tax_id = 10090",
        "is_centroid = true AND is_centroid = false",
        "has_3d = true AND has_3d = false",
        "has_3d = false AND plddt >= 80",
        "plddt >= 80 AND has_3d = false",
        "source = 'pdb' AND has_3d = false",
        "motif_3di = 'A-C-D-E-F' AND has_3d = false",
        "cys = 0 AND motif = 'C-x(2,4)-C-x(12)-H-x(3,5)-H'",
        "pro = 0 AND motif = 'P-x(2)-P'",
        "len <= 10 AND motif = 'C-x(2,4)-C-x(12)-H-x(3,5)-H'",
        "is_centroid = true AND pct_id < 90",
        "chain(hinge_residues >= 5 AND conformations = 1)",
        "chain(hinge_rmsd >= 2.0 AND conformations < 2)",
        "pi > 14.5",
        "gravy > 5.0",
        "seq_entropy > 4.5",
    ] {
        let expr = FilterExpr::parse(q).unwrap_or_else(|e| panic!("parse '{q}': {e}"));
        let plan = optimize_filter_expr(&expr);
        assert!(
            plan.short_circuited_empty && plan.expr.is_empty(),
            "expected '{q}' to optimize to Empty, got {:?}",
            plan.expr
        );
    }

    // Nullable/partial 3D metrics like `resolution >= 0.01` must NOT be elided to `has_3d = true`
    // because computational models in `.p3d` have `resolution_hundredths == 0` and return false.
    let res_expr = FilterExpr::parse("resolution >= 0.01").unwrap();
    let res_plan = optimize_filter_expr(&res_expr);
    assert!(
        matches!(
            res_plan.expr,
            FilterExpr::Pred(FieldPredicate::Structure3d {
                metric: Structure3dMetric::Resolution,
                ..
            })
        ),
        "expected resolution >= 0.01 to preserve Structure3d predicate, got {:?}",
        res_plan.expr
    );

    // Verify interval merging on `len`
    let expr = FilterExpr::parse("len >= 100 AND len >= 200 AND len <= 500 AND len <= 400")
        .expect("valid len conjunction");
    let plan = optimize_filter_expr(&expr);
    assert!(!plan.short_circuited_empty);
    assert_eq!(plan.inferred_len_bounds, SeqLenInterval::try_new(200, 400));
    assert_eq!(
        plan.expr,
        FilterExpr::Pred(FieldPredicate::SeqLen(NumericPredicate::between(
            200,
            400,
            PredicatePolarity::Positive,
        )))
    );
}

#[test]
fn test_pure_centroid_motif_omits_synthetic_len_preds() {
    let expr = FilterExpr::parse("is_centroid = true AND motif = 'C-x(2)-C'").unwrap();
    let plan = optimize_filter_expr(&expr);
    assert!(!plan.short_circuited_empty);
    assert_eq!(
        plan.inferred_len_bounds,
        SeqLenInterval::try_new(4, u16::MAX)
    );
    let FilterExpr::And(items) = &plan.expr else {
        panic!("expected And in plan.expr, got {:?}", plan.expr);
    };
    assert_eq!(
        items.len(),
        2,
        "expected only IsCentroid and PrositeMotif without synthetic SeqLen/CentroidLen, got {items:?}"
    );
    assert!(
        !items.iter().any(|e| matches!(
            e,
            FilterExpr::Pred(FieldPredicate::SeqLen(_) | FieldPredicate::CentroidLen(_))
        )),
        "unexpected synthetic length predicate in {items:?}"
    );
}

#[test]
fn test_optimizer_asymmetric_de_morgan_and_totality_guard() {
    // NOT (A OR B) -> (NOT A) AND (NOT B) with total leaf inversion on `len` and `has_3d`
    let expr = FilterExpr::parse("NOT (len < 100 OR has_3d = false)").unwrap();
    let plan = optimize_filter_expr(&expr);
    assert_eq!(
        plan.expr,
        FilterExpr::And(vec![
            FilterExpr::Pred(FieldPredicate::SeqLen(NumericPredicate::compare(
                CompOp::Ge,
                100
            ))),
            FilterExpr::Pred(FieldPredicate::Has3d(crate::dsl::Polarized::positive(
                ConformationFilter::With3dEnsemble
            ),)),
        ])
    );

    // Multi-conjunct NOT (A AND B) is preserved as Not(And(...)) so fused AND runs first!
    let expr_not_and = FilterExpr::parse("NOT (tax_id = 9606 AND motif = 'C-x(2)-C')").unwrap();
    let plan_not_and = optimize_filter_expr(&expr_not_and);
    assert!(
        matches!(plan_not_and.expr, FilterExpr::Not(ref inner) if matches!(**inner, FilterExpr::And(_))),
        "expected Not(And(...)) to be preserved, got {:?}",
        plan_not_and.expr
    );

    // Partial/nullable fields (`tax_id`, `family_id`) and multi-chain `.p3d` fields (`plddt`)
    // MUST NOT be leaf-inverted by `NOT` (`INV-OPT-NNF-TOTAL-INVERSION`).
    for non_total in [
        "NOT (tax_id = 9606)",
        "NOT (family_id = 1)",
        "NOT (plddt >= 80)",
    ] {
        let e = FilterExpr::parse(non_total).unwrap();
        let p = optimize_filter_expr(&e);
        assert!(
            matches!(p.expr, FilterExpr::Not(_)),
            "expected '{non_total}' to preserve outer FilterExpr::Not, got {:?}",
            p.expr
        );
    }
}

#[test]
fn test_optimizer_mw_and_or_factoring() {
    let mw_expr = FilterExpr::parse("mw BETWEEN 20000 AND 30000").unwrap();
    let exact_plan = optimize_filter_expr(&mw_expr);

    // `mw` injects `SeqLen` bounds unconditionally.
    let FilterExpr::And(exact_items) = exact_plan.expr else {
        panic!("expected And in exact_plan");
    };
    assert!(
        exact_items
            .iter()
            .any(|e| matches!(e, FilterExpr::Pred(FieldPredicate::SeqLen(_))))
    );

    // Common-conjunct OR factoring: `(tax_id = 9606 AND len >= 100) OR (tax_id = 9606 AND len <= 50)`
    let or_expr =
        FilterExpr::parse("(tax_id = 9606 AND len >= 100) OR (tax_id = 9606 AND len <= 50)")
            .unwrap();
    let factored = optimize_filter_expr(&or_expr);
    let FilterExpr::And(top_and) = factored.expr else {
        panic!(
            "expected factored And at top level, got {:?}",
            factored.expr
        );
    };
    assert_eq!(top_and.len(), 2);
    assert!(
        top_and
            .iter()
            .any(|e| matches!(e, FilterExpr::Pred(FieldPredicate::TaxId(_))))
    );
    assert!(top_and.iter().any(|e| matches!(e, FilterExpr::Or(_))));

    // Pre-optimization OR factoring across cross-tier `mw -> len` tightening (`INV-OPT-OR-COMMON-FACTOR`):
    // Without pre-optimization factoring, Branch 0 would merge `len >= 100` into `len >= 253`
    // (inferred from `mw >= 50000`), destroying syntactic equality with `len >= 100` in Branch 1.
    let mw_or_expr =
        FilterExpr::parse("(len >= 100 AND mw >= 50000) OR (len >= 100 AND pi <= 5.0)").unwrap();
    let mw_factored = optimize_filter_expr(&mw_or_expr);
    assert_eq!(
        mw_factored.inferred_len_bounds,
        SeqLenInterval::try_new(100, u16::MAX)
    );
    let FilterExpr::And(mw_top_and) = mw_factored.expr else {
        panic!(
            "expected factored And for mw_or_expr, got {:?}",
            mw_factored.expr
        );
    };
    assert!(
        mw_top_and.contains(&FilterExpr::Pred(FieldPredicate::SeqLen(
            NumericPredicate::compare(CompOp::Ge, 100)
        )))
    );
    assert!(mw_top_and.iter().any(|e| matches!(e, FilterExpr::Or(_))));

    // Post-optimization OR factoring after branch-local `len` interval merging:
    let merged_or_expr = FilterExpr::parse(
        "(len >= 100 AND len <= 200 AND cys = 0) OR (len BETWEEN 100 AND 200 AND pi <= 5.0)",
    )
    .unwrap();
    let merged_factored = optimize_filter_expr(&merged_or_expr);
    assert_eq!(
        merged_factored.inferred_len_bounds,
        SeqLenInterval::try_new(100, 200)
    );
    let FilterExpr::And(merged_top_and) = merged_factored.expr else {
        panic!(
            "expected factored And for merged_or_expr, got {:?}",
            merged_factored.expr
        );
    };
    assert!(
        merged_top_and.contains(&FilterExpr::Pred(FieldPredicate::SeqLen(
            NumericPredicate::between(100, 200, PredicatePolarity::Positive)
        )))
    );

    // Disjunctive `SeqLenInterval` bounding-hull hoisting across distinct branch intervals:
    let hull_or_expr = FilterExpr::parse(
        "(len BETWEEN 100 AND 150 AND cys = 0) OR (len BETWEEN 180 AND 220 AND pi <= 5.0)",
    )
    .unwrap();
    let hull_plan = optimize_filter_expr(&hull_or_expr);
    assert_eq!(
        hull_plan.inferred_len_bounds,
        SeqLenInterval::try_new(100, 220)
    );
    let FilterExpr::And(hull_top_and) = hull_plan.expr else {
        panic!(
            "expected hoisted hull And at top level, got {:?}",
            hull_plan.expr
        );
    };
    assert!(
        hull_top_and.contains(&FilterExpr::Pred(FieldPredicate::SeqLen(
            NumericPredicate::between(100, 220, PredicatePolarity::Positive)
        )))
    );
}

#[test]
fn test_rm79_motif_biophysics_contradictions_and_both_termini_len() {
    for q in [
        "motif = '<M-x(10,20)-K>' AND len > 25",
        "motif = '<M-x(10,20)-K>' AND len < 12",
        "motif = '[DE]-x(2)-[RK]' AND fcr = 0 AND len <= 1000",
        "motif = '[AVIL]-x(2)-[DE]' AND aliphatic_index = 0 AND len <= 1000",
        "motif = '[FWY]-x(2)-C' AND aromatic_pct = 0 AND len <= 1000",
        "motif = 'C-x(2)-C' AND cys_pct = 0 AND len <= 1000",
        "motif = 'C-x(2)-C' AND a280_01pct = 0 AND len <= 1000",
        "motif = 'W-x(2)-A' AND a280_01pct = 0 AND len <= 1000",
        "motif = '[DE]-x(2)-[RK]' AND seq_entropy = 0 AND len <= 1000",
        "motif = '[LIVMF](19)' AND max_hydro_19 <= 0",
        "n_term_gravy > 4.6",
        "c_term_gravy < -4.6",
        "n_term_gravy(16) >= 2.0 AND n_term_gravy(16) <= 0.5",
        "motif = '<M-I-V-L-F(12)' AND n_term_gravy(16) <= 0.0",
        "motif = '[RK](8)>' AND c_term_charge(8) <= 2.0",
    ] {
        let expr = FilterExpr::parse(q).expect(q);
        let plan = optimize_filter_expr(&expr);
        assert!(
            plan.short_circuited_empty,
            "expected '{q}' to be folded to contradiction, got {:?}",
            plan.expr
        );
        assert_eq!(plan.expr, FilterExpr::Empty);
    }

    // Without an upper length bound, long proteins (`<= 65,535` aa) can display-round to `0.00`/`0.000`
    // in `Exact` mode, so `optimize_filter_expr_with_config(..., Exact)` must NOT fold
    // `motif AND <metric> = 0` to Empty (`INV-OPT-SEMANTIC-EQUIVALENCE`).
    let exact_cfg = crate::dsl::optimizer::OptimizerConfig::for_vault(
        true,
        crate::dsl::FilterFloatPrecision::Exact,
    );
    for q in [
        "motif = '[DE]-x(2)-[RK]' AND fcr = 0",
        "motif = '[DE]-x(2)-[RK]' AND fcr <= 0.00009",
        "motif = '[DE]-x(2)-[RK]' AND fcr <= 0.0001",
        "motif = 'C-x(2)-C' AND a280_01pct = 0",
        "motif = 'C-x(2)-C' AND cys_pct = 0",
    ] {
        let e = FilterExpr::parse(q).expect(q);
        assert!(
            !crate::dsl::optimizer::optimize_filter_expr_with_config(&e, exact_cfg)
                .short_circuited_empty,
            "unbounded-length '{q}' must remain satisfiable in Exact mode for long display-rounded proteins"
        );
    }

    // Methionine ('M') has zero weight in Ikai (1980) aliphatic index, so '[LIVM]' must not
    // falsely fold `aliphatic_index = 0` to Empty (`INV-OPT-SEMANTIC-EQUIVALENCE`).
    let non_empty_expr =
        FilterExpr::parse("motif = '[LIVM]-x(2)-[DE]' AND aliphatic_index = 0 AND len <= 1000")
            .expect("parse [LIVM] + aliphatic_index = 0");
    assert!(!optimize_filter_expr(&non_empty_expr).short_circuited_empty);
}

#[test]
fn test_rm100_description_dsl_parsing_and_conjunct_fusion() {
    let e1 = FilterExpr::parse(
        "description ~= 'tyrosine' AND description ~= 'kinase' AND description != 'fragment'",
    )
    .expect("parse multi-conjunct description");
    let plan = optimize_filter_expr(&e1);
    let FilterExpr::Pred(FieldPredicate::DescriptionFused(fused)) = plan.expr else {
        panic!(
            "expected fused DescriptionFused predicate, got {:?}",
            plan.expr
        );
    };
    assert_eq!(fused.preds.len(), 3);
    assert!(!fused.required_bloom.is_zero());

    // Purely negated description conjuncts have a zero positive Bloom mask and must remain unfused
    let neg_only = FilterExpr::parse("description != 'fragment' AND description != 'putative'")
        .expect("parse");
    let neg_plan = optimize_filter_expr(&neg_only);
    assert!(matches!(neg_plan.expr, FilterExpr::And(_)));
}

#[test]
fn test_or_to_in_and_interval_coalescing() {
    let tax_or =
        FilterExpr::parse("tax_id = 9606 OR tax_id = 10090 OR tax_id = 9606").expect("parse");
    let tax_plan = optimize_filter_expr(&tax_or);
    assert!(matches!(
        tax_plan.expr,
        FilterExpr::Pred(FieldPredicate::TaxId(NumericPredicate {
            pred: super::super::ast::PositiveNumericPredicate::InSet { .. },
            ..
        }))
    ));

    let acc_or = FilterExpr::parse("accession = 'P01308' OR accession = 'P04637'").expect("parse");
    let acc_plan = optimize_filter_expr(&acc_or);
    assert!(matches!(
        acc_plan.expr,
        FilterExpr::Pred(FieldPredicate::Accession(
            super::super::ast::StringMatchPredicate::InSet { .. }
        ))
    ));

    // Overlapping discrete u16 intervals coalesce into a single [100, 300] interval
    let len_or = FilterExpr::parse("(len >= 100 AND len <= 200) OR (len >= 150 AND len <= 300)")
        .expect("parse");
    let len_plan = optimize_filter_expr(&len_or);
    assert!(matches!(
        len_plan.expr,
        FilterExpr::Pred(FieldPredicate::SeqLen(_))
    ));

    // Disjoint with a gap (20 vs 22) must NOT merge
    let len_gap =
        FilterExpr::parse("(len >= 10 AND len <= 20) OR (len >= 22 AND len <= 30)").expect("parse");
    let len_gap_plan = optimize_filter_expr(&len_gap);
    assert!(matches!(len_gap_plan.expr, FilterExpr::Or(ref b) if b.len() == 2));

    // Inclusive-touch continuous f32 intervals merge; exclusive-touch does NOT merge
    let bio_touch = FilterExpr::parse("gravy = -1.0..0.5 OR gravy = 0.5..2.0").expect("parse");
    let bio_touch_plan = optimize_filter_expr(&bio_touch);
    assert!(matches!(
        bio_touch_plan.expr,
        FilterExpr::Pred(FieldPredicate::Biophysics1d {
            metric: BiophysicsMetric::Gravy,
            ..
        })
    ));

    let bio_half_open = FilterExpr::parse("gravy >= 0.5 OR gravy >= 1.0").expect("parse");
    let bio_half_plan = optimize_filter_expr(&bio_half_open);
    assert!(matches!(
        bio_half_plan.expr,
        FilterExpr::Pred(FieldPredicate::Biophysics1d {
            metric: BiophysicsMetric::Gravy,
            ..
        })
    ));

    let bio_excl =
        FilterExpr::parse("(gravy > 0.0 AND gravy < 1.0) OR (gravy > 1.0 AND gravy < 2.0)")
            .expect("parse");
    let bio_excl_plan = optimize_filter_expr(&bio_excl);
    assert!(matches!(bio_excl_plan.expr, FilterExpr::Or(ref b) if b.len() == 2));
}

#[test]
fn test_wave2_lane2a_optimizer_correctness_regressions() {
    // 1. P0-4: `NOT (centroid_len < 200) AND len < 190` must NOT leak centroid_len into seq_len!
    let p0_4 = FilterExpr::parse("NOT (centroid_len < 200) AND len < 190").expect("parse P0-4");
    let p0_4_plan = optimize_filter_expr(&p0_4);
    assert!(!p0_4_plan.short_circuited_empty);
    assert_eq!(
        p0_4_plan.inferred_len_bounds,
        SeqLenInterval::try_new(0, 189)
    );

    let p0_4_between =
        FilterExpr::parse("NOT (centroid_len < 200) AND len BETWEEN 100 AND 400").expect("parse");
    let p0_4_between_plan = optimize_filter_expr(&p0_4_between);
    assert!(!p0_4_between_plan.short_circuited_empty);
    assert_eq!(
        p0_4_between_plan.inferred_len_bounds,
        SeqLenInterval::try_new(100, 400)
    );

    // 2. P1-7: Full u8 (`0..=255`) domain for `tm_helices` and `coiled_coils`.
    for q in [
        "tm_helices >= 65",
        "coiled_coils >= 65",
        "tm_helices = 200",
        "coiled_coils = 100",
    ] {
        let plan = optimize_filter_expr(&FilterExpr::parse(q).expect(q));
        assert!(
            !plan.short_circuited_empty,
            "'{q}' must not statically fold to Empty"
        );
    }
    for q in ["tm_helices <= 64", "coiled_coils <= 64"] {
        let plan = optimize_filter_expr(&FilterExpr::parse(q).expect(q));
        assert_ne!(
            plan.expr,
            FilterExpr::All,
            "'{q}' must not elide to All under 0..=255 domain"
        );
    }
    assert_eq!(
        optimize_filter_expr(&FilterExpr::parse("tm_helices >= 0").expect("parse")).expr,
        FilterExpr::All
    );
    assert_eq!(
        optimize_filter_expr(
            &FilterExpr::parse("tm_helices >= 200 AND tm_helices <= 150").expect("parse")
        )
        .expr,
        FilterExpr::Empty
    );

    // 3. P1-8: `conformations < 1.00005` matches `1` (must NOT fold to Empty), whereas `< 1` folds to Empty.
    let conf_lt_frac = FilterExpr::Pred(FieldPredicate::Structure3d {
        metric: crate::dsl::ast::Structure3dMetric::Conformations,
        pred: NumericPredicate::compare(CompOp::Lt, 1.00005),
    });
    let conf_ok = optimize_filter_expr(&conf_lt_frac);
    assert!(!conf_ok.short_circuited_empty);
    let conf_empty = optimize_filter_expr(&FilterExpr::parse("conformations < 1").expect("p"));
    assert!(conf_empty.short_circuited_empty);
    // Bare top-level `conformations < 1.00005 AND hinge_residues > 0` is existential across
    // distinct `.p3d` chains on the same protein, so it must NOT fold to Empty in `VaultSeq` scope;
    // wrapped in single-chain `chain(...)`, it IS a contradiction and MUST fold to Empty.
    let bare_existential = optimize_filter_expr(&FilterExpr::And(vec![
        conf_lt_frac.clone(),
        FilterExpr::parse("hinge_residues > 0").expect("p"),
    ]));
    assert!(!bare_existential.short_circuited_empty);
    let conf_hinge_contra =
        optimize_filter_expr(&FilterExpr::Chain(Box::new(FilterExpr::And(vec![
            conf_lt_frac,
            FilterExpr::parse("hinge_residues > 0").expect("p"),
        ]))));
    assert!(conf_hinge_contra.short_circuited_empty);
}

#[test]
fn test_wave2_lane2a_optimizer_overflow_float_null_scope_and_option_a() {
    // 4. P0-6 & P1-2: Unclamped overflow ranges stay satisfiable in both Quantized and Exact;
    //    off-grid / sub-bin continuous floats stay satisfiable in Exact mode (and fold to Empty
    //    in Quantized mode when no 8-bit bin center matches).
    let exact_cfg = crate::dsl::optimizer::OptimizerConfig::for_vault(
        true,
        crate::dsl::FilterFloatPrecision::Exact,
    );
    for q in [
        "mw > 655350",
        "mw >= 700000",
        "cys > 255",
        "pro > 255",
        "trp_tyr > 255",
        "charge > 63.5",
        "charge < -63.5",
        "a280_01pct > 5.10",
    ] {
        let expr = FilterExpr::parse(q).expect(q);
        for cfg in [
            crate::dsl::optimizer::OptimizerConfig::vault_default(),
            exact_cfg,
        ] {
            let plan = crate::dsl::optimizer::optimize_filter_expr_with_config(&expr, cfg);
            assert!(
                !plan.short_circuited_empty,
                "'{q}' must remain satisfiable under {cfg:?}, got {:?}",
                plan.expr
            );
        }
    }
    for q in ["pi = 5.02", "pi = 1.5", "gravy > 0.0 AND gravy < 0.02"] {
        let expr = FilterExpr::parse(q).expect(q);
        let plan = crate::dsl::optimizer::optimize_filter_expr_with_config(&expr, exact_cfg);
        assert!(
            !plan.short_circuited_empty,
            "'{q}' must remain satisfiable in Exact mode, got {:?}",
            plan.expr
        );
    }
    assert!(
        optimize_filter_expr(&FilterExpr::parse("pi = 5.02").expect("pi = 5.02"))
            .short_circuited_empty,
        "off-grid 'pi = 5.02' has no matching quantized bin and must fold to Empty in Quantized mode"
    );
    for contra in [
        "gravy > 1.0 AND gravy < 0.5",
        "pi = 5.0 AND pi = 6.0",
        "cys >= 300 AND cys <= 280",
        "pro_pct > 20.0 AND pro_pct < 10.0",
        "pro_pct = 5.0 AND pro_pct = 15.0",
    ] {
        let plan = optimize_filter_expr(&FilterExpr::parse(contra).expect(contra));
        assert!(
            plan.short_circuited_empty,
            "'{contra}' should fold to Empty"
        );
    }

    // 5. P1-3: Null-aware `tax_id_iv` keeps `tax_id NOT BETWEEN 1 AND 4294967294` satisfiable.
    assert!(
        !optimize_filter_expr(
            &FilterExpr::parse("tax_id NOT BETWEEN 1 AND 4294967294").expect("p")
        )
        .short_circuited_empty
    );

    // 6. P2-6: `NOT (arch = 'A~B')` must stay `FilterExpr::Not`, not rewrite to `arch != 'A~B'`.
    let not_arch = optimize_filter_expr(&FilterExpr::parse("NOT (arch = 'A~B')").expect("p"));
    assert!(matches!(not_arch.expr, FilterExpr::Not(_)));

    // 7. P2-6 OR-factoring opacity for scope-changing operators (`Chain`).
    let scope_or = FilterExpr::parse(
        "(tax_id = 9606 AND chain(plddt >= 90)) OR (tax_id = 9606 AND chain(plddt <= 50))",
    )
    .expect("parse scope or");
    let scope_opt = optimize_filter_expr(&scope_or);
    assert!(matches!(scope_opt.expr, FilterExpr::Or(_)));

    // 8. Lane 2B Option A alignment: bare negated `.p3d`/`triad` predicates do NOT contradict `has_3d = false`.
    for q in [
        "has_3d = false AND cofactor != 'ZN'",
        "has_3d = false AND source != 'pdb'",
        "has_3d = false AND plddt != 90",
        "has_3d = false AND triad != 'S-H:2.5..5.5'",
        "has_3d = false AND hinge_residues != 0",
    ] {
        let plan = optimize_filter_expr(&FilterExpr::parse(q).expect(q));
        assert!(
            !plan.short_circuited_empty,
            "Option A negated .p3d query '{q}' must not contradict has_3d = false"
        );
    }
    assert!(
        optimize_filter_expr(&FilterExpr::parse("has_3d = false AND cofactor = 'ZN'").expect("p"))
            .short_circuited_empty
    );
}

#[test]
fn test_abs_scope_aware_lowering_not_pushdown_and_bound_extractor_parity() {
    use crate::dsl::ast::{
        CompOp, ConformationFilter, FieldPredicate, FilterFloatPrecision, NumericPredicate,
        Polarized,
    };
    use pvault_core::types::Percentage;

    let vault_cfg = OptimizerConfig::vault_default();
    let p3d_cfg = OptimizerConfig::for_p3d_chain(FilterFloatPrecision::Quantized);
    let chain_cfg = p3d_cfg.with_scope(OptimizerUniverseScope::ChainScope);
    let prot_cfg = p3d_cfg.with_scope(OptimizerUniverseScope::ProteinScope);

    // 1. Relational ABS tautologies: VaultSeq -> All, P3dChain -> non-null relational presence,
    //    ProteinScope -> SeqLen >= 0.
    for (q, expected_p3d) in [
        (
            "ABS(cluster_size - 10) >= 0",
            FilterExpr::Pred(FieldPredicate::ClusterSize(NumericPredicate::compare(
                CompOp::Ge,
                0,
            ))),
        ),
        (
            "ABS(cluster_size - 10) > -1",
            FilterExpr::Pred(FieldPredicate::ClusterSize(NumericPredicate::compare(
                CompOp::Ge,
                0,
            ))),
        ),
        (
            "ABS(centroid_len - 100) >= 0",
            FilterExpr::Pred(FieldPredicate::CentroidLen(NumericPredicate::compare(
                CompOp::Ge,
                0,
            ))),
        ),
        (
            "ABS(pct_id - 50) >= 0",
            FilterExpr::Pred(FieldPredicate::PctId(NumericPredicate::compare(
                CompOp::Ge,
                Percentage::ZERO,
            ))),
        ),
        (
            "ABS(cov - 50) >= 0",
            FilterExpr::Pred(FieldPredicate::Cov(NumericPredicate::compare(
                CompOp::Ge,
                Percentage::ZERO,
            ))),
        ),
    ] {
        let parsed = FilterExpr::parse(q).expect(q);
        assert_eq!(
            optimize_filter_expr_with_config(&parsed, vault_cfg).expr,
            FilterExpr::All
        );
        assert_eq!(
            optimize_filter_expr_with_config(&parsed, p3d_cfg).expr,
            expected_p3d
        );
        assert_eq!(
            optimize_filter_expr_with_config(&parsed, prot_cfg).expr,
            FilterExpr::Pred(FieldPredicate::SeqLen(NumericPredicate::compare(
                CompOp::Ge,
                0
            )))
        );
    }

    // 2. ConformationsPresence: All strictly inside ChainScope, Has3d(With3dEnsemble) in VaultSeq/P3dChain/ProteinScope
    let conf_taut = FilterExpr::parse("ABS(conformations - 1) >= 0").expect("conf");
    let has3d_pos = FilterExpr::Pred(FieldPredicate::Has3d(Polarized::positive(
        ConformationFilter::With3dEnsemble,
    )));
    assert_eq!(
        optimize_filter_expr_with_config(&conf_taut, chain_cfg).expr,
        FilterExpr::All
    );
    assert_eq!(
        optimize_filter_expr_with_config(&conf_taut, p3d_cfg).expr,
        has3d_pos
    );
    assert_eq!(
        optimize_filter_expr_with_config(&conf_taut, vault_cfg).expr,
        has3d_pos
    );
    assert_eq!(
        optimize_filter_expr_with_config(&conf_taut, prot_cfg).expr,
        has3d_pos
    );
}

#[test]
fn test_abs_not_pushdown_and_bound_extractor_parity() {
    use crate::dsl::ast::FilterFloatPrecision;
    use crate::dsl::eval::sort::SortDomainBounds;
    use pvault_core::types::{BiophysicsColumnId, SeqLenInterval};

    // 3. `optimize_not` on `Not(Abs)`: full De Morgan + double-negation elimination + inferred_len_bounds
    let not_ge = optimize_filter_expr(&FilterExpr::parse("NOT (ABS(len - 100) >= 10)").expect("p"));
    assert_eq!(
        not_ge.expr,
        FilterExpr::parse("len BETWEEN 91 AND 109").expect("bet")
    );
    assert_eq!(not_ge.inferred_len_bounds, SeqLenInterval::try_new(91, 109));

    let not_ne = optimize_filter_expr(&FilterExpr::parse("NOT (ABS(len - 100) != 10)").expect("p"));
    assert_eq!(
        not_ne.expr,
        FilterExpr::parse("len = 90 OR len = 110").expect("or")
    );
    let not_ne_cs =
        optimize_filter_expr(&FilterExpr::parse("NOT (ABS(cluster_size - 100) != 10)").expect("p"));
    assert_eq!(
        not_ne_cs.expr,
        FilterExpr::parse("cluster_size IN (90, 110)").expect("in")
    );

    // 4. Post-lowering `mw -> len` propagation & `inferred_len_bounds`
    let abs_len = optimize_filter_expr(&FilterExpr::parse("ABS(len - 100) <= 10").expect("p"));
    assert_eq!(
        abs_len.inferred_len_bounds,
        SeqLenInterval::try_new(90, 110)
    );
    let abs_mw = optimize_filter_expr(&FilterExpr::parse("ABS(mw - 10000) <= 1000").expect("p"));
    assert!(abs_mw.inferred_len_bounds.is_some());

    // 5. Runtime bound-extractor parity on unoptimized `FilterExpr::Abs` (`INV-EXPLAIN-SINGLE-SOURCE`)
    let abs_pi = FilterExpr::parse("ABS(pi - 7.0) <= 0.5").expect("abs pi");
    let bet_pi = FilterExpr::parse("pi BETWEEN 6.5 AND 7.5").expect("bet pi");
    assert_eq!(
        SortDomainBounds::for_expr(
            Some(&abs_pi),
            BiophysicsColumnId::IsoelectricPoint,
            FilterFloatPrecision::Quantized,
        ),
        SortDomainBounds::for_expr(
            Some(&bet_pi),
            BiophysicsColumnId::IsoelectricPoint,
            FilterFloatPrecision::Quantized,
        )
    );
    let abs_idr = FilterExpr::parse("ABS(longest_idr - 40) <= 10").expect("abs idr");
    let bet_idr = FilterExpr::parse("longest_idr BETWEEN 30 AND 50").expect("bet idr");
    assert_eq!(
        SortDomainBounds::for_expr(
            Some(&abs_idr),
            BiophysicsColumnId::LongestIdr,
            FilterFloatPrecision::Quantized,
        ),
        SortDomainBounds::for_expr(
            Some(&bet_idr),
            BiophysicsColumnId::LongestIdr,
            FilterFloatPrecision::Quantized,
        )
    );
}

#[test]
fn test_abs_programmatic_f32_overflow_classification() {
    use crate::dsl::ast::{AbsPredicate, AbsTarget, CanonicalFilterField as F, CompOp};

    let mk_abs = |field, target, tol, op| {
        FilterExpr::Abs(Box::new(AbsPredicate {
            subject: AbsTarget::Scalar(field),
            target,
            tol,
            op,
        }))
    };

    // Entire [c - d, c + d] strictly above f32::MAX
    for (tol, op) in [(0.0, CompOp::Eq), (1.0, CompOp::Le), (1.0, CompOp::Lt)] {
        assert_eq!(
            optimize_filter_expr(&mk_abs(F::Gravy, 1e40, tol, op)).expr,
            FilterExpr::Empty
        );
    }
    assert_eq!(
        optimize_filter_expr(&mk_abs(F::Gravy, 1e40, 1.0, CompOp::Gt)).expr,
        FilterExpr::All
    );
    assert_eq!(
        optimize_filter_expr(&mk_abs(F::Plddt, 1e40, 1.0, CompOp::Ge)).expr,
        FilterExpr::parse("plddt BETWEEN 0 AND 100").expect("parse")
    );
    assert_eq!(
        optimize_filter_expr(&mk_abs(F::Gravy, 1e40, 1.0, CompOp::Ne)).expr,
        FilterExpr::All
    );

    // Interval strictly spanning all finite f32
    assert_eq!(
        optimize_filter_expr(&mk_abs(F::Plddt, 0.0, 1e40, CompOp::Le)).expr,
        FilterExpr::parse("plddt BETWEEN 0 AND 100").expect("parse")
    );
    assert_eq!(
        optimize_filter_expr(&mk_abs(F::Plddt, 0.0, 1e40, CompOp::Gt)).expr,
        FilterExpr::Empty
    );

    // One-sided overflow: (-inf, 0.0] and [0.0, +inf)
    assert_eq!(
        optimize_filter_expr(&mk_abs(F::Gravy, -3e38, 3e38, CompOp::Le)).expr,
        FilterExpr::parse("gravy <= 0").expect("parse")
    );
    assert_eq!(
        optimize_filter_expr(&mk_abs(F::Gravy, -3e38, 3e38, CompOp::Gt)).expr,
        FilterExpr::parse("gravy > 0").expect("parse")
    );
    assert_eq!(
        optimize_filter_expr(&mk_abs(F::Gravy, 3e38, 3e38, CompOp::Le)).expr,
        FilterExpr::parse("gravy >= 0").expect("parse")
    );
    assert_eq!(
        optimize_filter_expr(&mk_abs(F::Gravy, 3e38, 3e38, CompOp::Gt)).expr,
        FilterExpr::parse("gravy < 0").expect("parse")
    );
}

#[test]
fn test_dsl_spot_fixes_negated_empty_discrete_intervals_vault_seq() {
    let vault_cfg = OptimizerConfig::vault_default();

    // All discrete fields & integer-count biophysical fields fold negated empty intervals to All in VaultSeq
    for q in [
        "len NOT IN (100..101)",
        "seq_id NOT IN (5..6)",
        "cluster_id NOT IN (5..6)",
        "cluster_size NOT IN (5..6)",
        "centroid_len NOT IN (5..6)",
        "tax_id NOT IN (5..6)",
        "family_id NOT IN (5..6)",
        "chain_count NOT IN (5..6)",
        "pe NOT IN (1..2)",
        "pct_id NOT IN (5..6)",
        "cov NOT IN (5..6)",
        "longest_idr NOT IN (5..6)",
        "tm_helices NOT IN (1..2)",
        "coiled_coils NOT IN (1..2)",
        "cys NOT IN (0..1)",
        "cys NOT IN (300..301)",
        "pro NOT IN (0..1)",
        "trp_tyr NOT IN (0..1)",
    ] {
        let parsed = FilterExpr::parse(q).expect(q);
        assert_eq!(
            optimize_filter_expr_with_config(&parsed, vault_cfg).expr,
            FilterExpr::All,
            "VaultSeq must fold `{q}` to All"
        );
    }

    // Positive empty discrete intervals fold to Empty
    for q in [
        "pe IN (1..2)",
        "pct_id IN (5..6)",
        "cov IN (5..6)",
        "chain_count IN (5..6)",
        "cys IN (300..301)",
    ] {
        let parsed = FilterExpr::parse(q).expect(q);
        assert_eq!(
            optimize_filter_expr_with_config(&parsed, vault_cfg).expr,
            FilterExpr::Empty,
            "VaultSeq must fold `{q}` to Empty"
        );
    }

    // Non-empty sentinel-straddling cys interval `(254..256)` contains integer `255` -> must NOT fold to All
    let cys_255 = FilterExpr::parse("cys NOT IN (254..256)").expect("parse");
    assert_ne!(
        optimize_filter_expr_with_config(&cys_255, vault_cfg).expr,
        FilterExpr::All
    );
}

#[test]
fn test_dsl_spot_fixes_negated_empty_discrete_intervals_p3d_and_protein_scopes() {
    let vault_cfg = OptimizerConfig::vault_default();
    let p3d_cfg = OptimizerConfig::for_p3d_chain(FilterFloatPrecision::Quantized);
    let chain_cfg = p3d_cfg.with_scope(OptimizerUniverseScope::ChainScope);
    let prot_cfg = p3d_cfg.with_scope(OptimizerUniverseScope::ProteinScope);

    // P3dChain folds ChainNativeTotal fields (`len`, `chain_count`, `cys`, `pro`, `trp_tyr`),
    // while preserving nullable relational `.p3d` fields (`seq_id`, `pe`, `tax_id`, `family_id`, etc.)
    for q in [
        "len NOT IN (100..101)",
        "chain_count NOT IN (5..6)",
        "cys NOT IN (0..1)",
        "cys NOT IN (300..301)",
    ] {
        let parsed = FilterExpr::parse(q).expect(q);
        assert_eq!(
            optimize_filter_expr_with_config(&parsed, p3d_cfg).expr,
            FilterExpr::All,
            "P3dChain must fold total `{q}` to All"
        );
    }
    for q in ["len NOT IN (100..101)", "cys NOT IN (0..1)"] {
        let parsed = FilterExpr::parse(q).expect(q);
        assert_eq!(
            optimize_filter_expr_with_config(&parsed, chain_cfg).expr,
            FilterExpr::All,
            "ChainScope must fold `{q}` to All"
        );
    }
    for q in [
        "seq_id NOT IN (5..6)",
        "pe NOT IN (1..2)",
        "tax_id NOT IN (5..6)",
        "family_id NOT IN (5..6)",
        "cluster_size NOT IN (5..6)",
        "pct_id NOT IN (5..6)",
        "cov NOT IN (5..6)",
    ] {
        let parsed = FilterExpr::parse(q).expect(q);
        assert_eq!(
            optimize_filter_expr_with_config(&parsed, p3d_cfg).expr,
            parsed,
            "P3dChain must preserve nullable `{q}`"
        );
    }

    // ProteinScope strictly preserves negated leaves, and `chain_count = 0` stays satisfiable
    // in the optimizer across both `.pvault` `protein(chain_count = 0)` and `FROM structures`
    // `clusters_of(chain_count = 0)` / `clusters_of(chain_count NOT IN [0..0] AND len > 10)`.
    for q in [
        "len NOT IN (100..101)",
        "cys NOT IN (0..1)",
        "chain_count NOT IN (5..6)",
        "pe NOT IN (1..2)",
    ] {
        let parsed = FilterExpr::parse(q).expect(q);
        assert_eq!(
            optimize_filter_expr_with_config(&parsed, prot_cfg).expr,
            parsed,
            "ProteinScope must preserve negated `{q}`"
        );
    }
    let prot_cc0 = FilterExpr::parse("protein(chain_count = 0)").expect("parse");
    assert!(!optimize_filter_expr_with_config(&prot_cc0, vault_cfg).short_circuited_empty);
    let cl_cc0 = FilterExpr::parse("clusters_of(chain_count = 0)").expect("parse");
    assert!(!optimize_filter_expr_with_config(&cl_cc0, p3d_cfg).short_circuited_empty);
    let cl_not0 =
        FilterExpr::parse("clusters_of(chain_count NOT IN [0..0] AND len > 10)").expect("parse");
    assert_eq!(
        optimize_filter_expr_with_config(&cl_not0, p3d_cfg).expr,
        cl_not0
    );
}
