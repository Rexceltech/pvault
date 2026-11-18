use super::*;
use crate::dsl::optimize_filter_expr;

fn build_plan(expr: &FilterExpr) -> FusedAndPlan<'_> {
    let mut flat = Vec::new();
    collect_and_conjuncts(core::slice::from_ref(expr), &mut flat);
    FusedAndPlan::from_flat_conjuncts_with_context(flat, None, None)
}

#[test]
fn centroid_biophys_plan_elides_residual_cluster_seq_and_singleton_closures() {
    let raw =
        FilterExpr::parse("is_centroid = true AND len = 100..300 AND cys = 0 AND gravy < -0.2")
            .expect("parse filter");
    let opt = optimize_filter_expr(&raw);
    let plan = build_plan(&opt.expr);
    assert!(plan.only_centroids());
    assert_eq!(plan.cluster_bounds.min_centroid_len, 100);
    assert_eq!(plan.cluster_bounds.max_centroid_len, 300);
    let seq_bounds = plan.fused_soa_seq_len_bounds().expect("fused seq len");
    assert_eq!(seq_bounds.min(), 100);
    assert_eq!(seq_bounds.max(), 300);
    assert!(!plan.has_residual_cluster_pass1());
    assert!(!plan.has_residual_seq_dir_pass2(true));
    assert!(!plan.needs_member_deltas());
    assert!(!plan.singleton_needs_residual_pred(true));
    assert!(plan.can_match_any_singleton());
}

#[test]
fn strict_inequalities_and_non_contiguous_sets_classify_discrete_bounds_exact() {
    let strict_expr = FilterExpr::parse("cluster_size > 50 AND centroid_len < 300").expect("parse");
    let strict_plan = build_plan(&strict_expr);
    assert_eq!(strict_plan.cluster_bounds.min_members, 51);
    assert_eq!(strict_plan.cluster_bounds.max_centroid_len, 299);
    assert!(!strict_plan.has_residual_cluster_pass1());
    assert!(!strict_plan.can_match_any_singleton());

    let inset_expr = FilterExpr::parse("cluster_size IN (1, 50)").expect("parse");
    let inset_plan = build_plan(&inset_expr);
    assert!(inset_plan.has_residual_cluster_pass1());
    assert!(inset_plan.singleton_needs_residual_pred(true));
}

#[test]
fn disjoint_centroid_and_member_len_rejects_singletons_without_contradicting_multi_clusters() {
    let expr = FilterExpr::parse("centroid_len <= 100 AND len >= 200 AND cys = 0").expect("parse");
    let plan = build_plan(&expr);
    assert!(!plan.is_contradictory());
    assert!(!plan.can_match_any_singleton());
}

#[test]
fn correlated_selectivity_damping_and_tier0_cardinality_hint() {
    let stats = pvault_core::column_stats::VaultColumnStats::default();
    let single_expr = FilterExpr::parse("gravy >= 0.5").expect("parse");
    let multi_corr_expr =
        FilterExpr::parse("gravy >= 0.5 AND max_hydro_19 >= 1.5 AND aromatic_pct >= 10")
            .expect("parse");
    let p1 = build_plan(&single_expr);
    let p3 = build_plan(&multi_corr_expr);
    let s1 = p1.est_fused_1d_survival_permille(&stats).unwrap_or(1000);
    let s3 = p3.est_fused_1d_survival_permille(&stats).unwrap_or(1000);
    assert!(s3 <= s1, "monotonicity: {s3} <= {s1}");
    assert!(s3 <= 1000);

    let mixed = FilterExpr::parse("tax_id IN (9606, 10090) AND motif = 'C-x(2)-C' AND seq_id = 42")
        .expect("parse");
    let opt = optimize_filter_expr(&mixed);
    let mixed_plan = build_plan(&opt.expr);
    // Tier-0 exact seq_id must sort ahead of tax_id IN (...) and motif
    assert!(
        matches!(
            mixed_plan.tier0_exprs.first(),
            Some(FilterExpr::Pred(FieldPredicate::SeqId(_)))
        ),
        "expected seq_id first in tier0_exprs, got {:?}",
        mixed_plan.tier0_exprs
    );
}
