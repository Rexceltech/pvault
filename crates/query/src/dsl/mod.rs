//! 4-Tier SQL-Style Filter Mini-DSL (`WHERE`) & Biophysical Query Engine (`pvault_query::dsl`).

pub mod ast;
pub mod eval;
pub mod parser;

pub use ast::{
    BiophysicsEvalMode, CompOp, DEFAULT_FILTER_PAGE_LIMIT, EvalCostTier, FieldPredicate,
    FilterExpr, FilterPageRequest, FilteredSeqRecordDto, MAX_EXACT_BIOPHYSICS_CANDIDATES,
    MAX_EXPORT_ROWS, MAX_EXPR_DEPTH, MAX_EXPR_NODES, MAX_FILTER_PAGE_LIMIT, MAX_WHERE_LEN,
    NumericPredicate, PredicatePolarity, StringMatchPredicate, Structure3dMetric,
};

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::biophysics::BiophysicsMetric;

    #[test]
    fn test_dsl_parser_tiers_and_operators() {
        let expr = FilterExpr::parse(
            "tax_id = 9606 AND len IN 150..350 AND gravy < 0.0 AND plddt >= 85 AND NOT clusters_of(@h_0001)",
        )
        .expect("valid WHERE expression");

        assert_eq!(expr.max_cost_tier(), EvalCostTier::Tier3ABiophysics1D);
        let FilterExpr::And(children) = expr else {
            panic!("expected And");
        };
        assert_eq!(children.len(), 5);
        assert_eq!(children[0].max_cost_tier(), EvalCostTier::Tier0IndexBitmap);
        assert_eq!(children[1].max_cost_tier(), EvalCostTier::Tier2SeqDir);
        assert_eq!(
            children[2].max_cost_tier(),
            EvalCostTier::Tier3ABiophysics1D
        );
        assert_eq!(children[3].max_cost_tier(), EvalCostTier::Tier3BStructure3D);
        assert_eq!(children[4].max_cost_tier(), EvalCostTier::Tier0IndexBitmap);
    }

    #[test]
    fn test_dsl_parser_all_26_fields() {
        let queries = [
            "tax_id IN (9606, 10090)",
            "species ~= 'HUMAN'",
            "family = 'PF00001'",
            "family_id = 12",
            "cluster_id = 0",
            "seq_id IN 0..100",
            "accession ^= 'P00533'",
            "has_3d = true",
            "cluster_size >= 10",
            "centroid_len BETWEEN 100 AND 400",
            "conserved_pct >= 25.0",
            "len <= 500",
            "pct_id >= 50",
            "cov >= 80",
            "is_centroid = true",
            "pi IN 5.5..8.5",
            "pi = 5.5..7.5",
            "pi != 5.5..7.5",
            "pi 5.5..7.5",
            "cys = 0 AND gravy < 0.0 AND pi = 5.5..7.5 AND seq_entropy >= 3.0",
            "charge > -10.0",
            "gravy < 0.2",
            "cys == 0",
            "cys_pct <= 2.5",
            "aromatic_pct >= 5.0",
            "trp_tyr >= 2",
            "seq_entropy >= 3.5",
            "plddt >= 80",
            "resolution <= 2.2",
            "source IN ('pdb', 'afdb')",
            "conformations >= 2",
            "helix_pct >= 30.0 AND sheet_pct <= 40.0 AND coil_pct < 60.0",
        ];
        for q in queries {
            FilterExpr::parse(q).unwrap_or_else(|e| panic!("Failed to parse '{q}': {e}"));
        }
    }

    #[test]
    fn test_dsl_parser_bounds_and_errors() {
        assert!(FilterExpr::parse("").unwrap().is_all());
        assert!(FilterExpr::parse("   ").unwrap().is_all());

        let too_long = "a".repeat(MAX_WHERE_LEN + 1);
        assert!(FilterExpr::parse(&too_long).is_err());

        let deep = format!(
            "{}tax_id = 9606{}",
            "(".repeat(MAX_EXPR_DEPTH + 2),
            ")".repeat(MAX_EXPR_DEPTH + 2)
        );
        assert!(FilterExpr::parse(&deep).is_err());

        assert!(FilterExpr::parse("unknown_field = 1").is_err());
        assert!(FilterExpr::parse("len IN 300..100").is_err());
        assert!(FilterExpr::parse("source = 'invalid_src'").is_err());
        assert!(FilterExpr::parse("plddt > 120").is_err());
    }

    #[test]
    fn test_biophysics_metric_predicates() {
        let expr = FilterExpr::parse("pi >= 6.0 AND cys = 0").unwrap();
        let FilterExpr::And(items) = expr else {
            panic!("expected And");
        };
        assert!(matches!(
            items[0],
            FilterExpr::Pred(FieldPredicate::Biophysics1d {
                metric: BiophysicsMetric::IsoelectricPoint,
                ..
            })
        ));
        assert!(matches!(
            items[1],
            FilterExpr::Pred(FieldPredicate::Biophysics1d {
                metric: BiophysicsMetric::CysCount,
                ..
            })
        ));
    }
}
