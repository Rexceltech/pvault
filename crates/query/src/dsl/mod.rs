//! 4-Tier SQL-Style Filter Mini-DSL (`WHERE`) & Biophysical Query Engine (`pvault_query::dsl`).

pub mod ast;
pub mod eval;
pub mod optimizer;
pub mod parser;

pub use ast::{
    ArchPattern, ArchStep, ArchTarget, CanonicalFilterField, CompOp,
    ConstellationConstraintMatchDto, ConstellationNodeSpec, ConstellationSpec,
    DEFAULT_ARCH_MIN_LINKER_GAP, DEFAULT_FILTER_PAGE_LIMIT, DistanceConstraintSpec, EvalCostTier,
    FieldPredicate, FilterBiophysicsMode, FilterClusterSortOrder, FilterDescriptionPolicy,
    FilterExpr, FilterHistogramPolicy, FilterPageRequest, FilterRecordProjection, FilterSortOrder,
    FilteredClusterRecordDto, FilteredSeqRecordDto, MAX_3D_CONSTELLATION_CANDIDATES,
    MAX_ARCH_STEPS, MAX_CONSTELLATION_CONSTRAINTS, MAX_EXACT_MOTIF_CANDIDATES,
    MAX_EXACT_MOTIF_DELTA_CANDIDATES, MAX_EXPORT_ROWS, MAX_EXPR_DEPTH, MAX_EXPR_NODES,
    MAX_FILTER_PAGE_LIMIT, MAX_SORT_WINDOW, MAX_WHERE_LEN, NumericPredicate, PredEvalRoute,
    PredicatePolarity, ResidueAtomAnchor, StringMatchPredicate, Structure3dMetric,
    TerminalWindowPredicate,
};
pub use eval::ClusterCountSource;
pub use optimizer::{OptimizedFilterPlan, optimize_filter_expr};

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
    fn test_dsl_parser_all_55_canonical_fields() {
        assert_eq!(CanonicalFilterField::ALL.len(), 55);
        for &field in CanonicalFilterField::ALL {
            assert_eq!(CanonicalFilterField::parse_str(field.as_str()), Some(field));
            assert_eq!(
                CanonicalFilterField::parse_str(&field.as_str().to_ascii_uppercase()),
                Some(field)
            );
        }

        let queries = [
            "tax_id IN (9606, 10090)",
            "clade = 40674",
            "species ~= 'HUMAN'",
            "family = 'PF00001'",
            "family_id = 12",
            "cluster_id = 0",
            "seq_id IN 0..100",
            "accession ^= 'P00533'",
            "gene = 'TPS11'",
            "description ~= 'tyrosine kinase'",
            "description ^= 'Epidermal growth'",
            "description IN ('ATP-dependent DNA helicase RecQ')",
            "pe <= 2",
            "reviewed = true",
            "has_3d = true",
            "tier = 'seed'",
            "arch = 'PF00017~PF00018~PF00069'",
            "arch = 'SH2->SH3->Pkinase'",
            "arch = 'SH2~*~Pkinase'",
            "arch = 'PF00400{2,4}'",
            "arch = 'SH2-[5..30]->SH3~Pkinase'",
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
            "mw = 15000..45000",
            "mw <= 50000",
            "mw >= 10000",
            "aliphatic_index >= 80.0",
            "aliphatic_index = 70.0..110.0",
            "pro <= 15",
            "a280 >= 1.0",
            "fcr <= 25.0",
            "max_hydro_19 >= 1.6",
            "motif = 'C-x(2,4)-C-x(3)-[LIVMFYWC]-x(8)-H-x(3,5)-H'",
            "motif != 'N-x-[ST]'",
            "motif CONTAINS '[AC]-x-V-x(4)-{ED}'",
            "motif ~= 'A-C-D-E'",
            "n_term_gravy >= 1.2",
            "c_term_gravy <= -0.5",
            "n_term_charge(16) >= 2.0",
            "c_term_charge(20) BETWEEN -5.0 AND -1.0",
            "n_term_gravy(8) > 0.5 AND c_term_charge(64) < 0.0",
            "plddt >= 80",
            "min_plddt >= 70",
            "resolution <= 2.2",
            "source IN ('pdb', 'afdb')",
            "license = 'cc_by'",
            "cofactor = 'ZN'",
            "conformations >= 2",
            "helix_pct >= 30.0 AND sheet_pct <= 40.0 AND coil_pct < 60.0",
            "motif_3di = 'A-C-D-x(2,4)-[EF]'",
            "motif_3di != 'A-A-A-A'",
            "motif_3di CONTAINS 'D-P-x(2)-T'",
            "hinge_residues >= 5",
            "hinge_residues = 3..25",
            "hinge_rmsd >= 2.5",
            "hinge_rmsd = 1.5..8.0",
            "triad = 'S-H:2.5..5.5, H-D:2.5..5.0'",
        ];
        for q in queries {
            FilterExpr::parse(q).unwrap_or_else(|e| panic!("Failed to parse '{q}': {e}"));
        }
    }

    #[test]
    fn test_dsl_parser_rejects_removed_legacy_aliases() {
        let removed_aliases = [
            "taxid = 9606",
            "taxon = 9606",
            "clade_id = 40674",
            "lineage = 'Mammalia'",
            "organism = 'HUMAN'",
            "pfam = 'PF00001'",
            "cluster = 0",
            "seq = 0",
            "acc = 'P00533'",
            "id = 'P00533'",
            "gene_name = 'TPS11'",
            "gn = 'TPS11'",
            "desc = 'kinase'",
            "header = 'kinase'",
            "protein_existence = 1",
            "swissprot = true",
            "is_reviewed = true",
            "has3d = true",
            "pfam_tier = 'Domain'",
            "domain_arch = 'SH2~SH3'",
            "member_count >= 10",
            "members >= 10",
            "conservation_pct >= 50",
            "seq_len <= 300",
            "length <= 300",
            "pct_id_to_centroid >= 50",
            "identity >= 50",
            "cov_to_centroid >= 80",
            "coverage >= 80",
            "centroid = true",
            "isoelectric_point <= 7.0",
            "net_charge < 0",
            "charge_ph74 < 0",
            "hydropathy < 0",
            "cysteines = 0",
            "cys_count = 0",
            "cysteine_pct <= 2.0",
            "aromaticity >= 5.0",
            "wy_count >= 2",
            "entropy >= 3.0",
            "composition_entropy >= 3.0",
            "mol_weight <= 50000",
            "da <= 50000",
            "aliphatic >= 80",
            "ai >= 80",
            "prolines <= 10",
            "pro_count <= 10",
            "uv280 >= 1.0",
            "ext_coeff_280 >= 1.0",
            "charged_fraction <= 25",
            "charged_pct <= 25",
            "tm_hydropathy >= 1.6",
            "max_hydro >= 1.6",
            "hydro_window_19 >= 1.6",
            "prosite = 'C-x-C'",
            "pattern = 'C-x-C'",
            "elm = 'C-x-C'",
            "slim = 'C-x-C'",
            "nterm_gravy >= 1.0",
            "cterm_gravy <= 0.0",
            "nterm_charge >= 1.0",
            "n_term_net_charge >= 1.0",
            "cterm_charge <= -1.0",
            "c_term_net_charge <= -1.0",
            "mean_plddt >= 80",
            "res <= 2.0",
            "structure_source = 'pdb'",
            "license_3d = 'cc_by'",
            "structure_license = 'cc_by'",
            "cofactors = 'ZN'",
            "ligand = 'ZN'",
            "het = 'ZN'",
            "conf_count >= 2",
            "num_conformations >= 2",
            "helix >= 30",
            "sheet >= 20",
            "strand_pct >= 20",
            "coil <= 50",
            "loop_pct <= 50",
            "3di = 'A-C-D'",
            "state_3di = 'A-C-D'",
            "struct_motif = 'A-C-D'",
            "hinge_count >= 3",
            "conf_rmsd >= 1.5",
            "constellation = 'H-D-S:3.0..11.0'",
            "catalytic_triad = 'H-D-S:3.0..11.0'",
        ];
        for legacy in removed_aliases {
            assert!(
                FilterExpr::parse(legacy).is_err(),
                "Expected legacy alias query '{legacy}' to be rejected"
            );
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
        assert!(FilterExpr::parse("motif >= 'C-x-C'").is_err());
        assert!(FilterExpr::parse("motif = 10..20").is_err());
        assert!(FilterExpr::parse("motif_3di = 'U-V-W'").is_err());
        assert!(FilterExpr::parse("hinge_residues = -1").is_err());
        assert!(FilterExpr::parse("hinge_rmsd = -0.5").is_err());
        assert!(FilterExpr::parse("n_term_gravy(7) >= 1.0").is_err());
        assert!(FilterExpr::parse("c_term_charge(65) <= -1.0").is_err());
        assert!(FilterExpr::parse("n_term_gravy() >= 1.0").is_err());
    }

    #[test]
    fn test_biophysics_and_motif_predicates() {
        let expr = FilterExpr::parse(
            "pi >= 6.0 AND cys = 0 AND mw <= 50000 AND aliphatic_index >= 80.0 AND motif != 'N-x-[ST]' AND motif_3di = 'A-C-D' AND hinge_residues >= 2 AND hinge_rmsd >= 1.5",
        )
        .unwrap();
        let FilterExpr::And(items) = expr else {
            panic!("expected And");
        };
        assert_eq!(items.len(), 8);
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
        assert!(matches!(
            items[2],
            FilterExpr::Pred(FieldPredicate::Biophysics1d {
                metric: BiophysicsMetric::MolecularWeightDa,
                ..
            })
        ));
        assert!(matches!(
            items[3],
            FilterExpr::Pred(FieldPredicate::Biophysics1d {
                metric: BiophysicsMetric::AliphaticIndex,
                ..
            })
        ));
        assert!(matches!(
            items[4],
            FilterExpr::Pred(FieldPredicate::PrositeMotif {
                polarity: PredicatePolarity::Negated,
                ..
            })
        ));
        assert!(matches!(
            items[5],
            FilterExpr::Pred(FieldPredicate::Structure3diMotif {
                polarity: PredicatePolarity::Positive,
                ..
            })
        ));
        assert!(matches!(
            items[6],
            FilterExpr::Pred(FieldPredicate::Structure3d {
                metric: Structure3dMetric::HingeResidues,
                ..
            })
        ));
        assert!(matches!(
            items[7],
            FilterExpr::Pred(FieldPredicate::Structure3d {
                metric: Structure3dMetric::HingeRmsd,
                ..
            })
        ));
    }
}
