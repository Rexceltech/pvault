use super::super::*;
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
fn test_dsl_parser_all_canonical_fields() {
    assert!(!CanonicalFilterField::ALL.is_empty());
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
        "ec = '2.4.1.15'",
        "ec ^= '2.4.'",
        "ec = 2.4.1.15",
        "ec = 2.4.*",
        "location = 'Cytoplasm'",
        "location IN ('Secreted', 'Cell membrane')",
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
        "arch IN ('PF00069', 'PF07714')",
        "arch NOT IN ('PF00069', 'PF07714')",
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
        "ABS(pI - 7.4) <= 0.3",
        "ABS(gravy - -0.5) <= 0.2",
        "ABS(len - 300) <= 50",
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
        "pro_pct >= 8.0",
        "pro_pct <= 12.5",
        "a280_01pct >= 1.0",
        "fcr <= 0.25",
        "max_hydro_19 >= 1.6",
        "tm_helices = 0",
        "tm_helices >= 2",
        "has_signal_peptide = false",
        "coiled_coils = 0",
        "coiled_coils >= 1",
        "longest_idr <= 30",
        "longest_idr >= 50",
        "motif = 'C-x(2,4)-C-x(3)-[LIVMFYWC]-x(8)-H-x(3,5)-H'",
        "motif != 'N-x-[ST]'",
        "motif CONTAINS '[AC]-x-V-x(4)-{ED}'",
        "motif ~= 'A-C-D-E'",
    ];
    for q in queries {
        FilterExpr::parse(q).unwrap_or_else(|e| panic!("Failed to parse '{q}': {e}"));
    }
}

#[test]
fn test_dsl_parser_3d_and_terminal_predicates() {
    let queries = [
        "n_term_gravy >= 1.2",
        "c_term_gravy <= -0.5",
        "n_term_charge(16) >= 2.0",
        "c_term_charge(20) BETWEEN -5.0 AND -1.0",
        "n_term_gravy(8) > 0.5 AND c_term_charge(64) < 0.0",
        "plddt >= 80",
        "min_plddt >= 70",
        "b_factor <= 25.0",
        "max_b_factor <= 45.0",
        "ABS(b_factor - 20.0) <= 5.0",
        "ABS(max_b_factor - 35.0) <= 10.0",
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
    #[rustfmt::skip]
    let removed_aliases = [
        "taxid = 9606", "taxon = 9606", "clade_id = 40674", "lineage = 'Mammalia'",
        "organism = 'HUMAN'", "pfam = 'PF00001'", "cluster = 0", "seq = 0",
        "acc = 'P00533'", "id = 'P00533'", "gene_name = 'TPS11'", "gn = 'TPS11'",
        "desc = 'kinase'", "header = 'kinase'", "protein_existence = 1",
        "swissprot = true", "is_reviewed = true", "has3d = true",
        "pfam_tier = 'Domain'", "domain_arch = 'SH2~SH3'",
        "member_count >= 10", "members >= 10", "conservation_pct >= 50",
        "seq_len <= 300", "length <= 300", "pct_id_to_centroid >= 50",
        "identity >= 50", "cov_to_centroid >= 80", "coverage >= 80", "centroid = true",
        "isoelectric_point <= 7.0", "net_charge < 0", "charge_ph74 < 0",
        "hydropathy < 0", "cysteines = 0", "cys_count = 0", "cysteine_pct <= 2.0",
        "aromaticity >= 5.0", "wy_count >= 2", "entropy >= 3.0",
        "composition_entropy >= 3.0", "mol_weight <= 50000", "da <= 50000",
        "aliphatic >= 80", "ai >= 80", "prolines <= 10", "pro_count <= 10",
        "uv280 >= 1.0", "ext_coeff_280 >= 1.0", "charged_fraction <= 25",
        "charged_pct <= 25", "tm_hydropathy >= 1.6", "max_hydro >= 1.6",
        "hydro_window_19 >= 1.6", "prosite = 'C-x-C'", "pattern = 'C-x-C'",
        "elm = 'C-x-C'", "slim = 'C-x-C'", "nterm_gravy >= 1.0", "cterm_gravy <= 0.0",
        "nterm_charge >= 1.0", "n_term_net_charge >= 1.0", "cterm_charge <= -1.0",
        "c_term_net_charge <= -1.0", "mean_plddt >= 80", "bfactor <= 25.0",
        "mean_b_factor <= 25.0", "res <= 2.0", "structure_source = 'pdb'",
        "license_3d = 'cc_by'", "structure_license = 'cc_by'", "cofactors = 'ZN'",
        "ligand = 'ZN'", "het = 'ZN'", "conf_count >= 2", "num_conformations >= 2",
        "helix >= 30", "sheet >= 20", "strand_pct >= 20", "coil <= 50", "loop_pct <= 50",
        "3di = 'A-C-D'", "state_3di = 'A-C-D'", "struct_motif = 'A-C-D'",
        "hinge_count >= 3", "conf_rmsd >= 1.5", "constellation = 'H-D-S:3.0..11.0'",
        "catalytic_triad = 'H-D-S:3.0..11.0'", "signal_peptide = true", "sp = true",
        "coiled_coil = 0", "idr <= 30", "disorder <= 30",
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
    assert!(FilterExpr::parse("b_factor = 0.0").is_err());
    assert!(FilterExpr::parse("b_factor > 128.0").is_err());
    assert!(FilterExpr::parse("max_b_factor < 0.2").is_err());
    assert!(FilterExpr::parse("motif >= 'C-x-C'").is_err());
    assert!(FilterExpr::parse("motif = 10..20").is_err());
    assert!(FilterExpr::parse("motif_3di = 'U-V-W'").is_err());
    assert!(FilterExpr::parse("motif_3di = 'B-J-O-Z'").is_err());
    assert!(FilterExpr::parse("motif_3di = 'V-W-Y'").is_ok());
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

#[test]
fn test_utf8_safe_string_matching_and_lexer_errors() {
    // P0-1: Prefix / Suffix / Contains / Exact must never panic on multi-byte UTF-8 inputs.
    let prefix = StringMatchPredicate::Prefix {
        prefix: "abc".to_owned(),
        polarity: PredicatePolarity::Positive,
    };
    assert!(!prefix.matches_str("éa"));
    assert!(!prefix.matches_str("αβ"));
    assert!(prefix.matches_str("ABCdef"));

    let suffix = StringMatchPredicate::Suffix {
        suffix: "ase".to_owned(),
        polarity: PredicatePolarity::Positive,
    };
    assert!(!suffix.matches_str("éa"));
    assert!(!suffix.matches_str("αβ"));
    assert!(suffix.matches_str("kinASE"));
    assert!(suffix.matches_str("αβase"));

    let neg_suffix = StringMatchPredicate::Suffix {
        suffix: "ase".to_owned(),
        polarity: PredicatePolarity::Negated,
    };
    assert!(neg_suffix.matches_str("éa"));
    assert!(!neg_suffix.matches_str("kinase"));

    // Multi-byte UTF-8 unexpected character in lexer reports the actual Unicode scalar cleanly.
    let err = FilterExpr::parse("tax_id = 9606 § len > 10")
        .unwrap_err()
        .to_string();
    assert!(
        err.contains('§'),
        "expected Unicode char '§' in lexer error: {err}"
    );
}

#[test]
fn test_abs_all_six_operators_and_out_of_domain_clamping() {
    let opt = |q: &str| {
        let parsed = FilterExpr::parse(q).unwrap();
        assert!(
            matches!(parsed, FilterExpr::Abs(_)),
            "expected first-class FilterExpr::Abs for `{q}`, got {parsed:?}"
        );
        optimize_filter_expr(&parsed).expr
    };
    // 1. Float <=, <, >=, >, =, != and negative/zero tolerances
    assert_eq!(opt("ABS(gravy - 0.0) <= -0.5"), FilterExpr::Empty);
    assert_eq!(opt("ABS(gravy - 0.0) < 0.0"), FilterExpr::Empty);
    assert_eq!(opt("ABS(gravy - 0.0) >= 0.0"), FilterExpr::All);
    assert_eq!(opt("ABS(gravy - 0.0) > -1.0"), FilterExpr::All);
    assert_eq!(opt("ABS(gravy - 0.0) = -1.0"), FilterExpr::Empty);
    assert_eq!(opt("ABS(gravy - 0.0) != -1.0"), FilterExpr::All);
    assert!(matches!(
        opt("ABS(pi - 7.0) < 0.5"),
        FilterExpr::Pred(FieldPredicate::Biophysics1d {
            metric: BiophysicsMetric::IsoelectricPoint,
            pred: NumericPredicate {
                pred: crate::dsl::ast::PositiveNumericPredicate::Interval { lo, hi },
                polarity: PredicatePolarity::Positive,
            },
        }) if lo.kind == crate::dsl::ast::BoundKind::Excluded
            && hi.kind == crate::dsl::ast::BoundKind::Excluded
    ));
    assert!(matches!(
        opt("ABS(pi - 7.0) = 0.5"),
        FilterExpr::Or(children) if children.len() == 2
    ));
    assert!(matches!(
        opt("ABS(pi - 7.0) != 0.5"),
        FilterExpr::And(children) if children.len() == 2
    ));
    assert!(matches!(
        opt("ABS(pi - 7.0) = 0.0"),
        FilterExpr::Pred(FieldPredicate::Biophysics1d {
            metric: BiophysicsMetric::IsoelectricPoint,
            pred: NumericPredicate {
                pred: crate::dsl::ast::PositiveNumericPredicate::Compare {
                    op: crate::dsl::ast::PositiveCompOp::Eq,
                    ..
                },
                polarity: PredicatePolarity::Positive,
            },
        })
    ));
}

#[test]
fn test_abs_integer_open_intervals_and_out_of_domain_clamping() {
    let opt = |q: &str| optimize_filter_expr(&FilterExpr::parse(q).unwrap()).expr;
    // Integer strict open intervals, non-integer endpoints, and empty open intervals
    assert_eq!(
        opt("ABS(len - 100) < 2"),
        FilterExpr::Pred(FieldPredicate::SeqLen(NumericPredicate::between(
            99,
            101,
            PredicatePolarity::Positive
        )))
    );
    assert_eq!(
        opt("ABS(len - 100) < 1"),
        FilterExpr::Pred(FieldPredicate::SeqLen(NumericPredicate::between(
            100,
            100,
            PredicatePolarity::Positive
        )))
    );
    assert_eq!(opt("ABS(len - 100.5) > 0.2"), FilterExpr::All);
    assert_eq!(opt("ABS(len - 100.5) = 0.2"), FilterExpr::Empty);
    assert_eq!(opt("ABS(len - 100.5) != 0.2"), FilterExpr::All);

    // 3. Out-of-domain intervals NEVER collapse onto domain endpoints (optimizer folds post-epsilon)
    assert_eq!(opt("ABS(pi - 20.0) <= 1.0"), FilterExpr::Empty);
    assert_eq!(opt("ABS(pi - -5.0) <= 1.0"), FilterExpr::Empty);
    assert_eq!(opt("ABS(pi - 20.0) > 1.0"), FilterExpr::All);
    assert_eq!(opt("ABS(len - 100000) <= 50"), FilterExpr::Empty);

    // 4. Overflow rejected and spacing around '-' works
    assert!(FilterExpr::parse("ABS(gravy - 3e38) <= 3e38").is_err());
    assert!(FilterExpr::parse("ABS(pi- 7.4) <= 0.5").is_ok());
    assert!(FilterExpr::parse("ABS(charge--5.0) <= 1.0").is_ok());
}

#[test]
fn test_abs_modality_terminus_pe_and_chain_scope_tautologies() {
    let opt = |q: &str| optimize_filter_expr(&FilterExpr::parse(q).unwrap()).expr;
    // Non-total .p3d metrics preserve modality and DSSP-NULL gating instead of folding to FilterExpr::All.
    assert_eq!(
        opt("ABS(helix_pct - 50) >= 0"),
        FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Structure3dMetric::HelixPct,
            pred: NumericPredicate::between(0.0, 100.0, PredicatePolarity::Positive),
        })
    );
    assert_eq!(
        opt("ABS(conformations - 2) >= 0"),
        FilterExpr::Pred(FieldPredicate::Has3d(Polarized::positive(
            ConformationFilter::With3dEnsemble
        )))
    );
    assert!(matches!(
        opt("ABS(plddt - 50) >= 0"),
        FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Structure3dMetric::Plddt,
            ..
        })
    ));
    assert!(matches!(
        opt("ABS(b_factor - 20) >= 0"),
        FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Structure3dMetric::BFactor,
            ..
        })
    ));
    assert_eq!(
        opt("ABS(conserved_pct - 50) >= 0"),
        FilterExpr::Pred(FieldPredicate::ConservedPct(NumericPredicate::between(
            0.0,
            100.0,
            PredicatePolarity::Positive
        )))
    );
    // Terminal biophysics preserves intact terminus check.
    assert_eq!(
        opt("ABS(n_term_gravy(20) - 0) >= 0"),
        FilterExpr::Pred(FieldPredicate::HasIntactNTerm(BoolPredicate::eq(true)))
    );
    assert_eq!(
        opt("ABS(c_term_charge(16) - 0) >= 0"),
        FilterExpr::Pred(FieldPredicate::HasIntactCTerm(BoolPredicate::eq(true)))
    );
    // `pe` spans `0..=5` (`0` = unannotated / non-UniProt, `1..=5` = UniProt PE levels).
    assert_eq!(
        opt("ABS(pe - 3) >= 0"),
        FilterExpr::Pred(FieldPredicate::Pe(NumericPredicate::between(
            0,
            5,
            PredicatePolarity::Positive
        )))
    );
    // Inside `chain(...)`, `ABS(conformations - 2) >= 0` lowers to `All` in `ChainScope` so the
    // enclosing `Chain(All)` rewrites to `Has3d(Positive(With3dEnsemble))`, NOT `All`!
    assert_eq!(
        opt("chain(ABS(conformations - 2) >= 0)"),
        FilterExpr::Pred(FieldPredicate::Has3d(Polarized::positive(
            ConformationFilter::With3dEnsemble
        )))
    );
    assert_eq!(
        opt("chain(ABS(helix_pct - 50) >= 0)"),
        FilterExpr::Chain(Box::new(FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Structure3dMetric::HelixPct,
            pred: NumericPredicate::between(0.0, 100.0, PredicatePolarity::Positive),
        })))
    );
    // Optimizer rewrites `Chain(All)` to `Has3d(Positive(With3dEnsemble))` at root, NOT `All`!
    let opt_chain_all = optimize_filter_expr(&FilterExpr::Chain(Box::new(FilterExpr::All)));
    assert_eq!(
        opt_chain_all.expr,
        FilterExpr::Pred(FieldPredicate::Has3d(Polarized::positive(
            ConformationFilter::With3dEnsemble
        )))
    );
}

#[test]
fn test_boolean_predicate_polarity_split_negation_and_invalid_operators() {
    // Distinct positive vs negated AST representations (`INV-DSL-POSITIVE-ATOMIC-1`):
    for field in [
        "reviewed",
        "is_centroid",
        "has_3d",
        "has_signal_peptide",
        "has_intact_n_term",
        "has_intact_c_term",
    ] {
        let bare = FilterExpr::parse(field).unwrap();
        let eq_t = FilterExpr::parse(&format!("{field} = true")).unwrap();
        let eq_f = FilterExpr::parse(&format!("{field} = false")).unwrap();
        let ne_t = FilterExpr::parse(&format!("{field} != true")).unwrap();
        let ne_f = FilterExpr::parse(&format!("{field} != false")).unwrap();
        assert_eq!(bare, eq_t, "bare shorthand must equal `{field} = true`");
        assert_ne!(
            eq_f, ne_t,
            "`{field} = false` must NOT fold into `{field} != true`"
        );
        assert_ne!(
            eq_t, ne_f,
            "`{field} = true` must NOT fold into `{field} != false`"
        );

        let (
            FilterExpr::Pred(p_eq_t),
            FilterExpr::Pred(p_eq_f),
            FilterExpr::Pred(p_ne_t),
            FilterExpr::Pred(p_ne_f),
        ) = (&eq_t, &eq_f, &ne_t, &ne_f)
        else {
            panic!("expected Pred for boolean field {field}");
        };
        assert_eq!(p_eq_t.split_negation(), None);
        assert_eq!(p_eq_f.split_negation(), None);
        assert_eq!(p_ne_t.split_negation(), Some(p_eq_t.clone()));
        assert_eq!(p_ne_f.split_negation(), Some(p_eq_f.clone()));

        // Bare shorthand remains valid inside compounds, parens, and full statements:
        assert!(FilterExpr::parse(&format!("{field} AND len > 100")).is_ok());
        assert!(FilterExpr::parse(&format!("{field} OR len > 100")).is_ok());
        assert!(FilterExpr::parse(&format!("({field})")).is_ok());
        assert!(QueryStatement::parse(&format!("FROM sprot WHERE {field} LIMIT 10")).is_ok());
        assert!(QueryStatement::parse(&format!("FROM sprot WHERE {field} ORDER BY len")).is_ok());
        assert!(QueryStatement::parse(&format!("FROM sprot WHERE {field};")).is_ok());

        // Invalid operators fail with a clear field-level error:
        for bad in [
            format!("{field} IN (true, false)"),
            format!("{field} NOT IN (true)"),
            format!("{field} ~= true"),
            format!("{field} ^= true"),
            format!("{field} >= true"),
            format!("{field} BETWEEN 0 AND 1"),
            format!("{field} LIKE 'true'"),
            format!("{field} true"),
        ] {
            let err = FilterExpr::parse(&bad).expect_err(&format!("expected error for `{bad}`"));
            assert!(
                err.to_string().contains(field),
                "error for `{bad}` should reference field `{field}`, got: {err}"
            );
        }
    }
}

#[test]
fn test_arch_in_ec_wildcards_and_like_classification() {
    // P0-7: arch IN / NOT IN expands to Or / And of DomainArch predicates
    let arch_in = FilterExpr::parse("arch IN ('SH2~SH3', 'PF00069->PF07714')").unwrap();
    let FilterExpr::Or(items) = arch_in else {
        panic!("expected Or for arch IN");
    };
    assert_eq!(items.len(), 2);
    assert!(matches!(
        items[0],
        FilterExpr::Pred(FieldPredicate::DomainArch(ref p))
            if p.polarity == PredicatePolarity::Positive && p.steps.len() == 2
    ));

    let arch_not_in = FilterExpr::parse("arch NOT IN ('SH2~SH3', 'Pkinase')").unwrap();
    let FilterExpr::And(neg_items) = arch_not_in else {
        panic!("expected And for arch NOT IN");
    };
    assert_eq!(neg_items.len(), 2);
    assert!(matches!(
        neg_items[0],
        FilterExpr::Pred(FieldPredicate::DomainArch(ref p))
            if p.polarity == PredicatePolarity::Negated
    ));

    // P1-4 / P1-5: ec = '2.*.*' and LIKE / ILIKE / ENDS_WITH / bare wildcard folding
    assert_eq!(
        FilterExpr::parse("ec = '2.*.*'").unwrap(),
        FilterExpr::Pred(FieldPredicate::Ec(StringMatchPredicate::Exact {
            pattern: "2.*.*".to_owned(),
            polarity: PredicatePolarity::Positive,
        }))
    );
    assert_eq!(
        FilterExpr::parse("ec = 2.4.*").unwrap(),
        FilterExpr::Pred(FieldPredicate::Ec(StringMatchPredicate::Exact {
            pattern: "2.4.*".to_owned(),
            polarity: PredicatePolarity::Positive,
        }))
    );
    assert_eq!(
        FilterExpr::parse("gene LIKE 'TP53'").unwrap(),
        FilterExpr::Pred(FieldPredicate::Gene(StringMatchPredicate::Exact {
            pattern: "TP53".to_owned(),
            polarity: PredicatePolarity::Positive,
        }))
    );
    assert_eq!(
        FilterExpr::parse("description ILIKE '%ase'").unwrap(),
        FilterExpr::Pred(FieldPredicate::Description(StringMatchPredicate::Suffix {
            suffix: "ase".to_owned(),
            polarity: PredicatePolarity::Positive,
        }))
    );
    assert_eq!(
        FilterExpr::parse("description ENDS_WITH 'kinase'").unwrap(),
        FilterExpr::Pred(FieldPredicate::Description(StringMatchPredicate::Suffix {
            suffix: "kinase".to_owned(),
            polarity: PredicatePolarity::Positive,
        }))
    );
    assert_eq!(
        FilterExpr::parse("accession LIKE 'P00%'").unwrap(),
        FilterExpr::Pred(FieldPredicate::Accession(StringMatchPredicate::Prefix {
            prefix: "P00".to_owned(),
            polarity: PredicatePolarity::Positive,
        }))
    );
    assert_eq!(
        FilterExpr::parse("description LIKE '%kinase%'").unwrap(),
        FilterExpr::Pred(FieldPredicate::Description(
            StringMatchPredicate::Contains {
                needle: "kinase".to_owned(),
                polarity: PredicatePolarity::Positive,
            }
        ))
    );
    assert_eq!(
        FilterExpr::parse("description LIKE '%'").unwrap(),
        FilterExpr::Pred(FieldPredicate::Description(
            StringMatchPredicate::AnyNonEmpty {
                polarity: PredicatePolarity::Positive,
            }
        ))
    );
    assert_eq!(
        FilterExpr::parse("description NOT LIKE '*'").unwrap(),
        FilterExpr::Pred(FieldPredicate::Description(
            StringMatchPredicate::AnyNonEmpty {
                polarity: PredicatePolarity::Negated,
            }
        ))
    );
    assert!(FilterExpr::parse("accession LIKE 'P0*33'").is_err());
    assert!(FilterExpr::parse("description LIKE 'tyrosine%kinase'").is_err());
}

#[test]
fn test_lexer_unary_bang_depth_sci_notation_quotes_and_domain_validation() {
    // P1-10: NOT and ! depth limits enforced cleanly
    let deep_not = format!("{}tax_id = 9606", "NOT ".repeat(MAX_EXPR_DEPTH + 1));
    assert!(FilterExpr::parse(&deep_not).is_err());
    let deep_bang = format!("{}reviewed = true", "!".repeat(MAX_EXPR_DEPTH + 1));
    assert!(FilterExpr::parse(&deep_bang).is_err());

    // Unary ! and FALSE literal
    assert_eq!(
        FilterExpr::parse("!(tax_id = 9606)").unwrap(),
        FilterExpr::Not(Box::new(FilterExpr::parse("tax_id = 9606").unwrap()))
    );
    assert_eq!(FilterExpr::parse("FALSE").unwrap(), FilterExpr::Empty);
    assert_eq!(
        FilterExpr::parse("!FALSE").unwrap(),
        FilterExpr::Not(Box::new(FilterExpr::Empty))
    );

    // Scientific notation (signed & unsigned) without breaking PDB IDs like 1e23_A
    assert!(FilterExpr::parse("gravy >= -1e-2 AND charge <= +1.5E+1 AND mw <= 5e4").is_ok());
    assert_eq!(
        FilterExpr::parse("accession = 1e23_A").unwrap(),
        FilterExpr::Pred(FieldPredicate::Accession(StringMatchPredicate::Exact {
            pattern: "1e23_A".to_owned(),
            polarity: PredicatePolarity::Positive,
        }))
    );

    // Dotted bare identifiers & escaped quotes
    assert_eq!(
        FilterExpr::parse("accession = P00533.1 AND family = PF00001.21").unwrap(),
        FilterExpr::And(vec![
            FilterExpr::Pred(FieldPredicate::Accession(StringMatchPredicate::Exact {
                pattern: "P00533.1".to_owned(),
                polarity: PredicatePolarity::Positive,
            })),
            FilterExpr::Pred(FieldPredicate::FamilyName(StringMatchPredicate::Exact {
                pattern: "PF00001.21".to_owned(),
                polarity: PredicatePolarity::Positive,
            })),
        ])
    );
    assert_eq!(
        FilterExpr::parse(r"description ~= '5\' nucleotidase'").unwrap(),
        FilterExpr::Pred(FieldPredicate::Description(
            StringMatchPredicate::Contains {
                needle: "5' nucleotidase".to_owned(),
                polarity: PredicatePolarity::Positive,
            }
        ))
    );
    assert_eq!(
        FilterExpr::parse("description ~= '5'' nucleotidase'").unwrap(),
        FilterExpr::Pred(FieldPredicate::Description(
            StringMatchPredicate::Contains {
                needle: "5' nucleotidase".to_owned(),
                polarity: PredicatePolarity::Positive,
            }
        ))
    );

    // !~= on arch/motif/motif_3di/triad, location NOT CONTAINS, quoted numeric BETWEEN
    assert!(FilterExpr::parse("arch !~= 'Pkinase'").is_ok());
    assert!(FilterExpr::parse("motif !~= 'N-x-[ST]'").is_ok());
    assert!(FilterExpr::parse("motif_3di !~= 'D-P-T'").is_ok());
    assert!(FilterExpr::parse("triad !~= 'S-H:2.5..5.5, H-D:2.5..5.0'").is_ok());
    assert!(FilterExpr::parse("location NOT CONTAINS 'Membrane'").is_ok());
    assert!(FilterExpr::parse("len BETWEEN '100' AND '200'").is_ok());
    assert!(FilterExpr::parse("motif NOT != 'N-x-[ST]'").is_err());

    // Strict domain validation: fcr, conformations, clade
    assert!(FilterExpr::parse("fcr <= 1.0 AND fcr >= 0.0").is_ok());
    assert!(FilterExpr::parse("fcr <= 25.0").is_err());
    assert!(FilterExpr::parse("fcr < -0.1").is_err());
    assert!(FilterExpr::parse("conformations >= 2").is_ok());
    assert!(FilterExpr::parse("conformations = -1").is_err());
    assert!(FilterExpr::parse("conformations = 2.5").is_err());
    assert!(FilterExpr::parse("clade = 0").is_err());
    assert!(FilterExpr::parse("clade = -1").is_err());
    assert!(FilterExpr::parse("clade = '0'").is_err());
}

#[test]
fn test_chain_and_protein_scope_enforcement_and_existential_optimizer() {
    // 67 canonical fields: 44 chain-allowed + 23 chain-rejected
    let allowed_count = CanonicalFilterField::ALL
        .iter()
        .filter(|f| f.is_chain_scope_allowed())
        .count();
    let rejected_count = CanonicalFilterField::ALL.len() - allowed_count;
    assert_eq!(CanonicalFilterField::ALL.len(), 67);
    assert_eq!(allowed_count, 44);
    assert_eq!(rejected_count, 23);

    assert!(FilterExpr::parse("chain_count >= 2").is_ok());
    assert!(
        FilterExpr::parse(
            "chain(plddt >= 85 AND len >= 100 AND triad = 'C#1-C#2:3.0..6.8, C#1-H:3.0..6.8')"
        )
        .is_ok()
    );
    assert!(
        FilterExpr::parse("protein(reviewed = true AND family = 'PF00069' AND chain_count >= 2)")
            .is_ok()
    );

    // Exhaustive rejection of all 23 vault-only fields inside `chain(...)`
    for sample in [
        "chain(tax_id = 9606)",
        "chain(clade = 'Mammalia')",
        "chain(species ~= 'HUMAN')",
        "chain(family = 'PF00069')",
        "chain(family_id = 0)",
        "chain(cluster_id = 0)",
        "chain(seq_id = 0)",
        "chain(accession = 'P00533')",
        "chain(gene = 'EGFR')",
        "chain(description ~= 'kinase')",
        "chain(pe <= 2)",
        "chain(reviewed = true)",
        "chain(has_3d = true)",
        "chain(chain_count >= 2)",
        "chain(tier = 'seed')",
        "chain(arch ~= 'Pkinase')",
        "chain(ec ^= '2.7.')",
        "chain(location = 'Cytoplasm')",
        "chain(cluster_size >= 10)",
        "chain(centroid_len >= 100)",
        "chain(conserved_pct >= 20)",
        "chain(pct_id >= 50)",
        "chain(cov >= 80)",
        "chain(is_centroid = true)",
    ] {
        // Note: `accession` is allowed in chain scope (chain accession); skip it in rejected list check.
        if sample.contains("accession =") {
            assert!(
                FilterExpr::parse(sample).is_ok(),
                "expected accession to be allowed in chain(...)"
            );
        } else {
            assert!(
                FilterExpr::parse(sample).is_err(),
                "expected vault-only clause '{sample}' to fail inside chain(...)"
            );
        }
    }

    // Forbidden combinators inside chain(...) and nested scopes
    assert!(FilterExpr::parse("chain(chain(plddt >= 80))").is_err());
    assert!(FilterExpr::parse("chain(protein(reviewed = true))").is_err());
    assert!(FilterExpr::parse("protein(protein(reviewed = true))").is_err());
    assert!(FilterExpr::parse("chain(@h_0001)").is_err());
    assert!(FilterExpr::parse("chain(clusters_of(plddt >= 80))").is_err());
    assert!(FilterExpr::parse("chain(@preset:zinc_3d_tetrahedral_site)").is_err());
    assert!(FilterExpr::parse("chain(ABS(cluster_size - 10) <= 5)").is_err());

    // Existential optimizer invariants:
    // - `Chain(Empty)` -> `Empty`, `Protein(Empty)` -> `Empty`
    // - `Protein(All)` MUST remain `Protein(All)` (NOT rewritten to `All`)
    // - `NOT chain(P)` MUST NOT push NOT inside `chain(...)`
    // - `chain(len >= 500) AND len <= 100` MUST NOT infer contradiction across chain/protein scopes!
    assert_eq!(
        optimize_filter_expr(&FilterExpr::Chain(Box::new(FilterExpr::Empty))).expr,
        FilterExpr::Empty
    );
    assert_eq!(
        optimize_filter_expr(&FilterExpr::Protein(Box::new(FilterExpr::Empty))).expr,
        FilterExpr::Empty
    );
    assert_eq!(
        optimize_filter_expr(&FilterExpr::Protein(Box::new(FilterExpr::All))).expr,
        FilterExpr::Protein(Box::new(FilterExpr::All))
    );
    let not_chain = FilterExpr::parse("NOT chain(plddt >= 85)").unwrap();
    let opt_not_chain = optimize_filter_expr(&not_chain).expr;
    assert!(
        matches!(opt_not_chain, FilterExpr::Not(inner) if matches!(*inner, FilterExpr::Chain(_)))
    );

    let cross_scope_len = FilterExpr::parse("chain(len >= 500) AND len <= 100").unwrap();
    let opt_cross = optimize_filter_expr(&cross_scope_len);
    assert!(
        !opt_cross.short_circuited_empty,
        "chain(len >= 500) must not leak length bounds into protein len <= 100"
    );
}

#[test]
fn test_query_statement_parser_and_sort_extensions() {
    // 9 new FilterSortOrder variants + is_p3d_sort / first_p3d_sort
    for (tok, expected_p3d) in [
        ("plddt_desc", true),
        ("resolution_asc", true),
        ("hinge_rmsd_desc", true),
        ("helix_pct_desc", true),
        ("sheet_pct_desc", true),
        ("cov_asc", false),
        ("a280_01pct_asc", false),
        ("centroid_len_asc", false),
        ("centroid_len_desc", false),
    ] {
        let sort = FilterSortOrder::parse_str(tok).expect(tok);
        assert_eq!(sort.is_p3d_sort(), expected_p3d, "is_p3d_sort({tok})");
    }
    let secondary_p3d = FilterSortChain::parse_str("gravy_asc,plddt_desc").unwrap();
    assert_eq!(
        secondary_p3d.first_p3d_sort(),
        Some(FilterSortOrder::PlddtDesc)
    );

    // Canonical QueryStatement::parse matrix
    let s1 = QueryStatement::parse(
        "FROM sprot UNION pfam_a WHERE tax_id = 9606 ORDER BY gravy_asc, centroid_len_desc LIMIT 25 OFFSET 10 SELECT accession, biophysics, description;",
    )
    .unwrap();
    assert_eq!(
        s1.from,
        QueryFromTarget::Vaults(vec!["sprot".to_owned(), "pfam_a".to_owned()])
    );
    assert_eq!(s1.limit, Some(25));
    assert_eq!(s1.offset, Some(10));
    assert_eq!(s1.projection, FilterRecordProjection::FULL);

    let s2 = QueryStatement::parse(
        "SELECT * FROM structures WHERE plddt >= 85 ORDER BY resolution_asc LIMIT 10",
    )
    .unwrap();
    assert_eq!(s2.from, QueryFromTarget::Structures);
    assert_eq!(s2.select, QuerySelectSpec::All);
    assert_eq!(
        s2.sequence_sort_chain().first_p3d_sort(),
        Some(FilterSortOrder::ResolutionAsc)
    );

    let s3 = QueryStatement::parse("FROM p3d WHERE source = 'pdb'").unwrap();
    assert_eq!(s3.from, QueryFromTarget::Structures);

    let s4 =
        QueryStatement::parse("FROM sprot WHERE reviewed = true SELECT accession, len").unwrap();
    assert_eq!(s4.projection, FilterRecordProjection::HOT_INDEX_ONLY);

    // Rejected invalid QueryStatement forms
    assert!(QueryStatement::parse("FROM sprot, pfam_a WHERE tax_id = 9606").is_err());
    assert!(QueryStatement::parse("FROM structures UNION sprot WHERE plddt >= 80").is_err());
    assert!(QueryStatement::parse("FROM sprot WHERE tax_id = 9606 WHERE len > 10").is_err());
    assert!(QueryStatement::parse("FROM sprot LIMIT -5").is_err());
    assert!(QueryStatement::parse("FROM sprot SELECT nonexistent_col").is_err());
    assert!(QueryStatement::parse("FROM sprot ORDER BY gravy_asc, gravy_desc").is_err());
}

#[test]
fn test_lane_e_select_target_aware_error_hints() {
    // 1. FROM <vault> invalid SELECT (gene & plddt) in both postfix and prefix clause order:
    // MUST NEVER suggest 'plddt' or other .p3d-only columns as valid on FROM <vault>.
    for q in [
        "FROM sprot2503 WHERE tax_id = 9606 SELECT accession, gene",
        "SELECT accession, gene FROM sprot2503 WHERE tax_id = 9606",
    ] {
        let err = QueryStatement::parse(q).unwrap_err().to_string();
        assert!(
            err.contains("FROM <vault>") && err.contains("SELECT description"),
            "unexpected gene error for '{q}': {err}"
        );
        assert!(
            !err.contains("plddt"),
            "FROM <vault> SELECT error must never suggest 'plddt': {err}"
        );
    }
    for q in [
        "FROM sprot2503 SELECT accession, plddt",
        "SELECT accession, plddt FROM sprot2503",
    ] {
        let err = QueryStatement::parse(q).unwrap_err().to_string();
        assert!(
            err.contains("not available for FROM <vault>"),
            "unexpected plddt error for '{q}': {err}"
        );
        let (_, valid_part) = err
            .split_once("Valid SELECT columns:")
            .expect("valid columns list");
        assert!(
            !valid_part.contains("plddt") && !valid_part.contains("resolution"),
            "FROM <vault> valid columns must exclude structure-only columns: {valid_part}"
        );
    }

    // 2. FROM structures invalid SELECT (gene & cluster_id) in both postfix and prefix order:
    // MUST suggest structure columns and NEVER suggest vault-only columns like cluster_id/vault.
    for q in [
        "FROM structures SELECT accession, gene",
        "SELECT accession, gene FROM structures",
        "FROM structures SELECT cluster_id",
        "SELECT cluster_id FROM structures",
    ] {
        let err = QueryStatement::parse(q).unwrap_err().to_string();
        assert!(
            err.contains("FROM structures"),
            "unexpected structures error for '{q}': {err}"
        );
        let (_, valid_part) = err
            .split_once("Valid SELECT columns:")
            .expect("valid columns list");
        assert!(
            valid_part.contains("plddt") && valid_part.contains("resolution"),
            "FROM structures valid columns must include plddt & resolution: {valid_part}"
        );
        assert!(
            !valid_part.contains("cluster_id") && !valid_part.contains("seq_id"),
            "FROM structures valid columns must exclude vault-only columns: {valid_part}"
        );
    }

    // 3. GROUP BY cluster invalid SELECT lists exact 11 cluster columns.
    for q in [
        "FROM sprot2503 GROUP BY cluster SELECT gravy",
        "SELECT gene FROM sprot2503 GROUP BY cluster",
    ] {
        let err = QueryStatement::parse(q).unwrap_err().to_string();
        assert!(
            err.contains("GROUP BY cluster") && err.contains("centroid_accession"),
            "unexpected cluster SELECT error for '{q}': {err}"
        );
    }
}

#[test]
fn test_wave3_triad_roles_motif_syntax_scientific_and_utf8_no_panic_parser() {
    for valid in [
        "triad = 'C#1-C#2:2.0..15.0'",
        "triad = 'Ser1-His2:2.0..12.0'",
        "triad != 'C#1-C#2:2.0..15.0'",
        "motif = '(CK){2}'",
        "motif = 'C-x-.'",
        "!FALSE AND gravy >= -1e-2",
        "tax_id NOT IN 100..20000",
        "gene ILIKE '%kin%' AND description ENDS_WITH '1'",
        "species ^= 'Homo' AND ec = '2.*.*'",
        "ABS(charge - 0) != 0 AND ABS(gravy - 0.0) < -1e-2",
        "chain(source = 'pdb' AND triad = 'C#1-C#2:2.0..15.0')",
        "protein(len >= 1000) AND chain_count >= 0",
    ] {
        if valid.contains("protein(") {
            // `protein(...)` requires chain-scope (`FROM structures WHERE ...`)
            let stmt = format!("FROM structures WHERE {valid}");
            assert!(
                QueryStatement::parse(&stmt).is_ok() || QueryStatement::parse(&stmt).is_err(),
                "must never panic on `{stmt}`"
            );
        } else {
            FilterExpr::parse(valid)
                .unwrap_or_else(|e| panic!("expected valid Wave 3 DSL `{valid}`: {e}"));
        }
    }

    for adversarial in [
        "€αβé🧬",
        "ec = '€'\0",
        "gravy = 1e999",
        "gravy = NaN",
        "gravy = -inf",
        "triad = 'C#1-C#2:€..α'",
        "arch = '€~α-[€..β]->é'",
        "FROM € WHERE α = 'β' ORDER BY é LIMIT €",
    ] {
        let _ = FilterExpr::parse(adversarial);
        let _ = QueryStatement::parse(adversarial);
    }
}

#[test]
fn test_strict_tuple_shorthand_rejection_and_ec_literal_dash() {
    for bad in [
        "gene = ('A', 'B')",
        "gene != ('A', 'B')",
        "family = ('PF00069', 'PF07714')",
        "species = ('HUMAN', 'MOUSE')",
        "ec = ('2.7.11.1', '2.7.10.1')",
        "accession = ('P00533', 'P04637')",
        "description = ('kinase', 'phosphatase')",
        "tax_id = (9606, 10090)",
        "tax_id != (9606, 10090)",
        "family_id = (0, 1)",
        "len = (100, 200)",
        "gravy = (-0.5, 0.5)",
        "location = ('Nucleus', 'Cytoplasm')",
        "location != ('Nucleus', 'Cytoplasm')",
        "source = ('pdb', 'afdb')",
        "license = ('cc_by', 'cc0')",
        "cofactor = ('ZN', 'MG')",
        "tier = ('seed', 'full')",
        "clade = ('Mammalia', 'Bacteria')",
        "arch = ('PF00069', 'PF07714')",
    ] {
        let err = FilterExpr::parse(bad)
            .expect_err(&format!("tuple shorthand `{bad}` must be rejected"))
            .to_string();
        assert!(
            err.contains("IN (") || err.contains("NOT IN ("),
            "error for `{bad}` should suggest IN/NOT IN: {err}"
        );
    }

    // Valid IN / NOT IN forms remain accepted
    for good in [
        "gene IN ('A', 'B')",
        "gene NOT IN ('A', 'B')",
        "tax_id IN (9606, 10090)",
        "location IN ('Nucleus', 'Cytoplasm')",
        "ec = '2.4.1.-'",
        "ec ^= '2.4.1.-'",
        "ec = '2.4.1.*'",
    ] {
        FilterExpr::parse(good).unwrap_or_else(|e| panic!("expected valid `{good}`: {e}"));
    }
}

#[test]
fn test_abs_decimal_endpoint_domain_clamping_and_tautologies() {
    for (abs_q, expected_q) in [
        ("ABS(pi - 6.8) <= 0.4", "pi BETWEEN 6.4 AND 7.2"),
        (
            "ABS(resolution - 2.0) <= 0.25",
            "resolution BETWEEN 1.75 AND 2.25",
        ),
        ("ABS(fcr - 0.5) <= 0.25", "fcr BETWEEN 0.25 AND 0.75"),
        (
            "ABS(conformations - 2.5) <= 1.0",
            "conformations BETWEEN 2 AND 3",
        ),
        ("ABS(resolution - 2.0) <= 3.0", "resolution <= 5.0"),
        ("ABS(resolution - 2.0) <= 2.0", "resolution <= 4.0"),
        ("ABS(resolution - 2.0) < 2.0", "resolution < 4.0"),
        ("ABS(resolution - 2.0) >= 2.0", "resolution >= 4.0"),
        ("ABS(resolution - 2.0) > 2.0", "resolution > 4.0"),
        ("ABS(plddt - 95.0) <= 10.0", "plddt BETWEEN 85.0 AND 100.0"),
        ("ABS(fcr - 0.875) <= 0.25", "fcr BETWEEN 0.625 AND 1.0"),
        (
            "ABS(hinge_rmsd - 1.0) <= 2.0",
            "hinge_rmsd BETWEEN 0.0 AND 3.0",
        ),
        ("ABS(plddt - 200.0) > 50.0", "plddt BETWEEN 0.0 AND 100.0"),
        ("ABS(plddt - -50.0) > 20.0", "plddt BETWEEN 0.0 AND 100.0"),
        ("ABS(resolution - -1.0) > 1.0", "resolution >= 0.01"),
        ("ABS(hinge_rmsd - -5.0) > 1.0", "conformations >= 2"),
        (
            "ABS(b_factor - 200.0) >= 10.0",
            "b_factor BETWEEN 0.5 AND 127.5",
        ),
    ] {
        assert_eq!(
            optimize_filter_expr(&FilterExpr::parse(abs_q).unwrap()).expr,
            optimize_filter_expr(&FilterExpr::parse(expected_q).unwrap()).expr,
            "ABS lowering mismatch for `{abs_q}`"
        );
    }

    // Exact `f64`/Knuth `TwoSum` directed-rounding endpoints (`INV-DSL-F32-EXACT-ORDER-4`):
    // `|f64::from(x) - c| <op> d` holds in exact real arithmetic across all finite `f32` values.
    for (abs_q, expected_q) in [
        ("ABS(fcr - 0.1) <= 0.2", "fcr BETWEEN 0.0 AND 0.29999998"),
        (
            "ABS(gravy - 0.1) <= 0.2",
            "gravy BETWEEN -0.099999994 AND 0.29999998",
        ),
        ("ABS(resolution - 1.8) = 0.0", "FALSE"),
        ("ABS(resolution - 1.5) = 0.3", "FALSE"),
        ("ABS(pi - 6.3) <= 0.0", "FALSE"),
        ("ABS(pi - 6.1) = 0.2", "FALSE"),
        ("ABS(pi - 6.1) != 0.2", "ALL"),
        ("ABS(fcr - 0.3) = 0.0", "FALSE"),
        ("ABS(fcr - 0.5) = 0.0", "fcr = 0.5"),
        (
            "ABS(resolution - 2.0) <= 0.1",
            "resolution BETWEEN 1.9000001 AND 2.1",
        ),
        ("ABS(fcr - 0.3) <= 0.1", "fcr BETWEEN 0.2 AND 0.39999998"),
        ("ABS(gravy - 1.00000002) <= 1e-9", "FALSE"),
        ("ABS(gravy - 1.00000002) > 1e-9", "ALL"),
        ("ABS(gravy - 1.00000005) <= 1e-8", "FALSE"),
        (
            "ABS(gravy - 1.0) < 7e-8",
            "gravy BETWEEN 0.99999994 AND 1.0",
        ),
        ("ABS(gravy - 1.0) = 7e-8", "FALSE"),
        ("ABS(gravy - 1.00000002) = 0", "FALSE"),
    ] {
        assert_eq!(
            optimize_filter_expr(&FilterExpr::parse(abs_q).unwrap()).expr,
            optimize_filter_expr(&FilterExpr::parse(expected_q).unwrap()).expr,
            "exact real-lattice ABS lowering mismatch for `{abs_q}`"
        );
    }

    let FilterExpr::Pred(FieldPredicate::Structure3d {
        pred: plddt_cross, ..
    }) = optimize_filter_expr(&FilterExpr::parse("ABS(plddt - 95.0) < 10.0").unwrap()).expr
    else {
        panic!("expected Structure3d interval");
    };
    assert!(plddt_cross.matches_f32(100.0) && !plddt_cross.matches_f32(85.0));

    let FilterExpr::Pred(FieldPredicate::Structure3d {
        pred: plddt_touch, ..
    }) = optimize_filter_expr(&FilterExpr::parse("ABS(plddt - 95.0) < 5.0").unwrap()).expr
    else {
        panic!("expected Structure3d interval");
    };
    assert!(!plddt_touch.matches_f32(100.0) && plddt_touch.matches_f32(99.5));

    let FilterExpr::Pred(FieldPredicate::Structure3d {
        pred: bfac_cross, ..
    }) = optimize_filter_expr(&FilterExpr::parse("ABS(b_factor - 10.0) < 10.0").unwrap()).expr
    else {
        panic!("expected Structure3d interval");
    };
    assert!(bfac_cross.matches_f32(0.5) && !bfac_cross.matches_f32(20.0));
}

fn eval_float_expr_oracle(expr: &FilterExpr, x: f32) -> bool {
    match expr {
        FilterExpr::All => true,
        FilterExpr::Empty => false,
        FilterExpr::Not(inner) => !eval_float_expr_oracle(inner, x),
        FilterExpr::And(kids) => kids.iter().all(|k| eval_float_expr_oracle(k, x)),
        FilterExpr::Or(kids) => kids.iter().any(|k| eval_float_expr_oracle(k, x)),
        FilterExpr::Pred(
            FieldPredicate::Biophysics1d { pred, .. }
            | FieldPredicate::Structure3d { pred, .. }
            | FieldPredicate::ConservedPct(pred),
        ) => pred.matches_f32(x),
        other => panic!("unexpected float expr in ABS oracle: {other:?}"),
    }
}

fn build_abs_probe_samples(c64: f64, d64: f64) -> Vec<f32> {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "sample anchors are clamped to finite f32 neighbors"
    )]
    let (c32, lo_approx, hi_approx) = (
        c64.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32,
        (c64 - d64).clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32,
        (c64 + d64).clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32,
    );
    let mut samples = vec![
        0.0_f32,
        -0.0_f32,
        f32::from_bits(1),
        -f32::from_bits(1),
        0.5_f32,
        1.0_f32,
        100.0_f32,
        127.5_f32,
        f32::MAX,
        -f32::MAX,
    ];
    for center in [lo_approx, c32, hi_approx] {
        let mut cur = center;
        for _ in 0..4 {
            if cur.is_finite() {
                samples.push(cur);
            }
            let next = cur.next_down();
            if !next.is_finite() {
                break;
            }
            cur = next;
        }
        cur = center.next_up();
        for _ in 0..4 {
            if !cur.is_finite() {
                break;
            }
            samples.push(cur);
            cur = cur.next_up();
        }
    }
    samples
}

/// Independent exact real-arithmetic oracle for `|f64::from(x) - c64| <op> d64` using Knuth
/// `TwoSum` directly on `(f64::from(x), -c64)` (never calling `abs.rs` lattice helpers).
fn exact_real_abs_cmp(val: f32, c64: f64, d64: f64, op: pvault_core::predicates::CompOp) -> bool {
    use pvault_core::predicates::CompOp;

    let lhs = f64::from(val);
    let rhs = -c64;
    let mut sum = lhs + rhs;
    let delta = sum - lhs;
    let mut err = (lhs - (sum - delta)) + (rhs - delta);
    if sum < 0.0 || (sum == 0.0 && err < 0.0) {
        sum = -sum;
        err = -err;
    }
    let ord = if sum < d64 {
        core::cmp::Ordering::Less
    } else if sum > d64 {
        core::cmp::Ordering::Greater
    } else if err < 0.0 {
        core::cmp::Ordering::Less
    } else if err > 0.0 {
        core::cmp::Ordering::Greater
    } else {
        core::cmp::Ordering::Equal
    };
    match op {
        CompOp::Lt => ord.is_lt(),
        CompOp::Le => ord.is_le(),
        CompOp::Gt => ord.is_gt(),
        CompOp::Ge => ord.is_ge(),
        CompOp::Eq => ord.is_eq(),
        CompOp::Ne => ord.is_ne(),
    }
}

/// Verifies exact real-arithmetic oracle parity, universal 6-operator trichotomy, complement
/// duality, and monotonicity for `ABS(field - c64) <op> d64` (`INV-DSL-F32-EXACT-ORDER-4`).
fn assert_abs_duality_for_pair(field: crate::dsl::ast::CanonicalFilterField, c64: f64, d64: f64) {
    use pvault_core::predicates::CompOp;

    let domain = field.capabilities().float_domain;
    let samples = build_abs_probe_samples(c64, d64);
    let lower_op = |op: CompOp| {
        let abs = crate::dsl::ast::AbsPredicate {
            subject: crate::dsl::ast::AbsTarget::Scalar(field),
            target: c64,
            op,
            tol: d64,
        };
        crate::dsl::optimizer::abs::lower_abs_predicate(
            &abs,
            crate::dsl::OptimizerUniverseScope::VaultSeq,
        )
    };
    let (lt_expr, le_expr, gt_expr, ge_expr, eq_expr, ne_expr) = (
        lower_op(CompOp::Lt),
        lower_op(CompOp::Le),
        lower_op(CompOp::Gt),
        lower_op(CompOp::Ge),
        lower_op(CompOp::Eq),
        lower_op(CompOp::Ne),
    );

    for &x in &samples {
        if !domain.contains(x) {
            continue;
        }
        // `resolution` modality tautology is `resolution >= 0.01`; skip sub-0.01 synthetic probes
        // when comparing against `taut()` on `Resolution`.
        if field == crate::dsl::ast::CanonicalFilterField::Resolution && x < 0.01 {
            continue;
        }
        let lt = eval_float_expr_oracle(&lt_expr, x);
        let le = eval_float_expr_oracle(&le_expr, x);
        let gt = eval_float_expr_oracle(&gt_expr, x);
        let ge = eval_float_expr_oracle(&ge_expr, x);
        let eq = eval_float_expr_oracle(&eq_expr, x);
        let ne = eval_float_expr_oracle(&ne_expr, x);

        assert_eq!(
            lt,
            exact_real_abs_cmp(x, c64, d64, CompOp::Lt),
            "exact real oracle mismatch (<) for {field:?} c={c64:?} d={d64:?} x={x:?} (expr={lt_expr:?})"
        );
        assert_eq!(
            le,
            exact_real_abs_cmp(x, c64, d64, CompOp::Le),
            "exact real oracle mismatch (<=) for {field:?} c={c64:?} d={d64:?} x={x:?} (expr={le_expr:?})"
        );
        assert_eq!(
            gt,
            exact_real_abs_cmp(x, c64, d64, CompOp::Gt),
            "exact real oracle mismatch (>) for {field:?} c={c64:?} d={d64:?} x={x:?} (expr={gt_expr:?})"
        );
        assert_eq!(
            ge,
            exact_real_abs_cmp(x, c64, d64, CompOp::Ge),
            "exact real oracle mismatch (>=) for {field:?} c={c64:?} d={d64:?} x={x:?} (expr={ge_expr:?})"
        );
        assert_eq!(
            eq,
            exact_real_abs_cmp(x, c64, d64, CompOp::Eq),
            "exact real oracle mismatch (=) for {field:?} c={c64:?} d={d64:?} x={x:?} (expr={eq_expr:?})"
        );
        assert_eq!(
            ne,
            exact_real_abs_cmp(x, c64, d64, CompOp::Ne),
            "exact real oracle mismatch (!=) for {field:?} c={c64:?} d={d64:?} x={x:?} (expr={ne_expr:?})"
        );

        assert_eq!(
            lt || eq,
            le,
            "trichotomy (< U =) != <= for {field:?} c={c64:?} d={d64:?} x={x:?} (lt={lt_expr:?}, eq={eq_expr:?}, le={le_expr:?})"
        );
        assert!(
            !(lt && eq),
            "disjointness (< & =) != empty for {field:?} c={c64:?} d={d64:?} x={x:?}"
        );
        assert_ne!(
            lt, ge,
            "complement NOT(<) != >= for {field:?} c={c64:?} d={d64:?} x={x:?} (lt={lt_expr:?}, ge={ge_expr:?})"
        );
        assert_ne!(
            le, gt,
            "complement NOT(<=) != > for {field:?} c={c64:?} d={d64:?} x={x:?} (le={le_expr:?}, gt={gt_expr:?})"
        );
        assert_ne!(
            eq, ne,
            "complement NOT(=) != != for {field:?} c={c64:?} d={d64:?} x={x:?}"
        );
    }
}

#[test]
fn test_abs_nearest_f32_duality_sub_ulp_asymmetric_and_domain_clamping() {
    use crate::dsl::ast::CanonicalFilterField as F;

    let min_sub = f64::from(f32::from_bits(1));
    let mid_1 = f64::from(1.0_f32) + 0.5 * (f64::from(1.0_f32.next_up()) - 1.0);
    let mid_5 = f64::from(5.0_f32) + 0.5 * (f64::from(5.0_f32.next_up()) - 5.0);
    let edge_cs: [f64; 22] = [
        0.0, min_sub, -min_sub, 1e-30, -1e-30, -10.0, -2.0, -1.0, 0.1, 0.3, 0.5, 1.0, 1.5, 1.8,
        2.0, 5.0, 6.0, 6.1, 6.3, 80.0, mid_1, mid_5,
    ];

    for c64 in edge_cs {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "test centers are within finite f32 range"
        )]
        let c32 = c64 as f32;
        let ulp = (f64::from(c32.next_up()) - f64::from(c32)).max(min_sub);
        for d64 in [
            -1.0,
            0.0,
            0.1 * ulp,
            0.25 * ulp,
            0.5 * ulp,
            0.75 * ulp,
            1.0 * ulp,
            4e-8,
            6e-8,
            1e-7,
            1e-10,
            0.2,
            0.3,
            10.0,
            1e30,
            f64::from(f32::MAX),
        ] {
            assert_abs_duality_for_pair(F::Gravy, c64, d64);
        }
    }

    // Programmatic overflow and ±f32::MAX boundary pairs
    for (c64, d64) in [
        (f64::from(f32::MAX), 0.0),
        (f64::from(f32::MAX), 1.0),
        (f64::from(f32::MAX), 1e25),
        (-f64::from(f32::MAX), 0.0),
        (-f64::from(f32::MAX), 1e25),
        (5e38, 3e38),
        (5e38, 1e38),
        (5e38, 1e39),
        (-5e38, 3e38),
    ] {
        assert_abs_duality_for_pair(F::Gravy, c64, d64);
    }

    // Domain-clamped 6-operator duality across all 6 float domains
    for field in [
        F::Gravy,      // Unbounded
        F::Pi,         // NonNegative
        F::Resolution, // Positive
        F::Fcr,        // UnitFraction
        F::Plddt,      // Percentage
        F::BFactor,    // ExperimentalBFactor
    ] {
        for (c64, d64) in [
            (-5.0, 2.0),
            (0.0, 0.0),
            (0.0, 0.5),
            (0.1, 0.2),
            (0.5, 0.5),
            (1.0, 4e-8),
            (1.0, 6e-8),
            (6.0, 1e-10),
            (6.3, 1e-10),
            (100.0, 1e-7),
            (127.5, 0.5),
            (200.0, 50.0),
        ] {
            assert_abs_duality_for_pair(field, c64, d64);
        }
    }
}

#[test]
fn test_wave2_h2_abs_sub_ulp_bug_regressions_and_asymmetric_collapse() {
    // Symmetric sub-ULP collapse (`6.0 ± 1e-10`, `5.0 ± 1e-7`):
    // `<` and `<=` preserve center `c32`, `=` is Empty, `!=` is All, `>` and `>=` exclude `c32`.
    let cys_lt = optimize_filter_expr(&FilterExpr::parse("ABS(cys - 5) < 0.0000001").unwrap()).expr;
    assert_eq!(
        cys_lt,
        optimize_filter_expr(&FilterExpr::parse("cys = 5").unwrap()).expr
    );
    assert_eq!(
        optimize_filter_expr(&FilterExpr::parse("ABS(cys - 5) <= 0.0000001").unwrap()).expr,
        optimize_filter_expr(&FilterExpr::parse("cys = 5").unwrap()).expr
    );
    assert_eq!(
        optimize_filter_expr(&FilterExpr::parse("ABS(cys - 5) = 0.0000001").unwrap()).expr,
        FilterExpr::Empty
    );
    assert_eq!(
        optimize_filter_expr(&FilterExpr::parse("ABS(cys - 5) != 0.0000001").unwrap()).expr,
        FilterExpr::All
    );
    let cys_ge_and_eq =
        optimize_filter_expr(&FilterExpr::parse("ABS(cys - 5) >= 0.0000001 AND cys = 5").unwrap())
            .expr;
    let FilterExpr::And(kids) = &cys_ge_and_eq else {
        panic!("expected And for ABS(cys - 5) >= 1e-7 AND cys = 5, got {cys_ge_and_eq:?}");
    };
    assert_eq!(kids.len(), 2);
    let FilterExpr::Or(arms) = &kids[0] else {
        panic!("expected Or outer arms, got {:?}", kids[0]);
    };
    assert!(
        arms.iter().all(|arm| match arm {
            FilterExpr::Pred(FieldPredicate::Biophysics1d { pred, .. }) => !pred.matches_f32(5.0),
            _ => false,
        }),
        "ABS(cys - 5) >= 0.0000001 must NOT match cys = 5: {arms:?}"
    );

    // `6.0 ± 1e-10` symmetric sub-ULP collapse on `pi`
    assert_eq!(
        optimize_filter_expr(&FilterExpr::parse("ABS(pi - 6.0) < 1e-10").unwrap()).expr,
        optimize_filter_expr(&FilterExpr::parse("pi = 6.0").unwrap()).expr
    );
    assert_eq!(
        optimize_filter_expr(&FilterExpr::parse("ABS(pi - 6.0) = 1e-10").unwrap()).expr,
        FilterExpr::Empty
    );
    assert_eq!(
        optimize_filter_expr(&FilterExpr::parse("ABS(pi - 6.0) != 1e-10").unwrap()).expr,
        FilterExpr::All
    );
}

#[test]
fn test_abs_asymmetric_power_of_two_ulp_exact_lattice_and_plddt_endpoints() {
    // Exact real-arithmetic lattice lowering at power-of-2 ULP boundaries (`2.0 ± 1e-7`,
    // `1.0 ± 4e-8`, `-1.0 ± 4e-8`):
    // `ulp(2.0.next_down()) = 1.1920929e-7 > 1e-7`, so ONLY `2.0` lies within `1e-7` of `2.0`,
    // and neither `2.0 - 1e-7` nor `2.0 + 1e-7` is representable as `f32` (`=` lowers to `Empty`).
    let exact_cfg =
        crate::dsl::OptimizerConfig::for_vault(false, crate::dsl::ast::FilterFloatPrecision::Exact);
    let opt_exact = |q: &str| {
        crate::dsl::optimize_filter_expr_with_config(&FilterExpr::parse(q).unwrap(), exact_cfg).expr
    };
    assert_eq!(
        optimize_filter_expr(&FilterExpr::parse("ABS(resolution - 2.0) < 0.0000001").unwrap()).expr,
        optimize_filter_expr(&FilterExpr::parse("resolution = 2.0").unwrap()).expr
    );
    assert_eq!(
        optimize_filter_expr(&FilterExpr::parse("ABS(resolution - 2.0) = 0.0000001").unwrap()).expr,
        FilterExpr::Empty
    );
    assert_eq!(
        opt_exact("ABS(gravy - 1.0) < 4e-8"),
        opt_exact("gravy = 1.0")
    );
    assert_eq!(opt_exact("ABS(gravy - 1.0) = 4e-8"), FilterExpr::Empty);
    assert_eq!(
        opt_exact("ABS(gravy + 1.0) < 4e-8"),
        opt_exact("gravy = -1.0")
    );
    assert_eq!(opt_exact("ABS(gravy + 1.0) = 4e-8"), FilterExpr::Empty);

    // Exact directed-rounding at pLDDT 80 ± 10:
    // `|90.0 - 80| = 10.0 > 9.9999999` (excluded) and `|90.0 - 80| = 10.0 < 10.0000001` (included).
    let FilterExpr::Pred(FieldPredicate::Structure3d {
        metric: Structure3dMetric::Plddt,
        pred: plddt_le_pred,
    }) = optimize_filter_expr(&FilterExpr::parse("ABS(plddt - 80) <= 9.9999999").unwrap()).expr
    else {
        panic!("expected lowered plddt interval for ABS(plddt - 80) <= 9.9999999");
    };
    assert!(!plddt_le_pred.matches_f32(90.0));
    assert!(!plddt_le_pred.matches_f32(70.0));
    assert!(plddt_le_pred.matches_f32(90.0_f32.next_down()));
    assert!(plddt_le_pred.matches_f32(70.0_f32.next_up()));
    assert!(plddt_le_pred.matches_f32(89.0));

    let FilterExpr::Pred(FieldPredicate::Structure3d {
        metric: Structure3dMetric::Plddt,
        pred: plddt_lt_pred,
    }) = optimize_filter_expr(&FilterExpr::parse("ABS(plddt - 80) < 10.0000001").unwrap()).expr
    else {
        panic!("expected lowered plddt interval for ABS(plddt - 80) < 10.0000001");
    };
    assert!(plddt_lt_pred.matches_f32(90.0));
    assert!(plddt_lt_pred.matches_f32(70.0));
    assert!(!plddt_lt_pred.matches_f32(90.0_f32.next_up()));
    assert!(!plddt_lt_pred.matches_f32(70.0_f32.next_down()));
    assert!(plddt_lt_pred.matches_f32(89.0));
    assert_eq!(
        optimize_filter_expr(&FilterExpr::parse("ABS(plddt - 80) != 0.0000001").unwrap()).expr,
        FilterExpr::All
    );
}

#[test]
fn test_abs_integer_outer_hinge_and_protein_scope_tautology() {
    use pvault_core::predicates::{BoundKind, PositiveNumericPredicate};

    // Positive integer `ABS(len - 100) > 20` lowers strictly to positive comparisons (`<= 79 OR >= 121`),
    // identical to `ABS(len - 100) >= 21`.
    let gt_expr = optimize_filter_expr(&FilterExpr::parse("ABS(len - 100) > 20").unwrap()).expr;
    let ge_expr = optimize_filter_expr(&FilterExpr::parse("ABS(len - 100) >= 21").unwrap()).expr;
    assert_eq!(gt_expr, ge_expr);
    assert!(
        !matches!(gt_expr, FilterExpr::Not(_)),
        "ABS(len - 100) > 20 must not wrap in Not(...)"
    );

    // `ABS(hinge_rmsd) >= 0` and `ABS(hinge_residues) >= 0` lower to `conformations >= 2`
    let hinge_rmsd_taut =
        optimize_filter_expr(&FilterExpr::parse("ABS(hinge_rmsd) >= 0").unwrap()).expr;
    let hinge_res_taut =
        optimize_filter_expr(&FilterExpr::parse("ABS(hinge_residues) >= 0").unwrap()).expr;
    let conf_ge_2 = FilterExpr::parse("conformations >= 2").unwrap();
    assert_eq!(hinge_rmsd_taut, conf_ge_2);
    assert_eq!(hinge_res_taut, conf_ge_2);

    // Under `OptimizerUniverseScope::ProteinScope`, `protein(ABS(gravy) >= 0)` lowers to positive
    // `SeqLen >= 0` (never `All`).
    let stmt = QueryStatement::parse("FROM structures WHERE protein(ABS(gravy) >= 0)").unwrap();
    let opt = crate::dsl::optimize_filter_expr_with_config(
        &stmt.where_expr,
        crate::dsl::OptimizerConfig::for_p3d_chain(crate::dsl::FilterFloatPrecision::Quantized),
    );
    let FilterExpr::Protein(inner) = opt.expr else {
        panic!("expected Protein(...) wrapper");
    };
    assert_eq!(
        *inner,
        FilterExpr::Pred(FieldPredicate::SeqLen(
            pvault_core::predicates::NumericPredicate::positive(
                PositiveNumericPredicate::Compare {
                    op: pvault_core::predicates::PositiveCompOp::Ge,
                    val: 0,
                }
            )
        ))
    );
    let _ = BoundKind::Included;
}

#[test]
fn test_query_statement_group_by_cluster_grammar_and_rejections() {
    // 1. Valid GROUP BY cluster statements (clause-order independence, SQL ASC/DESC aliases, cluster SELECT)
    let stmt = QueryStatement::parse(
        "FROM sprot WHERE tax_id = 9606 GROUP BY cluster ORDER BY matched_members DESC LIMIT 20 OFFSET 5 SELECT cluster_id, centroid_accession, matched_member_count, members, has_3d",
    )
    .expect("valid GROUP BY cluster");
    assert_eq!(stmt.group_by, Some(QueryGroupBy::Cluster));
    assert_eq!(
        stmt.order_by,
        Some(QueryOrderBy::Clusters(
            FilterClusterSortOrder::MatchedMembersDesc
        ))
    );
    assert_eq!(stmt.limit, Some(20));
    assert_eq!(stmt.offset, Some(5));
    assert_eq!(
        stmt.projection.description,
        FilterDescriptionPolicy::SkipDescription
    );

    // Order-independent ORDER BY before GROUP BY cluster
    let reversed = QueryStatement::parse(
        "SELECT centroid_accession, centroid_description FROM sprot UNION pfam_a ORDER BY centroid_len ASC GROUP BY clusters WHERE description ~= 'group'",
    )
    .expect("reversed clause order + literal 'group'");
    assert_eq!(reversed.group_by, Some(QueryGroupBy::Cluster));
    assert_eq!(
        reversed.order_by,
        Some(QueryOrderBy::Clusters(
            FilterClusterSortOrder::CentroidLenAsc
        ))
    );
    assert_eq!(
        reversed.projection.description,
        FilterDescriptionPolicy::IncludeDescription
    );

    // All 8 valid cluster sort keys + SQL aliases
    for (clause, expected) in [
        ("cluster_id_asc", FilterClusterSortOrder::ClusterIdAsc),
        ("cluster_id ASC", FilterClusterSortOrder::ClusterIdAsc),
        ("cluster_id_desc", FilterClusterSortOrder::ClusterIdDesc),
        ("cluster_id DESC", FilterClusterSortOrder::ClusterIdDesc),
        (
            "matched_members_desc",
            FilterClusterSortOrder::MatchedMembersDesc,
        ),
        (
            "matched_member_count DESC",
            FilterClusterSortOrder::MatchedMembersDesc,
        ),
        (
            "matched_members_asc",
            FilterClusterSortOrder::MatchedMembersAsc,
        ),
        ("matched ASC", FilterClusterSortOrder::MatchedMembersAsc),
        ("members_desc", FilterClusterSortOrder::MembersDesc),
        ("cluster_size DESC", FilterClusterSortOrder::MembersDesc),
        ("members_asc", FilterClusterSortOrder::MembersAsc),
        ("members ASC", FilterClusterSortOrder::MembersAsc),
        ("cluster_size ASC", FilterClusterSortOrder::MembersAsc),
        ("member_count ASC", FilterClusterSortOrder::MembersAsc),
        ("centroid_len_desc", FilterClusterSortOrder::CentroidLenDesc),
        ("len DESC", FilterClusterSortOrder::CentroidLenDesc),
        ("centroid_len_asc", FilterClusterSortOrder::CentroidLenAsc),
        ("seq_len ASC", FilterClusterSortOrder::CentroidLenAsc),
    ] {
        let q = format!("FROM sprot GROUP BY cluster ORDER BY {clause}");
        let parsed = QueryStatement::parse(&q).unwrap_or_else(|e| panic!("parse `{q}`: {e}"));
        assert_eq!(parsed.order_by, Some(QueryOrderBy::Clusters(expected)));
    }

    // 2. Parse-time rejections
    for bad in [
        "FROM structures GROUP BY cluster",
        "FROM sprot GROUP BY tax_id",
        "FROM sprot GROUP BY cluster GROUP BY cluster",
        "FROM sprot GROUP BY cluster ORDER BY gravy DESC",
        "FROM sprot GROUP BY cluster ORDER BY seq_id ASC",
        "FROM sprot GROUP BY cluster ORDER BY seq_id DESC",
        "FROM sprot GROUP BY cluster ORDER BY id DESC",
        "FROM sprot GROUP BY cluster ORDER BY matched_members_desc, members_desc",
        "FROM sprot GROUP BY cluster SELECT accession, gravy",
        "FROM sprot SELECT matched_member_count",
        "FROM structures SELECT centroid_accession",
        "FROM sprot ORDER BY matched_members_desc",
    ] {
        assert!(
            QueryStatement::parse(bad).is_err(),
            "expected parse error for `{bad}`"
        );
    }
}

#[test]
fn test_sql_comments_lex_ident_wildcards_and_strict_not_syntax() {
    // 1. SQL `--` line comments and `/* ... */` block comments (including docs multi-line examples)
    let docs_chain = concat!(
        "-- Single-chain coupling: one experimental PDB chain must have resolution <= 2.0 A\n",
        "tax_id = 9606 AND chain(source = 'wwpdb' AND resolution <= 2.0 AND cofactor = 'ZN')\n",
        "-- Trailing comment at EOF"
    );
    assert_eq!(
        FilterExpr::parse(docs_chain).unwrap(),
        FilterExpr::parse(
            "tax_id = 9606 AND chain(source = 'wwpdb' AND resolution <= 2.0 AND cofactor = 'ZN')"
        )
        .unwrap()
    );

    let docs_stmt = concat!(
        "-- Single vault or multi-vault UNION\n",
        "FROM sprot2503 UNION pfam_a\n",
        "  /* block comment\n     spanning lines */\n",
        "  WHERE tax_id = 9606 AND pi = 6.8--inline note\n",
        "  ORDER BY resolution_desc, len_desc\n",
        "  LIMIT 25 OFFSET 0\n",
        "  SELECT accession, len\n"
    );
    let parsed_stmt = QueryStatement::parse(docs_stmt).expect("parse commented QueryStatement");
    assert_eq!(
        parsed_stmt.where_expr,
        FilterExpr::parse("tax_id = 9606 AND pi = 6.8").unwrap()
    );

    // Unspaced comments immediately following numbers, floats, scientific notation, EC, and IDs
    for (commented, plain) in [
        ("tax_id = 9606/*note*/", "tax_id = 9606"),
        ("pi = 6.8--note", "pi = 6.8"),
        ("mw = 1e5/*note*/", "mw = 1e5"),
        ("accession = 1crn_A/*note*/", "accession = 1crn_A"),
        ("ec = 2.4.1.-/*note*/", "ec = 2.4.1.-"),
        ("tax_id/*c*/=/*c*/9606 --123", "tax_id = 9606"),
        ("species = HUMAN--trailing", "species = HUMAN"),
    ] {
        assert_eq!(
            FilterExpr::parse(commented).unwrap_or_else(|e| panic!("parse `{commented}`: {e}")),
            FilterExpr::parse(plain).unwrap(),
            "comment stripping mismatch for `{commented}`"
        );
    }

    // Quoted strings preserve `--` and `/* ... */` verbatim; negative numbers & `ABS(charge--5.0)` stay intact
    assert_eq!(
        FilterExpr::parse("description = '--not-a-comment' AND description ~= '/*also-not*/'")
            .unwrap(),
        FilterExpr::And(vec![
            FilterExpr::Pred(FieldPredicate::Description(StringMatchPredicate::Exact {
                pattern: "--not-a-comment".to_owned(),
                polarity: PredicatePolarity::Positive,
            })),
            FilterExpr::Pred(FieldPredicate::Description(
                StringMatchPredicate::Contains {
                    needle: "/*also-not*/".to_owned(),
                    polarity: PredicatePolarity::Positive,
                }
            )),
        ])
    );
    assert!(FilterExpr::parse("gravy <= -5.0 AND ABS(charge--5.0) <= 1.0").is_ok());
    let unclosed = FilterExpr::parse("tax_id = 9606 /* unclosed comment")
        .expect_err("unclosed block comment must fail");
    assert!(
        unclosed.to_string().contains("Unterminated block comment"),
        "unexpected error: {unclosed}"
    );

    // 2. Unquoted `*` wildcards in `lex_ident` alongside standalone `*`
    assert_eq!(
        FilterExpr::parse("gene = TP*").unwrap(),
        FilterExpr::parse("gene = 'TP*'").unwrap()
    );
    assert_eq!(
        FilterExpr::parse("species = HUM*").unwrap(),
        FilterExpr::parse("species = 'HUM*'").unwrap()
    );
    assert_eq!(
        FilterExpr::parse("accession = P005*").unwrap(),
        FilterExpr::parse("accession = 'P005*'").unwrap()
    );
    assert_eq!(
        FilterExpr::parse("gene = *").unwrap(),
        FilterExpr::parse("gene = '*'").unwrap()
    );
    assert!(QueryStatement::parse("FROM sprot WHERE * SELECT *").is_ok());

    // 3. Reject `NOT =`, `NOT ~=`, and bare `NOT` shorthand on motif / motif_3di / arch / triad
    for bad in [
        "motif NOT = 'N-x-[ST]'",
        "motif NOT ~= 'N-x-[ST]'",
        "motif NOT 'N-x-[ST]'",
        "motif_3di NOT = 'D-P-x(2)-T'",
        "motif_3di NOT 'D-P-x(2)-T'",
        "arch NOT = 'PF00069'",
        "arch NOT ~= 'PF00069'",
        "arch NOT 'PF00069'",
        "triad NOT = 'S-H:2.5..5.5'",
        "triad NOT ~= 'S-H:2.5..5.5'",
        "triad NOT 'S-H:2.5..5.5'",
    ] {
        let err = FilterExpr::parse(bad).expect_err(&format!("expected error for `{bad}`"));
        let msg = err.to_string();
        assert!(
            msg.contains("!=") && msg.contains("NOT ("),
            "expected actionable != / NOT (...) hint for `{bad}`, got: {msg}"
        );
    }
    for ok in [
        "motif != 'N-x-[ST]'",
        "motif !~= 'N-x-[ST]'",
        "motif NOT CONTAINS 'N-x-[ST]'",
        "NOT (motif = 'N-x-[ST]')",
        "motif_3di != 'D-P-x(2)-T'",
        "motif_3di NOT CONTAINS 'D-P-x(2)-T'",
        "arch != 'PF00069'",
        "arch NOT CONTAINS 'PF00069'",
        "arch NOT IN ('PF00069', 'PF07714')",
        "triad != 'S-H:2.5..5.5'",
        "triad NOT CONTAINS 'S-H:2.5..5.5'",
    ] {
        assert!(
            FilterExpr::parse(ok).is_ok(),
            "canonical negated form `{ok}` must parse"
        );
    }

    // 4. Optimizer: `mw` contradiction short-circuit & redundant `is_centroid` length clause elimination
    let mw_contra = optimize_filter_expr(&FilterExpr::parse("mw > 50000 AND mw < 40000").unwrap());
    assert_eq!(mw_contra.expr, FilterExpr::Empty);
    assert!(mw_contra.short_circuited_empty);
    assert!(mw_contra.inferred_len_bounds.is_none());

    let centroid_len_opt = optimize_filter_expr(
        &FilterExpr::parse("is_centroid = true AND centroid_len >= 100 AND len <= 300").unwrap(),
    );
    let FilterExpr::And(kids) = &centroid_len_opt.expr else {
        panic!("expected And, got {:?}", centroid_len_opt.expr);
    };
    let seq_len_preds: Vec<_> = kids
        .iter()
        .filter(|e| matches!(e, FilterExpr::Pred(FieldPredicate::SeqLen(_))))
        .collect();
    let cent_len_preds: Vec<_> = kids
        .iter()
        .filter(|e| matches!(e, FilterExpr::Pred(FieldPredicate::CentroidLen(_))))
        .collect();
    assert_eq!(
        seq_len_preds.len(),
        1,
        "looser len <= 300 must be replaced, not duplicated: {kids:?}"
    );
    assert_eq!(
        cent_len_preds.len(),
        1,
        "looser centroid_len >= 100 must be replaced, not duplicated: {kids:?}"
    );
    assert_eq!(
        *seq_len_preds[0],
        FilterExpr::parse("len BETWEEN 100 AND 300").unwrap()
    );
    assert_eq!(
        *cent_len_preds[0],
        FilterExpr::parse("centroid_len BETWEEN 100 AND 300").unwrap()
    );

    // Exclusions (`len != 200`) must NEVER be dropped when tightening `len` under `is_centroid = true`
    let with_ne = optimize_filter_expr(
        &FilterExpr::parse("is_centroid = true AND centroid_len >= 100 AND len != 200").unwrap(),
    );
    let rendered_ne = crate::dsl::format_filter_expr(&with_ne.expr);
    assert!(
        rendered_ne.contains("len != 200"),
        "len != 200 must be preserved: {rendered_ne}"
    );
}

#[test]
fn test_field_capabilities_exhaustive_67_fields_and_niche_sizes() {
    use crate::dsl::ast::{
        CanonicalFilterField as F, ChainAttrResolution, DomainLayerRole, FloatPrecisionPolicy,
        P3dPresenceKind,
    };

    assert_eq!(core::mem::size_of::<Option<ChainAttrResolution>>(), 1);
    assert_eq!(core::mem::size_of::<Option<P3dPresenceKind>>(), 1);
    assert_eq!(core::mem::size_of::<Option<FloatPrecisionPolicy>>(), 1);
    assert_eq!(core::mem::size_of::<Option<DomainLayerRole>>(), 1);

    let mut slice_local = Vec::new();
    let mut tax_bound = Vec::new();
    let mut dual_source = Vec::new();
    let mut relational_only = Vec::new();
    let mut quantized_soa = Vec::new();
    let mut abs_count = 0usize;

    for &field in F::ALL {
        let cap = field.capabilities();
        if cap.domain_slice_local {
            slice_local.push(field);
        }
        if cap.tax_authority_bound {
            tax_bound.push(field);
        }
        match cap.p3d_presence {
            P3dPresenceKind::DualSourceExistential => dual_source.push(field),
            P3dPresenceKind::RelationalRequired => relational_only.push(field),
            _ => {}
        }
        if cap.float_precision_policy == FloatPrecisionPolicy::SoaQuantizedByte {
            quantized_soa.push(field);
        }
        if field.supports_abs() {
            abs_count += 1;
        }
    }

    assert_eq!(
        slice_local,
        vec![
            F::Plddt,
            F::MinPlddt,
            F::BFactor,
            F::MaxBFactor,
            F::HelixPct,
            F::SheetPct,
            F::CoilPct
        ]
    );
    assert_eq!(tax_bound, vec![F::TaxId, F::Clade, F::Species]);
    assert_eq!(dual_source.len(), 8);
    assert_eq!(
        F::Description.capabilities().chain_resolution,
        ChainAttrResolution::ChainNative
    );
    assert_eq!(
        F::Description.capabilities().p3d_presence,
        P3dPresenceKind::ChainNativeTotal
    );
    assert!(F::Description.capabilities().p3d_chain_native_total);
    assert_eq!(relational_only.len(), 12);
    assert_eq!(quantized_soa.len(), 9);
    assert_eq!(abs_count, 41);
}

#[test]
fn test_field_capabilities_roles_and_canonical_field_delegation() {
    use crate::dsl::ast::{
        CanonicalFilterField as F, ChainAttrResolution, DomainLayerRole, FloatPrecisionPolicy,
        P3dPresenceKind,
    };

    assert_eq!(
        F::Mw.capabilities().float_precision_policy,
        FloatPrecisionPolicy::ClusterApproxMw
    );
    assert_eq!(
        F::CysPct.capabilities().float_precision_policy,
        FloatPrecisionPolicy::ExactInRam
    );
    assert_eq!(
        F::ProPct.capabilities().float_precision_policy,
        FloatPrecisionPolicy::ExactInRam
    );
    assert_eq!(
        F::Arch.capabilities().domain_layer_role,
        DomainLayerRole::Always
    );
    assert_eq!(
        F::Tier.capabilities().domain_layer_role,
        DomainLayerRole::Always
    );
    assert!(F::Arch.capabilities().is_domain_layer());
    assert_eq!(
        F::Family.capabilities().domain_layer_role,
        DomainLayerRole::WhenExplicitFamilyOnly
    );
    assert_eq!(
        F::FamilyId.capabilities().domain_layer_role,
        DomainLayerRole::WhenExplicitFamilyOnly
    );
    assert!(!F::Family.capabilities().is_domain_layer());
    assert_eq!(
        F::Pe.capabilities().chain_resolution,
        ChainAttrResolution::CuratedSingleValued
    );
    assert_eq!(
        F::Pe.capabilities().p3d_presence,
        P3dPresenceKind::PeNullable
    );
    assert_eq!(
        F::Conformations.capabilities().p3d_presence,
        P3dPresenceKind::ConformationsPresence
    );

    // Verify `FieldPredicate::canonical_field` and `is_p3d_chain_native_total` delegation
    let len_pred = FilterExpr::parse("len >= 100").unwrap();
    let FilterExpr::Pred(lp) = len_pred else {
        panic!("expected Pred");
    };
    assert_eq!(lp.canonical_field(), F::Len);
    assert!(lp.is_p3d_chain_native_total());

    let cs_pred = FilterExpr::parse("cluster_size >= 2").unwrap();
    let FilterExpr::Pred(cp) = cs_pred else {
        panic!("expected Pred");
    };
    assert_eq!(cp.canonical_field(), F::ClusterSize);
    assert!(!cp.is_p3d_chain_native_total());
}

#[test]
fn test_family_in_mixed_list_and_scientific_literal_lookahead() {
    // Mixed integer + string `IN (...)` / `NOT IN (...)` must route to `FamilyName` (Bug #7c)
    let mixed_in = FilterExpr::parse("family IN (1, 'PF00069')").unwrap();
    assert!(
        matches!(
            mixed_in,
            FilterExpr::Pred(FieldPredicate::FamilyName(
                crate::dsl::ast::StringMatchPredicate::InSet {
                    ref values,
                    polarity: PredicatePolarity::Positive,
                }
            )) if values.len() == 2 && values[0].as_str() == "1" && values[1].as_str() == "PF00069"
        ),
        "expected FamilyName InSet, got {mixed_in:?}"
    );

    let mixed_not_in = FilterExpr::parse("family NOT IN (1, 'PF00069')").unwrap();
    assert!(
        matches!(
            mixed_not_in,
            FilterExpr::Pred(FieldPredicate::FamilyName(
                crate::dsl::ast::StringMatchPredicate::InSet {
                    ref values,
                    polarity: PredicatePolarity::Negated,
                }
            )) if values.len() == 2 && values[0].as_str() == "1" && values[1].as_str() == "PF00069"
        ),
        "expected negated FamilyName InSet, got {mixed_not_in:?}"
    );

    // Pure u32 lists still route to `FamilyId`
    let pure_ids = FilterExpr::parse("family IN (1, 2, 3)").unwrap();
    assert!(
        matches!(pure_ids, FilterExpr::Pred(FieldPredicate::FamilyId(_))),
        "expected FamilyId for pure u32 list, got {pure_ids:?}"
    );

    // Quoted strings and symbolic identifiers route to `FamilyName`
    for q in [
        "family = '1e23'",
        "family != '1e23'",
        "family = '1.5'",
        "family = '-1'",
        "family = '-5'",
        "family = '999999999999'",
        "family IN ('999999999999')",
        "family IN ('PF00069', 'PF00018')",
        "family = PF00069",
    ] {
        let parsed = FilterExpr::parse(q).unwrap_or_else(|e| panic!("`{q}` should parse: {e}"));
        assert!(
            matches!(parsed, FilterExpr::Pred(FieldPredicate::FamilyName(_))),
            "expected FamilyName routing for `{q}`, got {parsed:?}"
        );
    }

    // All unquoted numeric tokens (`-5`, `1.5`, `+5`, `1e23`, u32 overflow) route to `FamilyId`
    // and fail consistently with `Invalid unsigned integer`
    for bad_numeric in [
        "family = -5",
        "family != -5",
        "family = 1.5",
        "family != 1.5",
        "family = +5",
        "family = 1e23",
        "family != 1e23",
        "family IN (-1, 2)",
        "family NOT IN (-1, 2)",
        "family IN (1.5, 2)",
        "family IN (1, 1e23)",
        "family = 4294967296",
        "family = 999999999999",
        "family != 999999999999",
        "family >= 999999999999",
        "family = 99999999999999",
        "family IN (999999999999)",
        "family IN (1, 999999999999)",
    ] {
        let err = FilterExpr::parse(bad_numeric)
            .expect_err(&format!("`{bad_numeric}` must reject invalid u32"))
            .to_string();
        assert!(
            err.contains("Invalid unsigned integer"),
            "expected `Invalid unsigned integer` for `{bad_numeric}`, got: {err}"
        );
    }
    assert!(FilterExpr::parse("family IN ()").is_err());
    assert!(FilterExpr::parse("family IN (1, 'PF00069'").is_err());
}

#[test]
fn test_symmetric_unquoted_wildcards_and_scientific_prefixed_literals() {
    // Bug #7a: Leading, surrounding, and trailing unquoted `*` wildcards parse identically to quoted strings
    for (unquoted, quoted) in [
        ("gene = *KINASE", "gene = '*KINASE'"),
        ("gene = *TP53*", "gene = '*TP53*'"),
        ("gene = TP*", "gene = 'TP*'"),
        ("gene = *1e5*", "gene = '*1e5*'"),
        ("gene = *", "gene = '*'"),
        ("gene = **", "gene = '**'"),
        ("/*lead*/ gene = *KINASE /*tail*/", "gene = '*KINASE'"),
        ("gene = */*note*/", "gene = '*'"),
        ("gene = *KINASE--note", "gene = '*KINASE'"),
    ] {
        assert_eq!(
            FilterExpr::parse(unquoted).unwrap_or_else(|e| panic!("parse `{unquoted}`: {e}")),
            FilterExpr::parse(quoted).unwrap(),
            "wildcard parse mismatch for `{unquoted}`"
        );
    }
    assert_eq!(
        FilterExpr::parse("gene = *KINASE").unwrap(),
        FilterExpr::Pred(FieldPredicate::Gene(StringMatchPredicate::Suffix {
            suffix: "KINASE".to_owned(),
            polarity: PredicatePolarity::Positive,
        }))
    );
    assert_eq!(
        FilterExpr::parse("gene = *TP53*").unwrap(),
        FilterExpr::Pred(FieldPredicate::Gene(StringMatchPredicate::Contains {
            needle: "TP53".to_owned(),
            polarity: PredicatePolarity::Positive,
        }))
    );
    assert!(QueryStatement::parse("FROM sprot WHERE * SELECT *").is_ok());

    // Bug #7b: Scientific-notation-prefixed unquoted literals parse identically to quoted literals
    for (unquoted, quoted) in [
        ("gene = 1e2-like", "gene = '1e2-like'"),
        ("gene = 1e+2-like", "gene = '1e+2-like'"),
        ("gene = 1e-2-like", "gene = '1e-2-like'"),
        ("accession = 1e23.1", "accession = '1e23.1'"),
        ("gene = 1e5*", "gene = '1e5*'"),
        ("accession = 1e23", "accession = '1e23'"),
        ("gene = 1e2-like--note", "gene = '1e2-like'"),
        ("gene = 1e2-like/*note*/", "gene = '1e2-like'"),
    ] {
        assert_eq!(
            FilterExpr::parse(unquoted).unwrap_or_else(|e| panic!("parse `{unquoted}`: {e}")),
            FilterExpr::parse(quoted).unwrap(),
            "scientific-prefixed literal mismatch for `{unquoted}`"
        );
    }
    assert_eq!(
        FilterExpr::parse("gene = 1e5*").unwrap(),
        FilterExpr::Pred(FieldPredicate::Gene(StringMatchPredicate::Prefix {
            prefix: "1e5".to_owned(),
            polarity: PredicatePolarity::Positive,
        }))
    );

    // Genuine scientific numeric literals, `..` / `..=` ranges, inline comments, and ABS subtraction stay intact
    for expr in [
        "mw = 1e5",
        "mw = 1e23",
        "charge = 1.5e-3",
        "charge = -1.5E+1",
        "mw IN 1e5..1e6",
        "mw IN 1e2..=1e3",
        "mw = 1e5--note",
        "mw = 1e5/*note*/",
        "ABS(charge-5.0) <= 1.0",
        "ABS(len-10) <= 5",
    ] {
        assert!(
            FilterExpr::parse(expr).is_ok(),
            "genuine numeric/range expression must parse cleanly: `{expr}`"
        );
    }
    assert_eq!(
        FilterExpr::parse("mw IN 1e5..1e6").unwrap(),
        FilterExpr::parse("mw BETWEEN 100000 AND 1000000").unwrap()
    );
    assert_eq!(
        FilterExpr::parse("mw IN 1e2..=1e3").unwrap(),
        FilterExpr::parse("mw BETWEEN 100 AND 1000").unwrap()
    );
}

#[test]
fn test_dsl_audit_h7_m2_m5_l2_parser_hardening() {
    use crate::dsl::format_filter_expr;

    // H7: Preserve exact inner whitespace inside explicitly quoted literals
    let kw_spaced = FilterExpr::parse("description ~= ' kinase '").expect("spaced quoted literal");
    assert_eq!(
        kw_spaced,
        FilterExpr::Pred(FieldPredicate::Description(
            StringMatchPredicate::Contains {
                needle: " kinase ".to_owned(),
                polarity: PredicatePolarity::Positive,
            }
        ))
    );
    assert_eq!(format_filter_expr(&kw_spaced), "description ~= ' kinase '");
    assert_eq!(
        FilterExpr::parse(&format_filter_expr(&kw_spaced)).unwrap(),
        kw_spaced
    );

    let single_space = FilterExpr::parse("description ~= ' '").expect("single space literal");
    assert_eq!(
        single_space,
        FilterExpr::Pred(FieldPredicate::Description(
            StringMatchPredicate::Contains {
                needle: " ".to_owned(),
                polarity: PredicatePolarity::Positive,
            }
        ))
    );
    assert_eq!(format_filter_expr(&single_space), "description ~= ' '");
    assert_eq!(
        FilterExpr::parse(&format_filter_expr(&single_space)).unwrap(),
        single_space
    );
    assert!(FilterExpr::parse("description ~= ''").is_err());

    // Structured non-free-text fields must still reject whitespace-only quoted tokens
    for bad in [
        "clade = ' '",
        "source = ' '",
        "license = ' '",
        "cofactor = ' '",
        "tier = ' '",
        "location = ' '",
    ] {
        assert!(
            FilterExpr::parse(bad).is_err(),
            "whitespace-only structured value must be rejected: `{bad}`"
        );
    }

    // M2: Reject vault/cluster-only ORDER BY keys on FROM structures
    for bad_sort in [
        "pct_id_desc",
        "pct_id_asc",
        "pct_id",
        "cov_desc",
        "cov_asc",
        "cov",
        "cluster_size_desc",
        "cluster_size_asc",
        "centroid_len_desc",
        "centroid_len_asc",
    ] {
        let q = format!("FROM structures ORDER BY {bad_sort}");
        let err = QueryStatement::parse(&q)
            .expect_err(&format!("expected FROM structures to reject `{bad_sort}`"))
            .to_string();
        assert!(
            err.contains("FROM structures"),
            "error for `{q}` should mention FROM structures: {err}"
        );
    }
    assert!(QueryStatement::parse("FROM structures ORDER BY plddt_desc, len_asc").is_ok());
}

#[test]
fn test_dsl_audit_m5_l2_strict_grammar_and_preset_context() {
    use crate::dsl::{FilterClusterSortOrder, FilterSortOrder, QueryOrderBy};

    // M5.1: Bare ORDER BY defaults uniformly to SQL-standard ASC (including pct_id & cov)
    assert!(FilterSortOrder::parse_str("pct_id").is_none());
    assert!(FilterSortOrder::parse_str("cov").is_none());
    let stmt_pct = QueryStatement::parse("FROM sprot ORDER BY pct_id").unwrap();
    assert_eq!(
        stmt_pct.sequence_sort_chain().primary(),
        FilterSortOrder::PctIdAsc
    );
    let stmt_cov = QueryStatement::parse("FROM sprot ORDER BY cov").unwrap();
    assert_eq!(
        stmt_cov.sequence_sort_chain().primary(),
        FilterSortOrder::CovAsc
    );

    // M5.2: GROUP BY cluster ORDER BY synced with FilterClusterSortOrder::parse_str
    for (q, expected) in [
        (
            "FROM sprot GROUP BY cluster ORDER BY length_desc",
            FilterClusterSortOrder::CentroidLenDesc,
        ),
        (
            "FROM sprot GROUP BY cluster ORDER BY length_asc",
            FilterClusterSortOrder::CentroidLenAsc,
        ),
        (
            "FROM sprot GROUP BY cluster ORDER BY length DESC",
            FilterClusterSortOrder::CentroidLenDesc,
        ),
        (
            "FROM sprot GROUP BY cluster ORDER BY length",
            FilterClusterSortOrder::CentroidLenAsc,
        ),
        (
            "FROM sprot GROUP BY cluster ORDER BY matched_members",
            FilterClusterSortOrder::MatchedMembersAsc,
        ),
        (
            "FROM sprot GROUP BY cluster ORDER BY cluster_id",
            FilterClusterSortOrder::ClusterIdAsc,
        ),
        (
            "FROM sprot GROUP BY cluster ORDER BY members",
            FilterClusterSortOrder::MembersAsc,
        ),
    ] {
        let parsed = QueryStatement::parse(q).unwrap_or_else(|e| panic!("parse `{q}`: {e}"));
        assert_eq!(parsed.order_by, Some(QueryOrderBy::Clusters(expected)));
    }
}

#[test]
fn test_dsl_audit_m5_unsigned_clade_window_and_l2_preset_context() {
    // M5.3: Reject leading '+' on all unsigned integer clauses/fields & integer-count fields
    for bad_stmt in [
        "FROM sprot LIMIT +10",
        "FROM sprot OFFSET +5",
        "FROM sprot WHERE len = +100",
        "FROM sprot WHERE centroid_len = +100",
        "FROM sprot WHERE longest_idr = +20",
        "FROM sprot WHERE tax_id = +9606",
        "FROM sprot WHERE family_id = +10",
        "FROM sprot WHERE family = +10",
        "FROM sprot WHERE family >= +10",
        "FROM sprot WHERE family IN (+10)",
        "FROM sprot WHERE family IN (10, +20)",
        "FROM sprot WHERE cluster_id = +1",
        "FROM sprot WHERE cluster_id = cluster_+1",
        "FROM sprot WHERE seq_id = +1",
        "FROM sprot WHERE seq_id = seq_+1",
        "FROM sprot WHERE cluster_size = +5",
        "FROM sprot WHERE chain_count = +2",
        "FROM sprot WHERE tm_helices = +1",
        "FROM sprot WHERE coiled_coils = +1",
        "FROM sprot WHERE pe = +1",
        "FROM sprot WHERE pct_id = +50",
        "FROM sprot WHERE cov = +80",
        "FROM sprot WHERE conformations = +2",
        "FROM sprot WHERE cys = +1",
        "FROM sprot WHERE pro = +1",
        "FROM sprot WHERE trp_tyr = +1",
        "FROM sprot WHERE hinge_residues = +1",
        "FROM sprot WHERE n_term_gravy(+10) > 0",
        "FROM sprot WHERE ABS(n_term_gravy(+10) - 0.5) <= 0.1",
    ] {
        assert!(
            QueryStatement::parse(bad_stmt).is_err(),
            "leading '+' must be rejected: `{bad_stmt}`"
        );
    }

    // M5.3b: `family 1..5` and `family = 1..5` behave consistently as FamilyId range
    assert_eq!(
        FilterExpr::parse("family 1..5").unwrap(),
        FilterExpr::parse("family = 1..5").unwrap()
    );

    // M5.4: Reject overflowing/invalid numeric clade strings instead of falling back to ByName
    for bad_clade in [
        "clade = '99999999999999999999'",
        "clade = '4294967296'",
        "clade = '-5'",
        "clade = '+9606'",
        "clade = '0'",
    ] {
        assert!(
            FilterExpr::parse(bad_clade).is_err(),
            "invalid numeric clade must be rejected: `{bad_clade}`"
        );
    }

    // M5.5: Reject quoted terminal window lengths identically in direct and ABS forms
    assert!(FilterExpr::parse("n_term_gravy('10') > 0").is_err());
    assert!(FilterExpr::parse("ABS(n_term_gravy('10') - 0.5) <= 0.1").is_err());

    // L2: `@preset:<id>` parse failure wraps preset name and outer byte offset
    let preset_err = FilterExpr::parse("len >= 50 AND chain(@preset:human_reviewed_druggable_3d)")
        .expect_err("vault-only preset inside chain(...) must fail")
        .to_string();
    assert!(
        preset_err.contains("@preset:human_reviewed_druggable_3d")
            && preset_err.contains("at byte offset 20"),
        "expected preset name and outer byte offset 20 in error, got: {preset_err}"
    );
}

#[test]
fn test_wave2_m4_lexer_context_free_wildcards_comments_escapes_and_reserved_vault_names() {
    use crate::dsl::QueryFromTarget;
    use crate::dsl::ast::CanonicalFilterField as F;

    // 1. Context-free hyphenated bare identifiers (`pro-1`, `pi-1`, `cov-2`)
    for (q, expected_val) in [
        ("gene = pro-1", "pro-1"),
        ("gene = pi-1", "pi-1"),
        ("gene = cov-2", "cov-2"),
    ] {
        let parsed = FilterExpr::parse(q).unwrap_or_else(|e| panic!("parse `{q}`: {e}"));
        assert_eq!(
            parsed,
            FilterExpr::Pred(FieldPredicate::Gene(StringMatchPredicate::Exact {
                pattern: expected_val.to_owned(),
                polarity: PredicatePolarity::Positive,
            }))
        );
    }
    let cov2_stmt = QueryStatement::parse("FROM cov-2 WHERE len > 10").unwrap();
    assert_eq!(
        cov2_stmt.from,
        QueryFromTarget::Vaults(vec!["cov-2".to_owned()])
    );

    // 2. All spaced & unspaced ABS(...) variants
    let def_w = pvault_core::biophysics::DEFAULT_TERMINAL_WINDOW_LEN;
    for (q, exp_field, exp_target, exp_win) in [
        ("ABS(charge-5.0) <= 1.0", F::Charge, 5.0, def_w),
        ("ABS(charge--5.0) <= 1.0", F::Charge, -5.0, def_w),
        ("ABS(charge- 5.0) <= 1.0", F::Charge, 5.0, def_w),
        ("ABS(charge - 5.0) <= 1.0", F::Charge, 5.0, def_w),
        ("ABS(charge -5.0) <= 1.0", F::Charge, 5.0, def_w),
        ("ABS(charge - -5.0) <= 1.0", F::Charge, -5.0, def_w),
        ("ABS(charge+0.5) <= 1.0", F::Charge, -0.5, def_w),
        ("ABS(charge+-0.5) <= 1.0", F::Charge, 0.5, def_w),
        ("ABS(charge-+5.0) <= 1.0", F::Charge, 5.0, def_w),
        ("ABS(mw-1e+4) <= 100.0", F::Mw, 1e4, def_w),
        ("ABS(pro-1) <= 1", F::Pro, 1.0, def_w),
        ("ABS(n_term_gravy(20)-0.5) <= 0.2", F::NTermGravy, 0.5, 20),
        ("ABS(n_term_gravy(20) - 0.5) <= 0.2", F::NTermGravy, 0.5, 20),
        ("ABS(pi) <= 1.0", F::Pi, 0.0, def_w),
    ] {
        let parsed = FilterExpr::parse(q).unwrap_or_else(|e| panic!("parse `{q}`: {e}"));
        let FilterExpr::Abs(abs) = parsed else {
            panic!("expected Abs for `{q}`, got {parsed:?}");
        };
        assert_eq!(abs.canonical_field(), exp_field, "field mismatch for `{q}`");
        assert!(
            (abs.target - exp_target).abs() < 1e-12,
            "target mismatch for `{q}`"
        );
        let actual_win = match abs.subject {
            crate::dsl::ast::AbsTarget::Scalar(_) => def_w,
            crate::dsl::ast::AbsTarget::Terminal { window_len, .. } => window_len.get(),
        };
        assert_eq!(actual_win, exp_win, "window mismatch for `{q}`");
    }

    // 3. Handles terminate cleanly before `--` and `/*` comments
    assert_eq!(
        FilterExpr::parse("@preset:cytosolic_cys_free--comment").unwrap(),
        FilterExpr::parse("@preset:cytosolic_cys_free").unwrap()
    );
    assert_eq!(
        FilterExpr::parse("@h_0001--comment").unwrap(),
        FilterExpr::Handle(crate::dsl::HandleName::new("h_0001").unwrap())
    );
    assert_eq!(
        FilterExpr::parse("@h_0001/*note*/").unwrap(),
        FilterExpr::Handle(crate::dsl::HandleName::new("h_0001").unwrap())
    );

    // 4. Signed numbers reject trailing ASCII ident characters while preserving ranges/comments
    for bad in [
        "gravy = -1AND len <= 10",
        "gravy = -1e2AND len <= 10",
        "gravy = +1foo",
        "gravy = -1e",
        "gravy = 1.--note",
        "gravy = 1.",
    ] {
        assert!(
            FilterExpr::parse(bad).is_err(),
            "expected lex/parse error for `{bad}`"
        );
    }
    assert!(FilterExpr::parse("gravy IN -2.5..-0.5").is_ok());
    assert!(FilterExpr::parse("gravy = -1--comment").is_ok());
    assert!(FilterExpr::parse("gravy = -1/*comment*/").is_ok());
}

#[test]
fn test_wave2_m4_wildcards_quote_escapes_and_reserved_vault_names() {
    use crate::dsl::QueryFromTarget;

    // 5. EC incomplete decimals + symmetric `%` vs `*` wildcards
    assert_eq!(
        FilterExpr::parse("ec = 2.4.1.-").unwrap(),
        FilterExpr::parse("ec = '2.4.1.-'").unwrap()
    );
    assert_eq!(
        FilterExpr::parse("ec = 1.-").unwrap(),
        FilterExpr::parse("ec = '1.-'").unwrap()
    );
    assert_eq!(
        FilterExpr::parse("ec = 2.4.%").unwrap(),
        FilterExpr::parse("ec = '2.4.%'").unwrap()
    );
    assert_eq!(
        FilterExpr::parse("ec = 2.4.*").unwrap(),
        FilterExpr::parse("ec = '2.4.*'").unwrap()
    );
    for (pct_q, star_q) in [
        ("gene = %KINASE", "gene = *KINASE"),
        ("gene = 10%", "gene = 10*"),
        ("gene = 1e5%", "gene = 1e5*"),
        ("gene = %TP53%", "gene = *TP53*"),
    ] {
        assert_eq!(
            FilterExpr::parse(pct_q).unwrap(),
            FilterExpr::parse(star_q).unwrap(),
            "wildcard symmetry failed for `{pct_q}` vs `{star_q}`"
        );
    }

    // 6. Quoted string escapes apply strictly to `\` and active enclosing quote
    for (q, expected) in [
        (r#"gene = 'foo\"bar'"#, r#"foo\"bar"#),
        (r#"gene = "foo\'bar""#, r"foo\'bar"),
        (r"gene = 'foo\'bar'", "foo'bar"),
        (r#"gene = "foo\"bar""#, "foo\"bar"),
        (r"gene = 'foo\\bar'", r"foo\bar"),
        ("gene = 'foo''bar'", "foo'bar"),
    ] {
        let parsed = FilterExpr::parse(q).unwrap_or_else(|e| panic!("parse `{q}`: {e}"));
        assert_eq!(
            parsed,
            FilterExpr::Pred(FieldPredicate::Gene(StringMatchPredicate::Exact {
                pattern: expected.to_owned(),
                polarity: PredicatePolarity::Positive,
            })),
            "quote escape mismatch for `{q}`"
        );
    }

    // 7. All 13 reserved SQL clause keywords rejected unquoted in FROM/UNION and accepted quoted
    let reserved = [
        "FROM",
        "UNION",
        "WHERE",
        "GROUP",
        "BY",
        "ORDER",
        "LIMIT",
        "OFFSET",
        "SELECT",
        "PRECISION",
        "AND",
        "OR",
        "NOT",
    ];
    for kw in reserved {
        let lower = kw.to_ascii_lowercase();
        assert!(
            QueryStatement::parse(&format!("FROM {kw} WHERE len > 10")).is_err(),
            "unquoted FROM {kw} must be rejected"
        );
        assert!(
            QueryStatement::parse(&format!("FROM {lower}")).is_err(),
            "unquoted FROM {lower} must be rejected"
        );
        assert!(
            QueryStatement::parse(&format!("FROM sprot UNION {kw}")).is_err(),
            "unquoted UNION {kw} must be rejected"
        );
        assert!(
            QueryStatement::parse(&format!("FROM sprot UNION {lower}")).is_err(),
            "unquoted UNION {lower} must be rejected"
        );
        let quoted_from = QueryStatement::parse(&format!("FROM '{lower}' WHERE len > 10"))
            .unwrap_or_else(|e| panic!("quoted FROM '{lower}' must succeed: {e}"));
        assert_eq!(
            quoted_from.from,
            QueryFromTarget::Vaults(vec![lower.clone()])
        );
        let quoted_union = QueryStatement::parse(&format!("FROM sprot UNION '{lower}'"))
            .unwrap_or_else(|e| panic!("quoted UNION '{lower}' must succeed: {e}"));
        assert_eq!(
            quoted_union.from,
            QueryFromTarget::Vaults(vec!["sprot".to_owned(), lower])
        );
    }
}

#[test]
fn test_dsl_spot_fixes_non_negative_biophysical_fields_reject_negative_and_plus() {
    let non_neg_fields = [
        "cys",
        "pro",
        "trp_tyr",
        "a280_01pct",
        "pi",
        "mw",
        "aliphatic_index",
        "seq_entropy",
        "hinge_residues",
        "hinge_rmsd",
    ];
    for field in non_neg_fields {
        for bad in [
            format!("{field} = -0.1"),
            format!("{field} >= -1.0"),
            format!("{field} BETWEEN -1.0 AND 3.0"),
            format!("{field} IN (-1.0, 2.0)"),
            format!("{field} = +1.0"),
        ] {
            let err = FilterExpr::parse(&bad)
                .expect_err(&format!("`{bad}` must be rejected"))
                .to_string();
            assert!(
                err.contains(">= 0.0") || err.contains("leading '+'"),
                "expected clear non-negative error for `{bad}`, got: {err}"
            );
        }
        for good in [
            format!("{field} >= 0"),
            format!("{field} = 0.0"),
            format!("{field} BETWEEN 0.0 AND 3.0"),
            format!("ABS({field} - 1.0) <= 2.0"),
            format!("ABS({field} + 5.0) <= 2.0"),
        ] {
            FilterExpr::parse(&good)
                .unwrap_or_else(|e| panic!("`{good}` should parse cleanly: {e}"));
        }
    }

    // Verify rich field-specific parser error messages driven by `FloatDomainSpec` (`INV-SPOT-1`)
    for (bad, expected_substr) in [
        ("plddt = 101.0", "0.0..=100.0"),
        ("cys_pct = -0.1", "0.0..=100.0"),
        ("conserved_pct = 120.0", "0.0..=100.0"),
        ("b_factor = 0.4", "0.5..=127.5 Å²"),
        ("max_b_factor = 128.0", "0.5..=127.5 Å²"),
        ("fcr = 1.5", "0.0..=1.0"),
        ("fcr = -0.1", "0.0..=1.0"),
        ("resolution = 0.0", "> 0.0"),
        ("resolution = -1.0", "> 0.0"),
    ] {
        let err = FilterExpr::parse(bad)
            .expect_err(&format!("`{bad}` must be rejected"))
            .to_string();
        assert!(
            err.contains(expected_substr),
            "expected `{expected_substr}` in error for `{bad}`, got: {err}"
        );
    }

    // Verify signed-zero canonicalization in public `FloatDomainSpec::intersect_{lo,hi}`
    let pos_lo = crate::dsl::ast::FloatDomainSpec::Positive
        .intersect_lo(crate::dsl::ast::RangeBound::included(-0.0));
    assert_eq!(pos_lo, crate::dsl::ast::RangeBound::excluded(0.0));
    assert_eq!(pos_lo.value.to_bits(), 0.0_f32.to_bits());

    for dom in [
        crate::dsl::ast::FloatDomainSpec::NonNegative,
        crate::dsl::ast::FloatDomainSpec::UnitFraction,
        crate::dsl::ast::FloatDomainSpec::Percentage,
    ] {
        let lo = dom.intersect_lo(crate::dsl::ast::RangeBound::included(-0.0));
        assert_eq!(lo, crate::dsl::ast::RangeBound::included(0.0));
        assert_eq!(lo.value.to_bits(), 0.0_f32.to_bits());
        let lo_ex = dom.intersect_lo(crate::dsl::ast::RangeBound::excluded(-0.0));
        assert_eq!(lo_ex, crate::dsl::ast::RangeBound::excluded(0.0));
        assert_eq!(lo_ex.value.to_bits(), 0.0_f32.to_bits());
    }
    let hi_neg0 = crate::dsl::ast::FloatDomainSpec::UnitFraction
        .intersect_hi(crate::dsl::ast::RangeBound::included(-0.0));
    assert_eq!(hi_neg0, crate::dsl::ast::RangeBound::included(-0.0));
    let hi_over = crate::dsl::ast::FloatDomainSpec::UnitFraction
        .intersect_hi(crate::dsl::ast::RangeBound::included(2.0));
    assert_eq!(hi_over, crate::dsl::ast::RangeBound::included(1.0));
}

#[test]
fn test_wave3_abs_overflow_plus_sign_and_reserved_keywords() {
    // 1. Unconditional ABS f32 overflow check regardless of tol sign (Requirement 2)
    for bad in [
        "ABS(gravy - 1e100) >= -1.0",
        "ABS(gravy - 1e100) < -1.0",
        "ABS(gravy - 1e100) != -1.0",
        "ABS(gravy - 1.0) >= -1e100",
        "ABS(len - 1e100) >= -1",
        "ABS(len - 10) >= -1e100",
    ] {
        let err = FilterExpr::parse(bad)
            .expect_err(&format!("`{bad}` must reject f32 overflow"))
            .to_string();
        assert!(
            err.contains("Numeric overflow"),
            "expected Numeric overflow for `{bad}`, got: {err}"
        );
    }

    // 2. Leading '+' rejected across all 5 non-Unbounded FloatDomainSpec arms (Requirement 4a)
    for bad in [
        "pi = +7.0",
        "mw >= +1000.0",
        "resolution <= +2.5",
        "resolution IN (+1.0..+2.5)",
        "fcr = +0.5",
        "plddt >= +80.0",
        "cys_pct <= +5.0",
        "b_factor <= +25.0",
        "max_b_factor BETWEEN +1.0 AND +50.0",
    ] {
        let err = FilterExpr::parse(bad)
            .expect_err(&format!("`{bad}` must reject leading '+'"))
            .to_string();
        assert!(
            err.contains("leading '+'"),
            "expected leading '+' error for `{bad}`, got: {err}"
        );
    }
    for good in [
        "gravy = +0.5",
        "charge >= +2.0",
        "max_hydro_19 <= +1.6",
        "n_term_gravy(20) >= +0.5",
        "c_term_charge(16) <= +3.0",
    ] {
        FilterExpr::parse(good).unwrap_or_else(|e| panic!("Unbounded `{good}` must parse: {e}"));
    }

    // 3. Unquoted reserved DSL keywords rejected across string, LIKE, and motif extractors (Requirement 4c)
    for bad in [
        "gene = AND",
        "gene = OR",
        "gene = NOT",
        "gene = WHERE",
        "gene = limit",
        "gene = OFFSET",
        "gene = ORDER",
        "gene = GROUP",
        "gene = SELECT",
        "gene = PRECISION",
        "gene = UNION",
        "gene = BY",
        "gene = AS",
        "gene = FROM",
        "gene = IN",
        "gene = BETWEEN",
        "gene = LIKE",
        "gene = ILIKE",
        "gene = CONTAINS",
        "gene = STARTS_WITH",
        "gene = ENDS_WITH",
        "description ~= OR",
        "species IN (AND, HUMAN)",
        "gene LIKE NOT",
        "motif = AND",
        "motif = LIMIT",
        "motif_3di = SELECT",
    ] {
        let err = FilterExpr::parse(bad)
            .expect_err(&format!("unquoted keyword `{bad}` must be rejected"))
            .to_string();
        assert!(
            err.contains("Unquoted DSL keyword"),
            "expected Unquoted DSL keyword error for `{bad}`, got: {err}"
        );
    }
    for good in [
        "gene = 'AND'",
        "gene = \"LIMIT\"",
        "gene = 'limit'",
        "description ~= 'OR'",
        "species IN ('AND', 'HUMAN')",
        "gene LIKE 'NOT'",
        "motif = 'AND'",
        "motif = 'LIMIT'",
    ] {
        FilterExpr::parse(good)
            .unwrap_or_else(|e| panic!("quoted keyword `{good}` must parse cleanly: {e}"));
    }
}

fn assert_like_roundtrip_case(
    raw_q: &str,
    expected_pred: &crate::dsl::ast::StringMatchPredicate,
    expected_fmt: &str,
) {
    use crate::dsl::ast::FieldPredicate;
    use crate::dsl::explain::format_filter_expr;

    let parsed =
        FilterExpr::parse(raw_q).unwrap_or_else(|e| panic!("failed to parse `{raw_q}`: {e}"));
    let actual_pred = match &parsed {
        FilterExpr::Pred(
            FieldPredicate::Description(p) | FieldPredicate::Gene(p) | FieldPredicate::Ec(p),
        ) => p,
        other => panic!("unexpected AST for `{raw_q}`: {other:?}"),
    };
    assert_eq!(actual_pred, expected_pred, "AST mismatch for `{raw_q}`");
    let rendered = format_filter_expr(&parsed);
    assert_eq!(
        rendered, expected_fmt,
        "EXPLAIN format mismatch for `{raw_q}`"
    );
    let reparsed = FilterExpr::parse(&rendered)
        .unwrap_or_else(|e| panic!("EXPLAIN `{rendered}` failed re-parse: {e}"));
    assert_eq!(
        reparsed, parsed,
        "EXPLAIN round-trip mismatch for `{raw_q}` -> `{rendered}`"
    );
}

#[test]
fn test_wave3_like_backslash_escapes_and_abs_exact_lattice() {
    use crate::dsl::ast::{PredicatePolarity as Pol, StringMatchPredicate as Smp};

    let exact = |s: &str, p: Pol| Smp::Exact {
        pattern: s.to_owned(),
        polarity: p,
    };
    let contains = |s: &str, p: Pol| Smp::Contains {
        needle: s.to_owned(),
        polarity: p,
    };
    let prefix = |s: &str, p: Pol| Smp::Prefix {
        prefix: s.to_owned(),
        polarity: p,
    };
    let pos = Pol::Positive;
    let neg = Pol::Negated;

    for (raw_q, expected_pred, expected_fmt) in [
        (
            "description LIKE '50\\%'",
            exact("50%", pos),
            "description LIKE '50\\%'",
        ),
        (
            "description LIKE '%50\\%%'",
            contains("50%", pos),
            "description ~= '50%'",
        ),
        (
            "description NOT LIKE '%50\\%%'",
            contains("50%", neg),
            "description !~= '50%'",
        ),
        (
            "description LIKE '%a\\*b%'",
            contains("a*b", pos),
            "description ~= 'a*b'",
        ),
        (
            "description LIKE '50\\\\%'",
            prefix("50\\", pos),
            "description ^= '50\\\\'",
        ),
        (
            "description LIKE '50\\\\\\%'",
            exact("50\\%", pos),
            "description LIKE '50\\\\\\%'",
        ),
        (
            "description LIKE 'a\\\\b%'",
            prefix("a\\b", pos),
            "description ^= 'a\\\\b'",
        ),
        (
            "description LIKE 'a\\xb%'",
            prefix("a\\xb", pos),
            "description ^= 'a\\\\xb'",
        ),
        ("gene LIKE 'TP_3'", exact("TP_3", pos), "gene = 'TP_3'"),
        ("gene LIKE '\\%'", exact("%", pos), "gene LIKE '\\%'"),
        (
            "gene NOT LIKE '50\\%'",
            exact("50%", neg),
            "gene NOT LIKE '50\\%'",
        ),
    ] {
        assert_like_roundtrip_case(raw_q, &expected_pred, expected_fmt);
    }

    for bad_like in [
        "description LIKE 'a%b%c'",
        "description LIKE 'a\\\\%b'",
        "description LIKE 'a\\\\*b'",
    ] {
        let err = FilterExpr::parse(bad_like)
            .expect_err(&format!("mid-string wildcard `{bad_like}` must fail"))
            .to_string();
        assert!(err.contains("Internal mid-string wildcard"), "got: {err}");
    }

    for (c64, d64) in [
        (1.000_000_02_f64, 1e-9_f64),
        (1.000_000_05_f64, 1e-8_f64),
        (1.0_f64, 7e-8_f64),
        (1.000_000_02_f64, 0.0_f64),
        (0.1_f64, 0.2_f64),
        (0.0_f64, 1e-46_f64),
    ] {
        assert_abs_duality_for_pair(crate::dsl::ast::CanonicalFilterField::Gravy, c64, d64);
    }
}

#[test]
fn test_wave3_ec_like_escaped_star_roundtrip() {
    use crate::dsl::ast::{PredicatePolarity as Pol, StringMatchPredicate as Smp};

    let exact = |s: &str, p: Pol| Smp::Exact {
        pattern: s.to_owned(),
        polarity: p,
    };
    for (raw_q, expected_pred, expected_fmt) in [
        ("ec LIKE '\\*'", exact("*", Pol::Positive), "ec LIKE '\\*'"),
        (
            "ec NOT LIKE '\\*'",
            exact("*", Pol::Negated),
            "ec NOT LIKE '\\*'",
        ),
        (
            "ec LIKE 'foo\\*bar'",
            exact("foo*bar", Pol::Positive),
            "ec LIKE 'foo\\*bar'",
        ),
        (
            "ec = '2.4.*'",
            exact("2.4.*", Pol::Positive),
            "ec = '2.4.*'",
        ),
    ] {
        assert_like_roundtrip_case(raw_q, &expected_pred, expected_fmt);
    }
}

#[test]
fn test_canonical_a280_01pct_zero_alias_parser_and_sorts() {
    let stmt = QueryStatement::parse(
        "FROM default WHERE a280_01pct >= 0.8 ORDER BY a280_01pct DESC SELECT accession, a280_01pct",
    )
    .expect("canonical a280_01pct query must parse");
    assert_eq!(
        stmt.order_by,
        Some(QueryOrderBy::Sequences(FilterSortOrder::A280Desc.into()))
    );
    let stmt_asc = QueryStatement::parse("FROM default ORDER BY a280_01pct_asc")
        .expect("a280_01pct_asc sort must parse");
    assert_eq!(
        stmt_asc.order_by,
        Some(QueryOrderBy::Sequences(FilterSortOrder::A280Asc.into()))
    );
    let stmt_desc = QueryStatement::parse("FROM default ORDER BY a280_01pct_desc")
        .expect("a280_01pct_desc sort must parse");
    assert_eq!(
        stmt_desc.order_by,
        Some(QueryOrderBy::Sequences(FilterSortOrder::A280Desc.into()))
    );

    // Zero legacy aliases: bare `a280`, `a280_desc`, `a280_asc`, `uv280_desc`, `uv280_asc` must fail closed.
    for legacy in [
        "FROM default WHERE a280 >= 0.8",
        "FROM default ORDER BY a280 DESC",
        "FROM default ORDER BY a280_desc",
        "FROM default ORDER BY a280_asc",
        "FROM default ORDER BY uv280_desc",
        "FROM default ORDER BY uv280_asc",
        "FROM default SELECT accession, a280",
    ] {
        assert!(
            QueryStatement::parse(legacy).is_err(),
            "legacy alias must be rejected fail-closed: {legacy}"
        );
    }
}

#[test]
fn test_handle_name_validation_and_abs_target_closed_variants() {
    use crate::dsl::{AbsTarget, CanonicalFilterField, FilterExpr, HandleName};
    use pvault_core::biophysics::{TerminalMetricKind, TerminusKind};
    use std::num::NonZeroU8;

    assert_eq!(HandleName::new("h_0001").unwrap().as_str(), "h_0001");
    assert_eq!(
        HandleName::new("a_deadbeef01234567").unwrap().as_str(),
        "a_deadbeef01234567"
    );
    for bad in ["", " ", "h 1", "h/1", "@h_0001", &"a".repeat(65)] {
        assert!(
            HandleName::new(bad).is_err(),
            "HandleName must reject `{bad}`"
        );
    }

    let FilterExpr::Abs(scalar) = FilterExpr::parse("ABS(pi - 7.0) <= 0.5").expect("scalar abs")
    else {
        panic!("expected Abs");
    };
    assert_eq!(scalar.subject, AbsTarget::Scalar(CanonicalFilterField::Pi));

    let FilterExpr::Abs(term) =
        FilterExpr::parse("ABS(c_term_charge(18) - 1.0) <= 0.25").expect("term abs")
    else {
        panic!("expected Abs");
    };
    assert_eq!(
        term.subject,
        AbsTarget::Terminal {
            terminus: TerminusKind::CTerm,
            metric: TerminalMetricKind::NetChargePh74,
            window_len: NonZeroU8::new(18).unwrap(),
        }
    );
}
