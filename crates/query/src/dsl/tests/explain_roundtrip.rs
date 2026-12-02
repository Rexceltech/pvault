//! Atomic bracketed `IN` interval parsing and lossless `EXPLAIN` round-trip tests
//! (Bug #5 open/half-open `DomainSlice` & multi-chain atomicity; Bug #6 backslash escaping).

use std::f32::consts::PI;
use std::fmt::Write as _;
use std::io::Cursor;
use std::sync::Arc;

use pvault_core::biophysics::{BiophysicsMetric, TerminalMetricKind, TerminusKind};
use pvault_core::predicates::{
    BoundKind, DiscreteBounds, NumericPredicate, PositiveNumericPredicate, PredicatePolarity,
    RangeBound,
};
use pvault_core::types::{
    CanonicalSpan0, ClusterId, Residue, SeqId, StructureSource, TaxId, TopologyMode,
    VaultEntityKind,
};
use pvault_ingest::stockholm::parse_stockholm_stream;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::VaultWriter;

use crate::dsl::ast::{FieldPredicate, FilterExpr, StringMatchPredicate, Structure3dMetric};
use crate::dsl::{MetadataFilterSpec, format_filter_expr, optimize_filter_expr};
use crate::service::VaultService;

fn assert_interval_pred<T: PartialEq + std::fmt::Debug>(
    np: &NumericPredicate<T>,
    lo: RangeBound<T>,
    hi: RangeBound<T>,
    polarity: PredicatePolarity,
) {
    assert_eq!(np.polarity, polarity);
    assert_eq!(np.pred, PositiveNumericPredicate::Interval { lo, hi });
}

fn push_synthetic_chain(
    pw: &mut StructureVaultWriter,
    acc: &str,
    sec: Option<&str>,
    residues: Vec<Residue>,
    angles: &[(f32, f32, f32)],
    qual_q: u8,
    per_res_quality: Option<Vec<u8>>,
) -> anyhow::Result<()> {
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&residues, angles);
    let states_3di = pvault_3d::state3di::extract_3di_sequence(&atoms);
    let mut state0_frame =
        pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None)?;
    if let Some(q) = per_res_quality {
        state0_frame.quality_q = q;
    }
    let n = u16::try_from(residues.len()).expect("len fits u16");
    pw.add_chain(P3dChainInput {
        accession: acc.to_owned(),
        secondary_accession: sec.map(str::to_owned),
        description: format!("synthetic {acc}"),
        tax_id: TaxId::new(9606),
        span: CanonicalSpan0::from_raw(0, n).expect("valid span"),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: qual_q,
        col1_worst_quality_q: qual_q,
        residues,
        states_3di,
        state0_frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })
}

#[test]
fn test_bracketed_in_intervals_all_forms_and_family() {
    let cases = [
        (
            "len IN (10..50)",
            BoundKind::Excluded,
            BoundKind::Excluded,
            PredicatePolarity::Positive,
        ),
        (
            "len IN (10..50]",
            BoundKind::Excluded,
            BoundKind::Included,
            PredicatePolarity::Positive,
        ),
        (
            "len IN [10..50)",
            BoundKind::Included,
            BoundKind::Excluded,
            PredicatePolarity::Positive,
        ),
        (
            "len IN [10..50]",
            BoundKind::Included,
            BoundKind::Included,
            PredicatePolarity::Positive,
        ),
        (
            "len NOT IN (10..50)",
            BoundKind::Excluded,
            BoundKind::Excluded,
            PredicatePolarity::Negated,
        ),
        (
            "len NOT IN (10..50]",
            BoundKind::Excluded,
            BoundKind::Included,
            PredicatePolarity::Negated,
        ),
        (
            "len NOT IN [10..50)",
            BoundKind::Included,
            BoundKind::Excluded,
            PredicatePolarity::Negated,
        ),
        (
            "len NOT IN [10..50]",
            BoundKind::Included,
            BoundKind::Included,
            PredicatePolarity::Negated,
        ),
    ];

    for (q, lo_k, hi_k, pol) in cases {
        let expr = FilterExpr::parse(q).unwrap_or_else(|e| panic!("failed to parse `{q}`: {e}"));
        let FilterExpr::Pred(FieldPredicate::SeqLen(np)) = expr else {
            panic!("expected SeqLen for `{q}`, got {expr:?}");
        };
        assert_interval_pred(
            &np,
            RangeBound {
                value: 10u16,
                kind: lo_k,
            },
            RangeBound {
                value: 50u16,
                kind: hi_k,
            },
            pol,
        );
    }

    assert_eq!(
        FilterExpr::parse("len IN [10..50]").unwrap(),
        FilterExpr::parse("len BETWEEN 10 AND 50").unwrap()
    );
    assert_eq!(
        FilterExpr::parse("len NOT IN [10..50]").unwrap(),
        FilterExpr::parse("len NOT BETWEEN 10 AND 50").unwrap()
    );

    for q in [
        "family IN (1..5)",
        "family IN (1..5]",
        "family IN [1..5)",
        "family IN [1..5]",
        "family NOT IN (1..5)",
        "family NOT IN [1..5)",
    ] {
        let expr = FilterExpr::parse(q).unwrap_or_else(|e| panic!("failed to parse `{q}`: {e}"));
        assert!(
            matches!(
                expr,
                FilterExpr::Pred(FieldPredicate::FamilyId(NumericPredicate {
                    pred: PositiveNumericPredicate::Interval { .. },
                    ..
                }))
            ),
            "expected FamilyId interval for `{q}`, got {expr:?}"
        );
    }
}

#[test]
fn test_bracketed_in_intervals_across_field_families() {
    let all_fields = [
        "tax_id IN (1..9606]",
        "pe IN [1..4)",
        "family_id IN (0..10)",
        "seq_id IN (seq_1..seq_10]",
        "cluster_id IN [cluster_0..cluster_5)",
        "pct_id IN (50..95]",
        "cov IN [70..100)",
        "mw IN (1000.0..50000.0)",
        "pi IN [5.5..8.5)",
        "charge IN (-2.5..2.5]",
        "gravy IN (1e-5..1e-4)",
        "plddt IN (85.0..95.0)",
        "b_factor IN [10.0..40.0)",
        "resolution IN (1.5..2.5]",
        "conformations IN (1..5)",
        "helix_pct IN (45.0..55.0)",
        "sheet_pct IN [10.0..60.0)",
        "coil_pct IN (5.0..30.0]",
        "hinge_rmsd IN (0.5..3.5)",
        "hinge_residues IN [2.0..12.0)",
        "n_term_gravy(15) IN (-1.5..1.5)",
        "c_term_charge(20) NOT IN (-3.0..3.0]",
        "n_term_gravy IN [0.0..2.0)",
    ];
    for q in all_fields {
        let parsed = FilterExpr::parse(q).unwrap_or_else(|e| panic!("failed `{q}`: {e}"));
        let formatted = format_filter_expr(&parsed);
        let reparsed = FilterExpr::parse(&formatted)
            .unwrap_or_else(|e| panic!("reparse `{q}` -> `{formatted}` failed: {e}"));
        assert_eq!(
            reparsed, parsed,
            "round-trip mismatch for `{q}` -> `{formatted}`"
        );
    }

    // Spot-check typed fields (`TaxId`, `SeqId`, `ClusterId`, `Biophysics1d`, `Structure3d`, `TerminalBiophysics`)
    assert_eq!(
        FilterExpr::parse("tax_id IN (1..9606]").unwrap(),
        FilterExpr::Pred(FieldPredicate::TaxId(NumericPredicate::interval(
            RangeBound::excluded(TaxId::new(1).unwrap()),
            RangeBound::included(TaxId::new(9606).unwrap()),
            PredicatePolarity::Positive,
        )))
    );
    assert_eq!(
        FilterExpr::parse("seq_id IN (seq_1..seq_10]").unwrap(),
        FilterExpr::Pred(FieldPredicate::SeqId(NumericPredicate::interval(
            RangeBound::excluded(SeqId::new(1).unwrap()),
            RangeBound::included(SeqId::new(10).unwrap()),
            PredicatePolarity::Positive,
        )))
    );
    assert_eq!(
        FilterExpr::parse("cluster_id IN [cluster_0..cluster_5)").unwrap(),
        FilterExpr::Pred(FieldPredicate::ClusterId(NumericPredicate::interval(
            RangeBound::included(ClusterId::new(0).unwrap()),
            RangeBound::excluded(ClusterId::new(5).unwrap()),
            PredicatePolarity::Positive,
        )))
    );
    assert_eq!(
        FilterExpr::parse("pi IN [5.5..8.5)").unwrap(),
        FilterExpr::Pred(FieldPredicate::Biophysics1d {
            metric: BiophysicsMetric::IsoelectricPoint,
            pred: NumericPredicate::interval(
                RangeBound::included(5.5),
                RangeBound::excluded(8.5),
                PredicatePolarity::Positive,
            ),
        })
    );
    assert_eq!(
        FilterExpr::parse("plddt NOT IN (85.0..95.0)").unwrap(),
        FilterExpr::Pred(FieldPredicate::Structure3d {
            metric: Structure3dMetric::Plddt,
            pred: NumericPredicate::open_interval(85.0, 95.0, PredicatePolarity::Negated),
        })
    );
    let term_expr = FilterExpr::parse("n_term_gravy(15) NOT IN (-1.5..1.5]").unwrap();
    let FilterExpr::Pred(FieldPredicate::TerminalBiophysics(tp)) = term_expr else {
        panic!("expected TerminalBiophysics");
    };
    assert_eq!(tp.terminus, TerminusKind::NTerm);
    assert_eq!(tp.metric, TerminalMetricKind::Gravy);
    assert_eq!(tp.window_len, 15);
    assert_eq!(tp.polarity, PredicatePolarity::Negated);
    assert_eq!(
        tp.bounds,
        PositiveNumericPredicate::Interval {
            lo: RangeBound::excluded(-1.5),
            hi: RangeBound::included(1.5),
        }
    );
}

#[test]
fn test_bracketed_in_errors_and_inset_non_regression() {
    // Valid closed equal-endpoint `[5..5]` matches `BETWEEN 5 AND 5`
    assert_eq!(
        FilterExpr::parse("len IN [5..5]").unwrap(),
        FilterExpr::parse("len BETWEEN 5 AND 5").unwrap()
    );
    assert_eq!(
        FilterExpr::parse("charge IN [-0.0..0.0]").unwrap(),
        FilterExpr::parse("charge BETWEEN -0.0 AND 0.0").unwrap()
    );

    // Inverted bounds, degenerate open/half-open equal endpoints, `..=`, and malformed brackets fail cleanly
    let invalid_cases = [
        ("len IN (10..5)", "lower bound exceeds upper bound"),
        ("len IN (10..5]", "lower bound exceeds upper bound"),
        ("len IN [10..5)", "lower bound exceeds upper bound"),
        ("len IN [10..5]", "lower bound exceeds upper bound"),
        ("pi IN (8.5..5.5)", "lower bound exceeds upper bound"),
        ("len IN (5..5)", "Empty degenerate interval"),
        ("len IN (5..5]", "Empty degenerate interval"),
        ("len IN [5..5)", "Empty degenerate interval"),
        ("charge IN (-0.0..0.0)", "Empty degenerate interval"),
        ("plddt IN (90.0..90.0)", "Empty degenerate interval"),
        ("len IN (1..=5)", "must use '..' (not '..=')"),
        ("len IN [1..=5]", "must use '..' (not '..=')"),
        ("len IN (1..=5]", "must use '..' (not '..=')"),
        ("len IN [1..=5)", "must use '..' (not '..=')"),
        ("family IN (1..=5)", "must use '..' (not '..=')"),
        ("len IN [1, 2]", "for value lists use parentheses"),
        ("len IN (1, 2]", "Expected ',' or ')'"),
        ("len IN (1]", "Expected ',' or ')'"),
        ("len IN (1..5, 6)", "Expected closing ')' or ']'"),
        ("len IN [1..5", "Unclosed interval"),
        ("len IN (1..5", "Unclosed interval"),
        ("len IN ()", "Expected numeric value"),
        ("len IN []", "Expected numeric lower bound"),
        ("len IN (..5)", "Expected numeric value"),
        ("len IN (5..)", "Expected numeric upper bound"),
        ("plddt IN (-1.0..95.0)", "out of bounds"),
        ("conformations IN (1.5..5)", "Invalid conformation count"),
        ("family IN (-1..5)", "Invalid unsigned integer"),
    ];

    for (q, expected_substr) in invalid_cases {
        let err = FilterExpr::parse(q)
            .expect_err(&format!("expected `{q}` to fail parsing"))
            .to_string();
        assert!(
            err.contains(expected_substr),
            "error for `{q}` did not contain `{expected_substr}`: {err}"
        );
    }

    // Zero regression on `IN (v1)`, `IN (v1, v2)`, and mixed `family IN (1, 'PF00069')`
    assert_eq!(
        FilterExpr::parse("len IN (1)").unwrap(),
        FilterExpr::Pred(FieldPredicate::SeqLen(NumericPredicate::in_set(
            vec![1],
            PredicatePolarity::Positive,
        )))
    );
    assert_eq!(
        FilterExpr::parse("len IN (1, 2)").unwrap(),
        FilterExpr::Pred(FieldPredicate::SeqLen(NumericPredicate::in_set(
            vec![1, 2],
            PredicatePolarity::Positive,
        )))
    );
    assert_eq!(
        FilterExpr::parse("len NOT IN (1, 2)").unwrap(),
        FilterExpr::Pred(FieldPredicate::SeqLen(NumericPredicate::in_set(
            vec![1, 2],
            PredicatePolarity::Negated,
        )))
    );
    assert!(matches!(
        FilterExpr::parse("family IN (1, 'PF00069')").unwrap(),
        FilterExpr::Pred(FieldPredicate::FamilyName(StringMatchPredicate::InSet {
            polarity: PredicatePolarity::Positive,
            ..
        }))
    ));
}

#[test]
fn test_adjacent_exclusive_integer_intervals_empty_and_tautology() -> anyhow::Result<()> {
    let empty_len = FilterExpr::parse("len IN (5..6)")?;
    let FilterExpr::Pred(FieldPredicate::SeqLen(ref np)) = empty_len else {
        panic!("expected SeqLen");
    };
    assert_eq!(np.exact_discrete_bounds(0, u16::MAX), DiscreteBounds::Empty);
    assert!(!np.matches_ord(5));
    assert!(!np.matches_ord(6));

    let opt_empty = optimize_filter_expr(&empty_len);
    assert!(opt_empty.short_circuited_empty);
    assert_eq!(opt_empty.expr, FilterExpr::Empty);

    let taut_len = FilterExpr::parse("len NOT IN (5..6)")?;
    let FilterExpr::Pred(FieldPredicate::SeqLen(ref neg_np)) = taut_len else {
        panic!("expected SeqLen");
    };
    assert_eq!(
        neg_np.exact_discrete_bounds(0, u16::MAX),
        DiscreteBounds::Interval {
            min: 0,
            max: u16::MAX,
        }
    );
    assert!(neg_np.matches_ord(5));
    assert!(neg_np.matches_ord(6));

    let (_tmp, reader) = pvault_test_utils::create_small_test_vault("pvault_adj_int")?;
    let svc = VaultService::new(reader);
    assert!(svc.evaluate_filter_expr(&empty_len)?.is_empty());
    assert_eq!(
        svc.evaluate_filter_expr(&taut_len)?.len(),
        svc.reader().index_view().header().num_seqs
    );

    // Additional adjacent integer edge cases (`0..1`, `u16::MAX-1..u16::MAX`, `pe`, `seq_id`)
    for q in [
        "len IN (0..1)",
        "len IN (65534..65535)",
        "pe IN (1..2)",
        "seq_id IN (0..1)",
    ] {
        let e = FilterExpr::parse(q)?;
        assert!(
            svc.evaluate_filter_expr(&e)?.is_empty(),
            "`{q}` must be empty"
        );
    }
    Ok(())
}

#[test]
fn test_explain_bug6_backslash_escaping_and_ast_roundtrip() -> anyhow::Result<()> {
    // Raw string values containing trailing backslashes, backslash-quote pairs, and double quotes
    let raw_literals = [
        r"foo\",
        r"foo\'bar",
        r"a\b\c",
        r#"a\"b"#,
        r"a\\b",
        r"it's\here\",
    ];

    for raw in raw_literals {
        let exprs = [
            FilterExpr::Pred(FieldPredicate::Description(StringMatchPredicate::Exact {
                pattern: raw.to_owned(),
                polarity: PredicatePolarity::Positive,
            })),
            FilterExpr::Pred(FieldPredicate::Species(StringMatchPredicate::Prefix {
                prefix: raw.to_owned(),
                polarity: PredicatePolarity::Positive,
            })),
            FilterExpr::Pred(FieldPredicate::Species(StringMatchPredicate::Suffix {
                suffix: raw.to_owned(),
                polarity: PredicatePolarity::Negated,
            })),
            FilterExpr::Pred(FieldPredicate::Gene(StringMatchPredicate::Contains {
                needle: raw.to_owned(),
                polarity: PredicatePolarity::Positive,
            })),
        ];
        for expr in exprs {
            let formatted = format_filter_expr(&expr);
            let reparsed = FilterExpr::parse(&formatted).unwrap_or_else(|e| {
                panic!("Bug #6 round-trip failed for raw `{raw:?}` -> `{formatted}`: {e}")
            });
            assert_eq!(
                reparsed, expr,
                "Bug #6 AST mismatch for raw `{raw:?}` -> `{formatted}`"
            );
        }
    }

    // Verify exact DSL literal formatting for canonical examples from brief (including `''`)
    let trailing_bs = FilterExpr::parse(r"gene = 'foo\\'")?;
    assert_eq!(format_filter_expr(&trailing_bs), r"gene = 'foo\\'");
    assert_eq!(
        FilterExpr::parse(&format_filter_expr(&trailing_bs))?,
        trailing_bs
    );

    let bs_quote = FilterExpr::parse(r"description = 'foo\\''bar'")?;
    assert_eq!(format_filter_expr(&bs_quote), r"description = 'foo\\''bar'");
    assert_eq!(FilterExpr::parse(&format_filter_expr(&bs_quote))?, bs_quote);

    let mixed = FilterExpr::parse(r"description ~= 'it''s\\here\\'")?;
    assert_eq!(
        format_filter_expr(&mixed),
        r"description ~= 'it''s\\here\\'"
    );
    assert_eq!(FilterExpr::parse(&format_filter_expr(&mixed))?, mixed);

    let empty_pattern =
        FilterExpr::Pred(FieldPredicate::Description(StringMatchPredicate::Exact {
            pattern: String::new(),
            polarity: PredicatePolarity::Positive,
        }));
    assert_eq!(format_filter_expr(&empty_pattern), "description = ''");

    // Open/half-open intervals across `chain(...)`, `protein(...)`, and terminal windows
    let complex_exprs = [
        "plddt IN (85.0..95.0)",
        "plddt IN (85.0..92.0]",
        "plddt IN [85.0..95.0)",
        "plddt NOT IN (85.0..95.0)",
        "chain(plddt IN (85.0..95.0) AND helix_pct IN [40.0..60.0))",
        "protein(len IN (50..300) AND n_term_gravy(15) IN (-1.0..1.0])",
        "conformations IN (1..5)",
        "conformations NOT IN [2..4)",
    ];
    for q in complex_exprs {
        let parsed = FilterExpr::parse(q)?;
        let formatted = format_filter_expr(&parsed);
        assert_eq!(
            FilterExpr::parse(&formatted)?,
            parsed,
            "AST round-trip mismatch for `{q}` -> `{formatted}`"
        );
    }
    Ok(())
}

struct SliceChainSpec<'a> {
    sec: &'a str,
    angles: &'a [(f32, f32, f32)],
    qual_q: u8,
}

fn build_domain_slice_bug5_fixture()
-> anyhow::Result<(tempfile::TempDir, VaultService<LocalMmapStorage>)> {
    let tmp = tempfile::tempdir()?;
    let pv_path = tmp.path().join("pfam_bug5.pvault");
    let p3d_path = tmp.path().join("structures_bug5.p3d");

    let parent_seq = "A".repeat(120);
    let domain_seq = &parent_seq[74..120];
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID DomBug5\n#=GF AC PF99500.1\n");
    for i in 1..=6u32 {
        let _ = writeln!(sto, "P0000{i}_HUMAN/75-120 {domain_seq}");
    }
    sto.push_str("//\n");

    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    vw.set_entity_kind(VaultEntityKind::DomainSlice);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c))?;
    vw.finish(&pv_path)?;

    let helix = (-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI);
    let sheet = (-135.0 * PI / 180.0, 135.0 * PI / 180.0, PI);
    let parent_res: Vec<Residue> = parent_seq.bytes().filter_map(Residue::from_ascii).collect();

    let mut half_slice_angles = vec![sheet; 120];
    for a in &mut half_slice_angles[74..97] {
        *a = helix;
    }
    let mut beta_slice_angles = vec![helix; 120];
    for a in &mut beta_slice_angles[74..120] {
        *a = sheet;
    }
    let all_helix_angles = vec![helix; 120];

    let specs = [
        SliceChainSpec {
            sec: "P00001_HUMAN",
            angles: &half_slice_angles,
            qual_q: 90,
        },
        SliceChainSpec {
            sec: "P00002_HUMAN",
            angles: &beta_slice_angles,
            qual_q: 92,
        },
        SliceChainSpec {
            sec: "P00003_HUMAN",
            angles: &all_helix_angles,
            qual_q: 88,
        },
        SliceChainSpec {
            sec: "P00004_HUMAN",
            angles: &half_slice_angles,
            qual_q: 85,
        },
        SliceChainSpec {
            sec: "P00005_HUMAN",
            angles: &half_slice_angles,
            qual_q: 95,
        },
        SliceChainSpec {
            sec: "P00006_HUMAN",
            angles: &beta_slice_angles,
            qual_q: 96,
        },
    ];

    let mut pw = StructureVaultWriter::new().with_spool_dir(tmp.path());
    for (idx, spec) in specs.iter().enumerate() {
        // Parent N-terminal region (0..74) has low pLDDT=40 so parent chain mean (~59) differs
        // sharply from slice-local pLDDT (spec.qual_q in 74..120), proving Bug #5 would diverge
        // if EXPLAIN wrapped open/half-open intervals in `chain(...)`.
        let mut per_res_q = vec![40u8; 120];
        for q in &mut per_res_q[74..120] {
            *q = spec.qual_q;
        }
        push_synthetic_chain(
            &mut pw,
            &format!("AF-BUG5-{idx}"),
            Some(spec.sec),
            parent_res.clone(),
            spec.angles,
            55,
            Some(per_res_q),
        )?;
    }
    pw.finish(&p3d_path)?;

    let pv_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path)?)?);
    let p3d_reader = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);
    let svc = VaultService::new(pv_reader).with_structure_vault(p3d_reader);
    svc.rebuild_and_save_p3d_join_sidecar()?;
    svc.load_prebuilt_p3d_join_sidecar()?;
    Ok((tmp, svc))
}

#[test]
fn test_explain_domain_slice_roundtrip_bug5() -> anyhow::Result<()> {
    let (_tmp, svc) = build_domain_slice_bug5_fixture()?;
    assert!(
        svc.p3d_join_bitmaps()
            .expect("join index")
            .slice_summaries()
            .is_some(),
        "DomainSlice vault must populate v9 slice_summaries"
    );

    // Sanity check: both bare `ABS(helix_pct - 50) < 5` and bare `ABS(plddt - 90) < 5` use
    // slice-local RawSlice3dSummary and differ from parent-chain `chain(...)` semantics.
    let bare_helix = svc.evaluate_filter_expr(&FilterExpr::parse("ABS(helix_pct - 50) < 5")?)?;
    let chain_helix =
        svc.evaluate_filter_expr(&FilterExpr::parse("chain(ABS(helix_pct - 50) < 5)")?)?;
    assert!(
        !bare_helix.is_empty(),
        "half-helix domain slices should match bare ABS(helix_pct - 50) < 5"
    );
    assert_ne!(
        bare_helix, chain_helix,
        "fixture must distinguish slice-local RawSlice3dSummary from parent-chain helix_pct"
    );
    let bare_plddt = svc.evaluate_filter_expr(&FilterExpr::parse("ABS(plddt - 90) < 5")?)?;
    let chain_plddt =
        svc.evaluate_filter_expr(&FilterExpr::parse("chain(ABS(plddt - 90) < 5)")?)?;
    assert_eq!(bare_plddt.len(), 3);
    assert!(
        chain_plddt.is_empty(),
        "parent-chain pLDDT=55 must not match chain(ABS(plddt - 90) < 5)"
    );

    let queries = [
        "ABS(plddt - 90) < 5",
        "ABS(helix_pct - 50) < 5",
        "ABS(plddt - 90) < 5 AND plddt <= 92",
        "NOT (ABS(plddt - 90) < 5)",
    ];
    for q in queries {
        let spec = MetadataFilterSpec::parse_where(Some(q))?;
        let plan = svc.explain_filter_metadata(&spec, Some("pfam_bug5"), None);
        assert!(
            !plan.optimized_where.contains("chain("),
            "Bug #5 regression: EXPLAIN wrapped `{q}` in `chain(...)`: {}",
            plan.optimized_where
        );
        let orig_bm = svc.evaluate_filter_expr(&spec.expr)?;
        let rt_expr = FilterExpr::parse(&plan.optimized_where).unwrap_or_else(|e| {
            panic!(
                "failed to re-parse optimized_where for `{q}` -> `{}`: {e}",
                plan.optimized_where
            )
        });
        let rt_bm = svc.evaluate_filter_expr(&rt_expr)?;
        assert_eq!(
            rt_bm, orig_bm,
            "Bug #5 bitmap mismatch on DomainSlice for `{q}` -> `{}`",
            plan.optimized_where
        );
    }

    // Verify exact expected cardinalities for pLDDT queries (matches {88, 90, 92} out of 6)
    assert_eq!(
        svc.evaluate_filter_expr(&FilterExpr::parse("ABS(plddt - 90) < 5")?)?
            .len(),
        3
    );
    assert_eq!(
        svc.evaluate_filter_expr(&FilterExpr::parse("NOT (ABS(plddt - 90) < 5)")?)?
            .len(),
        3
    );
    Ok(())
}

#[test]
fn test_explain_multichain_full_length_single_chain_atomicity() -> anyhow::Result<()> {
    // FullLengthProtein vault with:
    // - MULTI_PLDDT: two chains (pLDDT=80 and pLDDT=98) -> satisfies `plddt > 85 AND plddt < 95`
    //   across separate chains, but MUST NOT satisfy atomic `plddt IN (85.0..95.0)`!
    // - SINGLE_MID: one chain (pLDDT=90) -> satisfies `plddt IN (85.0..95.0)`
    let tmp = tempfile::tempdir()?;
    let pv_path = tmp.path().join("flp_mc.pvault");
    let p3d_path = tmp.path().join("flp_mc.p3d");

    let seq = "ACDEFGHIKLMNPQRSTVWY";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID FlpMc\n#=GF AC PF99600.1\nMULTI_PLDDT {seq}\nSINGLE_MID {seq}\n//\n"
    );
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c))?;
    vw.finish(&pv_path)?;

    let residues: Vec<Residue> = seq.bytes().filter_map(Residue::from_ascii).collect();
    let angles = vec![(-1.0f32, -0.8f32, PI); residues.len()];
    let mut pw = StructureVaultWriter::new().with_spool_dir(tmp.path());
    push_synthetic_chain(
        &mut pw,
        "MULTI_PLDDT",
        None,
        residues.clone(),
        &angles,
        80,
        None,
    )?;
    push_synthetic_chain(
        &mut pw,
        "MULTI_PLDDT",
        None,
        residues.clone(),
        &angles,
        98,
        None,
    )?;
    push_synthetic_chain(&mut pw, "SINGLE_MID", None, residues, &angles, 90, None)?;
    pw.finish(&p3d_path)?;

    let pv_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path)?)?);
    let p3d_reader = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);
    let svc = VaultService::new(pv_reader).with_structure_vault(p3d_reader);
    svc.rebuild_and_save_p3d_join_sidecar()?;
    svc.load_prebuilt_p3d_join_sidecar()?;

    let multi_sid = svc
        .reader()
        .metadata()
        .lookup_accession("MULTI_PLDDT")
        .expect("MULTI_PLDDT")
        .get();
    let single_sid = svc
        .reader()
        .metadata()
        .lookup_accession("SINGLE_MID")
        .expect("SINGLE_MID")
        .get();

    // Non-atomic split conjunction matches BOTH proteins (cross-chain existential on MULTI_PLDDT)
    let split_bm =
        svc.evaluate_filter_expr(&FilterExpr::parse("plddt > 85.0 AND plddt < 95.0")?)?;
    assert!(split_bm.contains(multi_sid));
    assert!(split_bm.contains(single_sid));

    // Atomic `plddt IN (85.0..95.0)` preserves single-chain atomicity: matches ONLY SINGLE_MID
    let atomic_bm = svc.evaluate_filter_expr(&FilterExpr::parse("plddt IN (85.0..95.0)")?)?;
    assert!(!atomic_bm.contains(multi_sid));
    assert!(atomic_bm.contains(single_sid));

    // Negated forms match ONLY MULTI_PLDDT
    let not_wrap_bm =
        svc.evaluate_filter_expr(&FilterExpr::parse("NOT (plddt IN (85.0..95.0))")?)?;
    let not_in_bm = svc.evaluate_filter_expr(&FilterExpr::parse("plddt NOT IN (85.0..95.0)")?)?;
    assert_eq!(not_wrap_bm, not_in_bm);
    assert!(not_wrap_bm.contains(multi_sid));
    assert!(!not_wrap_bm.contains(single_sid));

    // EXPLAIN round-trip of ABS(plddt - 90) < 5 and NOT (ABS(plddt - 90) < 5) preserves atomicity
    for q in ["ABS(plddt - 90) < 5", "NOT (ABS(plddt - 90) < 5)"] {
        let spec = MetadataFilterSpec::parse_where(Some(q))?;
        let plan = svc.explain_filter_metadata(&spec, Some("flp_mc"), None);
        assert!(
            !plan.optimized_where.contains("chain("),
            "unexpected chain wrapper for `{q}`: {}",
            plan.optimized_where
        );
        let orig = svc.evaluate_filter_expr(&spec.expr)?;
        let rt = svc.evaluate_filter_expr(&FilterExpr::parse(&plan.optimized_where)?)?;
        assert_eq!(
            rt, orig,
            "round-trip mismatch for `{q}` -> {}",
            plan.optimized_where
        );
    }
    Ok(())
}

fn contains_residual_abs(expr: &FilterExpr) -> bool {
    match expr {
        FilterExpr::Abs(_) => true,
        FilterExpr::Not(inner)
        | FilterExpr::Chain(inner)
        | FilterExpr::Protein(inner)
        | FilterExpr::ClustersOf(inner) => contains_residual_abs(inner),
        FilterExpr::And(items) | FilterExpr::Or(items) => items.iter().any(contains_residual_abs),
        FilterExpr::All
        | FilterExpr::Empty
        | FilterExpr::Pred(_)
        | FilterExpr::Handle(_)
        | FilterExpr::Bitmap(_) => false,
    }
}

fn sample_open_abs_query(field: crate::dsl::ast::CanonicalFilterField) -> String {
    use crate::dsl::ast::CanonicalFilterField as F;
    match field {
        F::NTermGravy | F::CTermGravy | F::NTermCharge | F::CTermCharge => {
            format!("ABS({}(15) - 0.5) < 0.25", field.as_str())
        }
        F::Pe => "ABS(pe - 3) < 2".to_owned(),
        F::Pi => "ABS(pi - 6.5) < 1.0".to_owned(),
        F::Charge | F::Gravy | F::MaxHydro19 => {
            format!("ABS({} - 0.5) < 0.25", field.as_str())
        }
        F::SeqEntropy | F::A280 | F::Resolution | F::HingeRmsd => {
            format!("ABS({} - 2.0) < 0.5", field.as_str())
        }
        F::Fcr => "ABS(fcr - 0.3) < 0.1".to_owned(),
        F::Mw => "ABS(mw - 25000.0) < 500.0".to_owned(),
        F::Conformations => "ABS(conformations - 4) < 2".to_owned(),
        F::TmHelices | F::CoiledCoils | F::HingeResidues => {
            format!("ABS({} - 4) < 2", field.as_str())
        }
        _ => format!("ABS({} - 50) < 5", field.as_str()),
    }
}

fn assert_capability_matrix_invariants(field: crate::dsl::ast::CanonicalFilterField) {
    use crate::dsl::ast::{CanonicalFilterField as F, ChainAttrResolution, P3dPresenceKind};

    let cap = field.capabilities();
    match cap.chain_resolution {
        ChainAttrResolution::ChainNative => assert!(
            matches!(
                cap.p3d_presence,
                P3dPresenceKind::ChainNativeTotal
                    | P3dPresenceKind::ModalityGuarded
                    | P3dPresenceKind::TerminusGuarded
                    | P3dPresenceKind::ConformationsPresence
            ),
            "ChainNative field {field:?} had incompatible p3d_presence {:?}",
            cap.p3d_presence
        ),
        ChainAttrResolution::CuratedSingleValued => {
            assert_eq!(field, F::Pe);
            assert_eq!(cap.p3d_presence, P3dPresenceKind::PeNullable);
        }
        ChainAttrResolution::MultiValuedExistential => assert!(
            matches!(
                cap.p3d_presence,
                P3dPresenceKind::RelationalRequired | P3dPresenceKind::DualSourceExistential
            ),
            "MultiValuedExistential field {field:?} had incompatible p3d_presence {:?}",
            cap.p3d_presence
        ),
    }
    if cap.p3d_chain_native_total {
        assert_eq!(cap.chain_resolution, ChainAttrResolution::ChainNative);
        assert_eq!(cap.p3d_presence, P3dPresenceKind::ChainNativeTotal);
    }
    if cap.domain_slice_local {
        assert_eq!(cap.p3d_presence, P3dPresenceKind::ModalityGuarded);
    }
    if cap.tax_authority_bound {
        assert_eq!(cap.p3d_presence, P3dPresenceKind::DualSourceExistential);
    }
    assert_eq!(
        cap.is_nullable_in_p3d_chain(),
        !matches!(
            cap.p3d_presence,
            P3dPresenceKind::ChainNativeTotal | P3dPresenceKind::ConformationsPresence
        ),
        "is_nullable_in_p3d_chain mismatch for {field:?}"
    );
    assert_eq!(
        cap.is_multi_valued_in_p3d_chain(),
        cap.chain_resolution == ChainAttrResolution::MultiValuedExistential,
        "is_multi_valued_in_p3d_chain mismatch for {field:?}"
    );
    assert_eq!(
        cap.supports_p3d_structures_sort(),
        cap.chain_resolution == ChainAttrResolution::ChainNative,
        "supports_p3d_structures_sort mismatch for {field:?}"
    );
}

fn assert_abs_lowering_totality(field: crate::dsl::ast::CanonicalFilterField) {
    use crate::dsl::ast::{CanonicalFilterField as F, FilterFloatPrecision, P3dPresenceKind};
    use crate::dsl::optimizer::{
        OptimizerConfig, OptimizerUniverseScope, optimize_filter_expr_with_config,
    };

    if !field.supports_abs() {
        return;
    }

    let cap = field.capabilities();
    let taut_q = if matches!(
        field,
        F::NTermGravy | F::CTermGravy | F::NTermCharge | F::CTermCharge
    ) {
        format!("ABS({}(15) - 0) >= 0", field.as_str())
    } else {
        format!("ABS({} - 0) >= 0", field.as_str())
    };
    let taut_ast = FilterExpr::parse(&taut_q)
        .unwrap_or_else(|e| panic!("failed to parse ABS tautology `{taut_q}`: {e}"));
    assert!(matches!(taut_ast, FilterExpr::Abs(_)));

    for scope in [
        OptimizerUniverseScope::VaultSeq,
        OptimizerUniverseScope::P3dChain,
        OptimizerUniverseScope::ProteinScope,
        OptimizerUniverseScope::ChainScope,
    ] {
        let cfg =
            OptimizerConfig::for_vault(true, FilterFloatPrecision::Quantized).with_scope(scope);
        let opt = optimize_filter_expr_with_config(&taut_ast, cfg);
        assert!(
            !contains_residual_abs(&opt.expr),
            "residual FilterExpr::Abs after lowering `{taut_q}` under {scope:?}: {:?}",
            opt.expr
        );
        match cap.p3d_presence {
            P3dPresenceKind::RelationalRequired
                if matches!(
                    scope,
                    OptimizerUniverseScope::P3dChain | OptimizerUniverseScope::ProteinScope
                ) =>
            {
                assert_ne!(
                    opt.expr,
                    FilterExpr::All,
                    "Bug #2 violation: relational {field:?} ABS tautology lowered to All under {scope:?}"
                );
            }
            P3dPresenceKind::ModalityGuarded
            | P3dPresenceKind::TerminusGuarded
            | P3dPresenceKind::PeNullable => {
                assert_ne!(
                    opt.expr,
                    FilterExpr::All,
                    "nullable {field:?} ABS tautology must never lower to All under {scope:?}"
                );
            }
            P3dPresenceKind::ConformationsPresence => {
                assert_eq!(
                    opt.expr == FilterExpr::All,
                    scope == OptimizerUniverseScope::ChainScope,
                    "conformations ABS tautology must be All iff ChainScope (scope={scope:?})"
                );
            }
            _ => {}
        }
        let formatted = format_filter_expr(&opt.expr);
        let reparsed = FilterExpr::parse(&formatted).unwrap_or_else(|e| {
            panic!("EXPLAIN round-trip failed for `{taut_q}` ({scope:?}) -> `{formatted}`: {e}")
        });
        assert_eq!(
            reparsed, opt.expr,
            "EXPLAIN AST mismatch for `{taut_q}` ({scope:?}) -> `{formatted}`"
        );
    }

    let open_q = sample_open_abs_query(field);
    let open_ast = FilterExpr::parse(&open_q)
        .unwrap_or_else(|e| panic!("failed to parse open ABS `{open_q}`: {e}"));
    for scope in [
        OptimizerUniverseScope::VaultSeq,
        OptimizerUniverseScope::P3dChain,
    ] {
        let cfg =
            OptimizerConfig::for_vault(true, FilterFloatPrecision::Quantized).with_scope(scope);
        let opt = optimize_filter_expr_with_config(&open_ast, cfg);
        assert!(!contains_residual_abs(&opt.expr));
        let formatted = format_filter_expr(&opt.expr);
        assert!(
            !formatted.contains("chain("),
            "Bug #5 violation: EXPLAIN wrapped open ABS `{open_q}` ({scope:?}) in chain(...): `{formatted}`"
        );
        let reparsed = FilterExpr::parse(&formatted).unwrap_or_else(|e| {
            panic!("EXPLAIN round-trip failed for open ABS `{open_q}` ({scope:?}) -> `{formatted}`: {e}")
        });
        assert_eq!(
            reparsed, opt.expr,
            "EXPLAIN open ABS mismatch for `{open_q}` ({scope:?}) -> `{formatted}`"
        );
    }
}

fn assert_sort_order_precision_totality(order: crate::dsl::ast::FilterSortOrder) {
    use crate::dsl::ast::{FilterFloatPrecision, FilterSortOrder as S, FloatPrecisionPolicy};

    // Exhaustive match guarantees any newly added FilterSortOrder variant fails compilation here.
    let _: u8 = match order {
        S::SeqIdAsc
        | S::SeqIdDesc
        | S::SeqLenAsc
        | S::SeqLenDesc
        | S::PctIdDesc
        | S::PctIdAsc
        | S::CovDesc
        | S::CovAsc
        | S::ClusterSizeDesc
        | S::ClusterSizeAsc
        | S::GravyAsc
        | S::GravyDesc
        | S::PiAsc
        | S::PiDesc
        | S::ChargeAsc
        | S::ChargeDesc
        | S::AliphaticIndexDesc
        | S::AliphaticIndexAsc
        | S::SeqEntropyDesc
        | S::SeqEntropyAsc
        | S::CysCountAsc
        | S::CysCountDesc
        | S::MwAsc
        | S::MwDesc
        | S::A280Desc
        | S::A280Asc
        | S::LongestIdrAsc
        | S::LongestIdrDesc
        | S::TmHelicesAsc
        | S::TmHelicesDesc
        | S::CoiledCoilsAsc
        | S::CoiledCoilsDesc
        | S::CysPctAsc
        | S::CysPctDesc
        | S::AromaticPctAsc
        | S::AromaticPctDesc
        | S::ProPctAsc
        | S::ProPctDesc
        | S::FcrAsc
        | S::FcrDesc
        | S::PlddtDesc
        | S::PlddtAsc
        | S::ResolutionAsc
        | S::ResolutionDesc
        | S::HingeRmsdDesc
        | S::HingeRmsdAsc
        | S::HelixPctDesc
        | S::HelixPctAsc
        | S::SheetPctDesc
        | S::SheetPctAsc
        | S::CentroidLenAsc
        | S::CentroidLenDesc => order.metric_family_id(),
    };

    assert_eq!(
        S::parse_str(order.as_str()),
        Some(order),
        "sort order round-trip failed for {order:?}"
    );
    let policy = order
        .canonical_field()
        .capabilities()
        .float_precision_policy;
    let expected_exact = matches!(
        policy,
        FloatPrecisionPolicy::SoaQuantizedByte | FloatPrecisionPolicy::ClusterApproxMw
    );
    assert_eq!(
        order.requires_exact_float_refinement(FilterFloatPrecision::Exact),
        expected_exact,
        "Exact refinement policy mismatch for {order:?} ({policy:?})"
    );
    assert!(
        !order.requires_exact_float_refinement(FilterFloatPrecision::Quantized),
        "Quantized mode must never require exact refinement for {order:?}"
    );
    let expected_structures_sort = matches!(order, S::SeqIdAsc | S::SeqIdDesc)
        || order
            .canonical_field()
            .capabilities()
            .supports_p3d_structures_sort();
    assert_eq!(
        order.is_supported_for_structures(),
        expected_structures_sort,
        "is_supported_for_structures mismatch for {order:?}"
    );
}

#[test]
fn test_67_field_capabilities_cross_subsystem_totality() {
    use crate::dsl::ast::{CanonicalFilterField as F, FilterSortOrder as S};

    assert_eq!(F::ALL.len(), 67);
    for &field in F::ALL {
        assert_capability_matrix_invariants(field);
        assert_abs_lowering_totality(field);
    }

    assert_eq!(S::ALL.len(), 52);
    let mut seen_sort_strs = std::collections::HashSet::new();
    for &order in S::ALL {
        assert!(
            seen_sort_strs.insert(order.as_str()),
            "duplicate FilterSortOrder in S::ALL: {order:?}"
        );
        assert_sort_order_precision_totality(order);
    }
}

#[test]
fn test_float_domain_spot_67_field_counts_and_abs_explain_roundtrip_totality() {
    use crate::dsl::ast::{CanonicalFilterField as F, FilterFloatPrecision, FloatDomainSpec as D};
    use crate::dsl::optimizer::{
        OptimizerConfig, OptimizerUniverseScope, optimize_filter_expr_with_config,
    };

    let mut counts = [0usize; 7];
    let mut abs_float_fields = Vec::new();
    let mut abs_int_fields = Vec::new();

    for &field in F::ALL {
        let dom = field.capabilities().float_domain;
        let idx = match dom {
            D::NotFloat => 0,
            D::Unbounded => 1,
            D::NonNegative => 2,
            D::Positive => 3,
            D::UnitFraction => 4,
            D::Percentage => 5,
            D::ExperimentalBFactor => 6,
        };
        counts[idx] += 1;
        if dom.is_float_domain() {
            assert!(
                field.supports_abs(),
                "every float-domain field must support ABS: {field:?}"
            );
            abs_float_fields.push(field);
        } else if field.supports_abs() {
            abs_int_fields.push(field);
        }
    }

    assert_eq!(counts, [37, 7, 10, 1, 1, 9, 2]);
    assert_eq!(abs_float_fields.len(), 30);
    assert_eq!(abs_int_fields.len(), 11);

    let ops = ["<=", "<", ">=", ">", "=", "!="];
    let scopes = [
        OptimizerConfig::vault_default(),
        OptimizerConfig::for_p3d_chain(FilterFloatPrecision::Quantized),
        OptimizerConfig::for_p3d_chain(FilterFloatPrecision::Quantized)
            .with_scope(OptimizerUniverseScope::ChainScope),
        OptimizerConfig::for_p3d_chain(FilterFloatPrecision::Quantized)
            .with_scope(OptimizerUniverseScope::ProteinScope),
    ];

    for field in abs_float_fields {
        let subject = if matches!(
            field,
            F::NTermGravy | F::CTermGravy | F::NTermCharge | F::CTermCharge
        ) {
            format!("{}(15)", field.as_str())
        } else {
            field.as_str().to_owned()
        };
        for op in ops {
            for (c, d) in [
                ("-5.0", "2.0"),
                ("0.0", "0.0"),
                ("0.1", "0.2"),
                ("0.5", "0.5"),
                ("1.0", "4e-8"),
                ("1.5", "0.3"),
                ("6.0", "1e-10"),
                ("6.1", "0.2"),
                ("95.0", "10.0"),
                ("127.5", "5.0"),
                ("200.0", "50.0"),
                ("1.0", "1e30"),
            ] {
                let q = format!("ABS({subject} - {c}) {op} {d}");
                let parsed =
                    FilterExpr::parse(&q).unwrap_or_else(|e| panic!("failed to parse `{q}`: {e}"));
                for cfg in scopes {
                    let opt = optimize_filter_expr_with_config(&parsed, cfg);
                    assert!(
                        !contains_residual_abs(&opt.expr),
                        "residual ABS for `{q}` under {:?}",
                        cfg.scope
                    );
                    let formatted = format_filter_expr(&opt.expr);
                    let reparsed = FilterExpr::parse(&formatted).unwrap_or_else(|e| {
                        panic!(
                            "EXPLAIN round-trip re-parse failed for `{q}` ({:?}): `{formatted}` -> {e}",
                            cfg.scope
                        )
                    });
                    let opt2 = optimize_filter_expr_with_config(&reparsed, cfg);
                    let formatted2 = format_filter_expr(&opt2.expr);
                    let reparsed2 = FilterExpr::parse(&formatted2).unwrap_or_else(|e| {
                        panic!(
                            "2nd-pass EXPLAIN re-parse failed for `{q}` ({:?}): `{formatted2}` -> {e}",
                            cfg.scope
                        )
                    });
                    assert_eq!(
                        optimize_filter_expr_with_config(&reparsed2, cfg).expr,
                        opt2.expr,
                        "re-parsed EXPLAIN must stabilize for `{q}` ({:?})",
                        cfg.scope
                    );
                }
            }
        }
    }
}

#[test]
fn test_dsl_spot_fixes_abs_8_non_negative_biophys_roundtrip_and_equiv() -> anyhow::Result<()> {
    use crate::dsl::{
        FilterFloatPrecision, OptimizerConfig, OptimizerUniverseScope,
        optimize_filter_expr_with_config,
    };

    let (_tmp, reader) = pvault_test_utils::create_small_test_vault("pvault_abs_nonneg8")?;
    let svc = VaultService::new(reader);
    let non_neg_fields = [
        "cys",
        "pro",
        "trp_tyr",
        "a280_01pct",
        "pi",
        "mw",
        "aliphatic_index",
        "seq_entropy",
    ];
    let ops = ["<=", "<", ">=", ">", "=", "!="];
    let scopes = [
        OptimizerConfig::vault_default(),
        OptimizerConfig::for_p3d_chain(FilterFloatPrecision::Quantized),
        OptimizerConfig::for_p3d_chain(FilterFloatPrecision::Quantized)
            .with_scope(OptimizerUniverseScope::ChainScope),
        OptimizerConfig::for_p3d_chain(FilterFloatPrecision::Quantized)
            .with_scope(OptimizerUniverseScope::ProteinScope),
    ];

    for field in non_neg_fields {
        for op in ops {
            for q in [
                format!("ABS({field} - 1.0) {op} 2.0"),
                format!("ABS({field} - 1.0) {op} 1.0"),
                format!("ABS({field} + 5.0) {op} 2.0"),
                format!("ABS({field} - 1.0) {op} 1e30"),
            ] {
                let parsed = FilterExpr::parse(&q)?;
                for cfg in scopes {
                    let opt = optimize_filter_expr_with_config(&parsed, cfg);
                    let formatted = format_filter_expr(&opt.expr);
                    let reparsed = FilterExpr::parse(&formatted).unwrap_or_else(|e| {
                        panic!(
                            "ABS round-trip re-parse failed for `{q}` under {:?}: `{formatted}` -> {e}",
                            cfg.scope
                        )
                    });
                    let opt2 = optimize_filter_expr_with_config(&reparsed, cfg);
                    let formatted2 = format_filter_expr(&opt2.expr);
                    let reparsed2 = FilterExpr::parse(&formatted2).unwrap_or_else(|e| {
                        panic!("2nd-pass ABS re-parse failed for `{q}`: `{formatted2}` -> {e}")
                    });
                    assert_eq!(
                        optimize_filter_expr_with_config(&reparsed2, cfg).expr,
                        opt2.expr,
                        "re-parsed ABS must stabilize for `{q}` under {:?}",
                        cfg.scope
                    );
                }
                // Verify semantic equivalence on VaultService between raw ABS and re-parsed EXPLAIN
                let plan = svc.explain_filter_metadata(
                    &MetadataFilterSpec::new(parsed.clone()),
                    Some("test"),
                    Some(&q),
                );
                let reparsed = FilterExpr::parse(&plan.optimized_where).unwrap_or_else(|e| {
                    panic!(
                        "EXPLAIN optimized_where failed to re-parse for `{q}`: `{}` -> {e}",
                        plan.optimized_where
                    )
                });
                assert_eq!(
                    svc.evaluate_filter_expr(&parsed)?,
                    svc.evaluate_filter_expr(&reparsed)?,
                    "semantic mismatch between `{q}` and EXPLAIN `{}`",
                    plan.optimized_where
                );
            }
        }
    }
    Ok(())
}
