use super::*;
use pvault_core::biophysics::BiophysicsMetric;
use pvault_core::biophysics::CompiledBiophysPredicate;

#[test]
fn compile_biophys_predicate_mw_matches_exhaustive_65536_scan() {
    let test_vals = [
        f32::NAN,
        f32::NEG_INFINITY,
        f32::INFINITY,
        -10.0,
        -1e-5,
        0.0,
        1e-5,
        5.0,
        10.0,
        10.0 - 1e-4,
        10.0 + 1e-4,
        10_000.0,
        40_000.0,
        655_350.0,
        655_350.0 + 1e-5,
        700_000.0,
    ];
    let mut preds = Vec::new();
    for &val in &test_vals {
        for op in [
            CompOp::Eq,
            CompOp::Ne,
            CompOp::Lt,
            CompOp::Le,
            CompOp::Gt,
            CompOp::Ge,
        ] {
            preds.push(NumericPredicate::Compare { op, val });
        }
    }
    for &min in &test_vals {
        for &max in &test_vals {
            for polarity in [PredicatePolarity::Positive, PredicatePolarity::Negated] {
                preds.push(NumericPredicate::Between { min, max, polarity });
            }
        }
    }
    for polarity in [PredicatePolarity::Positive, PredicatePolarity::Negated] {
        preds.push(NumericPredicate::InSet {
            values: vec![],
            polarity,
        });
        preds.push(NumericPredicate::InSet {
            values: vec![0.0, 10.0, 20.0, 10_000.0, 655_350.0, f32::NAN, -5.0],
            polarity,
        });
    }

    for np in &preds {
        let fast = np.compile_biophys_predicate(BiophysicsMetric::MolecularWeightDa);
        let reference =
            CompiledBiophysPredicate::from_predicate(BiophysicsMetric::MolecularWeightDa, |v| {
                np.matches_f32(v)
            });
        assert_eq!(
            fast.mw_deca_intervals(),
            reference.mw_deca_intervals(),
            "Mismatch between binary-searched and exhaustive MolecularWeightDa deca-Da compilation for {np:?}"
        );
    }
}

#[test]
fn compile_biophys_predicate_u8_metrics_match_exhaustive_256_scan() {
    let u8_metrics = [
        BiophysicsMetric::IsoelectricPoint,
        BiophysicsMetric::Gravy,
        BiophysicsMetric::NetChargePh74,
        BiophysicsMetric::ShannonEntropyBits,
        BiophysicsMetric::AliphaticIndex,
        BiophysicsMetric::CysCount,
        BiophysicsMetric::ProCount,
        BiophysicsMetric::TrpTyrCount,
        BiophysicsMetric::AromaticPct,
        BiophysicsMetric::FractionChargedResidues,
        BiophysicsMetric::Uv280Extinction,
        BiophysicsMetric::MaxHydropathyWindow19,
        BiophysicsMetric::CysPct,
    ];
    let test_vals = [
        f32::NAN,
        f32::NEG_INFINITY,
        f32::INFINITY,
        -100.0,
        -63.5,
        -5.08,
        -1.0,
        -0.2,
        0.0,
        0.005,
        0.5,
        2.0,
        4.32,
        5.5,
        14.75,
        100.0,
        255.0,
        390.0,
        500.0,
    ];
    let mut preds = Vec::new();
    for &val in &test_vals {
        for op in [
            CompOp::Eq,
            CompOp::Ne,
            CompOp::Lt,
            CompOp::Le,
            CompOp::Gt,
            CompOp::Ge,
        ] {
            preds.push(NumericPredicate::Compare { op, val });
        }
    }
    for &min in &test_vals {
        for &max in &test_vals {
            for polarity in [PredicatePolarity::Positive, PredicatePolarity::Negated] {
                preds.push(NumericPredicate::Between { min, max, polarity });
            }
        }
    }

    for metric in u8_metrics {
        for np in &preds {
            let fast = np.compile_biophys_predicate(metric);
            let reference = CompiledBiophysPredicate::from_predicate(metric, |v| np.matches_f32(v));
            assert_eq!(
                fast, reference,
                "Mismatch between binary-searched and exhaustive compilation for {metric:?} {np:?}"
            );
        }
    }
}
