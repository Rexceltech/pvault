//! Biophysical/motif compiled bound synthesis, correlation damping, and complement classification.

use crate::prosite::{MotifCompositionBounds, PrositePattern, PrositeQueryExt};
use pvault_core::biophysics::{
    BiophysicsMetric, CompiledBiophysPredicate, Q74_C_TERM, Q74_N_TERM, TerminalMetricKind,
    TerminusKind, member_cys_pct_q, quantize_u8_sign_preserving,
};
use pvault_core::column_stats::VaultColumnStats;

use crate::dsl::ast::{
    CompOp, ConformationFilter, FieldPredicate, FilterExpr, NumericPredicate, PredicatePolarity,
    StringMatchPredicate, TerminalWindowPredicate,
};

pub(super) fn expr_contains_cold_description(expr: &FilterExpr) -> bool {
    match expr {
        FilterExpr::Pred(
            FieldPredicate::Description(_)
            | FieldPredicate::DescriptionFused(_)
            | FieldPredicate::Accession(StringMatchPredicate::Contains { .. })
            | FieldPredicate::FamilyName(StringMatchPredicate::Contains { .. }),
        ) => true,
        FilterExpr::ClustersOf(inner) | FilterExpr::Not(inner) => {
            expr_contains_cold_description(inner)
        }
        FilterExpr::And(children) | FilterExpr::Or(children) => {
            children.iter().any(expr_contains_cold_description)
        }
        _ => false,
    }
}

fn is_negated_numeric_pred<T>(np: &NumericPredicate<T>) -> bool {
    matches!(
        np,
        NumericPredicate::Compare { op: CompOp::Ne, .. }
            | NumericPredicate::Between {
                polarity: PredicatePolarity::Negated,
                ..
            }
            | NumericPredicate::InSet {
                polarity: PredicatePolarity::Negated,
                ..
            }
    )
}

const fn is_negated_string_pred(sp: &StringMatchPredicate) -> bool {
    matches!(
        sp,
        StringMatchPredicate::Exact {
            polarity: PredicatePolarity::Negated,
            ..
        } | StringMatchPredicate::Prefix {
            polarity: PredicatePolarity::Negated,
            ..
        } | StringMatchPredicate::Contains {
            polarity: PredicatePolarity::Negated,
            ..
        } | StringMatchPredicate::InSet {
            polarity: PredicatePolarity::Negated,
            ..
        }
    )
}

pub(crate) fn is_complement_tier0_expr(expr: &FilterExpr) -> bool {
    match expr {
        FilterExpr::Not(_) => true,
        FilterExpr::Pred(p) => match p {
            FieldPredicate::Reviewed(false)
            | FieldPredicate::Has3d(ConformationFilter::Without3dEnsemble)
            | FieldPredicate::Clade {
                polarity: PredicatePolarity::Negated,
                ..
            }
            | FieldPredicate::Location {
                polarity: PredicatePolarity::Negated,
                ..
            }
            | FieldPredicate::Tier {
                polarity: PredicatePolarity::Negated,
                ..
            } => true,
            FieldPredicate::TaxId(np) => is_negated_numeric_pred(np),
            FieldPredicate::FamilyId(np) => is_negated_numeric_pred(np),
            FieldPredicate::SeqId(np) => is_negated_numeric_pred(np),
            FieldPredicate::ClusterId(np) => is_negated_numeric_pred(np),
            FieldPredicate::Pe(np) => is_negated_numeric_pred(np),
            FieldPredicate::Accession(sp)
            | FieldPredicate::FamilyName(sp)
            | FieldPredicate::Gene(sp)
            | FieldPredicate::Species(sp)
            | FieldPredicate::Ec(sp) => is_negated_string_pred(sp),
            _ => false,
        },
        _ => false,
    }
}

pub(crate) fn compile_biophys_and_motif_bounds_with_len(
    biophys_preds: &[(BiophysicsMetric, &NumericPredicate<f32>)],
    motif_preds: &[(&PrositePattern, PredicatePolarity)],
    terminal_preds: &[&TerminalWindowPredicate],
    max_seq_len_opt: Option<u16>,
    stats: Option<&VaultColumnStats>,
) -> Vec<CompiledBiophysPredicate> {
    let mut compiled: Vec<CompiledBiophysPredicate> = biophys_preds
        .iter()
        .map(|&(m, p)| p.compile_biophys_predicate(m))
        .collect();

    let mut bounds = MotifCompositionBounds::default();
    let mut has_pos_motif = false;
    for &(pat, polarity) in motif_preds {
        if matches!(polarity, PredicatePolarity::Positive) {
            let b = *pat.composition_bounds();
            bounds = if has_pos_motif {
                bounds.max_with(b)
            } else {
                has_pos_motif = true;
                b
            };
        }
    }

    let eff_max_len = match (
        has_pos_motif.then_some(bounds.max_len).flatten(),
        max_seq_len_opt,
    ) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
    .filter(|&l| l > 0 && l < u16::MAX);

    if has_pos_motif {
        if bounds.min_cys > 0 {
            let min_cys_u8 = u8::try_from(bounds.min_cys.min(255)).unwrap_or(u8::MAX);
            compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
                BiophysicsMetric::CysCount,
                min_cys_u8,
            ));
        }
        if bounds.min_trp_tyr > 0 {
            let min_wy_u8 = u8::try_from(bounds.min_trp_tyr.min(255)).unwrap_or(u8::MAX);
            compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
                BiophysicsMetric::TrpTyrCount,
                min_wy_u8,
            ));
        }
        if bounds.min_pro > 0 {
            let min_pro_u8 = u8::try_from(bounds.min_pro.min(255)).unwrap_or(u8::MAX);
            compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
                BiophysicsMetric::ProCount,
                min_pro_u8,
            ));
        }
        if let Some(hydro_cp) = CompiledBiophysPredicate::from_coupled_hydro19_trp_tyr(
            bounds.min_max_hydro_19_tenths,
            bounds.min_max_hydro_19_no_wy_tenths,
            bounds.max_wy_hydro_drop_tenths,
        ) {
            compiled.push(hydro_cp);
        }

        if let Some(max_l) = eff_max_len {
            push_length_normalized_motif_bounds(&bounds, max_l, &mut compiled);
        }
    }

    if let Some(max_l) = eff_max_len {
        for &tp in terminal_preds {
            push_terminal_window_soa_bounds(tp, max_l, &mut compiled);
        }
        for &(pat, polarity) in motif_preds {
            if matches!(polarity, PredicatePolarity::Positive) && pat.anchors().is_anchored() {
                for synth_tp in pat.synthesized_terminal_predicates() {
                    push_terminal_window_soa_bounds(&synth_tp, max_l, &mut compiled);
                }
            }
        }
    }

    compiled.sort_by_cached_key(|cp| {
        (
            cp.needs_seq_len(),
            cp.est_survival_permille(stats),
            cp.active_quantized_bins(),
            cp.metric().eval_priority(),
        )
    });
    compiled
}

fn push_terminal_window_soa_bounds(
    tp: &TerminalWindowPredicate,
    max_l: u16,
    compiled: &mut Vec<CompiledBiophysPredicate>,
) {
    let max_l_f32 = f32::from(max_l);
    let w_m = f32::from(u16::from(tp.window_len).min(max_l));
    let r_m = (max_l_f32 - w_m).max(0.0);

    match tp.metric {
        TerminalMetricKind::Gravy => {
            let Some((g_min, g_max)) = tp.bounds.positive_bounds_f32(-4.5, 4.5) else {
                return;
            };
            if g_min > -4.45 {
                let num_min = w_m * g_min - 4.5 * r_m;
                let whole_min_opt = if num_min >= 0.0 {
                    Some(num_min / max_l_f32)
                } else if g_min > 0.0 {
                    let min_w_canon = ((w_m * g_min) / 4.5).ceil().max(1.0);
                    Some(num_min / (min_w_canon + r_m))
                } else {
                    None
                };
                if let Some(whole_min) = whole_min_opt {
                    let safe_min = whole_min - 0.05;
                    if safe_min > -4.45 {
                        let pred = NumericPredicate::Compare {
                            op: CompOp::Ge,
                            val: safe_min,
                        };
                        compiled.push(pred.compile_biophys_predicate(BiophysicsMetric::Gravy));
                    }
                }
            }
            if g_max < 4.45 {
                let num_max = w_m * g_max + 4.5 * r_m;
                let whole_max_opt = if num_max <= 0.0 {
                    Some(num_max / max_l_f32)
                } else if g_max < 0.0 {
                    let min_w_canon = ((w_m * (-g_max)) / 4.5).ceil().max(1.0);
                    Some(num_max / (min_w_canon + r_m))
                } else {
                    None
                };
                if let Some(whole_max) = whole_max_opt {
                    let safe_max = whole_max + 0.05;
                    if safe_max < 4.45 {
                        let pred = NumericPredicate::Compare {
                            op: CompOp::Le,
                            val: safe_max,
                        };
                        compiled.push(pred.compile_biophys_predicate(BiophysicsMetric::Gravy));
                    }
                }
            }
        }
        TerminalMetricKind::NetChargePh74 => {
            let abs_min = -(f32::from(tp.window_len)) + Q74_C_TERM;
            let abs_max = f32::from(tp.window_len) + Q74_N_TERM;
            let Some((q_min, q_max)) = tp.bounds.positive_bounds_f32(abs_min, abs_max) else {
                return;
            };
            if q_min > abs_min + 0.05 {
                let opp_min =
                    if tp.terminus == TerminusKind::NTerm && u16::from(tp.window_len) < max_l {
                        Q74_C_TERM
                    } else {
                        0.0
                    };
                let safe_min = q_min + opp_min - r_m - 0.51;
                if safe_min > -63.5 {
                    let pred = NumericPredicate::Compare {
                        op: CompOp::Ge,
                        val: safe_min,
                    };
                    compiled.push(pred.compile_biophys_predicate(BiophysicsMetric::NetChargePh74));
                }
            }
            if q_max < abs_max - 0.05 {
                let opp_max =
                    if tp.terminus == TerminusKind::CTerm && u16::from(tp.window_len) < max_l {
                        Q74_N_TERM
                    } else {
                        0.0
                    };
                let safe_max = q_max + opp_max + r_m + 0.51;
                if safe_max < 63.0 {
                    let pred = NumericPredicate::Compare {
                        op: CompOp::Le,
                        val: safe_max,
                    };
                    compiled.push(pred.compile_biophys_predicate(BiophysicsMetric::NetChargePh74));
                }
            }
        }
    }
}

fn push_length_normalized_motif_bounds(
    bounds: &MotifCompositionBounds,
    max_l: u16,
    compiled: &mut Vec<CompiledBiophysPredicate>,
) {
    let max_l_f32 = f32::from(max_l);
    if bounds.min_cys > 0 {
        let cys_u8 = u8::try_from(bounds.min_cys.min(255)).unwrap_or(u8::MAX);
        let min_cys_pct_q = member_cys_pct_q(cys_u8, max_l);
        if min_cys_pct_q > 0 {
            compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
                BiophysicsMetric::CysPct,
                min_cys_pct_q,
            ));
        }
    }
    if bounds.min_aromatic > 0 {
        let min_arom_pct = (f32::from(bounds.min_aromatic) * 100.0) / max_l_f32;
        let q = quantize_u8_sign_preserving(min_arom_pct, 2.0, 200);
        compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
            BiophysicsMetric::AromaticPct,
            q,
        ));
    }
    if bounds.min_charged_dekr > 0 {
        let min_fcr = f32::from(bounds.min_charged_dekr) / max_l_f32;
        let q = quantize_u8_sign_preserving(min_fcr, 200.0, 200);
        compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
            BiophysicsMetric::FractionChargedResidues,
            q,
        ));
    }
    if bounds.min_aliphatic > 0 {
        let min_ai = (f32::from(bounds.min_aliphatic) * 100.0) / max_l_f32;
        let q = quantize_u8_sign_preserving(min_ai, 0.5, 195);
        compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
            BiophysicsMetric::AliphaticIndex,
            q,
        ));
    }
    if bounds.min_trp_tyr > 0 || bounds.min_cys >= 2 {
        let min_ext =
            f32::from(bounds.min_trp_tyr) * 1_490.0 + f32::from(bounds.min_cys / 2) * 125.0;
        let max_mw = max_l_f32 * 186.213 + 18.015_24;
        let q = quantize_u8_sign_preserving(min_ext / max_mw, 50.0, 255);
        compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
            BiophysicsMetric::Uv280Extinction,
            q,
        ));
    }
    if bounds.min_distinct_canon_classes >= 2 {
        compiled.push(CompiledBiophysPredicate::from_min_quantized_u8(
            BiophysicsMetric::ShannonEntropyBits,
            1,
        ));
    }
}

pub(super) fn longest_idr_sentinel_status(np: &NumericPredicate<u16>) -> (bool, bool) {
    match np {
        NumericPredicate::Compare { op, val } => match op {
            CompOp::Eq => (*val >= 255, false),
            CompOp::Ne => (true, *val < 255),
            CompOp::Lt => (*val > 255, false),
            CompOp::Le => (*val >= 255, *val == u16::MAX),
            CompOp::Gt => (*val < u16::MAX, *val < 255),
            CompOp::Ge => (true, *val <= 255),
        },
        NumericPredicate::Between {
            min,
            max,
            polarity: PredicatePolarity::Positive,
        } => (*min <= *max && *max >= 255, *min <= 255 && *max == u16::MAX),
        NumericPredicate::Between {
            min,
            max,
            polarity: PredicatePolarity::Negated,
        } => (
            !(*min <= 255 && *max == u16::MAX),
            *min > *max || *max < 255,
        ),
        NumericPredicate::InSet {
            values,
            polarity: PredicatePolarity::Positive,
        } => (values.iter().any(|&v| v >= 255), false),
        NumericPredicate::InSet {
            values,
            polarity: PredicatePolarity::Negated,
        } => (true, values.iter().all(|&v| v < 255)),
    }
}

pub(super) fn combine_damped_correlation_groups(
    groups: &mut [Vec<u16>; CorrelationGroup::COUNT],
) -> u16 {
    let mut overall_survival = 1.0_f64;
    for group in groups {
        if group.is_empty() {
            continue;
        }
        group.sort_unstable();
        if group[0] == 0 {
            return 0;
        }
        let mut group_survival = 1.0_f64;
        let mut weight = 1.0_f64;
        for &pm in group.iter() {
            let s = f64::from(pm) / 1000.0;
            group_survival *= s.powf(weight);
            weight *= 0.5;
        }
        overall_survival *= group_survival;
    }
    let scaled = (overall_survival * 1000.0).round().clamp(1.0, 1000.0);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "scaled is rounded and clamped to finite [1.0, 1000.0] before u16 cast"
    )]
    let out = scaled as u16;
    out
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum CorrelationGroup {
    LengthMass = 0,
    HydrophobicityTm = 1,
    Electrostatics = 2,
    DisorderProline = 3,
    AromaticExtinction = 4,
    Sulfur = 5,
    ClusterStructure = 6,
    Termini = 7,
}

const _: () = assert!(core::mem::size_of::<Option<CorrelationGroup>>() == 1);

impl CorrelationGroup {
    pub(super) const COUNT: usize = 8;

    pub(super) const fn of_metric(metric: BiophysicsMetric) -> Self {
        match metric {
            BiophysicsMetric::MolecularWeightDa => Self::LengthMass,
            BiophysicsMetric::Gravy
            | BiophysicsMetric::MaxHydropathyWindow19
            | BiophysicsMetric::AliphaticIndex
            | BiophysicsMetric::Topology => Self::HydrophobicityTm,
            BiophysicsMetric::IsoelectricPoint
            | BiophysicsMetric::NetChargePh74
            | BiophysicsMetric::FractionChargedResidues => Self::Electrostatics,
            BiophysicsMetric::LongestIdr
            | BiophysicsMetric::ProCount
            | BiophysicsMetric::ProPct
            | BiophysicsMetric::ShannonEntropyBits => Self::DisorderProline,
            BiophysicsMetric::TrpTyrCount
            | BiophysicsMetric::AromaticPct
            | BiophysicsMetric::Uv280Extinction => Self::AromaticExtinction,
            BiophysicsMetric::CysCount | BiophysicsMetric::CysPct => Self::Sulfur,
        }
    }
}

pub(crate) fn numeric_pred_matches_u16_interval(
    np: &NumericPredicate<u16>,
    lo: u16,
    hi: u16,
) -> bool {
    if lo > hi {
        return false;
    }
    match np {
        NumericPredicate::Compare { op, val } => match op {
            CompOp::Eq => *val >= lo && *val <= hi,
            CompOp::Ne => lo < hi || lo != *val,
            CompOp::Lt => lo < *val,
            CompOp::Le => lo <= *val,
            CompOp::Gt => hi > *val,
            CompOp::Ge => hi >= *val,
        },
        NumericPredicate::Between {
            min,
            max,
            polarity: PredicatePolarity::Positive,
        } => *min <= *max && lo <= *max && hi >= *min,
        NumericPredicate::Between {
            min,
            max,
            polarity: PredicatePolarity::Negated,
        } => *min > *max || lo < *min || hi > *max,
        NumericPredicate::InSet {
            values,
            polarity: PredicatePolarity::Positive,
        } => values.iter().any(|&v| v >= lo && v <= hi),
        NumericPredicate::InSet {
            values,
            polarity: PredicatePolarity::Negated,
        } => {
            let span = u32::from(hi) - u32::from(lo) + 1;
            if span > u32::try_from(values.len()).unwrap_or(u32::MAX) {
                return true;
            }
            (lo..=hi).any(|v| !values.contains(&v))
        }
    }
}

pub(crate) fn numeric_pred_matches_u32_interval(
    np: &NumericPredicate<u32>,
    lo: u32,
    hi: u32,
) -> bool {
    if lo > hi {
        return false;
    }
    match np {
        NumericPredicate::Compare { op, val } => match op {
            CompOp::Eq => *val >= lo && *val <= hi,
            CompOp::Ne => lo < hi || lo != *val,
            CompOp::Lt => lo < *val,
            CompOp::Le => lo <= *val,
            CompOp::Gt => hi > *val,
            CompOp::Ge => hi >= *val,
        },
        NumericPredicate::Between {
            min,
            max,
            polarity: PredicatePolarity::Positive,
        } => *min <= *max && lo <= *max && hi >= *min,
        NumericPredicate::Between {
            min,
            max,
            polarity: PredicatePolarity::Negated,
        } => *min > *max || lo < *min || hi > *max,
        NumericPredicate::InSet {
            values,
            polarity: PredicatePolarity::Positive,
        } => values.iter().any(|&v| v >= lo && v <= hi),
        NumericPredicate::InSet {
            values,
            polarity: PredicatePolarity::Negated,
        } => {
            let span = u64::from(hi) - u64::from(lo) + 1;
            if span > u64::try_from(values.len()).unwrap_or(u64::MAX) {
                return true;
            }
            (lo..=hi).any(|v| !values.contains(&v))
        }
    }
}
