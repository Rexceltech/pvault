//! Biophysical/motif compiled bound synthesis, correlation damping, and complement classification.

use crate::prosite::{
    MotifCompositionBounds, MotifTopologyImplication, PrositePattern, PrositeQueryExt,
};
use pvault_core::biophysics::{
    BiophysicsMetric, CompiledBiophysPredicate, MAX_RESIDUE_MASS_DA, Q74_C_TERM_MIN,
    Q74_N_TERM_MAX, TERMINAL_WATER_MASS_DA, TerminalMetricKind, TerminusKind,
    TopologyComponentMask, member_cys_pct_q, quantize_u8_sign_preserving,
};
use pvault_core::column_stats::VaultColumnStats;
use pvault_core::types::BiophysicsColumnId;

use crate::dsl::ast::{
    BoundKind, CompOp, ConformationFilter, FieldPredicate, FilterExpr, NumericPredicate,
    PositiveCompOp, PositiveNumericPredicate, PredicatePolarity, StringMatchPredicate,
    TerminalWindowPredicate,
};

/// Maximum empirical sequence-level survival fraction (in permille, `850` = `85%`) for a
/// synthetic motif-derived [`CompiledBiophysPredicate`] to be retained in the runtime
/// `SoaBiophysView` scan (`INV-MOTIF-SOA-SELECTIVITY-GATE-4`).
pub(crate) const SYNTHETIC_MOTIF_SOA_MAX_SURVIVAL_PERMILLE: u16 = 850;

/// User-level topology and N-terminus context passed into biophysical/motif bound synthesis.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct TopologyBoundContext {
    pub(crate) user_topology_mask: Option<TopologyComponentMask>,
    pub(crate) n_term_non_intact: bool,
    pub(crate) curated_signal_peptide: bool,
}

pub(super) fn expr_contains_cold_description(expr: &FilterExpr) -> bool {
    match expr {
        FilterExpr::Pred(
            FieldPredicate::Description(_)
            | FieldPredicate::DescriptionFused(_)
            | FieldPredicate::Accession(
                StringMatchPredicate::Contains { .. } | StringMatchPredicate::Suffix { .. },
            )
            | FieldPredicate::FamilyName(
                StringMatchPredicate::Contains { .. } | StringMatchPredicate::Suffix { .. },
            ),
        ) => true,
        FilterExpr::ClustersOf(inner)
        | FilterExpr::Chain(inner)
        | FilterExpr::Protein(inner)
        | FilterExpr::Not(inner) => expr_contains_cold_description(inner),
        FilterExpr::And(children) | FilterExpr::Or(children) => {
            children.iter().any(expr_contains_cold_description)
        }
        _ => false,
    }
}

pub(crate) const fn is_negated_numeric_pred<T>(np: &NumericPredicate<T>) -> bool {
    np.is_negated()
}

/// Returns `true` iff `pred` is a positive `.p3d` / `triad` predicate that implies `has_3d = true`.
///
/// Bare negated `.p3d` predicates (`!=`, `NOT IN`, `NOT BETWEEN`, `PredicatePolarity::Negated`)
/// and `StructureLicense` (which can match 1D-only vaults) return `false` so Option A protein-level
/// complement negation never falsely contradicts `has_3d = false` or restricts candidates to `acc_matches`.
#[inline]
#[must_use]
pub(crate) fn p3d_pred_implies_has_3d(pred: &FieldPredicate) -> bool {
    match pred {
        FieldPredicate::StructureSource { polarity, .. }
        | FieldPredicate::StructureCofactor { polarity, .. }
        | FieldPredicate::Structure3diMotif { polarity, .. }
        | FieldPredicate::StructureConstellation { polarity, .. } => {
            *polarity == PredicatePolarity::Positive
        }
        FieldPredicate::Structure3d { pred, .. } => !is_negated_numeric_pred(pred),
        _ => false,
    }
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
        } | StringMatchPredicate::Suffix {
            polarity: PredicatePolarity::Negated,
            ..
        } | StringMatchPredicate::Contains {
            polarity: PredicatePolarity::Negated,
            ..
        } | StringMatchPredicate::InSet {
            polarity: PredicatePolarity::Negated,
            ..
        } | StringMatchPredicate::AnyNonEmpty {
            polarity: PredicatePolarity::Negated,
        }
    )
}

pub(crate) fn is_complement_tier0_expr(expr: &FilterExpr) -> bool {
    match expr {
        FilterExpr::Not(_) => true,
        FilterExpr::Pred(p) => match p {
            FieldPredicate::Reviewed(bp) if !bp.effective_value() => true,
            FieldPredicate::Has3d(cf)
                if cf.effective_filter() == ConformationFilter::Without3dEnsemble =>
            {
                true
            }
            FieldPredicate::Clade {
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

pub(in crate::dsl::eval::fused) fn is_stats_populated_for_metric(
    cp: &CompiledBiophysPredicate,
    stats: Option<&VaultColumnStats>,
) -> bool {
    let Some(st) = stats else {
        return false;
    };
    let col_opt = match cp.metric() {
        BiophysicsMetric::CysCount => Some(BiophysicsColumnId::CysCount),
        BiophysicsMetric::ProCount => Some(BiophysicsColumnId::ProCount),
        BiophysicsMetric::TrpTyrCount => Some(BiophysicsColumnId::TrpTyrCount),
        BiophysicsMetric::CysPct => Some(BiophysicsColumnId::CysPct),
        BiophysicsMetric::AromaticPct => Some(BiophysicsColumnId::AromaticPct),
        BiophysicsMetric::FractionChargedResidues => {
            Some(BiophysicsColumnId::FractionChargedResidues)
        }
        BiophysicsMetric::AliphaticIndex => Some(BiophysicsColumnId::AliphaticIndex),
        BiophysicsMetric::Uv280Extinction => Some(BiophysicsColumnId::Uv280Extinction),
        BiophysicsMetric::ShannonEntropyBits => Some(BiophysicsColumnId::ShannonEntropyBits),
        BiophysicsMetric::Gravy => Some(BiophysicsColumnId::Gravy),
        BiophysicsMetric::NetChargePh74 => Some(BiophysicsColumnId::NetChargePh74),
        BiophysicsMetric::IsoelectricPoint => Some(BiophysicsColumnId::IsoelectricPoint),
        BiophysicsMetric::MaxHydropathyWindow19 => Some(BiophysicsColumnId::MaxHydropathyWindow19),
        BiophysicsMetric::Topology => Some(BiophysicsColumnId::Topology),
        BiophysicsMetric::LongestIdr => Some(BiophysicsColumnId::LongestIdr),
        BiophysicsMetric::MolecularWeightDa | BiophysicsMetric::ProPct => None,
    };
    col_opt.is_some_and(|col| st.biophys_cdf[col.as_usize()].sample_count() > 0)
}

fn push_synthetic_motif_pred(
    compiled: &mut Vec<CompiledBiophysPredicate>,
    cp: CompiledBiophysPredicate,
    is_weak_universal_floor: bool,
    stats: Option<&VaultColumnStats>,
) {
    if cp.is_always_true() {
        return;
    }
    if cp.active_quantized_bins() == 0 {
        compiled.push(cp);
        return;
    }
    if is_stats_populated_for_metric(&cp, stats) {
        if cp.est_survival_permille(stats) <= SYNTHETIC_MOTIF_SOA_MAX_SURVIVAL_PERMILLE {
            compiled.push(cp);
        }
    } else if !is_weak_universal_floor {
        compiled.push(cp);
    }
}

fn push_motif_u8_count_bounds(
    compiled: &mut Vec<CompiledBiophysPredicate>,
    metric: BiophysicsMetric,
    min_count: u16,
    max_count: Option<u16>,
    stats: Option<&VaultColumnStats>,
) {
    let has_lo = min_count > 0;
    let has_hi = max_count.is_some_and(|hi| hi < 255);
    if !has_lo && !has_hi {
        return;
    }
    let interval = match max_count {
        Some(hi) if min_count > hi => None,
        Some(hi) => {
            let lo_u8 = u8::try_from(min_count.min(255)).unwrap_or(u8::MAX);
            let hi_u8 = u8::try_from(hi.min(255)).unwrap_or(u8::MAX);
            Some((lo_u8, hi_u8))
        }
        None => {
            let lo_u8 = u8::try_from(min_count.min(255)).unwrap_or(u8::MAX);
            Some((lo_u8, u8::MAX))
        }
    };
    push_synthetic_motif_pred(
        compiled,
        CompiledBiophysPredicate::from_u8_interval(metric, interval, false),
        false,
        stats,
    );
}

const fn motif_topology_mask(
    implication: MotifTopologyImplication,
    eff_max_len: Option<u16>,
    n_term_non_intact: bool,
    curated_signal_peptide: bool,
) -> Option<TopologyComponentMask> {
    let effective =
        if curated_signal_peptide && matches!(implication, MotifTopologyImplication::MatureTm) {
            MotifTopologyImplication::SignalPeptideOrTm
        } else {
            implication
        };
    let base = match effective {
        MotifTopologyImplication::None => return None,
        MotifTopologyImplication::SignalPeptideOrTm => TopologyComponentMask::REQUIRE_SP_OR_TM,
        MotifTopologyImplication::MatureTm => TopologyComponentMask {
            tm_mask16: !1,
            ..TopologyComponentMask::ALL
        },
    };
    let no_sp = n_term_non_intact || matches!(eff_max_len, Some(l) if l < 35);
    if no_sp {
        Some(base.intersect(TopologyComponentMask {
            sp_mask2: 0b01,
            ..TopologyComponentMask::ALL
        }))
    } else {
        Some(base)
    }
}

fn push_motif_electrostatic_bounds(
    motif_preds: &[(&PrositePattern, PredicatePolarity)],
    eff_max_len: Option<u16>,
    compiled: &mut Vec<CompiledBiophysPredicate>,
    stats: Option<&VaultColumnStats>,
) {
    let mut min_charge_q = -127i8;
    let mut max_charge_q = 127i8;
    let mut min_pi_q = 0u8;
    let mut max_pi_q = u8::MAX;
    for &(pat, polarity) in motif_preds {
        if !matches!(polarity, PredicatePolarity::Positive) {
            continue;
        }
        let eb = pat.electrostatic_bounds_for_max_len(eff_max_len);
        if let Some(lo) = eb.min_charge_q {
            min_charge_q = min_charge_q.max(lo);
        }
        if let Some(hi) = eb.max_charge_q {
            max_charge_q = max_charge_q.min(hi);
        }
        if let Some(lo) = eb.min_pi_q {
            min_pi_q = min_pi_q.max(lo);
        }
        if let Some(hi) = eb.max_pi_q {
            max_pi_q = max_pi_q.min(hi);
        }
    }
    if min_charge_q > -127 || max_charge_q < 127 {
        push_synthetic_motif_pred(
            compiled,
            CompiledBiophysPredicate::from_i8_range_inclusive(
                BiophysicsMetric::NetChargePh74,
                min_charge_q,
                max_charge_q,
            ),
            false,
            stats,
        );
    }
    if min_pi_q > 0 || max_pi_q < u8::MAX {
        let interval = (min_pi_q <= max_pi_q).then_some((min_pi_q, max_pi_q));
        push_synthetic_motif_pred(
            compiled,
            CompiledBiophysPredicate::from_u8_interval(
                BiophysicsMetric::IsoelectricPoint,
                interval,
                false,
            ),
            false,
            stats,
        );
    }
}

fn push_positive_motif_soa_bounds(
    bounds: &MotifCompositionBounds,
    motif_preds: &[(&PrositePattern, PredicatePolarity)],
    eff_max_len: Option<u16>,
    compiled: &mut Vec<CompiledBiophysPredicate>,
    stats: Option<&VaultColumnStats>,
) {
    push_motif_u8_count_bounds(
        compiled,
        BiophysicsMetric::CysCount,
        bounds.min_cys,
        bounds.max_cys,
        stats,
    );
    push_motif_u8_count_bounds(
        compiled,
        BiophysicsMetric::TrpTyrCount,
        bounds.min_trp_tyr,
        bounds.max_trp_tyr,
        stats,
    );
    push_motif_u8_count_bounds(
        compiled,
        BiophysicsMetric::ProCount,
        bounds.min_pro,
        bounds.max_pro,
        stats,
    );
    if let Some(hydro_cp) = CompiledBiophysPredicate::from_coupled_hydro19_trp_tyr(
        bounds.min_max_hydro_19_tenths,
        bounds.min_max_hydro_19_no_wy_tenths,
        bounds.max_wy_hydro_drop_tenths,
    ) {
        push_synthetic_motif_pred(compiled, hydro_cp, false, stats);
    }
    if let Some(max_g_q) = bounds.both_termini_max_gravy_q
        && max_g_q < 127
    {
        push_synthetic_motif_pred(
            compiled,
            CompiledBiophysPredicate::from_i8_range_inclusive(
                BiophysicsMetric::Gravy,
                -127,
                max_g_q,
            ),
            false,
            stats,
        );
    }
    push_motif_electrostatic_bounds(motif_preds, eff_max_len, compiled, stats);

    if let Some(max_l) = eff_max_len {
        push_length_normalized_motif_bounds(bounds, max_l, compiled, stats);
    } else if let Some(max_ai_q) = bounds.max_aliphatic_index_q()
        && max_ai_q < 195
    {
        push_synthetic_motif_pred(
            compiled,
            CompiledBiophysPredicate::from_u8_interval(
                BiophysicsMetric::AliphaticIndex,
                Some((0, max_ai_q)),
                false,
            ),
            false,
            stats,
        );
    }
}

pub(crate) fn compile_biophys_and_motif_bounds_with_len(
    biophys_preds: &[(BiophysicsMetric, &NumericPredicate<f32>)],
    motif_preds: &[(&PrositePattern, PredicatePolarity)],
    terminal_preds: &[&TerminalWindowPredicate],
    max_seq_len_opt: Option<u16>,
    topo_ctx: TopologyBoundContext,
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

    let motif_topo = has_pos_motif
        .then(|| {
            motif_topology_mask(
                bounds.topology_implication,
                eff_max_len,
                topo_ctx.n_term_non_intact,
                topo_ctx.curated_signal_peptide,
            )
        })
        .flatten();
    match (topo_ctx.user_topology_mask, motif_topo) {
        (Some(user_mask), Some(m_mask)) => {
            compiled.push(CompiledBiophysPredicate::from_topology_mask(
                user_mask.intersect(m_mask),
            ));
        }
        (Some(user_mask), None) => {
            compiled.push(CompiledBiophysPredicate::from_topology_mask(user_mask));
        }
        (None, Some(m_mask)) => {
            push_synthetic_motif_pred(
                &mut compiled,
                CompiledBiophysPredicate::from_topology_mask(m_mask),
                false,
                stats,
            );
        }
        (None, None) => {}
    }

    if has_pos_motif {
        push_positive_motif_soa_bounds(&bounds, motif_preds, eff_max_len, &mut compiled, stats);
    }

    if let Some(max_l) = eff_max_len {
        for &tp in terminal_preds {
            push_terminal_window_soa_bounds(
                tp,
                max_l,
                &mut compiled,
                TerminalSoaEmission::Explicit,
            );
        }
        for &(pat, polarity) in motif_preds {
            if matches!(polarity, PredicatePolarity::Positive) && pat.anchors().is_anchored() {
                for synth_tp in pat.synthesized_terminal_predicates() {
                    push_terminal_window_soa_bounds(
                        &synth_tp,
                        max_l,
                        &mut compiled,
                        TerminalSoaEmission::SyntheticMotif(stats),
                    );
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

#[derive(Copy, Clone)]
enum TerminalSoaEmission<'a> {
    Explicit,
    SyntheticMotif(Option<&'a VaultColumnStats>),
}

fn push_terminal_window_soa_bounds(
    tp: &TerminalWindowPredicate,
    max_l: u16,
    compiled: &mut Vec<CompiledBiophysPredicate>,
    emission: TerminalSoaEmission<'_>,
) {
    if tp.polarity.is_negated() || max_l == 0 {
        return;
    }
    let mut emit = |cp: CompiledBiophysPredicate| match emission {
        TerminalSoaEmission::Explicit => compiled.push(cp),
        TerminalSoaEmission::SyntheticMotif(stats) => {
            push_synthetic_motif_pred(compiled, cp, false, stats);
        }
    };
    let max_l_f32 = f32::from(max_l);
    let w_m = f32::from(u16::from(tp.window_len).min(max_l));
    let r_m = (max_l_f32 - w_m).max(0.0);

    match tp.metric {
        TerminalMetricKind::Gravy => {
            let Some((g_min, g_max)) = tp.bounds.positive_bounds_f32(-4.5, 4.5) else {
                return;
            };
            // Sound canonical-denominator extrema (`INV-TERMINAL-SOA-SOUNDNESS`):
            // For any canonical counts `w_c in [1, w_m]` and `r_c in [0, r_m]`,
            // `(w_c * g_min - 4.5 * r_c) / (w_c + r_c) = g_min - ((g_min + 4.5) * r_c) / (w_c + r_c)`
            // is strictly increasing in `w_c` and decreasing in `r_c`, attaining its global minimum
            // at `(w_c = 1, r_c = r_m)`. When `g_min < 0` (or `g_min == 0 && r_m > 0`), an `X`-rich
            // or all-`X` window can satisfy `term_gravy >= g_min` while whole-chain `gravy == -4.5`.
            if g_min > 0.0 || (g_min == 0.0 && r_m == 0.0) {
                let whole_min = (g_min - 4.5 * r_m) / (1.0 + r_m);
                let safe_min = whole_min - 0.05;
                if safe_min > -4.45 {
                    let pred = NumericPredicate::compare(CompOp::Ge, safe_min);
                    emit(pred.compile_biophys_predicate(BiophysicsMetric::Gravy));
                }
            }
            // Symmetric global maximum over `w_c in [1, w_m]`, `r_c in [0, r_m]` at `(w_c = 1, r_c = r_m)`.
            if g_max < 0.0 || (g_max == 0.0 && r_m == 0.0) {
                let whole_max = (g_max + 4.5 * r_m) / (1.0 + r_m);
                let safe_max = whole_max + 0.05;
                if safe_max < 4.45 {
                    let pred = NumericPredicate::compare(CompOp::Le, safe_max);
                    emit(pred.compile_biophys_predicate(BiophysicsMetric::Gravy));
                }
            }
        }
        TerminalMetricKind::NetChargePh74 => {
            let abs_min = -(f32::from(tp.window_len)) + Q74_C_TERM_MIN;
            let abs_max = f32::from(tp.window_len) + Q74_N_TERM_MAX;
            let Some((q_min, q_max)) = tp.bounds.positive_bounds_f32(abs_min, abs_max) else {
                return;
            };
            // Post-H5 terminus-intactness gating omits `q74_c_term` on C-truncated fragments
            // and `q74_n_term` on N-truncated fragments even when `window_len >= seq_len`,
            // whereas Section 6 whole-chain `charge_q` unconditionally includes both termini.
            // Under `BjellqvistPi-v2`, N-terminal `Pro` reaches `Q74_N_TERM_MAX = +0.9012`
            // and C-terminal `Default` reaches `Q74_C_TERM_MIN = -0.9999`. Always apply the
            // extremal opposite-terminus shift regardless of `window_len` vs `max_l` so SoA
            // prefiltering never false-negative prunes truncated fragments (`INV-TERMINAL-SOA-SOUNDNESS`).
            if q_min > abs_min + 0.05 {
                let opp_min = if tp.terminus == TerminusKind::NTerm {
                    Q74_C_TERM_MIN
                } else {
                    0.0
                };
                let safe_min = q_min + opp_min - r_m - 0.51;
                if safe_min > -63.5 {
                    let pred = NumericPredicate::compare(CompOp::Ge, safe_min);
                    emit(pred.compile_biophys_predicate(BiophysicsMetric::NetChargePh74));
                }
            }
            if q_max < abs_max - 0.05 {
                let opp_max = if tp.terminus == TerminusKind::CTerm {
                    Q74_N_TERM_MAX
                } else {
                    0.0
                };
                let safe_max = q_max + opp_max + r_m + 0.51;
                if safe_max < 63.0 {
                    let pred = NumericPredicate::compare(CompOp::Le, safe_max);
                    emit(pred.compile_biophys_predicate(BiophysicsMetric::NetChargePh74));
                }
            }
        }
    }
}

fn push_length_normalized_motif_bounds(
    bounds: &MotifCompositionBounds,
    max_l: u16,
    compiled: &mut Vec<CompiledBiophysPredicate>,
    stats: Option<&VaultColumnStats>,
) {
    let max_l_f32 = f32::from(max_l);
    if bounds.min_cys > 0 {
        let cys_u8 = u8::try_from(bounds.min_cys.min(255)).unwrap_or(u8::MAX);
        let min_cys_pct_q = member_cys_pct_q(cys_u8, max_l);
        if min_cys_pct_q > 0 {
            push_synthetic_motif_pred(
                compiled,
                CompiledBiophysPredicate::from_min_quantized_u8(
                    BiophysicsMetric::CysPct,
                    min_cys_pct_q,
                ),
                false,
                stats,
            );
        }
    }
    if bounds.min_aromatic > 0 {
        let min_arom_pct = (f32::from(bounds.min_aromatic) * 100.0) / max_l_f32;
        let q = quantize_u8_sign_preserving(min_arom_pct, 2.0, 200);
        push_synthetic_motif_pred(
            compiled,
            CompiledBiophysPredicate::from_min_quantized_u8(BiophysicsMetric::AromaticPct, q),
            q <= 1,
            stats,
        );
    }
    if bounds.min_charged_dekr > 0 {
        let min_fcr = f32::from(bounds.min_charged_dekr) / max_l_f32;
        let q = quantize_u8_sign_preserving(min_fcr, 200.0, 200);
        push_synthetic_motif_pred(
            compiled,
            CompiledBiophysPredicate::from_min_quantized_u8(
                BiophysicsMetric::FractionChargedResidues,
                q,
            ),
            q <= 1,
            stats,
        );
    }
    let min_ai_q = (bounds.min_aliphatic > 0).then(|| {
        let min_ai = (f32::from(bounds.min_aliphatic) * 100.0) / max_l_f32;
        quantize_u8_sign_preserving(min_ai, 0.5, 195)
    });
    let max_ai_q = bounds.max_aliphatic_index_q().filter(|&hi| hi < 195);
    if min_ai_q.is_some() || max_ai_q.is_some() {
        let lo = min_ai_q.unwrap_or(0);
        let hi = max_ai_q.unwrap_or(195);
        let interval = (lo <= hi).then_some((lo, hi));
        let is_weak = lo <= 1 && hi >= 195;
        push_synthetic_motif_pred(
            compiled,
            CompiledBiophysPredicate::from_u8_interval(
                BiophysicsMetric::AliphaticIndex,
                interval,
                false,
            ),
            is_weak,
            stats,
        );
    }
    if bounds.min_trp_tyr > 0 || bounds.min_cys >= 2 {
        let min_ext =
            f32::from(bounds.min_trp_tyr) * 1_490.0 + f32::from(bounds.min_cys / 2) * 125.0;
        let max_mw = max_l_f32 * MAX_RESIDUE_MASS_DA + TERMINAL_WATER_MASS_DA;
        let q = quantize_u8_sign_preserving(min_ext / max_mw, 50.0, 255);
        push_synthetic_motif_pred(
            compiled,
            CompiledBiophysPredicate::from_min_quantized_u8(BiophysicsMetric::Uv280Extinction, q),
            q <= 1,
            stats,
        );
    }
    if bounds.min_distinct_canon_classes >= 2 {
        push_synthetic_motif_pred(
            compiled,
            CompiledBiophysPredicate::from_min_quantized_u8(
                BiophysicsMetric::ShannonEntropyBits,
                1,
            ),
            true,
            stats,
        );
    }
}

pub(super) fn longest_idr_sentinel_status(np: &NumericPredicate<u16>) -> (bool, bool) {
    let (pos_p, pos_d) = match &np.pred {
        PositiveNumericPredicate::Compare { op, val } => match op {
            PositiveCompOp::Eq => (*val >= 255, false),
            PositiveCompOp::Lt => (*val > 255, false),
            PositiveCompOp::Le => (*val >= 255, *val == u16::MAX),
            PositiveCompOp::Gt => (*val < u16::MAX, *val < 255),
            PositiveCompOp::Ge => (true, *val <= 255),
        },
        PositiveNumericPredicate::Interval { lo, hi } => {
            let lo_v = match lo.kind {
                BoundKind::Included => Some(lo.value),
                BoundKind::Excluded => lo.value.checked_add(1),
            };
            let hi_v = match hi.kind {
                BoundKind::Included => Some(hi.value),
                BoundKind::Excluded => hi.value.checked_sub(1),
            };
            match (lo_v, hi_v) {
                (Some(a), Some(b)) if a <= b => (b >= 255, a <= 255 && b == u16::MAX),
                _ => (false, false),
            }
        }
        PositiveNumericPredicate::InSet { values } => (values.iter().any(|&v| v >= 255), false),
    };
    match np.polarity {
        PredicatePolarity::Positive => (pos_p, pos_d),
        PredicatePolarity::Negated => (!pos_d, !pos_p),
    }
}

pub(in crate::dsl::eval::fused) fn combine_damped_correlation_groups(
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
pub(in crate::dsl::eval::fused) enum CorrelationGroup {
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
    pub(in crate::dsl::eval::fused) const COUNT: usize = 8;

    pub(in crate::dsl::eval::fused) const fn of_metric(metric: BiophysicsMetric) -> Self {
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
    let (pos_p, pos_d) = match &np.pred {
        PositiveNumericPredicate::Compare { op, val } => match op {
            PositiveCompOp::Eq => (*val >= lo && *val <= hi, lo == hi && lo == *val),
            PositiveCompOp::Lt => (lo < *val, hi < *val),
            PositiveCompOp::Le => (lo <= *val, hi <= *val),
            PositiveCompOp::Gt => (hi > *val, lo > *val),
            PositiveCompOp::Ge => (hi >= *val, lo >= *val),
        },
        PositiveNumericPredicate::Interval { lo: lo_b, hi: hi_b } => {
            let eff_lo = match lo_b.kind {
                BoundKind::Included => Some(lo_b.value),
                BoundKind::Excluded => lo_b.value.checked_add(1),
            };
            let eff_hi = match hi_b.kind {
                BoundKind::Included => Some(hi_b.value),
                BoundKind::Excluded => hi_b.value.checked_sub(1),
            };
            match (eff_lo, eff_hi) {
                (Some(a), Some(b)) if a <= b => (lo <= b && hi >= a, lo >= a && hi <= b),
                _ => (false, false),
            }
        }
        PositiveNumericPredicate::InSet { values } => {
            let any = values.iter().any(|&v| v >= lo && v <= hi);
            let span = u32::from(hi) - u32::from(lo) + 1;
            let all = span <= u32::try_from(values.len()).unwrap_or(u32::MAX)
                && (lo..=hi).all(|v| values.contains(&v));
            (any, all)
        }
    };
    match np.polarity {
        PredicatePolarity::Positive => pos_p,
        PredicatePolarity::Negated => !pos_d,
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
    let (pos_p, pos_d) = match &np.pred {
        PositiveNumericPredicate::Compare { op, val } => match op {
            PositiveCompOp::Eq => (*val >= lo && *val <= hi, lo == hi && lo == *val),
            PositiveCompOp::Lt => (lo < *val, hi < *val),
            PositiveCompOp::Le => (lo <= *val, hi <= *val),
            PositiveCompOp::Gt => (hi > *val, lo > *val),
            PositiveCompOp::Ge => (hi >= *val, lo >= *val),
        },
        PositiveNumericPredicate::Interval { lo: lo_b, hi: hi_b } => {
            let eff_lo = match lo_b.kind {
                BoundKind::Included => Some(lo_b.value),
                BoundKind::Excluded => lo_b.value.checked_add(1),
            };
            let eff_hi = match hi_b.kind {
                BoundKind::Included => Some(hi_b.value),
                BoundKind::Excluded => hi_b.value.checked_sub(1),
            };
            match (eff_lo, eff_hi) {
                (Some(a), Some(b)) if a <= b => (lo <= b && hi >= a, lo >= a && hi <= b),
                _ => (false, false),
            }
        }
        PositiveNumericPredicate::InSet { values } => {
            let any = values.iter().any(|&v| v >= lo && v <= hi);
            let span = u64::from(hi) - u64::from(lo) + 1;
            let all = span <= u64::try_from(values.len()).unwrap_or(u64::MAX)
                && (lo..=hi).all(|v| values.contains(&v));
            (any, all)
        }
    };
    match np.polarity {
        PredicatePolarity::Positive => pos_p,
        PredicatePolarity::Negated => !pos_d,
    }
}
