//! Step 2.1 `RM-177` 3D Membrane-Slab 3-Bias Sanity Audit (`pvault_topo_train::bias_audit`).
//!
//! Operates strictly on dual-oracle-quarantined (`no O1 + O2`) proteins to verify zero systematic
//! (1) signed boundary offset bias, (2) `PDB100` vs. `AFDB` modality skew, or (3) helix-count
//! / energy-margin bias prior to admitting `LabelSourceTier::SilverSlab3d` spans.

use crate::crf_labels::Span1Based;
use crate::features_3d::{ProjectedChainSlab, SlabConfidenceGate};
use pvault_3d::membrane_slab::MembraneSlabClass;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

/// Minimum residue overlap (`>= 5 aa`) for a greedy 1-to-1 predicted-vs-true TM span match.
const MIN_SPAN_MATCH_OVERLAP_AA: usize = 5;

/// Quantile summary of signed integer boundary offsets (`pred - true`, in residues).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SignedOffsetStats {
    pub matched_spans: usize,
    pub mean: f64,
    pub p10: f64,
    pub q25: f64,
    pub median: f64,
    pub q75: f64,
    pub p90: f64,
    pub iqr: f64,
}

/// Paired start/end signed boundary offset diagnostics (`pred_start - true_start`, `pred_end - true_end`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BoundaryBiasSummary {
    pub stratum: String,
    pub proteins_evaluated: usize,
    pub start_offset: SignedOffsetStats,
    pub end_offset: SignedOffsetStats,
    /// `median(pred_width - true_width)` in residues (`> 0` = over-extension, `< 0` = under-extension).
    pub median_width_delta: f64,
    /// `median(start_offset + end_offset) / 2.0` (`0.0` = symmetric boundary placement).
    pub signed_center_shift: f64,
}

/// Stratified `PDB100` vs. `AFDB` parity diagnostics for a single `(modality, class)` cell.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ModalityParityRow {
    pub modality: String,
    pub class_name: String,
    pub proteins_with_3d: usize,
    pub protein_tp: usize,
    pub protein_recall: f64,
    pub true_spans: usize,
    pub pred_spans: usize,
    pub matched_spans: usize,
    pub span_precision: f64,
    pub span_recall: f64,
    pub span_f1: f64,
    pub median_pred_width: f64,
    pub median_true_width: f64,
}

/// Soluble negative false-positive rate stratified by `PDB100` vs. `AFDB`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SolubleFprRow {
    pub modality: String,
    pub evaluated: usize,
    pub false_alpha_tm: usize,
    pub false_beta_omp: usize,
    pub alpha_fpr: f64,
    pub beta_fpr: f64,
}

/// Helix-count agreement & over-/under-call breakdown on ground-truth `AlphaTm` chains.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HelixCountAgreement {
    pub stratum: String,
    pub evaluated: usize,
    pub exact_match: usize,
    pub within_one: usize,
    pub over_called: usize,
    pub under_called: usize,
    pub zero_called_fn: usize,
    pub exact_match_rate: f64,
    pub within_one_rate: f64,
}

/// Single row of the `slab_orientation_score` confidence-margin calibration grid.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MarginThresholdRow {
    pub class_name: String,
    pub modality: String,
    pub min_slab_score: f32,
    pub true_positives: usize,
    pub total_positives: usize,
    pub recall: f64,
    pub soluble_fps: usize,
    pub total_soluble: usize,
    pub soluble_fpr: f64,
    pub exact_count_rate: f64,
    pub span_f1: f64,
}

/// Complete Step 2.1 3-Bias Sanity Audit report (persisted in Markdown + `manifest.json`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BiasAuditReport {
    pub boundary_gold269_pdb: BoundaryBiasSummary,
    pub boundary_gold269_afdb: BoundaryBiasSummary,
    pub boundary_nonrule_pdb: BoundaryBiasSummary,
    pub boundary_nonrule_afdb: BoundaryBiasSummary,
    pub modality_parity: Vec<ModalityParityRow>,
    pub soluble_fpr: Vec<SolubleFprRow>,
    pub helix_count_agreement: Vec<HelixCountAgreement>,
    pub margin_grid: Vec<MarginThresholdRow>,
    pub calibrated_gate: SlabConfidenceGate,
}

/// Per-protein observation accumulated strictly from quarantined (`no O1 + O2`) entries.
#[derive(Clone, Debug)]
pub struct BiasAuditSample {
    pub is_gold269: bool,
    pub is_soluble_negative: bool,
    pub true_is_beta: bool,
    pub true_spans: Vec<Span1Based>,
    pub pdb_slab: Option<SlabAuditObs>,
    pub afdb_slab: Option<SlabAuditObs>,
}

/// Minimal `RM-177` slab observation stored per `(protein, modality)` for bias auditing.
#[derive(Clone, Debug)]
pub struct SlabAuditObs {
    pub class: MembraneSlabClass,
    pub slab_orientation_score: f32,
    pub mean_plddt: Option<u8>,
    pub spans: Vec<Span1Based>,
}

impl SlabAuditObs {
    #[must_use]
    pub fn from_projected(proj: &ProjectedChainSlab) -> Self {
        Self {
            class: proj.class,
            slab_orientation_score: proj.slab_orientation_score,
            mean_plddt: proj.mean_plddt,
            spans: proj.spans.clone(),
        }
    }
}

/// Evaluates all 3 bias axes across quarantined [`BiasAuditSample`]s.
#[must_use]
pub fn compute_bias_audit_report(
    samples: &[BiasAuditSample],
    gate: SlabConfidenceGate,
) -> BiasAuditReport {
    let boundary_gold269_pdb =
        compute_boundary_bias(samples, true, true, "Gold269 AlphaTM (PDB100)");
    let boundary_gold269_afdb =
        compute_boundary_bias(samples, true, false, "Gold269 AlphaTM (AFDB)");
    let boundary_nonrule_pdb =
        compute_boundary_bias(samples, false, true, "Non-Rule AlphaTM (PDB100)");
    let boundary_nonrule_afdb =
        compute_boundary_bias(samples, false, false, "Non-Rule AlphaTM (AFDB)");

    let modality_parity = vec![
        compute_modality_parity(samples, true, false, "PDB100", "AlphaTM"),
        compute_modality_parity(samples, false, false, "AFDB", "AlphaTM"),
        compute_modality_parity(samples, true, true, "PDB100", "BetaOMP"),
        compute_modality_parity(samples, false, true, "AFDB", "BetaOMP"),
    ];

    let soluble_fpr = vec![
        compute_soluble_fpr(samples, true, "PDB100"),
        compute_soluble_fpr(samples, false, "AFDB"),
    ];

    let helix_count_agreement = vec![
        compute_helix_count_agreement(samples, true, true, "Gold269 AlphaTM (PDB100)"),
        compute_helix_count_agreement(samples, true, false, "Gold269 AlphaTM (AFDB)"),
        compute_helix_count_agreement(samples, false, true, "Non-Rule AlphaTM (PDB100)"),
        compute_helix_count_agreement(samples, false, false, "Non-Rule AlphaTM (AFDB)"),
    ];

    let mut margin_grid = Vec::new();
    for &e_cut in &[8.0f32, 12.0, 16.0, 20.0, 25.0] {
        margin_grid.push(compute_margin_row(
            samples, true, false, e_cut, "PDB100", "AlphaTM",
        ));
        margin_grid.push(compute_margin_row(
            samples, false, false, e_cut, "AFDB", "AlphaTM",
        ));
    }
    for &e_cut in &[18.0f32, 22.0, 26.0, 30.0] {
        margin_grid.push(compute_margin_row(
            samples, true, true, e_cut, "PDB100", "BetaOMP",
        ));
        margin_grid.push(compute_margin_row(
            samples, false, true, e_cut, "AFDB", "BetaOMP",
        ));
    }

    BiasAuditReport {
        boundary_gold269_pdb,
        boundary_gold269_afdb,
        boundary_nonrule_pdb,
        boundary_nonrule_afdb,
        modality_parity,
        soluble_fpr,
        helix_count_agreement,
        margin_grid,
        calibrated_gate: gate,
    }
}

/// Greedy 1-to-1 span matching maximizing residue overlap (`>= MIN_SPAN_MATCH_OVERLAP_AA`).
#[must_use]
pub fn match_spans_greedy(pred: &[Span1Based], truth: &[Span1Based]) -> Vec<(usize, usize)> {
    let mut pairs: Vec<(usize, usize, usize)> = Vec::new();
    for (pi, p) in pred.iter().enumerate() {
        for (ti, t) in truth.iter().enumerate() {
            let ov_s = p.start_1based.max(t.start_1based);
            let ov_e = p.end_1based.min(t.end_1based);
            if ov_e >= ov_s {
                let ov = usize::from(ov_e - ov_s) + 1;
                if ov >= MIN_SPAN_MATCH_OVERLAP_AA {
                    pairs.push((ov, pi, ti));
                }
            }
        }
    }
    pairs.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let mut used_p = vec![false; pred.len()];
    let mut used_t = vec![false; truth.len()];
    let mut matched = Vec::new();
    for (_, pi, ti) in pairs {
        if !used_p[pi] && !used_t[ti] {
            used_p[pi] = true;
            used_t[ti] = true;
            matched.push((pi, ti));
        }
    }
    matched
}

fn compute_boundary_bias(
    samples: &[BiasAuditSample],
    gold_only: bool,
    use_pdb: bool,
    stratum: &str,
) -> BoundaryBiasSummary {
    let mut start_deltas = Vec::new();
    let mut end_deltas = Vec::new();
    let mut width_deltas = Vec::new();
    let mut center_shifts = Vec::new();
    let mut proteins_evaluated = 0usize;

    for s in samples {
        if s.is_soluble_negative || s.true_is_beta || s.true_spans.is_empty() {
            continue;
        }
        if gold_only && !s.is_gold269 {
            continue;
        }
        let obs = if use_pdb { &s.pdb_slab } else { &s.afdb_slab };
        let Some(obs) = obs else {
            continue;
        };
        if obs.class != MembraneSlabClass::AlphaTm {
            continue;
        }
        proteins_evaluated += 1;
        for (pi, ti) in match_spans_greedy(&obs.spans, &s.true_spans) {
            let p = obs.spans[pi];
            let t = s.true_spans[ti];
            let ds = i32::from(p.start_1based) - i32::from(t.start_1based);
            let de = i32::from(p.end_1based) - i32::from(t.end_1based);
            let pw = i32::from(p.end_1based) - i32::from(p.start_1based) + 1;
            let tw = i32::from(t.end_1based) - i32::from(t.start_1based) + 1;
            start_deltas.push(f64::from(ds));
            end_deltas.push(f64::from(de));
            width_deltas.push(f64::from(pw - tw));
            center_shifts.push(0.5 * f64::from(ds + de));
        }
    }

    BoundaryBiasSummary {
        stratum: stratum.to_owned(),
        proteins_evaluated,
        start_offset: summarize_signed_values(&mut start_deltas),
        end_offset: summarize_signed_values(&mut end_deltas),
        median_width_delta: percentile(&mut width_deltas, 0.50),
        signed_center_shift: percentile(&mut center_shifts, 0.50),
    }
}

fn compute_modality_parity(
    samples: &[BiasAuditSample],
    use_pdb: bool,
    is_beta: bool,
    modality: &str,
    class_name: &str,
) -> ModalityParityRow {
    let target_cls = if is_beta {
        MembraneSlabClass::BetaOmp
    } else {
        MembraneSlabClass::AlphaTm
    };
    let mut proteins_with_3d = 0usize;
    let mut protein_tp = 0usize;
    let mut true_spans = 0usize;
    let mut pred_spans = 0usize;
    let mut matched_spans = 0usize;
    let mut pred_widths = Vec::new();
    let mut true_widths = Vec::new();

    for s in samples {
        if s.is_soluble_negative || s.true_is_beta != is_beta || s.true_spans.is_empty() {
            continue;
        }
        let obs = if use_pdb { &s.pdb_slab } else { &s.afdb_slab };
        let Some(obs) = obs else {
            continue;
        };
        proteins_with_3d += 1;
        true_spans += s.true_spans.len();
        for sp in &s.true_spans {
            true_widths.push(f64::from(sp.end_1based - sp.start_1based) + 1.0);
        }
        if obs.class == target_cls {
            protein_tp += 1;
            pred_spans += obs.spans.len();
            for sp in &obs.spans {
                pred_widths.push(f64::from(sp.end_1based - sp.start_1based) + 1.0);
            }
            matched_spans += match_spans_greedy(&obs.spans, &s.true_spans).len();
        }
    }

    let protein_recall = ratio(protein_tp, proteins_with_3d);
    let span_precision = ratio(matched_spans, pred_spans);
    let span_recall = ratio(matched_spans, true_spans);
    let span_f1 = if span_precision + span_recall > 0.0 {
        2.0 * span_precision * span_recall / (span_precision + span_recall)
    } else {
        0.0
    };
    ModalityParityRow {
        modality: modality.to_owned(),
        class_name: class_name.to_owned(),
        proteins_with_3d,
        protein_tp,
        protein_recall,
        true_spans,
        pred_spans,
        matched_spans,
        span_precision,
        span_recall,
        span_f1,
        median_pred_width: percentile(&mut pred_widths, 0.50),
        median_true_width: percentile(&mut true_widths, 0.50),
    }
}

fn compute_soluble_fpr(
    samples: &[BiasAuditSample],
    use_pdb: bool,
    modality: &str,
) -> SolubleFprRow {
    let mut evaluated = 0usize;
    let mut false_alpha_tm = 0usize;
    let mut false_beta_omp = 0usize;
    for s in samples {
        if !s.is_soluble_negative {
            continue;
        }
        let obs = if use_pdb { &s.pdb_slab } else { &s.afdb_slab };
        let Some(obs) = obs else {
            continue;
        };
        evaluated += 1;
        match obs.class {
            MembraneSlabClass::AlphaTm => false_alpha_tm += 1,
            MembraneSlabClass::BetaOmp => false_beta_omp += 1,
            MembraneSlabClass::Soluble => {}
        }
    }
    SolubleFprRow {
        modality: modality.to_owned(),
        evaluated,
        false_alpha_tm,
        false_beta_omp,
        alpha_fpr: ratio(false_alpha_tm, evaluated),
        beta_fpr: ratio(false_beta_omp, evaluated),
    }
}

fn compute_helix_count_agreement(
    samples: &[BiasAuditSample],
    gold_only: bool,
    use_pdb: bool,
    stratum: &str,
) -> HelixCountAgreement {
    let mut evaluated = 0usize;
    let mut exact_match = 0usize;
    let mut within_one = 0usize;
    let mut over_called = 0usize;
    let mut under_called = 0usize;
    let mut zero_called_fn = 0usize;

    for s in samples {
        if s.is_soluble_negative || s.true_is_beta || s.true_spans.is_empty() {
            continue;
        }
        if gold_only && !s.is_gold269 {
            continue;
        }
        let obs = if use_pdb { &s.pdb_slab } else { &s.afdb_slab };
        let Some(obs) = obs else {
            continue;
        };
        evaluated += 1;
        let t_cnt = s.true_spans.len();
        let p_cnt = if obs.class == MembraneSlabClass::AlphaTm {
            obs.spans.len()
        } else {
            0
        };
        if p_cnt == 0 {
            zero_called_fn += 1;
        }
        let diff = p_cnt.abs_diff(t_cnt);
        if diff == 0 {
            exact_match += 1;
        }
        if diff <= 1 {
            within_one += 1;
        }
        if p_cnt > t_cnt {
            over_called += 1;
        } else if p_cnt < t_cnt {
            under_called += 1;
        }
    }

    HelixCountAgreement {
        stratum: stratum.to_owned(),
        evaluated,
        exact_match,
        within_one,
        over_called,
        under_called,
        zero_called_fn,
        exact_match_rate: ratio(exact_match, evaluated),
        within_one_rate: ratio(within_one, evaluated),
    }
}

fn compute_margin_row(
    samples: &[BiasAuditSample],
    use_pdb: bool,
    is_beta: bool,
    min_energy: f32,
    modality: &str,
    class_name: &str,
) -> MarginThresholdRow {
    let target_cls = if is_beta {
        MembraneSlabClass::BetaOmp
    } else {
        MembraneSlabClass::AlphaTm
    };
    let mut true_positives = 0usize;
    let mut total_positives = 0usize;
    let mut soluble_fps = 0usize;
    let mut total_soluble = 0usize;
    let mut exact_cnt = 0usize;
    let mut true_spans = 0usize;
    let mut pred_spans = 0usize;
    let mut matched_spans = 0usize;

    for s in samples {
        let obs = if use_pdb { &s.pdb_slab } else { &s.afdb_slab };
        let Some(obs) = obs else {
            continue;
        };
        let plddt_ok = use_pdb || obs.mean_plddt.is_some_and(|p| p >= 70);
        let fires = plddt_ok && obs.class == target_cls && obs.slab_orientation_score >= min_energy;
        if s.is_soluble_negative {
            total_soluble += 1;
            if fires {
                soluble_fps += 1;
            }
        } else if s.true_is_beta == is_beta && !s.true_spans.is_empty() {
            total_positives += 1;
            true_spans += s.true_spans.len();
            if fires {
                true_positives += 1;
                pred_spans += obs.spans.len();
                if obs.spans.len() == s.true_spans.len() {
                    exact_cnt += 1;
                }
                matched_spans += match_spans_greedy(&obs.spans, &s.true_spans).len();
            }
        }
    }
    let prec = ratio(matched_spans, pred_spans);
    let rec = ratio(matched_spans, true_spans);
    let f1 = if prec + rec > 0.0 {
        2.0 * prec * rec / (prec + rec)
    } else {
        0.0
    };
    MarginThresholdRow {
        class_name: class_name.to_owned(),
        modality: modality.to_owned(),
        min_slab_score: min_energy,
        true_positives,
        total_positives,
        recall: ratio(true_positives, total_positives),
        soluble_fps,
        total_soluble,
        soluble_fpr: ratio(soluble_fps, total_soluble),
        exact_count_rate: ratio(exact_cnt, true_positives),
        span_f1: f1,
    }
}

fn summarize_signed_values(vals: &mut [f64]) -> SignedOffsetStats {
    if vals.is_empty() {
        return SignedOffsetStats::default();
    }
    let sum: f64 = vals.iter().copied().sum();
    let mean = sum / (vals.len() as f64);
    let p10 = percentile(vals, 0.10);
    let q25 = percentile(vals, 0.25);
    let median = percentile(vals, 0.50);
    let q75 = percentile(vals, 0.75);
    let p90 = percentile(vals, 0.90);
    SignedOffsetStats {
        matched_spans: vals.len(),
        mean,
        p10,
        q25,
        median,
        q75,
        p90,
        iqr: q75 - q25,
    }
}

fn percentile(vals: &mut [f64], p: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(f64::total_cmp);
    let max_idx = vals.len() - 1;
    let pos = (p.clamp(0.0, 1.0)) * (max_idx as f64);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "pos is strictly clamped to [0, vals.len() - 1]"
    )]
    let lo = (pos.floor() as usize).min(max_idx);
    let hi = (lo + 1).min(max_idx);
    let frac = pos - (lo as f64);
    vals[lo] * (1.0 - frac) + vals[hi] * frac
}

#[inline]
fn ratio(num: usize, den: usize) -> f64 {
    if den == 0 {
        0.0
    } else {
        (num as f64) / (den as f64)
    }
}

/// Renders the Step 2.1 [`BiasAuditReport`] as a reproducible, publication-clean Markdown document.
#[must_use]
pub fn render_bias_audit_markdown(report: &BiasAuditReport) -> String {
    let mut md = String::with_capacity(4_096);
    let _ = writeln!(
        md,
        "# 3D Membrane-Slab 3-Bias Sanity Audit (Quarantined `no O1 + O2`)\n"
    );
    let _ = writeln!(
        md,
        "All metrics below are computed strictly on dual-oracle-quarantined (`no O1 + O2`) non-oracle Swiss-Prot proteins using the compiled `pvault-3d::membrane_slab::detect_membrane_slab` kernel.\n"
    );
    write_boundary_section(&mut md, report);
    write_modality_section(&mut md, report);
    write_helix_and_margin_section(&mut md, report);
    md
}

fn write_boundary_section(md: &mut String, report: &BiasAuditReport) {
    let _ = writeln!(
        md,
        "## 1. Signed Boundary Offsets (`pred - true`, residues)\n"
    );
    let _ = writeln!(
        md,
        "| Stratum | Proteins | Matched Spans | Start Median (Mean / IQR / P10..P90) | End Median (Mean / IQR / P10..P90) | Median Width Δ | Center Shift |"
    );
    let _ = writeln!(md, "| :--- | ---: | ---: | :---: | :---: | ---: | ---: |");
    for b in [
        &report.boundary_gold269_pdb,
        &report.boundary_gold269_afdb,
        &report.boundary_nonrule_pdb,
        &report.boundary_nonrule_afdb,
    ] {
        let _ = writeln!(
            md,
            "| {} | {} | {} | {:+.2} ({:+.2} / {:.2} / {:+.1}..{:+.1}) | {:+.2} ({:+.2} / {:.2} / {:+.1}..{:+.1}) | {:+.2} | {:+.2} |",
            b.stratum,
            b.proteins_evaluated,
            b.start_offset.matched_spans,
            b.start_offset.median,
            b.start_offset.mean,
            b.start_offset.iqr,
            b.start_offset.p10,
            b.start_offset.p90,
            b.end_offset.median,
            b.end_offset.mean,
            b.end_offset.iqr,
            b.end_offset.p10,
            b.end_offset.p90,
            b.median_width_delta,
            b.signed_center_shift,
        );
    }
}

fn write_modality_section(md: &mut String, report: &BiasAuditReport) {
    let _ = writeln!(md, "\n## 2. `PDB100` vs. `AFDB` Modality Parity\n");
    let _ = writeln!(
        md,
        "| Modality | Class | 3D Proteins | Protein Recall | Span Precision | Span Recall | Span F1 | Median Pred Width | Median True Width |"
    );
    let _ = writeln!(
        md,
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    );
    for r in &report.modality_parity {
        let _ = writeln!(
            md,
            "| {} | {} | {} | {:.4} ({}/{}) | {:.4} | {:.4} | {:.4} | {:.1} | {:.1} |",
            r.modality,
            r.class_name,
            r.proteins_with_3d,
            r.protein_recall,
            r.protein_tp,
            r.proteins_with_3d,
            r.span_precision,
            r.span_recall,
            r.span_f1,
            r.median_pred_width,
            r.median_true_width,
        );
    }

    let _ = writeln!(
        md,
        "\n### Soluble `Gold269` Negative False-Positive Rate (`PDB100` vs. `AFDB`)\n"
    );
    let _ = writeln!(
        md,
        "| Modality | Soluble Evaluated | False `AlphaTM` | `AlphaTM` FPR | False `BetaOMP` | `BetaOMP` FPR |"
    );
    let _ = writeln!(md, "| :--- | ---: | ---: | ---: | ---: | ---: |");
    for s in &report.soluble_fpr {
        let _ = writeln!(
            md,
            "| {} | {} | {} | {:.4} | {} | {:.4} |",
            s.modality, s.evaluated, s.false_alpha_tm, s.alpha_fpr, s.false_beta_omp, s.beta_fpr
        );
    }
}

fn write_helix_and_margin_section(md: &mut String, report: &BiasAuditReport) {
    let _ = writeln!(
        md,
        "\n## 3. Helix-Count Agreement & `SilverSlab3d` Confidence Margin Grid\n"
    );
    let _ = writeln!(
        md,
        "| Stratum | Evaluated | Exact (`Δ=0`) | Within `±1` | Over-Called | Under-Called | Zero-Called (FN) |"
    );
    let _ = writeln!(md, "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |");
    for h in &report.helix_count_agreement {
        let _ = writeln!(
            md,
            "| {} | {} | {:.4} ({}) | {:.4} ({}) | {} | {} | {} |",
            h.stratum,
            h.evaluated,
            h.exact_match_rate,
            h.exact_match,
            h.within_one_rate,
            h.within_one,
            h.over_called,
            h.under_called,
            h.zero_called_fn,
        );
    }

    let _ = writeln!(
        md,
        "\n### Confidence Margin Grid (`slab_orientation_score`, dimensionless)\n"
    );
    let _ = writeln!(
        md,
        "| Class | Modality | Min `slab_orientation_score` | Positive Recall | Soluble FPR | Span F1 | Exact Count Rate (on TP) |"
    );
    let _ = writeln!(md, "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |");
    for m in &report.margin_grid {
        let _ = writeln!(
            md,
            "| {} | {} | {:.1} | {:.4} ({}/{}) | {:.4} ({}/{}) | {:.4} | {:.4} |",
            m.class_name,
            m.modality,
            m.min_slab_score,
            m.recall,
            m.true_positives,
            m.total_positives,
            m.soluble_fpr,
            m.soluble_fps,
            m.total_soluble,
            m.span_f1,
            m.exact_count_rate,
        );
    }

    let _ = writeln!(
        md,
        "\n### Active Calibrated `SilverSlab3d` Admission Gate\n- `min_alpha_slab_score = {:.1}` (dimensionless)\n- `min_beta_slab_score = {:.1}` (dimensionless)\n- `min_afdb_slab_mean_plddt = {}`\n- Modeled coverage floor: `slab_observed_count >= 50% of seq_len OR >= 100 aa` with `>= 1` surviving target-mapped span (`RefSegmentTarget::ExactAccession`).\n",
        report.calibrated_gate.min_alpha_slab_score,
        report.calibrated_gate.min_beta_slab_score,
        report.calibrated_gate.min_afdb_slab_mean_plddt,
    );
}
