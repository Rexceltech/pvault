# SPDX-License-Identifier: AGPL-3.0-or-later
"""Scientific evaluation metrics for 13-state CRF topology models on PVTSHD01 Fold-0 CV."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .constants import (
    ALPHA_LOOP_MASK,
    ALPHA_TM_MASK,
    BETA_OMP_MASK,
    CrfState,
    LabelSourceTier,
    OMP_LOOP_MASK,
    PresenceFlags,
    SORTING_CLASS_TO_STATE_AND_FLAG,
    SORTING_STATE_TO_CLASS,
    TopoProteinClass,
)
from .crf import CrfGrammar
from .dataset import ProteinIndexRef

_ALPHA_TM_STATES = frozenset({int(CrfState.ALPHA_TM_IN_TO_OUT), int(CrfState.ALPHA_TM_OUT_TO_IN)})
_BETA_OMP_STATES = frozenset({int(CrfState.BETA_OMP_IN_TO_OUT), int(CrfState.BETA_OMP_OUT_TO_IN)})
_SORTING_STATES = frozenset(int(s) for s in SORTING_STATE_TO_CLASS)
_ORIENTED_LOOP_MASKS: dict[int, int] = {
    1 << int(CrfState.INSIDE): int(CrfState.INSIDE),
    1 << int(CrfState.OUTSIDE): int(CrfState.OUTSIDE),
    1 << int(CrfState.OMP_PERIPLASM): int(CrfState.OMP_PERIPLASM),
    1 << int(CrfState.OMP_OUTSIDE): int(CrfState.OMP_OUTSIDE),
}


def predict_primary_class(path: list[int]) -> tuple[TopoProteinClass, bool]:
    """Deterministic 13-state Viterbi -> 8-class mapping matching RawTopoRecord.primary_class.

    Precedence: BetaOMP > AlphaTM > N-terminal Sorting > Globular.
    Returns (predicted_class, is_zero_tm_non_inside_loop_anomaly).
    """
    if not path:
        return TopoProteinClass.GLOBULAR, False
    has_beta = any(s in _BETA_OMP_STATES for s in path)
    if has_beta:
        return TopoProteinClass.BETA_OMP, False
    has_alpha = any(s in _ALPHA_TM_STATES for s in path)
    if has_alpha:
        return TopoProteinClass.ALPHA_TM, False
    first = path[0]
    if first in _SORTING_STATES:
        return SORTING_STATE_TO_CLASS[CrfState(first)], False
    anomaly = any(s != int(CrfState.INSIDE) for s in path)
    return TopoProteinClass.GLOBULAR, anomaly


def extract_predicted_cleavage(path: list[int]) -> tuple[CrfState | None, int]:
    """Extracts N-terminal sorting state and 1-based cleavage end residue from a legal CRF path."""
    if not path or path[0] not in _SORTING_STATES:
        return None, 0
    sort_state = path[0]
    end = 0
    while end < len(path) and path[end] == sort_state:
        end += 1
    return CrfState(sort_state), end


def extract_spans_from_bool(flags: np.ndarray) -> list[tuple[int, int]]:
    """Extracts 0-based half-open [start, end) contiguous True runs."""
    spans: list[tuple[int, int]] = []
    n = int(flags.size)
    i = 0
    while i < n:
        if flags[i]:
            start = i
            while i < n and flags[i]:
                i += 1
            spans.append((start, i))
        else:
            i += 1
    return spans


def match_spans_greedy(
    pred_spans: list[tuple[int, int]],
    true_spans: list[tuple[int, int]],
    *,
    boundary_tol: int = 5,
) -> int:
    """Greedy 1-to-1 span match: overlap >= 50% of max(len) OR (>= 50% of min(len) & ±5 aa)."""
    candidates: list[tuple[int, int, int]] = []
    for pi, (ps, pe) in enumerate(pred_spans):
        len_p = pe - ps
        for ti, (ts, te) in enumerate(true_spans):
            ov = min(pe, te) - max(ps, ts)
            if ov <= 0:
                continue
            len_t = te - ts
            cond_max = (2 * ov) >= max(len_p, len_t)
            cond_tol = (
                (2 * ov) >= min(len_p, len_t)
                and abs(ps - ts) <= boundary_tol
                and abs(pe - te) <= boundary_tol
            )
            if cond_max or cond_tol:
                candidates.append((ov, pi, ti))

    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_p: set[int] = set()
    used_t: set[int] = set()
    matched = 0
    for _ov, pi, ti in candidates:
        if pi not in used_p and ti not in used_t:
            used_p.add(pi)
            used_t.add(ti)
            matched += 1
    return matched


def compute_binary_mcc(tp: int, tn: int, fp: int, fn: int) -> float:
    """Exact float64 Matthews Correlation Coefficient (returns 0.0 when denominator is 0)."""
    tp_f = float(tp)
    tn_f = float(tn)
    fp_f = float(fp)
    fn_f = float(fn)
    denom_sq = (tp_f + fp_f) * (tp_f + fn_f) * (tn_f + fp_f) * (tn_f + fn_f)
    if denom_sq <= 0.0:
        return 0.0
    return (tp_f * tn_f - fp_f * fn_f) / math.sqrt(denom_sq)


def compute_f1(tp: int, pred_pos: int, true_pos: int) -> tuple[float, float, float]:
    """Returns (precision, recall, f1) with clean 0.0 zero-guards."""
    prec = (float(tp) / float(pred_pos)) if pred_pos > 0 else 0.0
    rec = (float(tp) / float(true_pos)) if true_pos > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return prec, rec, f1


@dataclass(frozen=True)
class EvaluatedSample:
    """Single evaluated Fold-0 protein pairing metadata, label masks, and decoded CRF path."""

    ref: ProteinIndexRef
    label_masks: np.ndarray  # [L] uint16
    pred_path: list[int]


def evaluate_predictions(
    samples: list[EvaluatedSample],
    grammar: CrfGrammar,
) -> dict[str, Any]:
    """Computes full Stage-1 scientific metrics over a list of decoded Fold-0 predictions."""
    n = len(samples)
    if n == 0:
        return {"n_proteins": 0, "macro_mcc": 0.0}

    true_classes = np.empty(n, dtype=np.int32)
    pred_classes = np.empty(n, dtype=np.int32)
    illegal_paths = 0
    chimeric_paths = 0
    zero_tm_loop_anomalies = 0

    # Cleavage-site accumulators per sorting class (All exact-cleavage + Gold269-only subset)
    cleave_stats: dict[TopoProteinClass, dict[str, int]] = {
        cls: {"true_pos": 0, "pred_pos": 0, "tp_exact": 0, "tp_tol2": 0}
        for cls in SORTING_CLASS_TO_STATE_AND_FLAG
    }
    cleave_gold269_stats: dict[TopoProteinClass, dict[str, int]] = {
        cls: {"true_pos": 0, "pred_pos": 0, "tp_exact": 0, "tp_tol2": 0}
        for cls in SORTING_CLASS_TO_STATE_AND_FLAG
    }

    # Segment F1 accumulators for AlphaTM and BetaOMP
    seg_stats = {
        "AlphaTM": {"tp": 0, "pred": 0, "true": 0},
        "BetaOMP": {"tp": 0, "pred": 0, "true": 0},
    }

    # Oriented TOPO_DOM residue accuracy
    topo_dom_correct = 0
    topo_dom_total = 0
    topo_dom_protein_accs: list[float] = []

    # Pure Globular FPR
    glob_total = 0
    glob_fp = 0

    for idx, sample in enumerate(samples):
        path = sample.pred_path
        masks = sample.label_masks
        ref = sample.ref

        if not grammar.is_legal_path(path):
            illegal_paths += 1
        has_alpha = any(s in _ALPHA_TM_STATES for s in path)
        has_beta = any(s in _BETA_OMP_STATES for s in path)
        if has_alpha and has_beta:
            chimeric_paths += 1

        pred_cls, is_anomaly = predict_primary_class(path)
        if is_anomaly:
            zero_tm_loop_anomalies += 1
        true_classes[idx] = ref.primary_class
        pred_classes[idx] = int(pred_cls)

        if ref.primary_class == int(TopoProteinClass.GLOBULAR):
            glob_total += 1
            if pred_cls != TopoProteinClass.GLOBULAR:
                glob_fp += 1

        # Cleavage-site F1 (strictly excluding marginalized N-termini)
        pred_sort_state, pred_cleave = extract_predicted_cleavage(path)
        mask0 = int(masks[0])
        has_exact_cleave = (ref.presence_flags & int(PresenceFlags.HAS_EXACT_CLEAVAGE)) != 0
        has_gold269_cleave = (ref.presence_flags & int(PresenceFlags.HAS_GOLD269_CLEAVAGE)) != 0

        for sort_cls, (state_enum, pres_flag) in SORTING_CLASS_TO_STATE_AND_FLAG.items():
            state_bit = 1 << int(state_enum)
            is_gt_pos = ((ref.presence_flags & int(pres_flag)) != 0) and has_exact_cleave and ref.cleavage_pos > 0
            is_gt_gold269 = is_gt_pos and has_gold269_cleave
            is_known_neg = (mask0 & state_bit) == 0
            if is_gt_pos or is_known_neg:
                st = cleave_stats[sort_cls]
                if is_gt_pos:
                    st["true_pos"] += 1
                if pred_sort_state is state_enum:
                    st["pred_pos"] += 1
                    if is_gt_pos:
                        if pred_cleave == ref.cleavage_pos:
                            st["tp_exact"] += 1
                        if abs(pred_cleave - ref.cleavage_pos) <= 2:
                            st["tp_tol2"] += 1
            if is_gt_gold269 or is_known_neg:
                st_g = cleave_gold269_stats[sort_cls]
                if is_gt_gold269:
                    st_g["true_pos"] += 1
                if pred_sort_state is state_enum:
                    st_g["pred_pos"] += 1
                    if is_gt_gold269:
                        if pred_cleave == ref.cleavage_pos:
                            st_g["tp_exact"] += 1
                        if abs(pred_cleave - ref.cleavage_pos) <= 2:
                            st_g["tp_tol2"] += 1

        # Segment F1 for AlphaTM & BetaOMP (excluding predicted spans strictly inside unobserved wildcards)
        path_arr = np.asarray(path, dtype=np.int32)
        for kind_name, pred_state_set, tm_mask, loop_mask in (
            ("AlphaTM", _ALPHA_TM_STATES, ALPHA_TM_MASK, ALPHA_LOOP_MASK),
            ("BetaOMP", _BETA_OMP_STATES, BETA_OMP_MASK, OMP_LOOP_MASK),
        ):
            true_tm_bool = ((masks & tm_mask) != 0) & ((masks & (~tm_mask & 0xFFFF)) == 0)
            unobs_wildcard = ((masks & tm_mask) != 0) & ((masks & loop_mask) != 0)
            pred_tm_bool = np.isin(path_arr, list(pred_state_set))

            true_spans = extract_spans_from_bool(true_tm_bool)
            raw_pred_spans = extract_spans_from_bool(pred_tm_bool)
            # Filter out predicted spans that lie 100% inside unobserved slab wildcard regions.
            eval_pred_spans = [
                (ps, pe) for (ps, pe) in raw_pred_spans if not bool(np.all(unobs_wildcard[ps:pe]))
            ]
            matched = match_spans_greedy(eval_pred_spans, true_spans)
            seg_stats[kind_name]["tp"] += matched
            seg_stats[kind_name]["pred"] += len(eval_pred_spans)
            seg_stats[kind_name]["true"] += len(true_spans)

        # Oriented TOPO_DOM inside/outside residue accuracy
        if (ref.presence_flags & int(PresenceFlags.HAS_ORIENTED_TOPO_DOM)) != 0:
            prot_corr = 0
            prot_tot = 0
            for pos_i in range(len(path)):
                expected_state = _ORIENTED_LOOP_MASKS.get(int(masks[pos_i]))
                if expected_state is not None:
                    prot_tot += 1
                    if path[pos_i] == expected_state:
                        prot_corr += 1
            if prot_tot > 0:
                topo_dom_correct += prot_corr
                topo_dom_total += prot_tot
                topo_dom_protein_accs.append(float(prot_corr) / float(prot_tot))

    # 8-class per-class & Macro MCC
    per_class_mcc: dict[str, float] = {}
    per_class_support: dict[str, int] = {}
    present_mccs: list[float] = []
    for cls in TopoProteinClass:
        c_val = int(cls)
        t_pos = true_classes == c_val
        p_pos = pred_classes == c_val
        tp = int(np.sum(t_pos & p_pos))
        tn = int(np.sum((~t_pos) & (~p_pos)))
        fp = int(np.sum((~t_pos) & p_pos))
        fn = int(np.sum(t_pos & (~p_pos)))
        mcc = compute_binary_mcc(tp, tn, fp, fn)
        per_class_mcc[cls.display_name] = mcc
        support = int(np.sum(t_pos))
        per_class_support[cls.display_name] = support
        if support > 0:
            present_mccs.append(mcc)
    macro_mcc = float(np.mean(present_mccs)) if present_mccs else 0.0

    # Cleavage summaries (All exact-cleavage + Gold269-only experimental subset)
    def _summarize_cleave(stats_map: dict[TopoProteinClass, dict[str, int]]) -> dict[str, dict[str, float | int]]:
        out: dict[str, dict[str, float | int]] = {}
        for sort_cls, st in stats_map.items():
            p_ex, r_ex, f1_ex = compute_f1(st["tp_exact"], st["pred_pos"], st["true_pos"])
            p_t2, r_t2, f1_t2 = compute_f1(st["tp_tol2"], st["pred_pos"], st["true_pos"])
            out[sort_cls.display_name] = {
                "true_pos": st["true_pos"],
                "pred_pos": st["pred_pos"],
                "exact_precision": p_ex,
                "exact_recall": r_ex,
                "exact_f1": f1_ex,
                "tol2_precision": p_t2,
                "tol2_recall": r_t2,
                "tol2_f1": f1_t2,
            }
        return out

    cleavage_out = _summarize_cleave(cleave_stats)
    cleavage_gold269_out = _summarize_cleave(cleave_gold269_stats)

    # Segment summaries
    segment_out: dict[str, dict[str, float | int]] = {}
    for kind_name, st in seg_stats.items():
        prec, rec, f1 = compute_f1(st["tp"], st["pred"], st["true"])
        segment_out[kind_name] = {
            "matched": st["tp"],
            "pred_spans": st["pred"],
            "true_spans": st["true"],
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }

    topo_dom_res_acc = (float(topo_dom_correct) / float(topo_dom_total)) if topo_dom_total > 0 else 0.0
    topo_dom_prot_acc = float(np.mean(topo_dom_protein_accs)) if topo_dom_protein_accs else 0.0
    globular_fpr = (float(glob_fp) / float(glob_total)) if glob_total > 0 else 0.0

    return {
        "n_proteins": n,
        "illegal_paths": illegal_paths,
        "chimeric_paths": chimeric_paths,
        "zero_tm_non_inside_loop_anomalies": zero_tm_loop_anomalies,
        "macro_mcc": macro_mcc,
        "per_class_mcc": per_class_mcc,
        "per_class_support": per_class_support,
        "cleavage": cleavage_out,
        "cleavage_gold269": cleavage_gold269_out,
        "segments": segment_out,
        "oriented_topo_dom": {
            "n_proteins": len(topo_dom_protein_accs),
            "n_residues": topo_dom_total,
            "residue_accuracy": topo_dom_res_acc,
            "protein_mean_accuracy": topo_dom_prot_acc,
        },
        "globular_fpr": globular_fpr,
        "globular_total": glob_total,
        "globular_fp": glob_fp,
    }


def evaluate_stratified(
    samples: list[EvaluatedSample],
    grammar: CrfGrammar,
    *,
    long_chain_min_len: int = 1500,
) -> dict[str, Any]:
    """Evaluates All, Swiss-Prot Curated, Gold269+SilverNonRule, and Long-Chain strata."""
    all_metrics = evaluate_predictions(samples, grammar)
    curated_samples = [
        s for s in samples if s.ref.label_tier != int(LabelSourceTier.SILVER_SLAB_3D)
    ]
    gold_and_non_rule_samples = [
        s
        for s in samples
        if s.ref.label_tier in (int(LabelSourceTier.GOLD_269), int(LabelSourceTier.SILVER_NON_RULE))
    ]
    long_samples = [s for s in samples if s.ref.seq_len >= long_chain_min_len]
    return {
        "all": all_metrics,
        "swissprot_curated": evaluate_predictions(curated_samples, grammar),
        "gold_and_non_rule": evaluate_predictions(gold_and_non_rule_samples, grammar),
        "long_chain_ge_1500": evaluate_predictions(long_samples, grammar),
    }
