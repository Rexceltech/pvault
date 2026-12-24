# SPDX-License-Identifier: AGPL-3.0-or-later
"""Scientific evaluation metrics for 13-state / collapsed 23-state CRF topology models."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TypedDict

import numpy as np
import numpy.typing as npt

from .biophys_1d import AA_D, AA_E, AA_F, AA_H, AA_K, AA_P, AA_R, AA_W, AA_Y
from .constants import (
    ALPHA_LOOP_MASK,
    ALPHA_TM_MASK,
    BETA_OMP_MASK,
    LOC10_TAX_MASK,
    OMP_LOOP_MASK,
    PVTOPO_NUM_LOC_CLASSES,
    PVTOPO_NUM_MEM_ASSOC,
    SORTING_CLASS_TO_STATE_AND_FLAG,
    SORTING_STATE_TO_CLASS,
    CrfState,
    LabelSourceTier,
    MembraneAssociationKind,
    PresenceFlags,
    SubcellularCompartment,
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

# Exact SSOT match to pvault_core::biophysics::signalp_hmm::is_spase_i_forbidden_cleavage_residue
# and SIGNALP_HMM_MIN_CLEAVAGE_POS (von Heijne 1986 (-3, -1) rule).
MIN_SPASE_I_CLEAVAGE_POS = 15
_SPASE_I_FORBIDDEN_AA: frozenset[int] = frozenset(
    {AA_R, AA_K, AA_D, AA_E, AA_W, AA_Y, AA_F, AA_H, AA_P}
)


def is_wt_spase_i_blocked(aa_u8: npt.NDArray[np.uint8], cleavage_pos_1based: int) -> bool:
    """Returns True iff cleavage_pos_1based is blocked at -1 (P1) or -3 (P3) under von Heijne's SPase-I rule.

    Matches pvault_core::biophysics::detect_spase_i_cleavage_block_at bit-for-bit.
    """
    end = int(cleavage_pos_1based)
    if end < MIN_SPASE_I_CLEAVAGE_POS or end > int(aa_u8.size):
        return False
    p1 = int(aa_u8[end - 1])
    if p1 in _SPASE_I_FORBIDDEN_AA:
        return True
    p3 = int(aa_u8[end - 3])
    return p3 in _SPASE_I_FORBIDDEN_AA


class CleavageClassSummaryDict(TypedDict):
    """Typed cleavage-site evaluation summary for one sorting class."""

    true_pos: int
    pred_pos: int
    exact_precision: float
    exact_recall: float
    exact_f1: float
    pm1_precision: float
    pm1_recall: float
    pm1_f1: float
    tol2_precision: float
    tol2_recall: float
    tol2_f1: float


class SegmentSummaryDict(TypedDict):
    """Typed TM/OMP segment F1 summary."""

    matched: int
    pred_spans: int
    true_spans: int
    precision: float
    recall: float
    f1: float


class OrientedTopoDomDict(TypedDict):
    """Typed oriented TOPO_DOM residue/protein accuracy summary."""

    n_proteins: int
    n_residues: int
    residue_accuracy: float
    protein_mean_accuracy: float


class EvaluationMetricsDict(TypedDict):
    """Typed full scientific evaluation report over a stratum of decoded proteins."""

    n_proteins: int
    illegal_paths: int
    chimeric_paths: int
    zero_tm_non_inside_loop_anomalies: int
    macro_mcc: float
    per_class_mcc: dict[str, float]
    per_class_support: dict[str, int]
    cleavage: dict[str, CleavageClassSummaryDict]
    cleavage_gold269: dict[str, CleavageClassSummaryDict]
    cleavage_site_exact_match: float
    cleavage_site_pm1_match: float
    wt_spase_i_false_block_rate: float
    wt_spase_i_checked: int
    wt_spase_i_blocked: int
    segments: dict[str, SegmentSummaryDict]
    oriented_topo_dom: OrientedTopoDomDict
    globular_fpr: float
    globular_total: int
    globular_fp: int


class StratifiedMetricsDict(TypedDict):
    """Typed stratified evaluation report across All, Curated, Gold+NonRule, and Long-Chain strata."""

    all: EvaluationMetricsDict
    swissprot_curated: EvaluationMetricsDict
    gold_and_non_rule: EvaluationMetricsDict
    long_chain_ge_1500: EvaluationMetricsDict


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
    """Extracts N-terminal sorting state and 1-based cleavage end residue from a legal canonical 13-state path."""
    if not path or path[0] not in _SORTING_STATES:
        return None, 0
    sort_state = path[0]
    end = 0
    while end < len(path) and path[end] == sort_state:
        end += 1
    return CrfState(sort_state), end


def extract_spans_from_bool(flags: npt.NDArray[np.bool_]) -> list[tuple[int, int]]:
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


@dataclass(frozen=True, slots=True)
class EvaluatedSample:
    """Single evaluated protein pairing metadata, label masks, canonical 13-state path, and optional aa_u8."""

    ref: ProteinIndexRef
    label_masks: npt.NDArray[np.uint16]  # [L] uint16
    pred_path: list[int]  # canonical 13-state path
    aa_u8: npt.NDArray[np.uint8] | None = None


def _empty_metrics_dict() -> EvaluationMetricsDict:
    empty_cleave: dict[str, CleavageClassSummaryDict] = {
        cls.display_name: {
            "true_pos": 0,
            "pred_pos": 0,
            "exact_precision": 0.0,
            "exact_recall": 0.0,
            "exact_f1": 0.0,
            "pm1_precision": 0.0,
            "pm1_recall": 0.0,
            "pm1_f1": 0.0,
            "tol2_precision": 0.0,
            "tol2_recall": 0.0,
            "tol2_f1": 0.0,
        }
        for cls in SORTING_CLASS_TO_STATE_AND_FLAG
    }
    return {
        "n_proteins": 0,
        "illegal_paths": 0,
        "chimeric_paths": 0,
        "zero_tm_non_inside_loop_anomalies": 0,
        "macro_mcc": 0.0,
        "per_class_mcc": {c.display_name: 0.0 for c in TopoProteinClass},
        "per_class_support": {c.display_name: 0 for c in TopoProteinClass},
        "cleavage": empty_cleave,
        "cleavage_gold269": empty_cleave,
        "cleavage_site_exact_match": 0.0,
        "cleavage_site_pm1_match": 0.0,
        "wt_spase_i_false_block_rate": 0.0,
        "wt_spase_i_checked": 0,
        "wt_spase_i_blocked": 0,
        "segments": {
            "AlphaTM": {"matched": 0, "pred_spans": 0, "true_spans": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0},
            "BetaOMP": {"matched": 0, "pred_spans": 0, "true_spans": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0},
        },
        "oriented_topo_dom": {
            "n_proteins": 0,
            "n_residues": 0,
            "residue_accuracy": 0.0,
            "protein_mean_accuracy": 0.0,
        },
        "globular_fpr": 0.0,
        "globular_total": 0,
        "globular_fp": 0,
    }


def evaluate_predictions(
    samples: list[EvaluatedSample],
    grammar: CrfGrammar,
) -> EvaluationMetricsDict:
    """Computes full scientific metrics over decoded canonical 13-state predictions."""
    n = len(samples)
    if n == 0:
        return _empty_metrics_dict()

    canon_grammar = CrfGrammar.canonical() if grammar.is_latent23 else grammar
    true_classes = np.empty(n, dtype=np.int32)
    pred_classes = np.empty(n, dtype=np.int32)
    illegal_paths = 0
    chimeric_paths = 0
    zero_tm_loop_anomalies = 0

    cleave_stats: dict[TopoProteinClass, dict[str, int]] = {
        cls: {"true_pos": 0, "pred_pos": 0, "tp_exact": 0, "tp_pm1": 0, "tp_tol2": 0}
        for cls in SORTING_CLASS_TO_STATE_AND_FLAG
    }
    cleave_gold269_stats: dict[TopoProteinClass, dict[str, int]] = {
        cls: {"true_pos": 0, "pred_pos": 0, "tp_exact": 0, "tp_pm1": 0, "tp_tol2": 0}
        for cls in SORTING_CLASS_TO_STATE_AND_FLAG
    }
    wt_spase_i_checked = 0
    wt_spase_i_blocked = 0

    seg_stats = {
        "AlphaTM": {"tp": 0, "pred": 0, "true": 0},
        "BetaOMP": {"tp": 0, "pred": 0, "true": 0},
    }

    topo_dom_correct = 0
    topo_dom_total = 0
    topo_dom_protein_accs: list[float] = []

    glob_total = 0
    glob_fp = 0

    for idx, sample in enumerate(samples):
        path = sample.pred_path
        masks = sample.label_masks
        ref = sample.ref

        if not canon_grammar.is_legal_path(path):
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

        pred_sort_state, pred_cleave = extract_predicted_cleavage(path)
        mask0 = int(masks[0])
        has_exact_cleave = (ref.presence_flags & int(PresenceFlags.HAS_EXACT_CLEAVAGE)) != 0
        has_gold269_cleave = (ref.presence_flags & int(PresenceFlags.HAS_GOLD269_CLEAVAGE)) != 0

        # WT SPase-I false-block check on true Sec/SPI positives predicted as Sec/SPI.
        is_true_sec_spi = (ref.presence_flags & int(PresenceFlags.HAS_SEC_SPI)) != 0
        if (
            is_true_sec_spi
            and pred_sort_state is CrfState.SEC_SPI
            and pred_cleave >= MIN_SPASE_I_CLEAVAGE_POS
            and sample.aa_u8 is not None
        ):
            wt_spase_i_checked += 1
            if is_wt_spase_i_blocked(sample.aa_u8, pred_cleave):
                wt_spase_i_blocked += 1

        for sort_cls, (state_enum, pres_flag) in SORTING_CLASS_TO_STATE_AND_FLAG.items():
            state_bit = 1 << int(state_enum)
            is_gt_pos = (
                ((ref.presence_flags & int(pres_flag)) != 0)
                and has_exact_cleave
                and ref.cleavage_pos > 0
            )
            is_gt_gold269 = is_gt_pos and has_gold269_cleave
            is_known_neg = (mask0 & state_bit) == 0
            if is_gt_pos or is_known_neg:
                st = cleave_stats[sort_cls]
                if is_gt_pos:
                    st["true_pos"] += 1
                if pred_sort_state is state_enum:
                    st["pred_pos"] += 1
                    if is_gt_pos:
                        diff = abs(pred_cleave - ref.cleavage_pos)
                        if diff == 0:
                            st["tp_exact"] += 1
                        if diff <= 1:
                            st["tp_pm1"] += 1
                        if diff <= 2:
                            st["tp_tol2"] += 1
            if is_gt_gold269 or is_known_neg:
                st_g = cleave_gold269_stats[sort_cls]
                if is_gt_gold269:
                    st_g["true_pos"] += 1
                if pred_sort_state is state_enum:
                    st_g["pred_pos"] += 1
                    if is_gt_gold269:
                        diff = abs(pred_cleave - ref.cleavage_pos)
                        if diff == 0:
                            st_g["tp_exact"] += 1
                        if diff <= 1:
                            st_g["tp_pm1"] += 1
                        if diff <= 2:
                            st_g["tp_tol2"] += 1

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
            eval_pred_spans = [
                (ps, pe) for (ps, pe) in raw_pred_spans if not bool(np.all(unobs_wildcard[ps:pe]))
            ]
            matched = match_spans_greedy(eval_pred_spans, true_spans)
            seg_stats[kind_name]["tp"] += matched
            seg_stats[kind_name]["pred"] += len(eval_pred_spans)
            seg_stats[kind_name]["true"] += len(true_spans)

        if (ref.presence_flags & int(PresenceFlags.HAS_ORIENTED_TOPO_DOM)) != 0:
            prot_corr = 0
            prot_tot = 0
            for pos_i, st_val in enumerate(path):
                expected_state = _ORIENTED_LOOP_MASKS.get(int(masks[pos_i]))
                if expected_state is not None:
                    prot_tot += 1
                    if st_val == expected_state:
                        prot_corr += 1
            if prot_tot > 0:
                topo_dom_correct += prot_corr
                topo_dom_total += prot_tot
                topo_dom_protein_accs.append(float(prot_corr) / float(prot_tot))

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

    def _summarize_cleave(
        stats_map: dict[TopoProteinClass, dict[str, int]],
    ) -> dict[str, CleavageClassSummaryDict]:
        out: dict[str, CleavageClassSummaryDict] = {}
        for sort_cls, st in stats_map.items():
            p_ex, r_ex, f1_ex = compute_f1(st["tp_exact"], st["pred_pos"], st["true_pos"])
            p_p1, r_p1, f1_p1 = compute_f1(st["tp_pm1"], st["pred_pos"], st["true_pos"])
            p_t2, r_t2, f1_t2 = compute_f1(st["tp_tol2"], st["pred_pos"], st["true_pos"])
            out[sort_cls.display_name] = {
                "true_pos": st["true_pos"],
                "pred_pos": st["pred_pos"],
                "exact_precision": p_ex,
                "exact_recall": r_ex,
                "exact_f1": f1_ex,
                "pm1_precision": p_p1,
                "pm1_recall": r_p1,
                "pm1_f1": f1_p1,
                "tol2_precision": p_t2,
                "tol2_recall": r_t2,
                "tol2_f1": f1_t2,
            }
        return out

    cleavage_out = _summarize_cleave(cleave_stats)
    cleavage_gold269_out = _summarize_cleave(cleave_gold269_stats)
    sec_spi_cleave = cleavage_out[TopoProteinClass.SEC_SPI.display_name]

    segment_out: dict[str, SegmentSummaryDict] = {}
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
    wt_spase_i_rate = (
        float(wt_spase_i_blocked) / float(wt_spase_i_checked)
        if wt_spase_i_checked > 0
        else 0.0
    )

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
        "cleavage_site_exact_match": sec_spi_cleave["exact_recall"],
        "cleavage_site_pm1_match": sec_spi_cleave["pm1_recall"],
        "wt_spase_i_false_block_rate": wt_spase_i_rate,
        "wt_spase_i_checked": wt_spase_i_checked,
        "wt_spase_i_blocked": wt_spase_i_blocked,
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
) -> StratifiedMetricsDict:
    """Evaluates All, Swiss-Prot Curated, Gold269+GoldMemProtMd+SilverNonRule, and Long-Chain strata."""
    all_metrics = evaluate_predictions(samples, grammar)
    curated_samples = [
        s for s in samples if s.ref.label_tier != int(LabelSourceTier.SILVER_SLAB_3D)
    ]
    gold_and_non_rule_tiers = (
        int(LabelSourceTier.GOLD_269),
        int(LabelSourceTier.GOLD_MEMPROTMD),
        int(LabelSourceTier.SILVER_NON_RULE),
    )
    gold_and_non_rule_samples = [
        s for s in samples if s.ref.label_tier in gold_and_non_rule_tiers
    ]
    long_samples = [s for s in samples if s.ref.seq_len >= long_chain_min_len]
    return {
        "all": all_metrics,
        "swissprot_curated": evaluate_predictions(curated_samples, grammar),
        "gold_and_non_rule": evaluate_predictions(gold_and_non_rule_samples, grammar),
        "long_chain_ge_1500": evaluate_predictions(long_samples, grammar),
    }


def compute_binary_auroc(
    y_true: npt.NDArray[np.float64] | npt.NDArray[np.float32] | npt.NDArray[np.int64],
    y_score: npt.NDArray[np.float64] | npt.NDArray[np.float32],
) -> float:
    """Exact rank-based Mann-Whitney U binary AUROC with tie averaging (0.0 if single class)."""
    yt = np.asarray(y_true, dtype=np.float64) > 0.5
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(yt))
    n_neg = int(yt.size) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(ys, kind="mergesort")
    sorted_scores = ys[order]
    sorted_true = yt[order]
    n = int(yt.size)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (float(i + 1) + float(j))
        ranks[i:j] = avg_rank
        i = j
    pos_rank_sum = float(np.sum(ranks[sorted_true]))
    u_stat = pos_rank_sum - 0.5 * float(n_pos * (n_pos + 1))
    return float(u_stat / float(n_pos * n_neg))


def compute_binary_ece_15bin(
    y_true: npt.NDArray[np.float64] | npt.NDArray[np.float32] | npt.NDArray[np.int64],
    y_prob: npt.NDArray[np.float64] | npt.NDArray[np.float32],
    *,
    num_bins: int = 15,
) -> float:
    """Exact 15-bin equal-width binary Expected Calibration Error in [0, 1]."""
    yt = (np.asarray(y_true, dtype=np.float64) > 0.5).astype(np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = int(yt.size)
    if n == 0:
        return 0.0
    bin_idx = np.clip(np.floor(yp * float(num_bins)).astype(np.int64), 0, num_bins - 1)
    ece = 0.0
    for b in range(num_bins):
        sel = bin_idx == b
        cnt = int(np.sum(sel))
        if cnt > 0:
            ece += abs(float(np.sum(yt[sel])) - float(np.sum(yp[sel])))
    return float(ece / float(n))


class Loc10MetricsDict(TypedDict):
    """Typed scientific evaluation summary for LOC10 + MemAssoc4 heads."""

    n_loc10_proteins: int
    n_memassoc4_proteins: int
    loc10_macro_auroc: float
    loc10_macro_mcc: float
    loc10_jaccard: float
    loc10_macro_ece_15bin: float
    loc10_impossible_organelle_fpr: float
    loc10_impossible_organelle_checked: int
    loc10_per_compartment_auroc: dict[str, float]
    loc10_per_compartment_mcc: dict[str, float]
    loc10_per_compartment_ece: dict[str, float]
    memassoc4_macro_f1: float
    memassoc4_macro_auroc: float
    memassoc4_macro_ece_15bin: float
    memassoc4_per_class_f1: dict[str, float]


def evaluate_loc10_memassoc(
    loc10_probs: npt.NDArray[np.float32],
    loc10_targets: npt.NDArray[np.float32],
    loc10_mask: npt.NDArray[np.bool_],
    lineage_tax6: npt.NDArray[np.int64],
    mem4_probs: npt.NDArray[np.float32],
    mem4_targets: npt.NDArray[np.float32],
    mem4_mask: npt.NDArray[np.bool_],
    *,
    threshold: float = 0.5,
) -> Loc10MetricsDict:
    """Computes taxonomy-aware LOC10 + MemAssoc4 metrics (macro-AUROC, Jaccard, MCC, F1, ECE, impossible FPR)."""
    tax_lut = np.asarray(LOC10_TAX_MASK, dtype=np.bool_)
    loc_sel = np.asarray(loc10_mask, dtype=np.bool_)
    mem_sel = np.asarray(mem4_mask, dtype=np.bool_)
    tax_arr = np.asarray(lineage_tax6, dtype=np.int64)

    per_auroc: dict[str, float] = {}
    per_mcc: dict[str, float] = {}
    per_ece: dict[str, float] = {}
    aurocs: list[float] = []
    mccs: list[float] = []
    eces: list[float] = []

    imp_checked = 0
    imp_fp = 0
    jaccards: list[float] = []

    if bool(np.any(loc_sel)):
        lp = np.asarray(loc10_probs[loc_sel], dtype=np.float64)
        lt = np.asarray(loc10_targets[loc_sel], dtype=np.float64) > 0.5
        tx = tax_arr[loc_sel]
        valid_tax = tax_lut[tx]  # [M, 10]

        for c in range(PVTOPO_NUM_LOC_CLASSES):
            cname = SubcellularCompartment(c).display_name
            unmasked = valid_tax[:, c]
            masked = ~unmasked
            if bool(np.any(masked)):
                imp_checked += int(np.sum(masked))
                imp_fp += int(np.sum(lp[masked, c] >= threshold))
            if bool(np.any(unmasked)):
                yt_c = lt[unmasked, c]
                yp_c = lp[unmasked, c]
                pred_c = yp_c >= threshold
                tp = int(np.sum(yt_c & pred_c))
                tn = int(np.sum((~yt_c) & (~pred_c)))
                fp = int(np.sum((~yt_c) & pred_c))
                fn = int(np.sum(yt_c & (~pred_c)))
                mcc_c = compute_binary_mcc(tp, tn, fp, fn)
                ece_c = compute_binary_ece_15bin(yt_c.astype(np.float64), yp_c)
                per_mcc[cname] = mcc_c
                per_ece[cname] = ece_c
                mccs.append(mcc_c)
                eces.append(ece_c)
                if bool(np.any(yt_c)) and bool(np.any(~yt_c)):
                    auroc_c = compute_binary_auroc(yt_c.astype(np.float64), yp_c)
                    per_auroc[cname] = auroc_c
                    aurocs.append(auroc_c)
                else:
                    per_auroc[cname] = 0.0
            else:
                per_auroc[cname] = 0.0
                per_mcc[cname] = 0.0
                per_ece[cname] = 0.0

        pred_bin = (lp >= threshold) & valid_tax
        true_bin = lt & valid_tax
        for i in range(lp.shape[0]):
            inter = int(np.sum(pred_bin[i] & true_bin[i]))
            union = int(np.sum(pred_bin[i] | true_bin[i]))
            jaccards.append(float(inter) / float(union) if union > 0 else 1.0)
    else:
        for c in range(PVTOPO_NUM_LOC_CLASSES):
            cname = SubcellularCompartment(c).display_name
            per_auroc[cname] = 0.0
            per_mcc[cname] = 0.0
            per_ece[cname] = 0.0

    mem_per_f1: dict[str, float] = {}
    mem_f1s: list[float] = []
    mem_aurocs: list[float] = []
    mem_eces: list[float] = []
    if bool(np.any(mem_sel)):
        mp = np.asarray(mem4_probs[mem_sel], dtype=np.float64)
        mt = np.asarray(mem4_targets[mem_sel], dtype=np.float64) > 0.5
        for m in range(PVTOPO_NUM_MEM_ASSOC):
            mname = MembraneAssociationKind(m).display_name
            yt_m = mt[:, m]
            yp_m = mp[:, m]
            pred_m = yp_m >= threshold
            tp = int(np.sum(yt_m & pred_m))
            _, _, f1_m = compute_f1(tp, int(np.sum(pred_m)), int(np.sum(yt_m)))
            mem_per_f1[mname] = f1_m
            mem_f1s.append(f1_m)
            mem_eces.append(compute_binary_ece_15bin(yt_m.astype(np.float64), yp_m))
            if bool(np.any(yt_m)) and bool(np.any(~yt_m)):
                mem_aurocs.append(compute_binary_auroc(yt_m.astype(np.float64), yp_m))
    else:
        for m in range(PVTOPO_NUM_MEM_ASSOC):
            mem_per_f1[MembraneAssociationKind(m).display_name] = 0.0

    return {
        "n_loc10_proteins": int(np.sum(loc_sel)),
        "n_memassoc4_proteins": int(np.sum(mem_sel)),
        "loc10_macro_auroc": float(np.mean(aurocs)) if aurocs else 0.0,
        "loc10_macro_mcc": float(np.mean(mccs)) if mccs else 0.0,
        "loc10_jaccard": float(np.mean(jaccards)) if jaccards else 0.0,
        "loc10_macro_ece_15bin": float(np.mean(eces)) if eces else 0.0,
        "loc10_impossible_organelle_fpr": (
            float(imp_fp) / float(imp_checked) if imp_checked > 0 else 0.0
        ),
        "loc10_impossible_organelle_checked": imp_checked,
        "loc10_per_compartment_auroc": per_auroc,
        "loc10_per_compartment_mcc": per_mcc,
        "loc10_per_compartment_ece": per_ece,
        "memassoc4_macro_f1": float(np.mean(mem_f1s)) if mem_f1s else 0.0,
        "memassoc4_macro_auroc": float(np.mean(mem_aurocs)) if mem_aurocs else 0.0,
        "memassoc4_macro_ece_15bin": float(np.mean(mem_eces)) if mem_eces else 0.0,
        "memassoc4_per_class_f1": mem_per_f1,
    }
