# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pooled 5-fold + untouched Folds 1-4 OOF evaluation, per-fold stability, and leakage-free Gibbs temperature calibration."""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
import numpy.typing as npt
import torch

from .constants import (
    ALL_VALID_CRF_MASK,
    DEFAULT_FEATURE_CONFIG,
    LOC10_TAX_MASK,
    NUM_CRF_STATES,
    NUM_CV_FOLDS,
    PVTOPO_NUM_LOC_CLASSES,
    PVTOPO_NUM_MEM_ASSOC,
    PVTOPO_TEMP_MAX,
    PVTOPO_TEMP_MIN,
    STRUCT_3D_CHANNELS_V2,
    SUPERSTATE_STATE_MASKS,
    ArchKind,
    FeatureConfig,
    FeatureConfigDict,
    MembraneAssociationKind,
    ModalityRegime,
    SubcellularCompartment,
    TopoProteinClass,
    TopoSuperstate,
)
from .crf import (
    CrfGrammar,
    PartialLabelCrf,
    collapse_marginals_to_canon13,
    prepare_nll_label_masks,
)
from .dataset import (
    ProteinIndexRef,
    TopoShardCorpus,
    collate_protein_batch,
    make_eval_batches,
)
from .evaluate import (
    MonotonicityReportDict,
    _check_monotonicity,
    infer_feature_config_from_checkpoint,
    load_checkpoint,
)
from .metrics import (
    EvaluatedSample,
    StratifiedMetricsDict,
    compute_binary_ece_15bin,
    evaluate_predictions,
    evaluate_stratified,
)
from .models import TopoCrfModel
from .train import atomic_write_json, read_peak_rss_mib

_NUM_SUPERSTATES = len(TopoSuperstate)
_GOLDEN_RATIO = (math.sqrt(5.0) - 1.0) / 2.0


def _build_mask_luts() -> tuple[
    npt.NDArray[np.int8], npt.NDArray[np.int8], npt.NDArray[np.float32]
]:
    """Precomputes 8,192-entry exact-state and 9-superstate LUTs + [13, 9] collapse matrix."""
    n_masks = ALL_VALID_CRF_MASK + 1
    exact_lut = np.full((n_masks,), -1, dtype=np.int8)
    for s in range(NUM_CRF_STATES):
        exact_lut[1 << s] = s

    super_lut = np.full((n_masks,), -1, dtype=np.int8)
    for mask in range(1, n_masks):
        for g_idx, g_mask in enumerate(SUPERSTATE_STATE_MASKS):
            if (mask & g_mask) == mask:
                super_lut[mask] = g_idx
                break

    proj = np.zeros((NUM_CRF_STATES, _NUM_SUPERSTATES), dtype=np.float32)
    for g_idx, g_mask in enumerate(SUPERSTATE_STATE_MASKS):
        for s in range(NUM_CRF_STATES):
            if (g_mask >> s) & 1:
                proj[s, g_idx] = 1.0
    return exact_lut, super_lut, proj


_MASK_TO_EXACT_STATE, _MASK_TO_SUPERSTATE, _STATE_TO_SUPERSTATE_MAT = _build_mask_luts()


class CalibrationMetricSummaryDict(TypedDict):
    """Typed residue-level calibration statistics."""

    num_classes: int
    n_residues: int
    nll: float
    ece_15bin: float
    brier: float


class CalibrationFitResultDict(TypedDict):
    """Typed pre/post Gibbs temperature calibration receipt."""

    regime: str
    temperature: float
    hit_lower_bound: bool
    hit_upper_bound: bool
    crf_nll_pre_t1: float
    crf_nll_post_cal: float
    delta_crf_nll: float
    exact_13state_pre: CalibrationMetricSummaryDict
    exact_13state_post: CalibrationMetricSummaryDict
    superstate_9_pre: CalibrationMetricSummaryDict
    superstate_9_post: CalibrationMetricSummaryDict
    eval_calls: int


class FoldCheckpointMetaDict(TypedDict):
    """Typed per-fold checkpoint summary."""

    fold: int
    checkpoint: str
    best_epoch: int
    best_val_mean_macro_mcc: float
    ema_decay: float
    seed: int


class PerFoldAdvGuardDict(TypedDict):
    """Typed per-fold adversarial guard record."""

    fold: int
    globular_n: int
    fpr_unmasked_3d: float
    fpr_masked_nterm30_3d: float
    delta_fpr: float
    pass_le_0_005: bool


class PooledAdvGuardDict(TypedDict):
    """Typed pooled adversarial guard record."""

    globular_n: int
    fpr_unmasked_3d: float
    fpr_masked_nterm30_3d: float
    delta_fpr: float
    pass_le_0_005: bool
    per_fold: list[PerFoldAdvGuardDict]


class FoldMeanStdDict(TypedDict):
    """Typed summary of per-fold 4-regime mean MCCs."""

    values: list[float]
    mean: float
    std: float


CalibrationMode = Literal[
    "heldout_k5_averaged_ensemble",
    "oof_single_member_no_heldout_cal_split",
]


class BinaryCalibrationFitDict(TypedDict):
    """Typed pre/post binary sigmoid temperature calibration receipt for one LOC10/MemAssoc4 channel."""

    name: str
    temperature: float
    n_samples: int
    nll_pre_t1: float
    nll_post_cal: float
    ece_15bin_pre: float
    ece_15bin_post: float
    brier_pre: float
    brier_post: float


class Loc10MemAssocCalibrationRegimeDict(TypedDict):
    """Typed per-regime taxonomy-masked LOC10 (10) + MemAssoc4 (4) calibration receipt."""

    regime: str
    loc10_temperatures_f32: list[float]
    memassoc4_temperatures_f32: list[float]
    loc10_macro_ece_pre: float
    loc10_macro_ece_post: float
    memassoc4_macro_ece_pre: float
    memassoc4_macro_ece_post: float
    loc10_per_compartment: list[BinaryCalibrationFitDict]
    memassoc4_per_class: list[BinaryCalibrationFitDict]


class EnsembleOofReportDict(TypedDict):
    """Typed 5-fold OOF evaluation + 60-temperature calibration report."""

    arch: str
    in_channels: int
    feature_config: FeatureConfigDict
    dilations: list[int] | None
    use_latent_cs_crf: bool
    use_multiscale_stem: bool
    use_tax_crf_bias: bool
    use_loc10_head: bool
    bigru_hidden: int
    min_tm_duration_aa: int
    num_folds: int
    total_proteins: int
    total_clusters: int
    fold_protein_counts: list[int]
    fold_checkpoints: list[FoldCheckpointMetaDict]
    calibration_mode: CalibrationMode
    calibration_note: str
    temperatures_f32: list[float]
    loc10_temperatures_f32: list[list[float]]
    memassoc4_temperatures_f32: list[list[float]]
    loc10_calibration: dict[str, Loc10MemAssocCalibrationRegimeDict]
    untouched_folds_1_to_4_loc10_calibration: dict[str, Loc10MemAssocCalibrationRegimeDict]
    mean_macro_mcc_all: float
    mean_macro_mcc_curated: float
    mean_macro_mcc_gold_and_non_rule: float
    mean_macro_mcc_untouched_folds_1_to_4_all: float
    mean_macro_mcc_untouched_folds_1_to_4_curated: float
    mean_macro_mcc_untouched_folds_1_to_4_gold_and_non_rule: float
    per_fold_4regime_mean_mcc_all: FoldMeanStdDict
    per_fold_4regime_mean_mcc_curated: FoldMeanStdDict
    per_fold_4regime_mean_mcc_untouched_folds_1_to_4_all: FoldMeanStdDict
    per_fold_4regime_mean_mcc_untouched_folds_1_to_4_curated: FoldMeanStdDict
    monotonicity_all: MonotonicityReportDict
    monotonicity_curated: MonotonicityReportDict
    monotonicity_gold_and_non_rule: MonotonicityReportDict
    monotonicity_untouched_folds_1_to_4_all: MonotonicityReportDict
    monotonicity_untouched_folds_1_to_4_curated: MonotonicityReportDict
    monotonicity_untouched_folds_1_to_4_gold_and_non_rule: MonotonicityReportDict
    adversarial_nterm30_3d_guard: dict[str, PooledAdvGuardDict]
    diagnostic_no_slab_ch: StratifiedMetricsDict | None
    calibration: dict[str, CalibrationFitResultDict]
    oof_single_member_calibration: dict[str, CalibrationFitResultDict]
    untouched_folds_1_to_4_calibration: dict[str, CalibrationFitResultDict]
    per_fold_variance: dict[str, dict[str, dict[str, float]]]
    pooled_regimes: dict[str, StratifiedMetricsDict]
    untouched_folds_1_to_4_regimes: dict[str, StratifiedMetricsDict]
    per_fold_regimes: dict[str, list[StratifiedMetricsDict]]
    total_wall_secs: float
    peak_rss_mib: float


@dataclass(frozen=True, slots=True)
class CalibrationMetricSummary:
    """Exact residue-level calibration statistics (NLL, 15-bin ECE, canonical Brier 1950 in [0, 2])."""

    num_classes: int
    n_residues: int
    nll: float
    ece_15bin: float
    brier: float

    def to_dict(self) -> CalibrationMetricSummaryDict:
        return {
            "num_classes": self.num_classes,
            "n_residues": self.n_residues,
            "nll": self.nll,
            "ece_15bin": self.ece_15bin,
            "brier": self.brier,
        }


class StreamingCalibrationAccumulator:
    """O(1)-memory streaming accumulator for NLL, 15-bin equal-width ECE, and Brier (1950)."""

    def __init__(self, num_classes: int, num_bins: int = 15) -> None:
        if num_classes < 2 or num_bins < 1:
            raise ValueError("Invalid num_classes or num_bins")
        self.num_classes = num_classes
        self.num_bins = num_bins
        self.n_residues = 0
        self.nll_sum = 0.0
        self.brier_sum = 0.0
        self.bin_counts = np.zeros((num_bins,), dtype=np.int64)
        self.bin_conf_sum = np.zeros((num_bins,), dtype=np.float64)
        self.bin_acc_sum = np.zeros((num_bins,), dtype=np.float64)

    def update(
        self,
        probs: npt.NDArray[np.float32] | npt.NDArray[np.float64],
        targets: npt.NDArray[np.int64],
    ) -> None:
        """Accumulates a batch of simplex probabilities [M, C] and integer targets [M]."""
        m = int(targets.size)
        if m == 0:
            return
        if probs.ndim != 2 or probs.shape != (m, self.num_classes):
            raise ValueError(f"Expected probs shape ({m}, {self.num_classes}), got {probs.shape}")
        p64 = probs.astype(np.float64, copy=False)
        rows = np.arange(m, dtype=np.intp)
        true_p = p64[rows, targets]

        self.n_residues += m
        self.nll_sum += float(-np.log(np.maximum(true_p, 1.0e-12)).sum(dtype=np.float64))
        brier_vec = (p64 * p64).sum(axis=1) - 2.0 * true_p + 1.0
        self.brier_sum += float(brier_vec.sum(dtype=np.float64))

        pred = np.argmax(p64, axis=1)
        conf = p64[rows, pred]
        corr = (pred == targets).astype(np.float64)
        bin_idx = np.clip(
            np.ceil(conf * float(self.num_bins)).astype(np.int64) - 1, 0, self.num_bins - 1
        )

        self.bin_counts += np.bincount(bin_idx, minlength=self.num_bins)
        self.bin_conf_sum += np.bincount(bin_idx, weights=conf, minlength=self.num_bins)
        self.bin_acc_sum += np.bincount(bin_idx, weights=corr, minlength=self.num_bins)

    def finalize(self) -> CalibrationMetricSummary:
        if self.n_residues == 0:
            return CalibrationMetricSummary(
                num_classes=self.num_classes,
                n_residues=0,
                nll=0.0,
                ece_15bin=0.0,
                brier=0.0,
            )
        inv_n = 1.0 / float(self.n_residues)
        ece = float(np.abs(self.bin_acc_sum - self.bin_conf_sum).sum(dtype=np.float64) * inv_n)
        return CalibrationMetricSummary(
            num_classes=self.num_classes,
            n_residues=self.n_residues,
            nll=float(self.nll_sum * inv_n),
            ece_15bin=ece,
            brier=float(self.brier_sum * inv_n),
        )


@dataclass(frozen=True, slots=True)
class CalibrationFitResult:
    """Complete pre/post Gibbs temperature calibration receipt for one modality regime."""

    regime: str
    temperature: float
    hit_lower_bound: bool
    hit_upper_bound: bool
    crf_nll_pre_t1: float
    crf_nll_post_cal: float
    exact_13state_pre: CalibrationMetricSummary
    exact_13state_post: CalibrationMetricSummary
    superstate_9_pre: CalibrationMetricSummary
    superstate_9_post: CalibrationMetricSummary
    eval_calls: int

    def to_dict(self) -> CalibrationFitResultDict:
        return {
            "regime": self.regime,
            "temperature": self.temperature,
            "hit_lower_bound": self.hit_lower_bound,
            "hit_upper_bound": self.hit_upper_bound,
            "crf_nll_pre_t1": self.crf_nll_pre_t1,
            "crf_nll_post_cal": self.crf_nll_post_cal,
            "delta_crf_nll": self.crf_nll_post_cal - self.crf_nll_pre_t1,
            "exact_13state_pre": self.exact_13state_pre.to_dict(),
            "exact_13state_post": self.exact_13state_post.to_dict(),
            "superstate_9_pre": self.superstate_9_pre.to_dict(),
            "superstate_9_post": self.superstate_9_post.to_dict(),
            "eval_calls": self.eval_calls,
        }


@dataclass(frozen=True, slots=True)
class CachedFoldEmissions:
    """Flat CSR emission & label-mask cache supporting both 13-state and 23-state CRFs."""

    fold_idx: int
    emit_slab: npt.NDArray[np.float32]  # [total_fold_res, S] float32 (S = 13 or 23)
    label_mask_slab: npt.NDArray[np.uint16]  # [total_fold_res] uint16 (raw 13-state shard masks)
    res_offsets: npt.NDArray[np.int64]  # [N_fold + 1] int64
    seq_lens: npt.NDArray[np.int32]  # [N_fold] int32
    eval_batches: list[list[int]]
    nll_label_mask_slab: npt.NDArray[np.int32] | npt.NDArray[np.uint16] | None = None
    lineage_tax6: npt.NDArray[np.int64] | None = None

    @property
    def num_states(self) -> int:
        return int(self.emit_slab.shape[1])


@dataclass(frozen=True, slots=True)
class CachedFoldLocLogits:
    """Per-fold OOF logits & targets for taxonomy-masked LOC10 (10) + MemAssoc4 (4) calibration."""

    fold_idx: int
    loc10_logits: npt.NDArray[np.float32]  # [N, 10]
    loc10_targets: npt.NDArray[np.float32]  # [N, 10]
    loc10_mask: npt.NDArray[np.bool_]  # [N]
    lineage_tax6: npt.NDArray[np.int64]  # [N]
    mem4_logits: npt.NDArray[np.float32]  # [N, 4]
    mem4_targets: npt.NDArray[np.float32]  # [N, 4]
    mem4_mask: npt.NDArray[np.bool_]  # [N]


def _binary_nll_at_temp(
    logits: npt.NDArray[np.float64],
    targets: npt.NDArray[np.float64],
    temperature: float,
) -> float:
    scaled = logits / float(temperature)
    loss = np.maximum(scaled, 0.0) - targets * scaled + np.log1p(np.exp(-np.abs(scaled)))
    return float(np.mean(loss, dtype=np.float64))


def _sigmoid_f64(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    clipped = np.clip(x, -80.0, 80.0)
    return np.asarray(1.0 / (1.0 + np.exp(-clipped)), dtype=np.float64)


def fit_binary_temperature_1d(
    logits: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    targets: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    *,
    name: str,
    t_min: float = PVTOPO_TEMP_MIN,
    t_max: float = PVTOPO_TEMP_MAX,
    grid_points: int = 15,
    golden_iters: int = 16,
) -> BinaryCalibrationFitDict:
    """Fits exact 1D binary sigmoid temperature T in [t_min, t_max] minimizing NLL (0.0 fallback on empty)."""
    if t_min <= 0.0 or t_min >= t_max:
        raise ValueError(f"Invalid temperature bracket [{t_min}, {t_max}]")
    z = np.asarray(logits, dtype=np.float64)
    y = (np.asarray(targets, dtype=np.float64) > 0.5).astype(np.float64)
    n = int(z.size)
    if n == 0:
        return {
            "name": name,
            "temperature": 1.0,
            "n_samples": 0,
            "nll_pre_t1": 0.0,
            "nll_post_cal": 0.0,
            "ece_15bin_pre": 0.0,
            "ece_15bin_post": 0.0,
            "brier_pre": 0.0,
            "brier_post": 0.0,
        }

    cache: dict[float, float] = {}

    def eval_nll(t_val: float) -> float:
        key = round(float(t_val), 8)
        if key not in cache:
            cache[key] = _binary_nll_at_temp(z, y, key)
        return cache[key]

    grid = sorted(
        {float(t_min), 1.0, float(t_max)} | set(np.geomspace(t_min, t_max, grid_points).tolist())
    )
    vals = [eval_nll(t) for t in grid]
    nll_pre = eval_nll(1.0)
    best_idx = int(np.argmin(vals))
    a = grid[max(0, best_idx - 1)]
    b = grid[min(len(grid) - 1, best_idx + 1)]
    c = b - _GOLDEN_RATIO * (b - a)
    d = a + _GOLDEN_RATIO * (b - a)
    fc = eval_nll(c)
    fd = eval_nll(d)
    for _ in range(golden_iters):
        if fc <= fd:
            b, d, fd = d, c, fc
            c = b - _GOLDEN_RATIO * (b - a)
            fc = eval_nll(c)
        else:
            a, c, fc = c, d, fd
            d = a + _GOLDEN_RATIO * (b - a)
            fd = eval_nll(d)

    best_t, best_nll = min(cache.items(), key=lambda kv: kv[1])
    best_t = float(min(max(best_t, t_min), t_max))

    p_pre = _sigmoid_f64(z)
    p_post = _sigmoid_f64(z / best_t)
    return {
        "name": name,
        "temperature": best_t,
        "n_samples": n,
        "nll_pre_t1": nll_pre,
        "nll_post_cal": best_nll,
        "ece_15bin_pre": compute_binary_ece_15bin(y, p_pre),
        "ece_15bin_post": compute_binary_ece_15bin(y, p_post),
        "brier_pre": float(np.mean((p_pre - y) ** 2, dtype=np.float64)),
        "brier_post": float(np.mean((p_post - y) ** 2, dtype=np.float64)),
    }


def fit_loc10_memassoc_temperatures_on_oof(
    fold_loc_caches: Sequence[CachedFoldLocLogits],
    *,
    regime_name: str,
    t_min: float = PVTOPO_TEMP_MIN,
    t_max: float = PVTOPO_TEMP_MAX,
) -> Loc10MemAssocCalibrationRegimeDict:
    """Fits taxonomy-masked per-compartment LOC10 (10) & MemAssoc4 (4) temperatures on OOF logits.

    Strictly fits T_loc[c] ONLY on rows where has_loc10==True AND LOC10_TAX_MASK[tax6][c] == 1
    (INV-TOPO-V5-LOC10-MEMASSOC-HEAD-5).
    """
    if not fold_loc_caches:
        return {
            "regime": regime_name,
            "loc10_temperatures_f32": [1.0] * PVTOPO_NUM_LOC_CLASSES,
            "memassoc4_temperatures_f32": [1.0] * PVTOPO_NUM_MEM_ASSOC,
            "loc10_macro_ece_pre": 0.0,
            "loc10_macro_ece_post": 0.0,
            "memassoc4_macro_ece_pre": 0.0,
            "memassoc4_macro_ece_post": 0.0,
            "loc10_per_compartment": [
                fit_binary_temperature_1d(
                    np.empty(0, dtype=np.float32),
                    np.empty(0, dtype=np.float32),
                    name=SubcellularCompartment(c).display_name,
                )
                for c in range(PVTOPO_NUM_LOC_CLASSES)
            ],
            "memassoc4_per_class": [
                fit_binary_temperature_1d(
                    np.empty(0, dtype=np.float32),
                    np.empty(0, dtype=np.float32),
                    name=MembraneAssociationKind(m).display_name,
                )
                for m in range(PVTOPO_NUM_MEM_ASSOC)
            ],
        }

    loc_z = np.concatenate([c.loc10_logits for c in fold_loc_caches], axis=0)
    loc_y = np.concatenate([c.loc10_targets for c in fold_loc_caches], axis=0)
    loc_m = np.concatenate([c.loc10_mask for c in fold_loc_caches], axis=0)
    tax6 = np.concatenate([c.lineage_tax6 for c in fold_loc_caches], axis=0)
    mem_z = np.concatenate([c.mem4_logits for c in fold_loc_caches], axis=0)
    mem_y = np.concatenate([c.mem4_targets for c in fold_loc_caches], axis=0)
    mem_m = np.concatenate([c.mem4_mask for c in fold_loc_caches], axis=0)

    tax_lut = np.asarray(LOC10_TAX_MASK, dtype=np.bool_)
    valid_tax = tax_lut[tax6]  # [N, 10]

    loc_fits: list[BinaryCalibrationFitDict] = []
    loc_temps: list[float] = []
    loc_eces_pre: list[float] = []
    loc_eces_post: list[float] = []
    for c in range(PVTOPO_NUM_LOC_CLASSES):
        sel = loc_m & valid_tax[:, c]
        fit = fit_binary_temperature_1d(
            loc_z[sel, c],
            loc_y[sel, c],
            name=SubcellularCompartment(c).display_name,
            t_min=t_min,
            t_max=t_max,
        )
        loc_fits.append(fit)
        loc_temps.append(fit["temperature"])
        if fit["n_samples"] > 0:
            loc_eces_pre.append(fit["ece_15bin_pre"])
            loc_eces_post.append(fit["ece_15bin_post"])

    mem_fits: list[BinaryCalibrationFitDict] = []
    mem_temps: list[float] = []
    mem_eces_pre: list[float] = []
    mem_eces_post: list[float] = []
    for m in range(PVTOPO_NUM_MEM_ASSOC):
        fit = fit_binary_temperature_1d(
            mem_z[mem_m, m],
            mem_y[mem_m, m],
            name=MembraneAssociationKind(m).display_name,
            t_min=t_min,
            t_max=t_max,
        )
        mem_fits.append(fit)
        mem_temps.append(fit["temperature"])
        if fit["n_samples"] > 0:
            mem_eces_pre.append(fit["ece_15bin_pre"])
            mem_eces_post.append(fit["ece_15bin_post"])

    return {
        "regime": regime_name,
        "loc10_temperatures_f32": loc_temps,
        "memassoc4_temperatures_f32": mem_temps,
        "loc10_macro_ece_pre": float(np.mean(loc_eces_pre)) if loc_eces_pre else 0.0,
        "loc10_macro_ece_post": float(np.mean(loc_eces_post)) if loc_eces_post else 0.0,
        "memassoc4_macro_ece_pre": float(np.mean(mem_eces_pre)) if mem_eces_pre else 0.0,
        "memassoc4_macro_ece_post": float(np.mean(mem_eces_post)) if mem_eces_post else 0.0,
        "loc10_per_compartment": loc_fits,
        "memassoc4_per_class": mem_fits,
    }


def _build_local_batches(
    seq_lens: npt.NDArray[np.int32],
    *,
    max_tokens_per_batch: int = 16384,
    max_batch_size: int = 32,
) -> list[list[int]]:
    order = [int(i) for i in np.argsort(seq_lens, kind="stable").tolist()]
    batches: list[list[int]] = []
    curr: list[int] = []
    curr_max = 0
    for idx in order:
        slen = int(seq_lens[idx])
        next_max = max(curr_max, slen)
        if curr and (
            len(curr) + 1 > max_batch_size or (len(curr) + 1) * next_max > max_tokens_per_batch
        ):
            batches.append(curr)
            curr = [idx]
            curr_max = slen
        else:
            curr.append(idx)
            curr_max = next_max
    if curr:
        batches.append(curr)
    return batches


@torch.no_grad()
def _eval_pooled_crf_nll_with_crfs(
    crfs: Sequence[PartialLabelCrf],
    fold_caches: Sequence[CachedFoldEmissions],
    temperature: float,
) -> float:
    """Exact residue-weighted corpus partial-label CRF MLE (nats/res)."""
    total_nll = 0.0
    total_res = 0
    for cache in fold_caches:
        crf = crfs[cache.fold_idx]
        num_states = cache.num_states
        nll_slab = (
            cache.nll_label_mask_slab
            if cache.nll_label_mask_slab is not None
            else cache.label_mask_slab
        )
        for batch_indices in cache.eval_batches:
            bsz = len(batch_indices)
            lens = [int(cache.seq_lens[i]) for i in batch_indices]
            t_max = max(lens)
            emit_buf = np.zeros((bsz, t_max, num_states), dtype=np.float32)
            mask_buf = np.ones((bsz, t_max), dtype=np.int32)
            tax_buf = np.zeros((bsz,), dtype=np.int64)
            for b, idx in enumerate(batch_indices):
                s = int(cache.res_offsets[idx])
                e = int(cache.res_offsets[idx + 1])
                slen = e - s
                emit_buf[b, :slen, :] = cache.emit_slab[s:e]
                mask_buf[b, :slen] = nll_slab[s:e].astype(np.int32, copy=False)
                if cache.lineage_tax6 is not None:
                    tax_buf[b] = int(cache.lineage_tax6[idx])
            nll_vec = crf.per_sequence_nll_at_temperature(
                torch.from_numpy(emit_buf),
                torch.from_numpy(mask_buf),
                torch.tensor(lens, dtype=torch.int64),
                temperature=temperature,
                lineage_tax6=torch.from_numpy(tax_buf) if cache.lineage_tax6 is not None else None,
            )
            total_nll += float(nll_vec.sum(dtype=torch.float64).item())
            total_res += sum(lens)
    if total_res == 0:
        raise ValueError("Cannot evaluate OOF CRF NLL over 0 residues")
    return total_nll / float(total_res)


@torch.no_grad()
def _eval_residue_calibration_with_crfs(
    crfs: Sequence[PartialLabelCrf],
    fold_caches: Sequence[CachedFoldEmissions],
    temperature: float,
) -> tuple[CalibrationMetricSummary, CalibrationMetricSummary]:
    """Computes streaming exact-13-state and collapsed-9-superstate NLL, ECE, and Brier (1950).

    When the active CRF uses the 23-state Latent-CS grammar, collapses [B, T, 23] marginal
    posteriors surjectively via LATENT23_TO_CANON13 onto canonical [B, T, 13] prior to LUT updates.
    """
    acc_13 = StreamingCalibrationAccumulator(NUM_CRF_STATES)
    acc_9 = StreamingCalibrationAccumulator(_NUM_SUPERSTATES)

    for cache in fold_caches:
        crf = crfs[cache.fold_idx]
        num_states = cache.num_states
        for batch_indices in cache.eval_batches:
            bsz = len(batch_indices)
            lens = [int(cache.seq_lens[i]) for i in batch_indices]
            t_max = max(lens)
            emit_buf = np.zeros((bsz, t_max, num_states), dtype=np.float32)
            tax_buf = np.zeros((bsz,), dtype=np.int64)
            for b, idx in enumerate(batch_indices):
                s = int(cache.res_offsets[idx])
                e = int(cache.res_offsets[idx + 1])
                emit_buf[b, : e - s, :] = cache.emit_slab[s:e]
                if cache.lineage_tax6 is not None:
                    tax_buf[b] = int(cache.lineage_tax6[idx])

            post_raw, _ = crf.marginal_posteriors(
                torch.from_numpy(emit_buf),
                torch.tensor(lens, dtype=torch.int64),
                temperature=temperature,
                lineage_tax6=torch.from_numpy(tax_buf) if cache.lineage_tax6 is not None else None,
            )
            post_13 = collapse_marginals_to_canon13(post_raw, crf.grammar)
            post_np = post_13.cpu().numpy()

            flat_probs_list: list[npt.NDArray[np.float32]] = []
            flat_masks_list: list[npt.NDArray[np.uint16]] = []
            for b, idx in enumerate(batch_indices):
                s = int(cache.res_offsets[idx])
                e = int(cache.res_offsets[idx + 1])
                slen = e - s
                flat_probs_list.append(post_np[b, :slen, :])
                flat_masks_list.append(cache.label_mask_slab[s:e])
            probs = np.concatenate(flat_probs_list, axis=0)
            masks = np.concatenate(flat_masks_list, axis=0)

            exact_targets = _MASK_TO_EXACT_STATE[masks]
            exact_sel = exact_targets >= 0
            if bool(np.any(exact_sel)):
                acc_13.update(probs[exact_sel], exact_targets[exact_sel].astype(np.int64))

            super_targets = _MASK_TO_SUPERSTATE[masks]
            super_sel = super_targets >= 0
            if bool(np.any(super_sel)):
                super_probs = probs[super_sel] @ _STATE_TO_SUPERSTATE_MAT
                acc_9.update(super_probs, super_targets[super_sel].astype(np.int64))

    return acc_13.finalize(), acc_9.finalize()


def _fit_temperature_with_crfs(
    crfs: Sequence[PartialLabelCrf],
    fold_caches: Sequence[CachedFoldEmissions],
    *,
    regime_name: str,
    t_min: float = PVTOPO_TEMP_MIN,
    t_max: float = PVTOPO_TEMP_MAX,
    grid_points: int = 15,
    golden_iters: int = 14,
) -> CalibrationFitResult:
    if t_min <= 0.0 or t_min >= t_max:
        raise ValueError(f"Invalid temperature bracket [{t_min}, {t_max}]")
    cache_eval: dict[float, float] = {}

    def eval_nll(t_val: float) -> float:
        key = round(float(t_val), 8)
        if key not in cache_eval:
            cache_eval[key] = _eval_pooled_crf_nll_with_crfs(crfs, fold_caches, key)
        return cache_eval[key]

    grid = sorted(
        {float(t_min), 1.0, float(t_max)} | set(np.geomspace(t_min, t_max, grid_points).tolist())
    )
    vals = [eval_nll(t) for t in grid]
    nll_pre = eval_nll(1.0)

    best_idx = int(np.argmin(vals))
    a = grid[max(0, best_idx - 1)]
    b = grid[min(len(grid) - 1, best_idx + 1)]

    c = b - _GOLDEN_RATIO * (b - a)
    d = a + _GOLDEN_RATIO * (b - a)
    fc = eval_nll(c)
    fd = eval_nll(d)
    for _ in range(golden_iters):
        if fc <= fd:
            b, d, fd = d, c, fc
            c = b - _GOLDEN_RATIO * (b - a)
            fc = eval_nll(c)
        else:
            a, c, fc = c, d, fd
            d = a + _GOLDEN_RATIO * (b - a)
            fd = eval_nll(d)

    best_t, best_nll = min(cache_eval.items(), key=lambda kv: kv[1])
    best_t = float(min(max(best_t, t_min), t_max))

    exact_pre, super_pre = _eval_residue_calibration_with_crfs(crfs, fold_caches, 1.0)
    exact_post, super_post = _eval_residue_calibration_with_crfs(crfs, fold_caches, best_t)

    return CalibrationFitResult(
        regime=regime_name,
        temperature=best_t,
        hit_lower_bound=abs(best_t - t_min) <= 1.0e-4,
        hit_upper_bound=abs(best_t - t_max) <= 1.0e-4,
        crf_nll_pre_t1=nll_pre,
        crf_nll_post_cal=best_nll,
        exact_13state_pre=exact_pre,
        exact_13state_post=exact_post,
        superstate_9_pre=super_pre,
        superstate_9_post=super_post,
        eval_calls=len(cache_eval),
    )


@torch.no_grad()
def evaluate_residue_calibration_on_caches(
    fold_models: Sequence[TopoCrfModel],
    fold_caches: Sequence[CachedFoldEmissions],
    temperature: float,
) -> tuple[CalibrationMetricSummary, CalibrationMetricSummary]:
    """Computes streaming exact-13-state and collapsed-9-superstate NLL, ECE, and Brier (1950)."""
    return _eval_residue_calibration_with_crfs(
        [m.crf for m in fold_models], fold_caches, temperature
    )


def fit_temperature_on_oof_caches(
    fold_models: Sequence[TopoCrfModel],
    fold_caches: Sequence[CachedFoldEmissions],
    *,
    regime_name: str,
    t_min: float = PVTOPO_TEMP_MIN,
    t_max: float = PVTOPO_TEMP_MAX,
    grid_points: int = 15,
    golden_iters: int = 14,
) -> CalibrationFitResult:
    """Fits per-regime Gibbs temperature T in [t_min, t_max] by minimizing exact OOF CRF MLE NLL."""
    return _fit_temperature_with_crfs(
        [m.crf for m in fold_models],
        fold_caches,
        regime_name=regime_name,
        t_min=t_min,
        t_max=t_max,
        grid_points=grid_points,
        golden_iters=golden_iters,
    )


@torch.no_grad()
def build_averaged_ensemble_crf(fold_models: Sequence[TopoCrfModel]) -> PartialLabelCrf:
    """Constructs the exact K-member averaged CRF potential module matching production inference."""
    if not fold_models:
        raise ValueError("Cannot average CRF potentials across 0 models")
    ref_crf = fold_models[0].crf
    for idx, m in enumerate(fold_models[1:], start=1):
        if m.crf.grammar != ref_crf.grammar:
            raise ValueError(f"Ensemble member {idx} grammar disagrees with member 0")
        if m.crf.min_tm_duration_aa != ref_crf.min_tm_duration_aa:
            raise ValueError(f"Ensemble member {idx} min_tm_duration_aa disagrees with member 0")
    avg_crf = PartialLabelCrf(
        ref_crf.grammar,
        min_tm_duration_aa=ref_crf.min_tm_duration_aa,
        use_tax_crf_bias=ref_crf.use_tax_crf_bias,
    )
    inv_k = 1.0 / float(len(fold_models))
    start_sum = torch.zeros_like(ref_crf.start_scores, dtype=torch.float32)
    end_sum = torch.zeros_like(ref_crf.end_scores, dtype=torch.float32)
    trans_sum = torch.zeros_like(ref_crf.transitions, dtype=torch.float32)
    tax_bias_sum = (
        torch.zeros_like(ref_crf.tax_crf_bias, dtype=torch.float32)
        if ref_crf.tax_crf_bias is not None
        else None
    )
    for m in fold_models:
        start_sum.add_(m.crf.start_scores.detach().to(torch.float32))
        end_sum.add_(m.crf.end_scores.detach().to(torch.float32))
        trans_sum.add_(m.crf.transitions.detach().to(torch.float32))
        if tax_bias_sum is not None and m.crf.tax_crf_bias is not None:
            tax_bias_sum.add_(m.crf.tax_crf_bias.detach().to(torch.float32))
    avg_crf.start_scores.copy_(start_sum * inv_k)
    avg_crf.end_scores.copy_(end_sum * inv_k)
    avg_crf.transitions.copy_(trans_sum * inv_k)
    if tax_bias_sum is not None and avg_crf.tax_crf_bias is not None:
        avg_crf.tax_crf_bias.copy_(tax_bias_sum * inv_k)
    return avg_crf


@torch.no_grad()
def fit_ensemble_temperature_on_averaged_logits(
    fold_models: Sequence[TopoCrfModel],
    corpus: TopoShardCorpus,
    cal_refs: list[ProteinIndexRef],
    *,
    regime: ModalityRegime,
    feature_cfg: FeatureConfig = DEFAULT_FEATURE_CONFIG,
    t_min: float = PVTOPO_TEMP_MIN,
    t_max: float = PVTOPO_TEMP_MAX,
    max_tokens_per_batch: int = 16384,
) -> CalibrationFitResult:
    """Fits true K-member ensemble Gibbs temperature T* over averaged ensemble logits & averaged CRF potentials.

    MUST ONLY be invoked on a disjoint held-out calibration split where all K members are 100% unseen (INV-B7).
    """
    if not fold_models:
        raise ValueError("fold_models must be non-empty")
    topo_cal_refs = [r for r in cal_refs if r.has_topology_crf]
    if not topo_cal_refs:
        raise ValueError(
            "cal_refs contains zero topology-labeled CRF rows (HAS_TOPOLOGY_CRF_LABEL == 1)"
        )
    for m in fold_models:
        m.eval()

    avg_crf = build_averaged_ensemble_crf(fold_models)
    grammar = avg_crf.grammar
    num_states = grammar.num_states
    d_min = avg_crf.min_tm_duration_aa
    inv_k = 1.0 / float(len(fold_models))

    n_prot = len(topo_cal_refs)
    total_res = sum(r.seq_len for r in topo_cal_refs)
    emit_slab = np.empty((total_res, num_states), dtype=np.float32)
    mask_slab = np.empty((total_res,), dtype=np.uint16)
    nll_mask_slab = np.empty((total_res,), dtype=np.int32)
    res_offsets = np.empty((n_prot + 1,), dtype=np.int64)
    seq_lens = np.empty((n_prot,), dtype=np.int32)
    cal_tax6 = np.empty((n_prot,), dtype=np.int64)

    batches = make_eval_batches(
        topo_cal_refs, max_tokens_per_batch=max_tokens_per_batch, max_batch_size=32
    )
    prot_cursor = 0
    res_cursor = 0
    res_offsets[0] = 0

    for batch_refs in batches:
        batch = collate_protein_batch(
            corpus,
            batch_refs,
            regime=regime,
            feature_cfg=feature_cfg,
            active_grammar=grammar,
            min_tm_duration_aa=d_min,
        )
        emit_sum: torch.Tensor | None = None
        for m in fold_models:
            em = m.emit(batch.features, batch.lengths).to(torch.float32)
            emit_sum = em if emit_sum is None else (emit_sum + em)
        assert emit_sum is not None
        emit_bar_np = (emit_sum * inv_k).cpu().numpy()

        for b, ref in enumerate(batch.refs):
            slen = ref.seq_len
            _, lmask, _, _, _ = corpus.slice_protein_views(ref)
            lmask_copy = lmask.copy()
            nll_mask = prepare_nll_label_masks(
                lmask_copy,
                primary_class=ref.primary_class,
                cleavage_pos=ref.cleavage_pos,
                presence_flags=ref.presence_flags,
                grammar=grammar,
                min_tm_duration_aa=d_min,
            )
            emit_slab[res_cursor : res_cursor + slen, :] = emit_bar_np[b, :slen, :]
            mask_slab[res_cursor : res_cursor + slen] = lmask_copy
            nll_mask_slab[res_cursor : res_cursor + slen] = nll_mask
            cal_tax6[prot_cursor] = ref.lineage_tax6
            res_cursor += slen
            prot_cursor += 1
            res_offsets[prot_cursor] = res_cursor
            seq_lens[prot_cursor - 1] = slen

    assert prot_cursor == n_prot and res_cursor == total_res
    cache = CachedFoldEmissions(
        fold_idx=0,
        emit_slab=emit_slab,
        label_mask_slab=mask_slab,
        res_offsets=res_offsets,
        seq_lens=seq_lens,
        eval_batches=_build_local_batches(seq_lens, max_tokens_per_batch=max_tokens_per_batch),
        nll_label_mask_slab=nll_mask_slab,
        lineage_tax6=cal_tax6,
    )
    return _fit_temperature_with_crfs(
        [avg_crf],
        [cache],
        regime_name=regime.value,
        t_min=t_min,
        t_max=t_max,
    )


@torch.no_grad()
def _collect_fold_oof_emissions_and_samples(
    model: TopoCrfModel,
    corpus: TopoShardCorpus,
    val_refs: list[ProteinIndexRef],
    *,
    fold_idx: int,
    regime: ModalityRegime,
    feature_cfg: FeatureConfig = DEFAULT_FEATURE_CONFIG,
    mask_slab_channels: bool = False,
    max_tokens_per_batch: int = 16384,
    use_state18_decode: bool = False,
) -> tuple[list[EvaluatedSample], CachedFoldEmissions, CachedFoldLocLogits | None]:
    model.eval()
    grammar = model.crf.grammar
    num_states = grammar.num_states
    d_min = model.min_tm_duration_aa

    topo_refs = [r for r in val_refs if r.has_topology_crf]
    n_topo = len(topo_refs)
    total_res = sum(r.seq_len for r in topo_refs)
    emit_slab = np.empty((total_res, num_states), dtype=np.float32)
    mask_slab = np.empty((total_res,), dtype=np.uint16)
    nll_mask_slab = np.empty((total_res,), dtype=np.int32)
    res_offsets = np.empty((n_topo + 1,), dtype=np.int64)
    seq_lens = np.empty((n_topo,), dtype=np.int32)
    topo_tax6 = np.empty((n_topo,), dtype=np.int64)

    n_all = len(val_refs)
    collect_loc = model.use_loc10_head
    loc_z_arr = np.zeros((n_all, PVTOPO_NUM_LOC_CLASSES), dtype=np.float32)
    loc_y_arr = np.zeros((n_all, PVTOPO_NUM_LOC_CLASSES), dtype=np.float32)
    loc_m_arr = np.zeros((n_all,), dtype=np.bool_)
    all_tax6 = np.zeros((n_all,), dtype=np.int64)
    mem_z_arr = np.zeros((n_all, PVTOPO_NUM_MEM_ASSOC), dtype=np.float32)
    mem_y_arr = np.zeros((n_all, PVTOPO_NUM_MEM_ASSOC), dtype=np.float32)
    mem_m_arr = np.zeros((n_all,), dtype=np.bool_)

    batches = make_eval_batches(val_refs, max_tokens_per_batch=max_tokens_per_batch, max_batch_size=32)
    samples: list[EvaluatedSample] = []
    prot_cursor = 0
    res_cursor = 0
    all_cursor = 0
    res_offsets[0] = 0

    for batch_refs in batches:
        batch = collate_protein_batch(
            corpus,
            batch_refs,
            regime=regime,
            feature_cfg=feature_cfg,
            mask_slab_channels=mask_slab_channels,
            active_grammar=grammar,
            min_tm_duration_aa=d_min,
        )
        if collect_loc:
            emissions, _, _, loc_out = model.forward_trunk_and_heads(
                batch.features, batch.lengths, batch.lineage_tax6, compute_aux=False
            )
            emissions = emissions.to(torch.float32)
            assert loc_out is not None
            bsz = len(batch.refs)
            loc_z_arr[all_cursor : all_cursor + bsz] = loc_out.loc10_logits.cpu().numpy()
            loc_y_arr[all_cursor : all_cursor + bsz] = batch.loc10_targets.cpu().numpy()
            loc_m_arr[all_cursor : all_cursor + bsz] = batch.loc10_loss_mask.cpu().numpy()
            all_tax6[all_cursor : all_cursor + bsz] = batch.lineage_tax6.cpu().numpy()
            mem_z_arr[all_cursor : all_cursor + bsz] = loc_out.mem_assoc4_logits.cpu().numpy()
            mem_y_arr[all_cursor : all_cursor + bsz] = batch.mem_assoc4_targets.cpu().numpy()
            mem_m_arr[all_cursor : all_cursor + bsz] = batch.mem_assoc4_loss_mask.cpu().numpy()
            all_cursor += bsz
        else:
            emissions = model.emit(batch.features, batch.lengths).to(torch.float32)

        topo_idx = batch.has_topology_crf.nonzero(as_tuple=False).flatten()
        if topo_idx.numel() == 0:
            continue
        t_topo = int(batch.lengths[topo_idx].max().item())
        em_topo = emissions[topo_idx, :t_topo]
        len_topo = batch.lengths[topo_idx]
        tax_topo = batch.lineage_tax6[topo_idx]
        if use_state18_decode and grammar.is_latent23:
            paths, _, _, _ = model.crf.posterior_viterbi_decode_state18(
                em_topo, len_topo, lineage_tax6=tax_topo
            )
        else:
            paths = model.crf.viterbi_decode_canon13(em_topo, len_topo, lineage_tax6=tax_topo)
        emit_np = em_topo.cpu().numpy()
        topo_idx_list = [int(i) for i in topo_idx.tolist()]

        for local_b, (orig_b, path) in enumerate(zip(topo_idx_list, paths, strict=True)):
            ref = batch.refs[orig_b]
            slen = ref.seq_len
            aa_u8, lmask, _, _, _ = corpus.slice_protein_views(ref)
            lmask_copy = lmask.copy()
            nll_mask = prepare_nll_label_masks(
                lmask_copy,
                primary_class=ref.primary_class,
                cleavage_pos=ref.cleavage_pos,
                presence_flags=ref.presence_flags,
                grammar=grammar,
                min_tm_duration_aa=d_min,
            )
            emit_slab[res_cursor : res_cursor + slen, :] = emit_np[local_b, :slen, :]
            mask_slab[res_cursor : res_cursor + slen] = lmask_copy
            nll_mask_slab[res_cursor : res_cursor + slen] = nll_mask
            topo_tax6[prot_cursor] = ref.lineage_tax6
            res_cursor += slen
            prot_cursor += 1
            res_offsets[prot_cursor] = res_cursor
            seq_lens[prot_cursor - 1] = slen
            samples.append(
                EvaluatedSample(
                    ref=ref, label_masks=lmask_copy, pred_path=path, aa_u8=aa_u8.copy()
                )
            )

    assert prot_cursor == n_topo and res_cursor == total_res
    cache = CachedFoldEmissions(
        fold_idx=fold_idx,
        emit_slab=emit_slab,
        label_mask_slab=mask_slab,
        res_offsets=res_offsets,
        seq_lens=seq_lens,
        eval_batches=_build_local_batches(seq_lens, max_tokens_per_batch=max_tokens_per_batch),
        nll_label_mask_slab=nll_mask_slab,
        lineage_tax6=topo_tax6,
    )
    loc_cache: CachedFoldLocLogits | None = (
        CachedFoldLocLogits(
            fold_idx=fold_idx,
            loc10_logits=loc_z_arr[:all_cursor],
            loc10_targets=loc_y_arr[:all_cursor],
            loc10_mask=loc_m_arr[:all_cursor],
            lineage_tax6=all_tax6[:all_cursor],
            mem4_logits=mem_z_arr[:all_cursor],
            mem4_targets=mem_y_arr[:all_cursor],
            mem4_mask=mem_m_arr[:all_cursor],
        )
        if collect_loc
        else None
    )
    return samples, cache, loc_cache


def _summarize_per_fold_variance(
    per_fold_strat: list[StratifiedMetricsDict],
) -> dict[str, dict[str, float]]:
    def stats(values: list[float]) -> dict[str, float]:
        arr = np.asarray(values, dtype=np.float64)
        return {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=0)),
            "min": float(arr.min()),
            "max": float(arr.max()),
        }

    return {
        "macro_mcc_all": stats([float(f["all"]["macro_mcc"]) for f in per_fold_strat]),
        "macro_mcc_curated": stats([float(f["swissprot_curated"]["macro_mcc"]) for f in per_fold_strat]),
        "macro_mcc_gold_and_non_rule": stats(
            [float(f["gold_and_non_rule"]["macro_mcc"]) for f in per_fold_strat]
        ),
        "alpha_tm_seg_f1": stats([float(f["all"]["segments"]["AlphaTM"]["f1"]) for f in per_fold_strat]),
        "beta_omp_seg_f1": stats([float(f["all"]["segments"]["BetaOMP"]["f1"]) for f in per_fold_strat]),
        "oriented_topo_dom_acc": stats(
            [float(f["all"]["oriented_topo_dom"]["residue_accuracy"]) for f in per_fold_strat]
        ),
        "cleavage_site_exact_match": stats(
            [float(f["all"]["cleavage_site_exact_match"]) for f in per_fold_strat]
        ),
        "cleavage_site_pm1_match": stats(
            [float(f["all"]["cleavage_site_pm1_match"]) for f in per_fold_strat]
        ),
        "wt_spase_i_false_block_rate": stats(
            [float(f["all"]["wt_spase_i_false_block_rate"]) for f in per_fold_strat]
        ),
        "globular_fpr": stats([float(f["all"]["globular_fpr"]) for f in per_fold_strat]),
    }


@torch.no_grad()
def _decode_adversarial_fold(
    model: TopoCrfModel,
    corpus: TopoShardCorpus,
    glob_refs: list[ProteinIndexRef],
    *,
    regime: ModalityRegime,
    feature_cfg: FeatureConfig = DEFAULT_FEATURE_CONFIG,
    mask_aa: int = 30,
    use_state18_decode: bool = False,
) -> list[EvaluatedSample]:
    model.eval()
    batches = make_eval_batches(glob_refs, max_tokens_per_batch=16384, max_batch_size=32)
    samples: list[EvaluatedSample] = []
    for batch_refs in batches:
        batch = collate_protein_batch(
            corpus,
            batch_refs,
            regime=regime,
            feature_cfg=feature_cfg,
            adversarial_mask_nterm_3d_aa=mask_aa,
            active_grammar=model.crf.grammar,
            min_tm_duration_aa=model.min_tm_duration_aa,
        )
        emissions = model.emit(batch.features, batch.lengths).to(torch.float32)
        if use_state18_decode and model.use_latent_cs_crf:
            paths, _, _, _ = model.crf.posterior_viterbi_decode_state18(
                emissions, batch.lengths, lineage_tax6=batch.lineage_tax6
            )
        else:
            paths = model.crf.viterbi_decode_canon13(
                emissions, batch.lengths, lineage_tax6=batch.lineage_tax6
            )
        for ref, path in zip(batch.refs, paths, strict=True):
            aa_u8, lmask, _, _, _ = corpus.slice_protein_views(ref)
            samples.append(
                EvaluatedSample(
                    ref=ref, label_masks=lmask.copy(), pred_path=path, aa_u8=aa_u8.copy()
                )
            )
    return samples


def _assert_disjoint_calibration_corpus(
    train_corpus: TopoShardCorpus,
    cal_corpus: TopoShardCorpus,
) -> None:
    """Fail-closed anti-leakage guard verifying 0 seq_hash64 and 0 cluster_key overlap with cal split."""
    train_hashes = {r.seq_hash64 for r in train_corpus.refs}
    cal_hashes = {r.seq_hash64 for r in cal_corpus.refs}
    h_ov = train_hashes & cal_hashes
    if h_ov:
        raise ValueError(
            f"Calibration split leakage detected: {len(h_ov)} seq_hash64 overlap with training corpus"
        )
    train_clusters = {r.cluster_key for r in train_corpus.refs}
    cal_clusters = {r.cluster_key for r in cal_corpus.refs}
    c_ov = train_clusters & cal_clusters
    if c_ov:
        raise ValueError(
            f"Calibration split leakage detected: {len(c_ov)} cluster_key overlap with training corpus"
        )


def evaluate_5fold_oof(
    fold_checkpoints: Sequence[Path],
    shards_dir: Path,
    *,
    cal_shards_dir: Path | None = None,
    threads: int = 6,
    verify_sha256: bool = True,
    recompute_transitive_folds: bool | None = None,
) -> EnsembleOofReportDict:
    """Runs pooled 5-fold + untouched Folds 1-4 OOF evaluation & leakage-free Gibbs temperature calibration."""
    if len(fold_checkpoints) != NUM_CV_FOLDS:
        raise ValueError(f"Expected {NUM_CV_FOLDS} fold checkpoints, got {len(fold_checkpoints)}")

    t0_total = time.perf_counter()
    torch.set_num_threads(threads)

    fold_models: list[TopoCrfModel] = []
    fold_meta: list[FoldCheckpointMetaDict] = []
    ref_arch: ArchKind | None = None
    ref_grammar: CrfGrammar | None = None
    ref_feature_cfg: FeatureConfig | None = None
    ref_in_channels: int | None = None
    ref_dilations: tuple[int, ...] | None = None
    ref_min_tm_duration_aa: int | None = None
    ref_multiscale_stem: bool | None = None
    ref_use_tax_crf_bias: bool | None = None
    ref_use_loc10_head: bool | None = None
    ref_bigru_hidden: int | None = None
    ref_loc_head_bottleneck: int | None = None
    ref_use_loc_global_ctx: bool | None = None
    ref_use_state18_decode: bool | None = None
    seen_folds: set[int] = set()

    for expected_fold, ckpt_path in enumerate(fold_checkpoints):
        model, raw = load_checkpoint(Path(ckpt_path))
        cfg_raw = raw.get("config", {})
        ckpt_fold = int(
            cfg_raw.get("val_fold", expected_fold) if isinstance(cfg_raw, Mapping) else expected_fold
        )
        if ckpt_fold != expected_fold:
            raise ValueError(
                f"Checkpoint {ckpt_path} has val_fold={ckpt_fold}, expected fold {expected_fold}"
            )
        if ckpt_fold in seen_folds:
            raise ValueError(f"Duplicate val_fold={ckpt_fold} in fold checkpoints")
        seen_folds.add(ckpt_fold)
        ckpt_feature_cfg = infer_feature_config_from_checkpoint(raw)
        ckpt_use_state18 = bool(
            raw.get("use_state18_decode", model.use_loc10_head and model.crf.grammar.is_latent23)
        )
        if ref_grammar is None:
            ref_arch = model.arch
            ref_grammar = model.crf.grammar
            ref_feature_cfg = ckpt_feature_cfg
            ref_in_channels = model.in_channels
            ref_dilations = model.dilations
            ref_min_tm_duration_aa = model.min_tm_duration_aa
            ref_multiscale_stem = model.use_multiscale_stem
            ref_use_tax_crf_bias = model.use_tax_crf_bias
            ref_use_loc10_head = model.use_loc10_head
            ref_bigru_hidden = model.bigru_hidden
            ref_loc_head_bottleneck = model.loc_head_bottleneck
            ref_use_loc_global_ctx = model.use_loc_global_ctx
            ref_use_state18_decode = ckpt_use_state18
        else:
            if model.arch is not ref_arch:
                raise ValueError(f"Fold {expected_fold} arch {model.arch} disagrees with fold 0 {ref_arch}")
            if model.crf.grammar != ref_grammar:
                raise ValueError(f"Fold {expected_fold} grammar disagrees with fold 0")
            if ckpt_feature_cfg != ref_feature_cfg:
                raise ValueError(
                    f"Fold {expected_fold} feature_config {ckpt_feature_cfg} disagrees with fold 0 {ref_feature_cfg}"
                )
            if model.in_channels != ref_in_channels:
                raise ValueError(
                    f"Fold {expected_fold} in_channels {model.in_channels} disagrees with fold 0 {ref_in_channels}"
                )
            if model.dilations != ref_dilations:
                raise ValueError(
                    f"Fold {expected_fold} dilations {model.dilations} disagrees with fold 0 {ref_dilations}"
                )
            if model.min_tm_duration_aa != ref_min_tm_duration_aa:
                raise ValueError(
                    f"Fold {expected_fold} min_tm_duration_aa {model.min_tm_duration_aa} "
                    f"disagrees with fold 0 {ref_min_tm_duration_aa}"
                )
            if model.use_multiscale_stem != ref_multiscale_stem:
                raise ValueError(
                    f"Fold {expected_fold} use_multiscale_stem disagrees with fold 0"
                )
            if model.use_tax_crf_bias != ref_use_tax_crf_bias:
                raise ValueError(
                    f"Fold {expected_fold} use_tax_crf_bias disagrees with fold 0"
                )
            if model.use_loc10_head != ref_use_loc10_head:
                raise ValueError(
                    f"Fold {expected_fold} use_loc10_head disagrees with fold 0"
                )
            if model.bigru_hidden != ref_bigru_hidden:
                raise ValueError(
                    f"Fold {expected_fold} bigru_hidden {model.bigru_hidden} "
                    f"disagrees with fold 0 {ref_bigru_hidden}"
                )
            if model.loc_head_bottleneck != ref_loc_head_bottleneck:
                raise ValueError(
                    f"Fold {expected_fold} loc_head_bottleneck {model.loc_head_bottleneck} "
                    f"disagrees with fold 0 {ref_loc_head_bottleneck}"
                )
            if model.use_loc_global_ctx != ref_use_loc_global_ctx:
                raise ValueError(
                    f"Fold {expected_fold} use_loc_global_ctx disagrees with fold 0"
                )
            if ckpt_use_state18 != ref_use_state18_decode:
                raise ValueError(
                    f"Fold {expected_fold} use_state18_decode disagrees with fold 0"
                )
        fold_models.append(model)
        fold_meta.append(
            {
                "fold": expected_fold,
                "checkpoint": str(ckpt_path),
                "best_epoch": int(raw.get("best_epoch", -1)),
                "best_val_mean_macro_mcc": float(raw.get("best_val_mean_macro_mcc", 0.0)),
                "ema_decay": float(raw.get("ema_decay", 0.0)),
                "seed": int(cfg_raw.get("seed", -1) if isinstance(cfg_raw, Mapping) else -1),
            }
        )

    assert ref_arch is not None
    assert ref_grammar is not None
    assert ref_feature_cfg is not None
    assert ref_in_channels is not None
    assert ref_min_tm_duration_aa is not None
    assert ref_multiscale_stem is not None

    eval_grammar = CrfGrammar.canonical()

    with TopoShardCorpus(shards_dir, verify_sha256=verify_sha256) as corpus:
        resolved_dim, effective_s3d, *_ = ref_feature_cfg.resolve_for_shard_channels(
            corpus.struct3d_channels, format_version=corpus.format_version
        )
        if resolved_dim != ref_in_channels:
            raise ValueError(
                f"Checkpoint in_channels ({ref_in_channels}) mismatches resolved FeatureConfig "
                f"dimension ({resolved_dim}) for shard struct3d_channels={corpus.struct3d_channels}"
            )
        fold_val_refs: list[list[ProteinIndexRef]] = []
        covered_ids: set[tuple[int, int]] = set()
        unique_clusters: set[tuple[int, int]] = set()
        for f in range(NUM_CV_FOLDS):
            _, val_refs = corpus.split_train_val(
                val_fold=f,
                recompute_transitive_folds=recompute_transitive_folds,
            )
            fold_val_refs.append(val_refs)
            for r in val_refs:
                key = (r.shard_idx, r.rec_idx)
                if key in covered_ids:
                    raise ValueError(f"Duplicate protein {key} across OOF folds")
                covered_ids.add(key)
                unique_clusters.add(r.cluster_key)

        if len(covered_ids) != len(corpus.refs):
            raise ValueError(
                f"OOF fold union covers {len(covered_ids)} proteins != corpus {len(corpus.refs)}"
            )

        cal_corpus_ctx: TopoShardCorpus | None = None
        if cal_shards_dir is not None:
            cal_corpus_ctx = TopoShardCorpus(cal_shards_dir, verify_sha256=verify_sha256)
            try:
                _assert_disjoint_calibration_corpus(corpus, cal_corpus_ctx)
                cal_dim, *_ = ref_feature_cfg.resolve_for_shard_channels(
                    cal_corpus_ctx.struct3d_channels, format_version=cal_corpus_ctx.format_version
                )
                if cal_dim != ref_in_channels:
                    raise ValueError(
                        f"Calibration corpus FeatureConfig dim ({cal_dim}) mismatches checkpoint "
                        f"in_channels ({ref_in_channels})"
                    )
            except Exception:
                cal_corpus_ctx.close()
                raise

        try:
            pooled_regimes: dict[str, StratifiedMetricsDict] = {}
            untouched_regimes: dict[str, StratifiedMetricsDict] = {}
            per_fold_by_regime: dict[str, list[StratifiedMetricsDict]] = {}
            per_fold_variance: dict[str, dict[str, dict[str, float]]] = {}
            oof_single_cal_by_regime: dict[str, CalibrationFitResultDict] = {}
            untouched_cal_by_regime: dict[str, CalibrationFitResultDict] = {}
            exported_cal_by_regime: dict[str, CalibrationFitResultDict] = {}
            temperatures_f32: list[float] = []
            loc10_temperatures_f32: list[list[float]] = []
            memassoc4_temperatures_f32: list[list[float]] = []
            loc10_cal_by_regime: dict[str, Loc10MemAssocCalibrationRegimeDict] = {}
            untouched_loc10_cal_by_regime: dict[str, Loc10MemAssocCalibrationRegimeDict] = {}
            use_state18 = bool(ref_use_state18_decode) and ref_grammar.is_latent23

            for regime in ModalityRegime:
                t_reg = time.perf_counter()
                pooled_samples: list[EvaluatedSample] = []
                untouched_samples: list[EvaluatedSample] = []
                fold_caches: list[CachedFoldEmissions] = []
                fold_loc_caches: list[CachedFoldLocLogits] = []
                fold_strats: list[StratifiedMetricsDict] = []

                for f in range(NUM_CV_FOLDS):
                    f_samples, f_cache, f_loc_cache = _collect_fold_oof_emissions_and_samples(
                        fold_models[f],
                        corpus,
                        fold_val_refs[f],
                        fold_idx=f,
                        regime=regime,
                        feature_cfg=ref_feature_cfg,
                        use_state18_decode=use_state18,
                    )
                    fold_strats.append(evaluate_stratified(f_samples, eval_grammar))
                    pooled_samples.extend(f_samples)
                    if f >= 1:
                        untouched_samples.extend(f_samples)
                    fold_caches.append(f_cache)
                    if f_loc_cache is not None:
                        fold_loc_caches.append(f_loc_cache)

                pooled_regimes[regime.value] = evaluate_stratified(pooled_samples, eval_grammar)
                untouched_regimes[regime.value] = evaluate_stratified(untouched_samples, eval_grammar)
                per_fold_by_regime[regime.value] = fold_strats
                per_fold_variance[regime.value] = _summarize_per_fold_variance(fold_strats)

                oof_cal_res = fit_temperature_on_oof_caches(
                    fold_models,
                    fold_caches,
                    regime_name=regime.value,
                )
                oof_single_cal_by_regime[regime.value] = oof_cal_res.to_dict()

                untouched_caches = [c for c in fold_caches if c.fold_idx >= 1]
                untouched_cal_res = fit_temperature_on_oof_caches(
                    fold_models,
                    untouched_caches,
                    regime_name=regime.value,
                )
                untouched_cal_by_regime[regime.value] = untouched_cal_res.to_dict()

                loc_cal_res = fit_loc10_memassoc_temperatures_on_oof(
                    fold_loc_caches,
                    regime_name=regime.value,
                )
                loc10_cal_by_regime[regime.value] = loc_cal_res
                loc10_temperatures_f32.append(loc_cal_res["loc10_temperatures_f32"])
                memassoc4_temperatures_f32.append(loc_cal_res["memassoc4_temperatures_f32"])
                untouched_loc10_cal_by_regime[regime.value] = (
                    fit_loc10_memassoc_temperatures_on_oof(
                        [c for c in fold_loc_caches if c.fold_idx >= 1],
                        regime_name=regime.value,
                    )
                )

                if cal_corpus_ctx is not None:
                    ens_cal_res = fit_ensemble_temperature_on_averaged_logits(
                        fold_models,
                        cal_corpus_ctx,
                        cal_corpus_ctx.refs,
                        regime=regime,
                        feature_cfg=ref_feature_cfg,
                    )
                    exported_cal_by_regime[regime.value] = ens_cal_res.to_dict()
                    temperatures_f32.append(ens_cal_res.temperature)
                    shown_cal = ens_cal_res
                else:
                    exported_cal_by_regime[regime.value] = oof_cal_res.to_dict()
                    temperatures_f32.append(oof_cal_res.temperature)
                    shown_cal = oof_cal_res

                del fold_caches
                del fold_loc_caches
                del pooled_samples
                del untouched_samples
                print(
                    f"[OOF {regime.value:9s}] pooled_mcc={pooled_regimes[regime.value]['all']['macro_mcc']:.4f} "
                    f"f1_4_mcc={untouched_regimes[regime.value]['all']['macro_mcc']:.4f} "
                    f"curated={pooled_regimes[regime.value]['swissprot_curated']['macro_mcc']:.4f} "
                    f"T*={shown_cal.temperature:.4f} crf_nll={shown_cal.crf_nll_pre_t1:.4f}->{shown_cal.crf_nll_post_cal:.4f} "
                    f"ece13={shown_cal.exact_13state_pre.ece_15bin:.4f}->{shown_cal.exact_13state_post.ece_15bin:.4f} "
                    f"loc_ece={loc_cal_res['loc10_macro_ece_pre']:.4f}->{loc_cal_res['loc10_macro_ece_post']:.4f} "
                    f"t={time.perf_counter() - t_reg:.1f}s rss={read_peak_rss_mib():.0f}MiB",
                    flush=True,
                )

            diagnostic_no_slab_ch: StratifiedMetricsDict | None = None
            if effective_s3d == STRUCT_3D_CHANNELS_V2:
                pooled_no_slab: list[EvaluatedSample] = []
                for f in range(NUM_CV_FOLDS):
                    ns_samples, _, _ = _collect_fold_oof_emissions_and_samples(
                        fold_models[f],
                        corpus,
                        fold_val_refs[f],
                        fold_idx=f,
                        regime=ModalityRegime.SEQ_1D_MSA_3D,
                        feature_cfg=ref_feature_cfg,
                        mask_slab_channels=True,
                        use_state18_decode=use_state18,
                    )
                    pooled_no_slab.extend(ns_samples)
                diagnostic_no_slab_ch = evaluate_stratified(pooled_no_slab, eval_grammar)

            adv_guard: dict[str, PooledAdvGuardDict] = {}
            for regime in (ModalityRegime.SEQ_1D_3D, ModalityRegime.SEQ_1D_MSA_3D):
                unmasked_fpr = float(pooled_regimes[regime.value]["all"]["globular_fpr"])
                pooled_masked: list[EvaluatedSample] = []
                per_fold_adv: list[PerFoldAdvGuardDict] = []
                for f in range(NUM_CV_FOLDS):
                    glob_f = [
                        r
                        for r in fold_val_refs[f]
                        if r.has_topology_crf and r.primary_class == int(TopoProteinClass.GLOBULAR)
                    ]
                    m_samples = _decode_adversarial_fold(
                        fold_models[f],
                        corpus,
                        glob_f,
                        regime=regime,
                        feature_cfg=ref_feature_cfg,
                        mask_aa=30,
                        use_state18_decode=use_state18,
                    )
                    pooled_masked.extend(m_samples)
                    m_metrics = evaluate_predictions(m_samples, eval_grammar)
                    f_unmasked = float(per_fold_by_regime[regime.value][f]["all"]["globular_fpr"])
                    f_masked = float(m_metrics["globular_fpr"])
                    per_fold_adv.append(
                        {
                            "fold": f,
                            "globular_n": len(glob_f),
                            "fpr_unmasked_3d": f_unmasked,
                            "fpr_masked_nterm30_3d": f_masked,
                            "delta_fpr": f_masked - f_unmasked,
                            "pass_le_0_005": (f_masked - f_unmasked) <= 0.005,
                        }
                    )
                masked_metrics = evaluate_predictions(pooled_masked, eval_grammar)
                masked_fpr = float(masked_metrics["globular_fpr"])
                delta_fpr = masked_fpr - unmasked_fpr
                adv_guard[regime.value] = {
                    "globular_n": len(pooled_masked),
                    "fpr_unmasked_3d": unmasked_fpr,
                    "fpr_masked_nterm30_3d": masked_fpr,
                    "delta_fpr": delta_fpr,
                    "pass_le_0_005": delta_fpr <= 0.005,
                    "per_fold": per_fold_adv,
                }

            mean_all = float(np.mean([v["all"]["macro_mcc"] for v in pooled_regimes.values()]))
            mean_curated = float(
                np.mean([v["swissprot_curated"]["macro_mcc"] for v in pooled_regimes.values()])
            )
            mean_gold_non_rule = float(
                np.mean([v["gold_and_non_rule"]["macro_mcc"] for v in pooled_regimes.values()])
            )
            mean_f1_4_all = float(
                np.mean([v["all"]["macro_mcc"] for v in untouched_regimes.values()])
            )
            mean_f1_4_curated = float(
                np.mean([v["swissprot_curated"]["macro_mcc"] for v in untouched_regimes.values()])
            )
            mean_f1_4_gold_non_rule = float(
                np.mean([v["gold_and_non_rule"]["macro_mcc"] for v in untouched_regimes.values()])
            )

            fold_4reg_all = [
                float(
                    np.mean([per_fold_by_regime[r.value][f]["all"]["macro_mcc"] for r in ModalityRegime])
                )
                for f in range(NUM_CV_FOLDS)
            ]
            fold_4reg_curated = [
                float(
                    np.mean(
                        [
                            per_fold_by_regime[r.value][f]["swissprot_curated"]["macro_mcc"]
                            for r in ModalityRegime
                        ]
                    )
                )
                for f in range(NUM_CV_FOLDS)
            ]

            fold_4reg_f1_4_all = fold_4reg_all[1:]
            fold_4reg_f1_4_curated = fold_4reg_curated[1:]

            cal_mode: CalibrationMode = (
                "heldout_k5_averaged_ensemble"
                if cal_corpus_ctx is not None
                else "oof_single_member_no_heldout_cal_split"
            )
            cal_note = (
                f"True K=5 averaged-logit & averaged-CRF Gibbs temperatures fit on disjoint held-out "
                f"calibration split ({len(cal_corpus_ctx.refs)} proteins, 0 overlap)."
                if cal_corpus_ctx is not None
                else (
                    "No separate disjoint --cal-shards-dir provided; exported temperatures_f32 use "
                    "100% leakage-free single-member OOF calibration (forbidding 4/5-in-sample leaked "
                    "CV averages). Pass a disjoint --cal-shards-dir for unseen K=5 averaged-logit fit."
                )
            )

            return {
                "arch": ref_arch.value,
                "in_channels": ref_in_channels,
                "feature_config": ref_feature_cfg.to_dict(),
                "dilations": list(ref_dilations) if ref_dilations else None,
                "use_latent_cs_crf": ref_grammar.is_latent23,
                "use_multiscale_stem": ref_multiscale_stem,
                "use_tax_crf_bias": fold_models[0].use_tax_crf_bias,
                "use_loc10_head": fold_models[0].use_loc10_head,
                "bigru_hidden": fold_models[0].bigru_hidden,
                "min_tm_duration_aa": ref_min_tm_duration_aa,
                "num_folds": NUM_CV_FOLDS,
                "total_proteins": len(corpus.refs),
                "total_clusters": len(unique_clusters),
                "fold_protein_counts": [len(v) for v in fold_val_refs],
                "fold_checkpoints": fold_meta,
                "calibration_mode": cal_mode,
                "calibration_note": cal_note,
                "temperatures_f32": temperatures_f32,
                "loc10_temperatures_f32": loc10_temperatures_f32,
                "memassoc4_temperatures_f32": memassoc4_temperatures_f32,
                "loc10_calibration": loc10_cal_by_regime,
                "untouched_folds_1_to_4_loc10_calibration": untouched_loc10_cal_by_regime,
                "mean_macro_mcc_all": mean_all,
                "mean_macro_mcc_curated": mean_curated,
                "mean_macro_mcc_gold_and_non_rule": mean_gold_non_rule,
                "mean_macro_mcc_untouched_folds_1_to_4_all": mean_f1_4_all,
                "mean_macro_mcc_untouched_folds_1_to_4_curated": mean_f1_4_curated,
                "mean_macro_mcc_untouched_folds_1_to_4_gold_and_non_rule": mean_f1_4_gold_non_rule,
                "per_fold_4regime_mean_mcc_all": {
                    "values": fold_4reg_all,
                    "mean": float(np.mean(fold_4reg_all)),
                    "std": float(np.std(fold_4reg_all, ddof=0)),
                },
                "per_fold_4regime_mean_mcc_curated": {
                    "values": fold_4reg_curated,
                    "mean": float(np.mean(fold_4reg_curated)),
                    "std": float(np.std(fold_4reg_curated, ddof=0)),
                },
                "per_fold_4regime_mean_mcc_untouched_folds_1_to_4_all": {
                    "values": fold_4reg_f1_4_all,
                    "mean": float(np.mean(fold_4reg_f1_4_all)),
                    "std": float(np.std(fold_4reg_f1_4_all, ddof=0)),
                },
                "per_fold_4regime_mean_mcc_untouched_folds_1_to_4_curated": {
                    "values": fold_4reg_f1_4_curated,
                    "mean": float(np.mean(fold_4reg_f1_4_curated)),
                    "std": float(np.std(fold_4reg_f1_4_curated, ddof=0)),
                },
                "monotonicity_all": _check_monotonicity(pooled_regimes, "all"),
                "monotonicity_curated": _check_monotonicity(pooled_regimes, "swissprot_curated"),
                "monotonicity_gold_and_non_rule": _check_monotonicity(
                    pooled_regimes, "gold_and_non_rule"
                ),
                "monotonicity_untouched_folds_1_to_4_all": _check_monotonicity(
                    untouched_regimes, "all"
                ),
                "monotonicity_untouched_folds_1_to_4_curated": _check_monotonicity(
                    untouched_regimes, "swissprot_curated"
                ),
                "monotonicity_untouched_folds_1_to_4_gold_and_non_rule": _check_monotonicity(
                    untouched_regimes, "gold_and_non_rule"
                ),
                "adversarial_nterm30_3d_guard": adv_guard,
                "diagnostic_no_slab_ch": diagnostic_no_slab_ch,
                "calibration": exported_cal_by_regime,
                "oof_single_member_calibration": oof_single_cal_by_regime,
                "untouched_folds_1_to_4_calibration": untouched_cal_by_regime,
                "per_fold_variance": per_fold_variance,
                "pooled_regimes": pooled_regimes,
                "untouched_folds_1_to_4_regimes": untouched_regimes,
                "per_fold_regimes": per_fold_by_regime,
                "total_wall_secs": time.perf_counter() - t0_total,
                "peak_rss_mib": read_peak_rss_mib(),
            }
        finally:
            if cal_corpus_ctx is not None:
                cal_corpus_ctx.close()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run pooled 5-fold + untouched Folds 1-4 OOF evaluation and Gibbs temperature calibration."
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        nargs=5,
        required=True,
        help="5 fold checkpoints ordered fold_0 .. fold_4",
    )
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument(
        "--cal-shards-dir",
        type=Path,
        default=None,
        help="Optional disjoint held-out calibration shard directory for true unseen K=5 averaged-logit calibration",
    )
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--skip-sha256", action="store_true")
    parser.add_argument("--raw-shard-folds", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    report = evaluate_5fold_oof(
        fold_checkpoints=list(args.checkpoints),
        shards_dir=args.shards_dir,
        cal_shards_dir=args.cal_shards_dir,
        threads=args.threads,
        verify_sha256=not args.skip_sha256,
        recompute_transitive_folds=False if args.raw_shard_folds else None,
    )
    atomic_write_json(args.out_json, report)
    print(
        f"[5-Fold OOF] N={report['total_proteins']} "
        f"mean_mcc_all={report['mean_macro_mcc_all']:.4f} "
        f"f1_4_mcc_all={report['mean_macro_mcc_untouched_folds_1_to_4_all']:.4f} "
        f"mean_mcc_curated={report['mean_macro_mcc_curated']:.4f} "
        f"mode={report['calibration_mode']} "
        f"T*={[round(t, 4) for t in report['temperatures_f32']]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
