# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pooled 5-fold OOF evaluation, per-fold stability, and exact Gibbs temperature calibration."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from .constants import (
    ALL_VALID_CRF_MASK,
    ArchKind,
    DEFAULT_FEATURE_CONFIG,
    FeatureConfig,
    ModalityRegime,
    NUM_CRF_STATES,
    NUM_CV_FOLDS,
    PVTOPO_TEMP_MAX,
    PVTOPO_TEMP_MIN,
    STRUCT_3D_CHANNELS_V2,
    SUPERSTATE_STATE_MASKS,
    TopoProteinClass,
    TopoSuperstate,
)
from .crf import CrfGrammar
from .dataset import (
    ProteinIndexRef,
    TopoShardCorpus,
    collate_protein_batch,
    ensure_mask_satisfiable_for_min_tm_duration,
    make_eval_batches,
)
from .evaluate import _check_monotonicity, infer_feature_config_from_checkpoint, load_checkpoint
from .metrics import EvaluatedSample, evaluate_predictions, evaluate_stratified
from .models import TopoCrfModel
from .train import atomic_write_json, read_peak_rss_mib

_NUM_SUPERSTATES = len(TopoSuperstate)
_GOLDEN_RATIO = (math.sqrt(5.0) - 1.0) / 2.0


def _build_mask_luts() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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


@dataclass(frozen=True)
class CalibrationMetricSummary:
    """Exact residue-level calibration statistics (NLL, 15-bin ECE, canonical Brier 1950 in [0, 2])."""

    num_classes: int
    n_residues: int
    nll: float
    ece_15bin: float
    brier: float

    def to_dict(self) -> dict[str, int | float]:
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

    def update(self, probs: np.ndarray, targets: np.ndarray) -> None:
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
        # Canonical Brier (1950): sum_c (p_c - 1[c == y])^2 == sum_c p_c^2 - 2 p_y + 1 in [0, 2].
        brier_vec = (p64 * p64).sum(axis=1) - 2.0 * true_p + 1.0
        self.brier_sum += float(brier_vec.sum(dtype=np.float64))

        pred = np.argmax(p64, axis=1)
        conf = p64[rows, pred]
        corr = (pred == targets).astype(np.float64)
        bin_idx = np.clip(np.ceil(conf * float(self.num_bins)).astype(np.int64) - 1, 0, self.num_bins - 1)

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


@dataclass(frozen=True)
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

    def to_dict(self) -> dict[str, Any]:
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


@dataclass(frozen=True)
class CachedFoldEmissions:
    """Flat CSR emission & label-mask cache for one held-out fold to bound RAM cleanly."""

    fold_idx: int
    emit_slab: np.ndarray  # [total_fold_res, 13] float32
    label_mask_slab: np.ndarray  # [total_fold_res] uint16 (raw unmodified shard masks for eval metrics)
    res_offsets: np.ndarray  # [N_fold + 1] int64
    seq_lens: np.ndarray  # [N_fold] int32
    eval_batches: list[list[int]]  # local protein indices grouped by length
    nll_label_mask_slab: np.ndarray | None = None  # [total_fold_res] uint16 (duration-satisfiable for OOF NLL)


def _build_local_batches(
    seq_lens: np.ndarray,
    *,
    max_tokens_per_batch: int = 16384,
    max_batch_size: int = 32,
) -> list[list[int]]:
    order = np.argsort(seq_lens, kind="stable").tolist()
    batches: list[list[int]] = []
    curr: list[int] = []
    curr_max = 0
    for idx in order:
        slen = int(seq_lens[idx])
        next_max = max(curr_max, slen)
        if curr and (len(curr) + 1 > max_batch_size or (len(curr) + 1) * next_max > max_tokens_per_batch):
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
def _eval_pooled_oof_crf_nll(
    fold_models: list[TopoCrfModel],
    fold_caches: list[CachedFoldEmissions],
    temperature: float,
) -> float:
    """Exact residue-weighted corpus partial-label CRF MLE (nats/res) dispatching each protein to its held-out fold CRF."""
    total_nll = 0.0
    total_res = 0
    for cache in fold_caches:
        crf = fold_models[cache.fold_idx].crf
        nll_slab = (
            cache.nll_label_mask_slab
            if cache.nll_label_mask_slab is not None
            else cache.label_mask_slab
        )
        for batch_indices in cache.eval_batches:
            bsz = len(batch_indices)
            lens = [int(cache.seq_lens[i]) for i in batch_indices]
            t_max = max(lens)
            emit_buf = np.zeros((bsz, t_max, NUM_CRF_STATES), dtype=np.float32)
            mask_buf = np.ones((bsz, t_max), dtype=np.int32)
            for b, idx in enumerate(batch_indices):
                s = int(cache.res_offsets[idx])
                e = int(cache.res_offsets[idx + 1])
                slen = e - s
                emit_buf[b, :slen, :] = cache.emit_slab[s:e]
                mask_buf[b, :slen] = nll_slab[s:e].astype(np.int32, copy=False)
            nll_vec = crf.per_sequence_nll_at_temperature(
                torch.from_numpy(emit_buf),
                torch.from_numpy(mask_buf),
                torch.tensor(lens, dtype=torch.int64),
                temperature=temperature,
            )
            total_nll += float(nll_vec.sum(dtype=torch.float64).item())
            total_res += sum(lens)
    if total_res == 0:
        raise ValueError("Cannot evaluate OOF CRF NLL over 0 residues")
    return total_nll / float(total_res)


@torch.no_grad()
def evaluate_residue_calibration_on_caches(
    fold_models: list[TopoCrfModel],
    fold_caches: list[CachedFoldEmissions],
    temperature: float,
) -> tuple[CalibrationMetricSummary, CalibrationMetricSummary]:
    """Computes streaming exact-13-state and collapsed-9-superstate NLL, ECE, and Brier (1950)."""
    acc_13 = StreamingCalibrationAccumulator(NUM_CRF_STATES)
    acc_9 = StreamingCalibrationAccumulator(_NUM_SUPERSTATES)

    for cache in fold_caches:
        crf = fold_models[cache.fold_idx].crf
        for batch_indices in cache.eval_batches:
            bsz = len(batch_indices)
            lens = [int(cache.seq_lens[i]) for i in batch_indices]
            t_max = max(lens)
            emit_buf = np.zeros((bsz, t_max, NUM_CRF_STATES), dtype=np.float32)
            for b, idx in enumerate(batch_indices):
                s = int(cache.res_offsets[idx])
                e = int(cache.res_offsets[idx + 1])
                emit_buf[b, : e - s, :] = cache.emit_slab[s:e]

            post_t, _ = crf.marginal_posteriors(
                torch.from_numpy(emit_buf),
                torch.tensor(lens, dtype=torch.int64),
                temperature=temperature,
            )
            post_np = post_t.cpu().numpy()

            # Flatten valid residues across the batch to run vectorized LUT updates.
            flat_probs_list: list[np.ndarray] = []
            flat_masks_list: list[np.ndarray] = []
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


def fit_temperature_on_oof_caches(
    fold_models: list[TopoCrfModel],
    fold_caches: list[CachedFoldEmissions],
    *,
    regime_name: str,
    t_min: float = PVTOPO_TEMP_MIN,
    t_max: float = PVTOPO_TEMP_MAX,
    grid_points: int = 15,
    golden_iters: int = 14,
) -> CalibrationFitResult:
    """Fits per-regime Gibbs temperature T in [t_min, t_max] by minimizing exact OOF CRF MLE NLL."""
    if t_min <= 0.0 or t_min >= t_max:
        raise ValueError(f"Invalid temperature bracket [{t_min}, {t_max}]")
    cache_eval: dict[float, float] = {}

    def eval_nll(t_val: float) -> float:
        key = round(float(t_val), 8)
        if key not in cache_eval:
            cache_eval[key] = _eval_pooled_oof_crf_nll(fold_models, fold_caches, key)
        return cache_eval[key]

    # Always include exact endpoints and T=1.0 in the coarse scan.
    grid = sorted({float(t_min), 1.0, float(t_max)} | set(np.geomspace(t_min, t_max, grid_points).tolist()))
    vals = [eval_nll(t) for t in grid]
    nll_pre = eval_nll(1.0)

    best_idx = int(np.argmin(vals))
    a = grid[max(0, best_idx - 1)]
    b = grid[min(len(grid) - 1, best_idx + 1)]

    # Bounded golden-section refinement on [a, b].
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

    exact_pre, super_pre = evaluate_residue_calibration_on_caches(fold_models, fold_caches, 1.0)
    exact_post, super_post = evaluate_residue_calibration_on_caches(fold_models, fold_caches, best_t)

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
) -> tuple[list[EvaluatedSample], CachedFoldEmissions]:
    model.eval()
    n_prot = len(val_refs)
    total_res = sum(r.seq_len for r in val_refs)
    emit_slab = np.empty((total_res, NUM_CRF_STATES), dtype=np.float32)
    mask_slab = np.empty((total_res,), dtype=np.uint16)
    nll_mask_slab = np.empty((total_res,), dtype=np.uint16)
    res_offsets = np.empty((n_prot + 1,), dtype=np.int64)
    seq_lens = np.empty((n_prot,), dtype=np.int32)
    d_min = model.min_tm_duration_aa

    batches = make_eval_batches(val_refs, max_tokens_per_batch=max_tokens_per_batch, max_batch_size=32)
    samples: list[EvaluatedSample] = []
    prot_cursor = 0
    res_cursor = 0
    res_offsets[0] = 0

    for batch_refs in batches:
        batch = collate_protein_batch(
            corpus,
            batch_refs,
            regime=regime,
            feature_cfg=feature_cfg,
            mask_slab_channels=mask_slab_channels,
        )
        emissions = model.emit(batch.features, batch.lengths).to(torch.float32)
        paths = model.crf.viterbi_decode(emissions, batch.lengths)
        emit_np = emissions.cpu().numpy()

        for b, (ref, path) in enumerate(zip(batch.refs, paths)):
            slen = ref.seq_len
            _, lmask, _, _, _ = corpus.slice_protein_views(ref)
            lmask_copy = lmask.copy()
            nll_mask = (
                ensure_mask_satisfiable_for_min_tm_duration(
                    lmask_copy, ref.primary_class, corpus.grammar, d_min
                )
                if d_min > 1
                else lmask_copy
            )
            emit_slab[res_cursor : res_cursor + slen, :] = emit_np[b, :slen, :]
            mask_slab[res_cursor : res_cursor + slen] = lmask_copy
            nll_mask_slab[res_cursor : res_cursor + slen] = nll_mask
            res_cursor += slen
            prot_cursor += 1
            res_offsets[prot_cursor] = res_cursor
            seq_lens[prot_cursor - 1] = slen
            samples.append(EvaluatedSample(ref=ref, label_masks=lmask_copy, pred_path=path))

    assert prot_cursor == n_prot and res_cursor == total_res
    cache = CachedFoldEmissions(
        fold_idx=fold_idx,
        emit_slab=emit_slab,
        label_mask_slab=mask_slab,
        res_offsets=res_offsets,
        seq_lens=seq_lens,
        eval_batches=_build_local_batches(seq_lens, max_tokens_per_batch=max_tokens_per_batch),
        nll_label_mask_slab=nll_mask_slab,
    )
    return samples, cache


def _summarize_per_fold_variance(per_fold_strat: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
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
        )
        emissions = model.emit(batch.features, batch.lengths).to(torch.float32)
        paths = model.crf.viterbi_decode(emissions, batch.lengths)
        for ref, path in zip(batch.refs, paths):
            _, lmask, _, _, _ = corpus.slice_protein_views(ref)
            samples.append(EvaluatedSample(ref=ref, label_masks=lmask.copy(), pred_path=path))
    return samples


def evaluate_5fold_oof(
    fold_checkpoints: list[Path],
    shards_dir: Path,
    *,
    threads: int = 6,
    verify_sha256: bool = True,
    recompute_transitive_folds: bool = True,
) -> dict[str, Any]:
    """Runs full pooled 5-fold OOF evaluation + per-regime Gibbs temperature calibration."""
    if len(fold_checkpoints) != NUM_CV_FOLDS:
        raise ValueError(f"Expected {NUM_CV_FOLDS} fold checkpoints, got {len(fold_checkpoints)}")

    t0_total = time.perf_counter()
    torch.set_num_threads(threads)

    fold_models: list[TopoCrfModel] = []
    fold_meta: list[dict[str, Any]] = []
    ref_grammar: CrfGrammar | None = None
    ref_feature_cfg: FeatureConfig | None = None
    ref_in_channels: int | None = None
    ref_dilations: tuple[int, ...] | None = None
    ref_min_tm_duration_aa: int | None = None
    seen_folds: set[int] = set()

    for expected_fold, ckpt_path in enumerate(fold_checkpoints):
        model, raw = load_checkpoint(Path(ckpt_path))
        if model.arch is not ArchKind.A1:
            raise ValueError(f"Fold {expected_fold} checkpoint arch is {model.arch}, expected A1")
        ckpt_fold = int(raw.get("config", {}).get("val_fold", expected_fold))
        if ckpt_fold != expected_fold:
            raise ValueError(
                f"Checkpoint {ckpt_path} has val_fold={ckpt_fold}, expected fold {expected_fold}"
            )
        if ckpt_fold in seen_folds:
            raise ValueError(f"Duplicate val_fold={ckpt_fold} in fold checkpoints")
        seen_folds.add(ckpt_fold)
        ckpt_feature_cfg = infer_feature_config_from_checkpoint(raw)
        if ref_grammar is None:
            ref_grammar = model.crf.grammar
            ref_feature_cfg = ckpt_feature_cfg
            ref_in_channels = model.in_channels
            ref_dilations = model.dilations
            ref_min_tm_duration_aa = model.min_tm_duration_aa
        else:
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
        fold_models.append(model)
        fold_meta.append(
            {
                "fold": expected_fold,
                "checkpoint": str(ckpt_path),
                "best_epoch": int(raw.get("best_epoch", -1)),
                "best_val_mean_macro_mcc": float(raw.get("best_val_mean_macro_mcc", 0.0)),
                "ema_decay": float(raw.get("ema_decay", 0.0)),
                "seed": int(raw.get("config", {}).get("seed", -1)),
            }
        )

    assert ref_grammar is not None
    assert ref_feature_cfg is not None
    assert ref_in_channels is not None

    with TopoShardCorpus(shards_dir, verify_sha256=verify_sha256) as corpus:
        resolved_dim, effective_s3d, *_ = ref_feature_cfg.resolve_for_shard_channels(
            corpus.struct3d_channels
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

        pooled_regimes: dict[str, dict[str, Any]] = {}
        per_fold_by_regime: dict[str, list[dict[str, Any]]] = {}
        per_fold_variance: dict[str, dict[str, dict[str, float]]] = {}
        calibration_by_regime: dict[str, dict[str, Any]] = {}
        temperatures_f32: list[float] = []

        for regime in ModalityRegime:
            t_reg = time.perf_counter()
            pooled_samples: list[EvaluatedSample] = []
            fold_caches: list[CachedFoldEmissions] = []
            fold_strats: list[dict[str, Any]] = []

            for f in range(NUM_CV_FOLDS):
                f_samples, f_cache = _collect_fold_oof_emissions_and_samples(
                    fold_models[f],
                    corpus,
                    fold_val_refs[f],
                    fold_idx=f,
                    regime=regime,
                    feature_cfg=ref_feature_cfg,
                )
                fold_strats.append(evaluate_stratified(f_samples, corpus.grammar))
                pooled_samples.extend(f_samples)
                fold_caches.append(f_cache)

            pooled_regimes[regime.value] = evaluate_stratified(pooled_samples, corpus.grammar)
            per_fold_by_regime[regime.value] = fold_strats
            per_fold_variance[regime.value] = _summarize_per_fold_variance(fold_strats)

            cal_res = fit_temperature_on_oof_caches(
                fold_models,
                fold_caches,
                regime_name=regime.value,
            )
            calibration_by_regime[regime.value] = cal_res.to_dict()
            temperatures_f32.append(cal_res.temperature)

            # Free flat emission slabs before moving to the next regime (bounded RAM).
            del fold_caches
            del pooled_samples
            print(
                f"[OOF {regime.value:9s}] pooled_mcc={pooled_regimes[regime.value]['all']['macro_mcc']:.4f} "
                f"curated={pooled_regimes[regime.value]['swissprot_curated']['macro_mcc']:.4f} "
                f"T*={cal_res.temperature:.4f} crf_nll={cal_res.crf_nll_pre_t1:.4f}->{cal_res.crf_nll_post_cal:.4f} "
                f"ece13={cal_res.exact_13state_pre.ece_15bin:.4f}->{cal_res.exact_13state_post.ece_15bin:.4f} "
                f"t={time.perf_counter() - t_reg:.1f}s rss={read_peak_rss_mib():.0f}MiB",
                flush=True,
            )

        # Pooled anti-circularity diagnostic when PVTSHD02 slab channels are active
        diagnostic_no_slab_ch: dict[str, Any] | None = None
        if effective_s3d == STRUCT_3D_CHANNELS_V2:
            pooled_no_slab: list[EvaluatedSample] = []
            for f in range(NUM_CV_FOLDS):
                ns_samples, _ = _collect_fold_oof_emissions_and_samples(
                    fold_models[f],
                    corpus,
                    fold_val_refs[f],
                    fold_idx=f,
                    regime=ModalityRegime.SEQ_1D_MSA_3D,
                    feature_cfg=ref_feature_cfg,
                    mask_slab_channels=True,
                )
                pooled_no_slab.extend(ns_samples)
            diagnostic_no_slab_ch = evaluate_stratified(pooled_no_slab, corpus.grammar)

        # Pooled + per-fold adversarial missing-N-term-3D cytosolic FPR guard
        adv_guard: dict[str, dict[str, Any]] = {}
        for regime in (ModalityRegime.SEQ_1D_3D, ModalityRegime.SEQ_1D_MSA_3D):
            unmasked_fpr = float(pooled_regimes[regime.value]["all"]["globular_fpr"])
            pooled_masked: list[EvaluatedSample] = []
            per_fold_adv: list[dict[str, float | int | bool]] = []
            for f in range(NUM_CV_FOLDS):
                glob_f = [
                    r for r in fold_val_refs[f] if r.primary_class == int(TopoProteinClass.GLOBULAR)
                ]
                m_samples = _decode_adversarial_fold(
                    fold_models[f],
                    corpus,
                    glob_f,
                    regime=regime,
                    feature_cfg=ref_feature_cfg,
                    mask_aa=30,
                )
                pooled_masked.extend(m_samples)
                m_metrics = evaluate_predictions(m_samples, corpus.grammar)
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
            masked_metrics = evaluate_predictions(pooled_masked, corpus.grammar)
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

        # Per-fold 4-regime mean Macro MCC stability across folds 0..4
        fold_4reg_all = [
            float(np.mean([per_fold_by_regime[r.value][f]["all"]["macro_mcc"] for r in ModalityRegime]))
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

        return {
            "arch": ArchKind.A1.value,
            "in_channels": ref_in_channels,
            "feature_config": ref_feature_cfg.to_dict(),
            "dilations": list(ref_dilations) if ref_dilations else None,
            "min_tm_duration_aa": ref_min_tm_duration_aa,
            "num_folds": NUM_CV_FOLDS,
            "total_proteins": len(corpus.refs),
            "total_clusters": len(unique_clusters),
            "fold_protein_counts": [len(v) for v in fold_val_refs],
            "fold_checkpoints": fold_meta,
            "temperatures_f32": temperatures_f32,
            "mean_macro_mcc_all": mean_all,
            "mean_macro_mcc_curated": mean_curated,
            "mean_macro_mcc_gold_and_non_rule": mean_gold_non_rule,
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
            "monotonicity_all": _check_monotonicity(pooled_regimes, "all"),
            "monotonicity_curated": _check_monotonicity(pooled_regimes, "swissprot_curated"),
            "monotonicity_gold_and_non_rule": _check_monotonicity(pooled_regimes, "gold_and_non_rule"),
            "adversarial_nterm30_3d_guard": adv_guard,
            "diagnostic_no_slab_ch": diagnostic_no_slab_ch,
            "calibration": calibration_by_regime,
            "per_fold_variance": per_fold_variance,
            "pooled_regimes": pooled_regimes,
            "per_fold_regimes": per_fold_by_regime,
            "total_wall_secs": time.perf_counter() - t0_total,
            "peak_rss_mib": read_peak_rss_mib(),
        }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run pooled 5-fold OOF evaluation and Gibbs temperature calibration."
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        nargs=5,
        required=True,
        help="5 fold checkpoints ordered fold_0 .. fold_4",
    )
    parser.add_argument("--shards-dir", type=Path, required=True)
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
        threads=args.threads,
        verify_sha256=not args.skip_sha256,
        recompute_transitive_folds=not args.raw_shard_folds,
    )
    atomic_write_json(args.out_json, report)
    print(
        f"[5-Fold OOF] N={report['total_proteins']} mean_mcc_all={report['mean_macro_mcc_all']:.4f} "
        f"mean_mcc_curated={report['mean_macro_mcc_curated']:.4f} "
        f"T*={[round(t, 4) for t in report['temperatures_f32']]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
