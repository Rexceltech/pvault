# SPDX-License-Identifier: AGPL-3.0-or-later
"""Turnkey 3-regime evaluator for the non-ProteinGym Disjoint Mutation Dev Set
(Axis 1: S669 experimental ddG; Axis 2: Disjoint ClinVar 50 human genes).

Supports scoring EITHER:
  - A zero-copy 64B-aligned exported `.pvvep` binary (`MmapPvvepModel` + pure-NumPy BLIS
    inference — strictly zero top-level or runtime `torch` imports!), OR
  - A PyTorch `.pt` checkpoint (`best.pt` / `last.pt`, using EMA weights by default).

Evaluates all 3 regimes (`3d_plus_msa`, `3d_only`, `msa_only`) on the identical bimodal
cohort (`has_3d && has_msa`) and reports sliced metrics for:
  - `all`: full ProteinGym-disjoint dev panel (`max_id_to_proteingym < 0.30`)
  - `unseen_fold_only`: proteins in `fold_1_val` or `not_in_pvvshd01`
  - `unseen_strict_30pct`: `unseen_fold_only` AND `max_id_to_train_folds < 0.30`
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from .constants import (
    AA_ALPHABET,
    AuxPresenceFlags,
    ModalityRegime,
    MsaDepthTier,
    NUM_AA_CHANNELS,
)
from .dataset import PvvshdCorpus
from .export_pvvep import (
    MmapPvvepModel,
    load_checkpoint_weights_for_export,
    numpy_infer_pvvep,
    numpy_single_mutant_delta_e,
)
from .features import (
    CompactSampleRecord,
    DualGraphConfig,
    ModalityDropoutConfig,
    build_compact_sample_numpy,
)

AA_TO_IDX: dict[str, int] = {aa: i for i, aa in enumerate(AA_ALPHABET)}

REGIME_SPECS: tuple[tuple[str, ModalityRegime], ...] = (
    ("3d_plus_msa", ModalityRegime.DUAL_3D_MSA),
    ("3d_only", ModalityRegime.STRUCT_3D_ONLY),
    ("msa_only", ModalityRegime.MSA_ONLY),
)

S669_HIGH_NEFF_THRESHOLD: float = 32.0
V12_MAX_3D_ONLY_REGRESSION: float = 0.02


# ---------------------------------------------------------------------------
# Pure-NumPy Ranking, Correlation, Calibration & Classification Metrics
# ---------------------------------------------------------------------------


def _average_ranks_numpy(x: np.ndarray) -> np.ndarray:
    """Computes exact 1-based average ranks handling ties in O(N log N) pure NumPy."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    edges = np.flatnonzero(
        np.concatenate(([True], sorted_vals[1:] != sorted_vals[:-1], [True]))
    )
    avg_ranks = 0.5 * (edges[:-1] + edges[1:] - 1) + 1.0
    ranks_sorted = np.repeat(avg_ranks, np.diff(edges))
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def compute_pearson_numpy(x: np.ndarray, y: np.ndarray) -> float | None:
    """Computes exact Pearson r in pure NumPy; returns None if <2 finite points or zero variance."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    a = a[valid]
    b = b[valid]
    if a.size < 2:
        return None
    da = a - float(a.mean())
    db = b - float(b.mean())
    denom = math.sqrt(float(np.dot(da, da)) * float(np.dot(db, db)))
    if denom <= 0.0 or not math.isfinite(denom):
        return None
    return float(np.clip(float(np.dot(da, db)) / denom, -1.0, 1.0))


def compute_spearman_numpy(x: np.ndarray, y: np.ndarray) -> float | None:
    """Computes exact tie-corrected Spearman rho in pure NumPy."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    a = a[valid]
    b = b[valid]
    if a.size < 2:
        return None
    ra = _average_ranks_numpy(a)
    rb = _average_ranks_numpy(b)
    return compute_pearson_numpy(ra, rb)


def compute_rmse_numpy(pred: np.ndarray, target: np.ndarray) -> float | None:
    """Computes raw root-mean-square error over finite pairs."""
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    valid = np.isfinite(p) & np.isfinite(t)
    if not bool(valid.any()):
        return None
    diff = p[valid] - t[valid]
    return float(math.sqrt(float(np.mean(diff * diff))))


def compute_zscore_rmse_numpy(pred: np.ndarray, target: np.ndarray) -> float | None:
    """Computes scale-free RMSE between z-scored predictions and z-scored targets
    (equals `sqrt(2 * (1 - r))`, directly reflecting sign-consistent linear agreement)."""
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    valid = np.isfinite(p) & np.isfinite(t)
    p = p[valid]
    t = t[valid]
    if p.size < 2:
        return None
    sp = float(p.std())
    st = float(t.std())
    if sp <= 0.0 or st <= 0.0:
        return None
    zp = (p - float(p.mean())) / sp
    zt = (t - float(t.mean())) / st
    diff = zp - zt
    return float(math.sqrt(float(np.mean(diff * diff))))


def compute_auroc_numpy(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Vectorized exact tie-corrected Mann-Whitney U AUROC in pure NumPy."""
    y = np.asarray(labels, dtype=np.bool_)
    s = np.asarray(scores, dtype=np.float64)
    valid = np.isfinite(s)
    y = y[valid]
    s = s[valid]
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _average_ranks_numpy(s)
    pos_rank_sum = float(ranks[y].sum())
    auc = (pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def compute_auprc_numpy(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Exact tie-safe Average Precision (AUPRC) matching `sklearn.metrics.average_precision_score`."""
    y = np.asarray(labels, dtype=np.bool_)
    s = np.asarray(scores, dtype=np.float64)
    valid = np.isfinite(s)
    y = y[valid]
    s = s[valid]
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == y.size:
        return None
    # Sort descending by score; aggregate tied-score groups identically to sklearn precision_recall_curve
    order = np.argsort(-s, kind="mergesort")
    s_desc = s[order]
    y_desc = y[order].astype(np.float64)
    distinct = np.flatnonzero(np.concatenate((s_desc[:-1] != s_desc[1:], [True])))
    tps = np.cumsum(y_desc)[distinct]
    totals = (distinct + 1).astype(np.float64)
    precision = tps / totals
    recall = tps / float(n_pos)
    recall_prev = np.concatenate(([0.0], recall[:-1]))
    ap = float(np.sum((recall - recall_prev) * precision))
    return float(np.clip(ap, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Dev Panel Data Structures & Loader
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DevProteinMeta:
    accession: str
    axis: str  # "s669" or "clinvar"
    gene_or_protein: str
    uniprot_ac: str
    seq_len: int
    has_3d: bool
    has_msa: bool
    pvvshd01_fold: str
    is_fold_held_out: bool
    max_id_to_train_folds: float
    is_unseen_strict: bool
    max_id_to_proteingym: float


@dataclass(frozen=True)
class S669Mutation:
    accession: str
    wt_aa: str
    pos_1based: int
    mut_aa: str
    ddg_exp: float


@dataclass(frozen=True)
class ClinVarMutation:
    accession: str
    gene: str
    wt_aa: str
    pos_1based: int
    mut_aa: str
    label: int  # 1 = Pathogenic, 0 = Benign
    star_tier: int


@dataclass(frozen=True)
class DisjointDevDataset:
    dev_dir: Path
    pvvshd01_dir: Path
    manifest: dict[str, Any]
    proteins: dict[str, DevProteinMeta]
    s669_mutations: tuple[S669Mutation, ...]
    clinvar_mutations: tuple[ClinVarMutation, ...]
    pvvshd_dir: Path | None = None

    def __post_init__(self) -> None:
        if self.pvvshd_dir is None:
            object.__setattr__(self, "pvvshd_dir", self.pvvshd01_dir)


def load_disjoint_dev_dataset(
    dev_dir: str | Path,
    pvvshd_subdir: str | None = None,
) -> DisjointDevDataset:
    """Loads `manifest.json`, `dev_proteins.csv`, `s669_disjoint.csv`, and `clinvar_disjoint_50.csv`.

    Resolves `pvvshd_subdir` (`pvvshd01` when `None`, or explicit e.g. `pvvshd02`) BEFORE validating
    `(shard_dir / "manifest.json").is_file()`, so `pvvshd02`-only workspaces succeed without `pvvshd01/`.
    """
    root = Path(dev_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing dev set manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if pvvshd_subdir is None:
        pvvshd_rel = manifest.get("pvvshd01_shards_dir", "pvvshd01")
    else:
        pvvshd_rel = str(pvvshd_subdir)
    pvvshd_dir = root / pvvshd_rel
    if not (pvvshd_dir / "manifest.json").is_file():
        raise FileNotFoundError(f"Missing pre-extracted PVVSHD shard dir ({pvvshd_rel}): {pvvshd_dir}")

    proteins: dict[str, DevProteinMeta] = {}
    with (root / "dev_proteins.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            acc = row["accession"].strip()
            proteins[acc] = DevProteinMeta(
                accession=acc,
                axis=row["axis"].strip(),
                gene_or_protein=row["gene_or_protein"].strip(),
                uniprot_ac=row["uniprot_ac"].strip(),
                seq_len=int(row["seq_len"]),
                has_3d=bool(int(row["has_3d"])),
                has_msa=bool(int(row["has_msa"])),
                pvvshd01_fold=row["pvvshd01_fold"].strip(),
                is_fold_held_out=bool(int(row["is_fold_held_out"])),
                max_id_to_train_folds=float(row["max_id_to_train_folds"]),
                is_unseen_strict=bool(int(row["is_unseen_strict"])),
                max_id_to_proteingym=float(row["max_id_to_proteingym"]),
            )

    s669_muts: list[S669Mutation] = []
    with (root / "s669_disjoint.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            s669_muts.append(
                S669Mutation(
                    accession=row["accession"].strip(),
                    wt_aa=row["wt_aa"].strip().upper(),
                    pos_1based=int(row["pos_1based"]),
                    mut_aa=row["mut_aa"].strip().upper(),
                    ddg_exp=float(row["ddg_exp"]),
                )
            )

    clin_muts: list[ClinVarMutation] = []
    with (root / "clinvar_disjoint_50.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            clin_muts.append(
                ClinVarMutation(
                    accession=row["accession"].strip(),
                    gene=row["gene"].strip(),
                    wt_aa=row["wt_aa"].strip().upper(),
                    pos_1based=int(row["pos_1based"]),
                    mut_aa=row["mut_aa"].strip().upper(),
                    label=int(row["label"]),
                    star_tier=int(row.get("star_tier", 1)),
                )
            )

    return DisjointDevDataset(
        dev_dir=root,
        pvvshd01_dir=pvvshd_dir,
        pvvshd_dir=pvvshd_dir,
        manifest=manifest,
        proteins=proteins,
        s669_mutations=tuple(s669_muts),
        clinvar_mutations=tuple(clin_muts),
    )


# ---------------------------------------------------------------------------
# Dual-Backend Single-Mutant Delta-E Scorers (Zero-PyTorch .pvvep OR .pt)
# ---------------------------------------------------------------------------


def _score_samples_pvvep_numpy(
    mmap_model: MmapPvvepModel,
    samples: list[CompactSampleRecord],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Scores every protein via pure-NumPy `MmapPvvepModel`, returning `{acc: (delta_e[L,20], aa_u8[L])}`."""
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for sample in samples:
        h_np, j_np, _ = numpy_infer_pvvep(mmap_model, sample)
        de = numpy_single_mutant_delta_e(h_np, j_np, sample.nbr_idx, sample.edge_mask, sample.aa_u8)
        out[sample.accession] = (de, sample.aa_u8.copy())
    return out


def _load_pytorch_checkpoint_model(
    ckpt_path: Path,
    *,
    use_raw_weights: bool = False,
    device_str: str = "auto",
    amp_mode: str = "none",
) -> tuple[Any, Any, dict[str, Any]]:
    """Lazily imports PyTorch and loads `VepPottsGnn` once (EMA weights by default)."""
    import torch

    from .model import VepModelConfig, VepPottsGnn

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_arch = payload.get("model_arch") or (payload.get("model_config") or {}).get("model_arch")
    if model_arch == "dual_tower_v2":
        from .model_dual_tower import load_dual_tower_checkpoint_for_eval

        return load_dual_tower_checkpoint_for_eval(
            ckpt_path,
            payload=payload,
            use_raw_weights=use_raw_weights,
            device_str=device_str,
            amp_mode=amp_mode,
        )
    if model_arch in ("pvvep02_struct3d", "pvvep02_evo"):
        from .model_v2 import load_v2_tower_checkpoint_for_eval

        return load_v2_tower_checkpoint_for_eval(
            ckpt_path,
            payload=payload,
            use_raw_weights=use_raw_weights,
            device_str=device_str,
            amp_mode=amp_mode,
        )

    ref_cfg, np_sd = load_checkpoint_weights_for_export(ckpt_path, use_raw_weights=use_raw_weights)
    cfg = VepModelConfig.from_dict(ref_cfg)
    model = VepPottsGnn(cfg)
    missing, unexpected = model.load_state_dict(
        {k: torch.from_numpy(v.copy()) for k, v in np_sd.items()},
        strict=False,
    )
    non_aux_missing = [k for k in missing if not k.startswith("aux_")]
    if non_aux_missing or unexpected:
        raise ValueError(
            f"Checkpoint weight mismatch: missing={non_aux_missing}, unexpected={unexpected}"
        )
    model.to(device)
    model.eval()

    weights_source = (
        "raw"
        if use_raw_weights or payload.get("ema_state_dict") is None
        else "ema"
    )
    model_meta = {
        "backend": "pytorch_checkpoint",
        "path": str(ckpt_path),
        "weights_source": weights_source,
        "epoch": payload.get("epoch"),
        "global_step": payload.get("global_step"),
        "device": str(device),
        "amp": amp_mode,
        "model_config": ref_cfg,
    }
    return model, device, model_meta


def _score_samples_pytorch_model(
    model: Any,
    device: Any,
    samples: list[CompactSampleRecord],
    *,
    amp_mode: str = "none",
    max_tokens: int = 8_192,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Scores length-sorted token-budgeted batches with an already-loaded `VepPottsGnn`."""
    import torch

    from .features import collate_vep_batch
    from .model import score_single_mutant_delta_e

    ordered = sorted(samples, key=lambda s: s.seq_len)
    batches: list[list[CompactSampleRecord]] = []
    cur: list[CompactSampleRecord] = []
    for s in ordered:
        new_max = max((x.seq_len for x in cur), default=0)
        new_max = max(new_max, s.seq_len)
        if cur and (len(cur) + 1) * new_max > max_tokens:
            batches.append(cur)
            cur = [s]
        else:
            cur.append(s)
    if cur:
        batches.append(cur)

    use_bf16 = amp_mode == "bf16" and device.type == "cuda"
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    with torch.no_grad():
        for b_samples in batches:
            batch_cpu = collate_vep_batch(b_samples)
            batch = {
                k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in batch_cpu.items()
            }
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
            ):
                outputs = model(batch, return_aux=False)
            de_batch = score_single_mutant_delta_e(
                outputs.h_i.to(torch.float32),
                outputs.J_ij.to(torch.float32),
                batch["nbr_idx"],
                batch["edge_mask"],
                batch["aa_u8"],
            ).cpu().numpy()
            for bi, s in enumerate(b_samples):
                out[s.accession] = (de_batch[bi, : s.seq_len].copy(), s.aa_u8.copy())
    return out


# ---------------------------------------------------------------------------
# Axis Scoring & Cohort Slicing
# ---------------------------------------------------------------------------


def _evaluate_s669_slice(
    mutations: list[S669Mutation],
    score_map: dict[str, tuple[np.ndarray, np.ndarray]],
    allowed_accs: set[str],
) -> dict[str, Any]:
    """Evaluates S669 thermostability mutations (`+delta_e` vs `ddg_exp`, higher = more stable)."""
    by_prot: dict[str, list[tuple[float, float]]] = defaultdict(list)
    pooled_pred: list[float] = []
    pooled_ddg: list[float] = []
    wt_mismatches = 0

    for m in mutations:
        if m.accession not in allowed_accs or m.accession not in score_map:
            continue
        de_mat, aa_u8 = score_map[m.accession]
        pos0 = m.pos_1based - 1
        wt_idx = AA_TO_IDX.get(m.wt_aa, -1)
        mut_idx = AA_TO_IDX.get(m.mut_aa, -1)
        if not (0 <= pos0 < de_mat.shape[0]) or wt_idx < 0 or mut_idx < 0:
            wt_mismatches += 1
            continue
        if int(aa_u8[pos0]) != wt_idx:
            wt_mismatches += 1
            continue
        pred = float(de_mat[pos0, mut_idx])
        by_prot[m.accession].append((pred, m.ddg_exp))
        pooled_pred.append(pred)
        pooled_ddg.append(m.ddg_exp)

    if wt_mismatches > 0:
        raise ValueError(f"S669 WT residue mismatch count={wt_mismatches} (must be 0)")

    p_arr = np.asarray(pooled_pred, dtype=np.float64)
    y_arr = np.asarray(pooled_ddg, dtype=np.float64)

    per_prot_rho: list[float] = []
    per_prot_r: list[float] = []
    for pairs in by_prot.values():
        if len(pairs) < 3:
            continue
        px = np.asarray([u[0] for u in pairs], dtype=np.float64)
        py = np.asarray([u[1] for u in pairs], dtype=np.float64)
        rho = compute_spearman_numpy(px, py)
        if rho is not None:
            per_prot_rho.append(rho)
        rr = compute_pearson_numpy(px, py)
        if rr is not None:
            per_prot_r.append(rr)

    return {
        "num_proteins": len(by_prot),
        "num_proteins_ge3_muts": len(per_prot_rho),
        "num_mutations": int(p_arr.size),
        "spearman_pooled": compute_spearman_numpy(p_arr, y_arr),
        "spearman_per_protein_mean": (
            float(np.mean(per_prot_rho)) if per_prot_rho else None
        ),
        "pearson_pooled": compute_pearson_numpy(p_arr, y_arr),
        "pearson_per_protein_mean": float(np.mean(per_prot_r)) if per_prot_r else None,
        "rmse_raw": compute_rmse_numpy(p_arr, y_arr),
        "rmse_zscored": compute_zscore_rmse_numpy(p_arr, y_arr),
    }


def _evaluate_clinvar_slice(
    mutations: list[ClinVarMutation],
    score_map: dict[str, tuple[np.ndarray, np.ndarray]],
    allowed_accs: set[str],
) -> dict[str, Any]:
    """Evaluates Disjoint ClinVar (`-delta_e` pathogenicity score vs `label=1 Pathogenic / 0 Benign`)."""
    by_gene: dict[str, list[tuple[float, int]]] = defaultdict(list)
    pooled_score: list[float] = []
    pooled_label: list[int] = []
    wt_mismatches = 0

    for m in mutations:
        if m.accession not in allowed_accs or m.accession not in score_map:
            continue
        de_mat, aa_u8 = score_map[m.accession]
        pos0 = m.pos_1based - 1
        wt_idx = AA_TO_IDX.get(m.wt_aa, -1)
        mut_idx = AA_TO_IDX.get(m.mut_aa, -1)
        if not (0 <= pos0 < de_mat.shape[0]) or wt_idx < 0 or mut_idx < 0:
            wt_mismatches += 1
            continue
        if int(aa_u8[pos0]) != wt_idx:
            wt_mismatches += 1
            continue
        path_score = -float(de_mat[pos0, mut_idx])
        by_gene[m.accession].append((path_score, m.label))
        pooled_score.append(path_score)
        pooled_label.append(m.label)

    if wt_mismatches > 0:
        raise ValueError(f"ClinVar WT residue mismatch count={wt_mismatches} (must be 0)")

    s_arr = np.asarray(pooled_score, dtype=np.float64)
    y_arr = np.asarray(pooled_label, dtype=np.int64)

    per_gene_auroc: list[float] = []
    per_gene_auprc: list[float] = []
    per_gene_rho: list[float] = []
    for pairs in by_gene.values():
        gs = np.asarray([u[0] for u in pairs], dtype=np.float64)
        gy = np.asarray([u[1] for u in pairs], dtype=np.int64)
        auc = compute_auroc_numpy(gs, gy)
        if auc is not None:
            per_gene_auroc.append(auc)
        ap = compute_auprc_numpy(gs, gy)
        if ap is not None:
            per_gene_auprc.append(ap)
        rho = compute_spearman_numpy(gs, gy)
        if rho is not None:
            per_gene_rho.append(rho)

    return {
        "num_genes": len(by_gene),
        "num_genes_evaluable_auroc": len(per_gene_auroc),
        "num_variants": int(y_arr.size),
        "num_pathogenic": int((y_arr == 1).sum()),
        "num_benign": int((y_arr == 0).sum()),
        "auroc_per_gene_mean": float(np.mean(per_gene_auroc)) if per_gene_auroc else None,
        "auroc_pooled": compute_auroc_numpy(s_arr, y_arr),
        "auprc_per_gene_mean": float(np.mean(per_gene_auprc)) if per_gene_auprc else None,
        "auprc_pooled": compute_auprc_numpy(s_arr, y_arr),
        "spearman_per_gene_mean": float(np.mean(per_gene_rho)) if per_gene_rho else None,
        "spearman_pooled": compute_spearman_numpy(s_arr, y_arr),
    }


def _walk_nested(obj: Any, *keys: str) -> Any:
    cur: Any = obj
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def _extract_finite_metric(obj: Any, *keys: str) -> float | None:
    val = _walk_nested(obj, *keys)
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fval = float(val)
    return fval if math.isfinite(fval) else None


def _extract_positive_count(obj: Any, *keys: str) -> int:
    val = _walk_nested(obj, *keys)
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return 0
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0.0:
        return 0
    return int(fval)


def _check_slice_strict_gt(
    regimes_a: Any,
    regimes_b: Any,
    *,
    regime_a: str,
    regime_b: str,
    axis: str,
    slice_name: str,
    metric_key: str,
    count_keys: tuple[str, str],
) -> dict[str, Any]:
    """Fail-closed strict `a > b` comparison requiring non-empty strata & finite metrics."""
    va = _extract_finite_metric(regimes_a, regime_a, axis, slice_name, metric_key)
    vb = _extract_finite_metric(regimes_b, regime_b, axis, slice_name, metric_key)
    a_ok = all(_extract_positive_count(regimes_a, regime_a, axis, slice_name, ck) > 0 for ck in count_keys)
    b_ok = all(_extract_positive_count(regimes_b, regime_b, axis, slice_name, ck) > 0 for ck in count_keys)
    passed = a_ok and b_ok and (va is not None) and (vb is not None) and (va > vb)
    return {
        "status": "pass" if passed else "fail",
        "candidate": va,
        "reference": vb,
        "delta": (va - vb) if (va is not None and vb is not None) else None,
    }


def _check_slice_no_regression(
    regimes_cand: Any,
    regimes_base: Any,
    *,
    regime: str,
    axis: str,
    slice_name: str,
    metric_key: str,
    count_keys: tuple[str, str],
    max_regression: float,
) -> dict[str, Any]:
    """Fail-closed non-regression check (`cand >= base - max_regression`) requiring non-empty strata."""
    vc = _extract_finite_metric(regimes_cand, regime, axis, slice_name, metric_key)
    vb = _extract_finite_metric(regimes_base, regime, axis, slice_name, metric_key)
    c_ok = all(_extract_positive_count(regimes_cand, regime, axis, slice_name, ck) > 0 for ck in count_keys)
    b_ok = all(_extract_positive_count(regimes_base, regime, axis, slice_name, ck) > 0 for ck in count_keys)
    passed = (
        c_ok
        and b_ok
        and (vc is not None)
        and (vb is not None)
        and ((vc - vb) >= -float(max_regression))
    )
    return {
        "status": "pass" if passed else "fail",
        "candidate": vc,
        "reference": vb,
        "delta": (vc - vb) if (vc is not None and vb is not None) else None,
        "max_regression": float(max_regression),
    }


def compute_v12_gate(
    regime_results: dict[str, Any],
    *,
    baseline_report: dict[str, Any] | None = None,
    eval_report: dict[str, Any] | None = None,
    max_3d_only_regression: float = V12_MAX_3D_ONLY_REGRESSION,
    evaluated_regimes: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Computes fail-closed `v1.2` disjoint-dev promotion gate (`INV-V12-DEV-GATE-1`).

    Every sub-check reports `status in {"pass", "fail", "not_provided", "skipped_single_tower"}`.
    Empty strata, missing keys, `None`, or non-finite values always evaluate strictly to `"fail"`.
    When evaluating a single-tower `pvvep02_*` model (missing `"3d_plus_msa"` or `"3d_only"`),
    cross-regime checks requiring unavailable regimes report `"skipped_single_tower"`,
    `core_passed` is `None`, and `full_promotion_passed` remains strictly `False`.
    """
    ev_set: set[str] | None = set(evaluated_regimes) if evaluated_regimes is not None else None
    has_dual = (ev_set is None) or ("3d_plus_msa" in ev_set)
    has_3d = (ev_set is None) or ("3d_only" in ev_set)
    single_tower_core_skip = (ev_set is not None) and (not (has_dual and has_3d))

    if single_tower_core_skip:
        checks: dict[str, dict[str, Any]] = {
            "s669_all_dual_beats_3d": {"status": "skipped_single_tower"},
            "s669_high_neff_dual_beats_3d": {"status": "skipped_single_tower"},
            "clinvar_all_dual_beats_3d": {"status": "skipped_single_tower"},
        }
    else:
        checks = {
            "s669_all_dual_beats_3d": _check_slice_strict_gt(
                regime_results,
                regime_results,
                regime_a="3d_plus_msa",
                regime_b="3d_only",
                axis="s669",
                slice_name="all",
                metric_key="spearman_per_protein_mean",
                count_keys=("num_proteins", "num_mutations"),
            ),
            "s669_high_neff_dual_beats_3d": _check_slice_strict_gt(
                regime_results,
                regime_results,
                regime_a="3d_plus_msa",
                regime_b="3d_only",
                axis="s669",
                slice_name="high_neff",
                metric_key="spearman_per_protein_mean",
                count_keys=("num_proteins", "num_mutations"),
            ),
            "clinvar_all_dual_beats_3d": _check_slice_strict_gt(
                regime_results,
                regime_results,
                regime_a="3d_plus_msa",
                regime_b="3d_only",
                axis="clinvar_disjoint_50",
                slice_name="all",
                metric_key="auroc_per_gene_mean",
                count_keys=("num_genes", "num_variants"),
            ),
        }

    if baseline_report is None:
        checks["baseline_s669_all_dual_beats"] = {"status": "not_provided"}
        checks["baseline_clinvar_all_dual_beats"] = {"status": "not_provided"}
        checks["baseline_s669_3d_only_unseen_strict_no_regression"] = {"status": "not_provided"}
        checks["baseline_clinvar_3d_only_unseen_strict_no_regression"] = {"status": "not_provided"}
        baseline_passed: bool | None = None
    else:
        base_regimes = _walk_nested(baseline_report, "regimes")
        if has_dual:
            checks["baseline_s669_all_dual_beats"] = _check_slice_strict_gt(
                regime_results,
                base_regimes,
                regime_a="3d_plus_msa",
                regime_b="3d_plus_msa",
                axis="s669",
                slice_name="all",
                metric_key="spearman_per_protein_mean",
                count_keys=("num_proteins", "num_mutations"),
            )
            checks["baseline_clinvar_all_dual_beats"] = _check_slice_strict_gt(
                regime_results,
                base_regimes,
                regime_a="3d_plus_msa",
                regime_b="3d_plus_msa",
                axis="clinvar_disjoint_50",
                slice_name="all",
                metric_key="auroc_per_gene_mean",
                count_keys=("num_genes", "num_variants"),
            )
        else:
            checks["baseline_s669_all_dual_beats"] = {"status": "skipped_single_tower"}
            checks["baseline_clinvar_all_dual_beats"] = {"status": "skipped_single_tower"}

        if has_3d:
            checks["baseline_s669_3d_only_unseen_strict_no_regression"] = _check_slice_no_regression(
                regime_results,
                base_regimes,
                regime="3d_only",
                axis="s669",
                slice_name="unseen_strict_30pct",
                metric_key="spearman_per_protein_mean",
                count_keys=("num_proteins", "num_mutations"),
                max_regression=max_3d_only_regression,
            )
            checks["baseline_clinvar_3d_only_unseen_strict_no_regression"] = _check_slice_no_regression(
                regime_results,
                base_regimes,
                regime="3d_only",
                axis="clinvar_disjoint_50",
                slice_name="unseen_strict_30pct",
                metric_key="auroc_per_gene_mean",
                count_keys=("num_genes", "num_variants"),
                max_regression=max_3d_only_regression,
            )
        else:
            checks["baseline_s669_3d_only_unseen_strict_no_regression"] = {"status": "skipped_single_tower"}
            checks["baseline_clinvar_3d_only_unseen_strict_no_regression"] = {"status": "skipped_single_tower"}

        base_keys = (
            "baseline_s669_all_dual_beats",
            "baseline_clinvar_all_dual_beats",
            "baseline_s669_3d_only_unseen_strict_no_regression",
            "baseline_clinvar_3d_only_unseen_strict_no_regression",
        )
        if any(checks[k]["status"] == "skipped_single_tower" for k in base_keys):
            baseline_passed = None
        else:
            baseline_passed = all(checks[k]["status"] == "pass" for k in base_keys)

    if eval_report is None:
        checks["eval_monotonicity_gate"] = {"status": "not_provided", "passed": None}
        monotonicity_passed: bool | None = None
    else:
        mono_raw = _walk_nested(eval_report, "monotonicity_gate", "passed")
        mono_ok = mono_raw is True
        checks["eval_monotonicity_gate"] = {
            "status": "pass" if mono_ok else "fail",
            "passed": mono_raw if isinstance(mono_raw, bool) else None,
        }
        monotonicity_passed = mono_ok

    if single_tower_core_skip:
        core_passed: bool | None = None
    else:
        core_passed = all(
            checks[k]["status"] == "pass"
            for k in (
                "s669_all_dual_beats_3d",
                "s669_high_neff_dual_beats_3d",
                "clinvar_all_dual_beats_3d",
            )
        )
    full_promotion_passed = bool(
        (core_passed is True) and (baseline_passed is True) and (monotonicity_passed is True)
    )
    return {
        "high_neff_threshold": S669_HIGH_NEFF_THRESHOLD,
        "max_3d_only_regression": float(max_3d_only_regression),
        "core_passed": core_passed,
        "baseline_passed": baseline_passed,
        "monotonicity_passed": monotonicity_passed,
        "full_promotion_passed": full_promotion_passed,
        "passed": full_promotion_passed,
        "checks": checks,
    }


def evaluate_disjoint_dev(
    *,
    dev_dir: str | Path,
    pvvep_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    evo_checkpoint_path: str | Path | None = None,
    pvvshd_subdir: str = "auto",
    fusion_weight: float = 0.75,
    fusion_mode: str = "global",
    use_raw_weights: bool = False,
    device: str = "auto",
    amp: str = "none",
    max_tokens: int = 8_192,
    out_preds_csv: str | Path | None = None,
    baseline_json: str | Path | None = None,
    eval_json: str | Path | None = None,
) -> dict[str, Any]:
    """Runs disjoint-dev evaluation across S669 and Disjoint ClinVar 50 on the identical bimodal cohort.

    Supports `.pvvep` binaries (zero PyTorch), `v1` / `dual_tower_v2` `.pt` checkpoints, single-tower
    `pvvep02_struct3d` / `pvvep02_evo` checkpoints (zero score fabrication), and paired
    `pvvep02_struct3d` + `--evo-checkpoint pvvep02_evo` WT-free RMS-normalized late fusion.
    """
    if (pvvep_path is None) == (checkpoint_path is None):
        raise ValueError("Provide exactly one of `pvvep_path` or `checkpoint_path`")
    if pvvshd_subdir not in ("auto", "pvvshd01", "pvvshd02"):
        raise ValueError(f"pvvshd_subdir must be one of ('auto', 'pvvshd01', 'pvvshd02'), got {pvvshd_subdir!r}")
    if not math.isfinite(fusion_weight) or fusion_weight < 0.0:
        raise ValueError(f"fusion_weight must be finite >= 0.0, got {fusion_weight!r}")
    if fusion_mode not in ("global", "per_residue_convex"):
        raise ValueError(f"fusion_mode must be 'global' or 'per_residue_convex', got {fusion_mode!r}")
    if evo_checkpoint_path is not None and pvvep_path is not None:
        raise ValueError("--evo-checkpoint cannot be combined with --pvvep")

    t0 = time.perf_counter()

    # Load model metadata BEFORE loading shards so `auto` resolves pvvshd01/pvvshd02 lazily
    # and invalid checkpoint pairings fail closed before reading any shard files.
    torch_model: Any = None
    evo_model: Any = None
    torch_device: Any = None
    mmap_model: MmapPvvepModel | None = None
    graph_cfg: DualGraphConfig | None = None

    if pvvep_path is not None:
        mmap_model = MmapPvvepModel(pvvep_path)
        hdr = mmap_model.header
        graph_cfg = DualGraphConfig.for_k(
            k_neighbors=hdr.k_neighbors,
            num_rbf=hdr.num_rbf,
            max_rel_pos=hdr.max_rel_pos,
        )
        model_meta: dict[str, Any] = {
            "backend": "pvvep01_numpy_mmap",
            "path": str(Path(pvvep_path)),
            "num_members": hdr.num_members,
            "hidden_dim": hdr.hidden_dim,
            "num_layers": hdr.num_layers,
            "k_neighbors": hdr.k_neighbors,
            "payload_sha256_hex": hdr.payload_sha256.hex(),
        }
        resolved_subdir = "pvvshd01" if pvvshd_subdir == "auto" else pvvshd_subdir
    else:
        assert checkpoint_path is not None
        torch_model, torch_device, model_meta = _load_pytorch_checkpoint_model(
            Path(checkpoint_path),
            use_raw_weights=use_raw_weights,
            device_str=device,
            amp_mode=amp,
        )
        arch = model_meta.get("model_arch")
        if evo_checkpoint_path is not None:
            if arch != "pvvep02_struct3d":
                raise ValueError(
                    f"--evo-checkpoint requires --checkpoint with model_arch='pvvep02_struct3d', got {arch!r}"
                )
            evo_model, _, evo_meta = _load_pytorch_checkpoint_model(
                Path(evo_checkpoint_path),
                use_raw_weights=use_raw_weights,
                device_str=str(torch_device),
                amp_mode=amp,
            )
            if evo_meta.get("model_arch") != "pvvep02_evo":
                raise ValueError(
                    f"--evo-checkpoint must have model_arch='pvvep02_evo', got {evo_meta.get('model_arch')!r}"
                )
            model_meta = dict(model_meta)
            model_meta["backend"] = "pytorch_pvvep02_paired_late_fusion"
            model_meta["fusion_weight"] = float(fusion_weight)
            model_meta["fusion_mode"] = str(fusion_mode)
            model_meta["evo_model"] = evo_meta

        if pvvshd_subdir == "auto":
            resolved_subdir = "pvvshd02" if arch in ("pvvep02_struct3d", "pvvep02_evo") else "pvvshd01"
        else:
            resolved_subdir = pvvshd_subdir

        if arch not in ("pvvep02_struct3d", "pvvep02_evo"):
            ref_cfg = model_meta["model_config"]
            graph_cfg = DualGraphConfig.for_k(
                k_neighbors=int(ref_cfg["k_neighbors"]),
                num_rbf=int(ref_cfg["num_rbf"]),
                max_rel_pos=int(ref_cfg["max_rel_pos"]),
            )

    try:
        ds = load_disjoint_dev_dataset(dev_dir, pvvshd_subdir=resolved_subdir)
    except Exception:
        if mmap_model is not None:
            mmap_model.close()
        raise

    arch = model_meta.get("model_arch")
    is_v2_paired = (arch == "pvvep02_struct3d") and (evo_model is not None)
    is_v2_single_3d = (arch == "pvvep02_struct3d") and (evo_model is None)
    is_v2_single_evo = arch == "pvvep02_evo"
    is_v2 = is_v2_paired or is_v2_single_3d or is_v2_single_evo
    is_dual_tower = arch == "dual_tower_v2"

    if is_v2_single_3d:
        evaluated_regimes: tuple[str, ...] = ("3d_only",)
        single_tower_mode = True
    elif is_v2_single_evo:
        evaluated_regimes = ("msa_only",)
        single_tower_mode = True
    else:
        evaluated_regimes = ("3d_plus_msa", "3d_only", "msa_only")
        single_tower_mode = False

    dt_build_fn: Any = None
    dt_score_fn: Any = None
    if is_dual_tower:
        from .model_dual_tower import (
            build_dual_tower_sample_numpy as dt_build_fn,
            score_dual_tower_samples_for_dev as dt_score_fn,
        )

    v2_build_3d: Any = None
    v2_build_evo: Any = None
    v2_score_3d: Any = None
    v2_score_evo: Any = None
    v2_fuse_fn: Any = None
    v2_local_weights_fn: Any = None
    if is_v2:
        from .model_v2 import (
            build_evo_v2_sample_numpy as v2_build_evo,
            build_struct3d_v2_sample_numpy as v2_build_3d,
            compute_v2_per_residue_fusion_weights as v2_local_weights_fn,
            score_evo_v2_samples_with_rms as v2_score_evo,
            score_independent_v2_late_fusion as v2_fuse_fn,
            score_struct3d_v2_samples_with_rms as v2_score_3d,
        )

    bimodal_accs: set[str] = set()
    high_neff_accs: set[str] = set()
    neff_by_acc: dict[str, float] = {}
    local_fusion_weights_by_acc: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    samples_by_regime: dict[str, list[Any]] = {r: [] for r in evaluated_regimes}
    v2_samples_3d: list[Any] = []
    v2_samples_evo: list[Any] = []
    drop_cfg = ModalityDropoutConfig()

    shard_dir_active = ds.pvvshd_dir if ds.pvvshd_dir is not None else ds.pvvshd01_dir
    try:
        with PvvshdCorpus(shard_dir_active) as corpus:
            if is_v2 and corpus.format_version != 2:
                raise ValueError(
                    f"PVVEP02 independent towers require PVVSHD02 (format_version=2) shards, "
                    f"got format_version={corpus.format_version} in {shard_dir_active}"
                )
            for idx in range(len(corpus)):
                view = corpus[idx]
                acc = view.accession
                flags = int(view.record["aux_flags"])
                has_3d = (flags & int(AuxPresenceFlags.HAS_3D_COORDS)) != 0
                has_msa = (flags & int(AuxPresenceFlags.HAS_MSA)) != 0
                if acc in ds.proteins and has_3d and has_msa:
                    bimodal_accs.add(acc)
                    n_eff_full = float(view.record["n_eff_tier_f16"][int(MsaDepthTier.FULL)])
                    neff_by_acc[acc] = n_eff_full if math.isfinite(n_eff_full) else 0.0
                    if math.isfinite(n_eff_full) and n_eff_full >= S669_HIGH_NEFF_THRESHOLD:
                        high_neff_accs.add(acc)

                    if is_v2:
                        if is_v2_paired and fusion_mode == "per_residue_convex":
                            sc_full = view.tier_scalars_f16(MsaDepthTier.FULL)
                            gap_f = sc_full[:, 2] if sc_full is not None else None
                            local_fusion_weights_by_acc[acc] = v2_local_weights_fn(
                                coord_mask=view.coord_mask_u8,
                                coord_qual_f16=view.coord_qual_f16,
                                modality=int(view.record["modality"]),
                                gap_frac=gap_f,
                                n_eff_full=neff_by_acc[acc],
                                has_msa=True,
                                fusion_weight=fusion_weight,
                            )
                        if is_v2_paired or is_v2_single_3d:
                            v2_samples_3d.append(
                                v2_build_3d(
                                    view,
                                    is_training=False,
                                    model_cfg=torch_model.cfg,
                                    dropout_cfg=drop_cfg,
                                    partner_dropout_prob=0.0,
                                    pocket_dropout_prob=0.0,
                                )
                            )
                        if is_v2_paired or is_v2_single_evo:
                            evo_cfg = evo_model.cfg if is_v2_paired else torch_model.cfg
                            v2_samples_evo.append(
                                v2_build_evo(
                                    view,
                                    is_training=False,
                                    model_cfg=evo_cfg,
                                    dropout_cfg=drop_cfg,
                                )
                            )
                    else:
                        assert graph_cfg is not None
                        for r_name, r_enum in REGIME_SPECS:
                            if is_dual_tower:
                                samples_by_regime[r_name].append(
                                    dt_build_fn(
                                        view,
                                        fusion_mode=torch_model.cfg.fusion_mode,
                                        is_training=False,
                                        forced_regime=r_enum,
                                        graph_cfg=graph_cfg,
                                        dropout_cfg=drop_cfg,
                                    )
                                )
                            else:
                                samples_by_regime[r_name].append(
                                    build_compact_sample_numpy(
                                        view,
                                        is_training=False,
                                        forced_regime=r_enum,
                                        graph_cfg=graph_cfg,
                                        dropout_cfg=drop_cfg,
                                    )
                                )
                del view

        # Cohort slices (all intersected with the identical bimodal cohort!)
        s669_slices = {
            "all": {
                acc for acc in bimodal_accs if ds.proteins[acc].axis == "s669"
            },
            "high_neff": {
                acc
                for acc in bimodal_accs
                if ds.proteins[acc].axis == "s669" and acc in high_neff_accs
            },
            "unseen_fold_only": {
                acc
                for acc in bimodal_accs
                if ds.proteins[acc].axis == "s669" and ds.proteins[acc].is_fold_held_out
            },
            "unseen_strict_30pct": {
                acc
                for acc in bimodal_accs
                if ds.proteins[acc].axis == "s669" and ds.proteins[acc].is_unseen_strict
            },
        }
        clin_slices = {
            "all": {
                acc for acc in bimodal_accs if ds.proteins[acc].axis == "clinvar"
            },
            "unseen_fold_only": {
                acc
                for acc in bimodal_accs
                if ds.proteins[acc].axis == "clinvar" and ds.proteins[acc].is_fold_held_out
            },
            "unseen_strict_30pct": {
                acc
                for acc in bimodal_accs
                if ds.proteins[acc].axis == "clinvar" and ds.proteins[acc].is_unseen_strict
            },
        }

        regime_results: dict[str, Any] = {}
        regime_score_maps: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}

        def _pack_regime_result(
            smap: dict[str, tuple[np.ndarray, np.ndarray]],
            elapsed: float,
        ) -> dict[str, Any]:
            return {
                "elapsed_secs": round(elapsed, 3),
                "s669": {
                    sl_name: _evaluate_s669_slice(
                        list(ds.s669_mutations), smap, sl_accs
                    )
                    for sl_name, sl_accs in s669_slices.items()
                },
                "clinvar_disjoint_50": {
                    sl_name: _evaluate_clinvar_slice(
                        list(ds.clinvar_mutations), smap, sl_accs
                    )
                    for sl_name, sl_accs in clin_slices.items()
                },
            }

        if is_v2:
            smap_3d: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            sigma_3d_map: dict[str, float] = {}
            smap_evo: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            sigma_evo_map: dict[str, float] = {}

            if is_v2_paired or is_v2_single_3d:
                t_3d = time.perf_counter()
                smap_3d, sigma_3d_map = v2_score_3d(
                    torch_model,
                    torch_device,
                    v2_samples_3d,
                    amp_mode=amp,
                    max_tokens=max_tokens,
                )
                dt_3d = time.perf_counter() - t_3d
                regime_score_maps["3d_only"] = smap_3d
                regime_results["3d_only"] = _pack_regime_result(smap_3d, dt_3d)

            if is_v2_paired or is_v2_single_evo:
                t_evo = time.perf_counter()
                target_evo_model = evo_model if is_v2_paired else torch_model
                smap_evo, sigma_evo_map = v2_score_evo(
                    target_evo_model,
                    torch_device,
                    v2_samples_evo,
                    amp_mode=amp,
                    max_tokens=max_tokens,
                )
                dt_evo = time.perf_counter() - t_evo
                regime_score_maps["msa_only"] = smap_evo
                regime_results["msa_only"] = _pack_regime_result(smap_evo, dt_evo)

            if is_v2_paired:
                t_fus = time.perf_counter()
                smap_dual: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                for acc in sorted(bimodal_accs):
                    de_3d, aa_u8 = smap_3d[acc]
                    de_evo, _ = smap_evo[acc]
                    alpha_3d, beta_evo = local_fusion_weights_by_acc.get(acc, (None, None))
                    de_dual = v2_fuse_fn(
                        de_3d,
                        sigma_3d_map[acc],
                        de_evo,
                        sigma_evo_map[acc],
                        neff_by_acc.get(acc, 0.0),
                        True,
                        fusion_weight=fusion_weight,
                        fusion_mode=fusion_mode,
                        alpha_3d=alpha_3d,
                        beta_evo=beta_evo,
                    )
                    smap_dual[acc] = (np.asarray(de_dual, dtype=np.float32), aa_u8)
                dt_fus = time.perf_counter() - t_fus
                regime_score_maps["3d_plus_msa"] = smap_dual
                regime_results["3d_plus_msa"] = _pack_regime_result(smap_dual, dt_fus)
        else:
            for r_name, r_enum in REGIME_SPECS:
                tr = time.perf_counter()
                if mmap_model is not None:
                    smap = _score_samples_pvvep_numpy(mmap_model, samples_by_regime[r_name])
                elif is_dual_tower:
                    smap = dt_score_fn(
                        torch_model,
                        torch_device,
                        samples_by_regime[r_name],
                        regime=r_enum,
                        amp_mode=amp,
                        max_tokens=max_tokens,
                    )
                else:
                    smap = _score_samples_pytorch_model(
                        torch_model,
                        torch_device,
                        samples_by_regime[r_name],
                        amp_mode=amp,
                        max_tokens=max_tokens,
                    )
                regime_score_maps[r_name] = smap
                regime_results[r_name] = _pack_regime_result(smap, time.perf_counter() - tr)
    finally:
        if mmap_model is not None:
            mmap_model.close()

    if out_preds_csv is not None:
        _write_predictions_csv(Path(out_preds_csv), ds, bimodal_accs, regime_score_maps)

    baseline_report: dict[str, Any] | None = None
    if baseline_json is not None:
        baseline_report = json.loads(Path(baseline_json).read_text(encoding="utf-8"))
    eval_report: dict[str, Any] | None = None
    if eval_json is not None:
        eval_report = json.loads(Path(eval_json).read_text(encoding="utf-8"))
    v12_gate = compute_v12_gate(
        regime_results,
        baseline_report=baseline_report,
        eval_report=eval_report,
        evaluated_regimes=evaluated_regimes if single_tower_mode else None,
    )

    return {
        "schema_version": "VEP_DISJOINT_DEV_EVAL_V1",
        "dev_dir": str(ds.dev_dir),
        "pvvshd_subdir": resolved_subdir,
        "model": model_meta,
        "evaluated_regimes": list(evaluated_regimes),
        "single_tower_mode": single_tower_mode,
        "strictly_non_proteingym": True,
        "max_id_to_proteingym_overall": ds.manifest.get("max_id_to_proteingym_overall"),
        "bimodal_cohort_counts": {
            "s669_all": len(s669_slices["all"]),
            "s669_high_neff": len(s669_slices["high_neff"]),
            "s669_unseen_fold_only": len(s669_slices["unseen_fold_only"]),
            "s669_unseen_strict_30pct": len(s669_slices["unseen_strict_30pct"]),
            "clinvar_all": len(clin_slices["all"]),
            "clinvar_unseen_fold_only": len(clin_slices["unseen_fold_only"]),
            "clinvar_unseen_strict_30pct": len(clin_slices["unseen_strict_30pct"]),
        },
        "sign_conventions": ds.manifest.get("sign_conventions", {}),
        "total_elapsed_secs": round(time.perf_counter() - t0, 3),
        "regimes": regime_results,
        "v12_gate": v12_gate,
    }


def _write_predictions_csv(
    out_path: Path,
    ds: DisjointDevDataset,
    bimodal_accs: set[str],
    regime_score_maps: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "axis", "accession", "gene_or_protein", "mutation", "target_value",
            "pvvshd01_fold", "is_fold_held_out", "is_unseen_strict",
            "delta_e_3d_plus_msa", "delta_e_3d_only", "delta_e_msa_only",
        ])

        def _fmt_regime_vals(acc: str, pos0: int, mi: int) -> list[str]:
            cells: list[str] = []
            for r, _ in REGIME_SPECS:
                rmap = regime_score_maps.get(r)
                if rmap is not None and acc in rmap:
                    cells.append(f"{float(rmap[acc][0][pos0, mi]):.6f}")
                else:
                    cells.append("")
            return cells

        for m in ds.s669_mutations:
            if m.accession not in bimodal_accs:
                continue
            pm = ds.proteins[m.accession]
            pos0 = m.pos_1based - 1
            mi = AA_TO_IDX[m.mut_aa]
            w.writerow([
                "s669", m.accession, pm.gene_or_protein, f"{m.wt_aa}{m.pos_1based}{m.mut_aa}",
                f"{m.ddg_exp:.5f}", pm.pvvshd01_fold, int(pm.is_fold_held_out), int(pm.is_unseen_strict),
                *_fmt_regime_vals(m.accession, pos0, mi),
            ])
        for m in ds.clinvar_mutations:
            if m.accession not in bimodal_accs:
                continue
            pm = ds.proteins[m.accession]
            pos0 = m.pos_1based - 1
            mi = AA_TO_IDX[m.mut_aa]
            w.writerow([
                "clinvar", m.accession, pm.gene_or_protein, f"{m.wt_aa}{m.pos_1based}{m.mut_aa}",
                str(m.label), pm.pvvshd01_fold, int(pm.is_fold_held_out), int(pm.is_unseen_strict),
                *_fmt_regime_vals(m.accession, pos0, mi),
            ])


def _fmt(v: float | None, digits: int = 4) -> str:
    return "   N/A" if v is None else f"{v:+.{digits}f}" if digits == 4 and v < 0 else f"{v:.{digits}f}"


def _print_summary_table(report: dict[str, Any]) -> None:
    m = report["model"]
    active_regimes = [r_name for r_name, _ in REGIME_SPECS if r_name in report.get("regimes", {})]
    print(
        f"\n=== PVVEP Disjoint Mutation Dev Set Evaluation "
        f"({m.get('backend')}, {report['total_elapsed_secs']:.2f}s) ==="
    )
    print(f"  Model:   {m.get('path')}")
    if isinstance(m.get("evo_model"), dict):
        print(
            f"  Evo:     {m['evo_model'].get('path')} "
            f"(fusion_weight={m.get('fusion_weight')}, fusion_mode={m.get('fusion_mode', 'global')})"
        )
    print(f"  Dev Dir: {report['dev_dir']} (max_id_to_proteingym={report['max_id_to_proteingym_overall']})")

    print("\n--- Axis 1: Disjoint S669 Thermostability (+delta_e vs ddG_unfolding) ---")
    print(
        f"{'Regime':<13} {'Slice':<20} {'Prots':>5} {'Muts':>5} "
        f"{'Sp(pool)':>9} {'Sp(mean)':>9} {'r(pool)':>9} {'RMSE(z)':>8}"
    )
    for r_name in active_regimes:
        for sl in ("all", "high_neff", "unseen_fold_only", "unseen_strict_30pct"):
            s = report["regimes"][r_name]["s669"][sl]
            print(
                f"{r_name:<13} {sl:<20} {s['num_proteins']:5d} {s['num_mutations']:5d} "
                f"{_fmt(s['spearman_pooled']):>9} {_fmt(s['spearman_per_protein_mean']):>9} "
                f"{_fmt(s['pearson_pooled']):>9} {_fmt(s['rmse_zscored']):>8}"
            )

    print("\n--- Axis 2: Disjoint ClinVar 50 Human Genes (-delta_e vs Pathogenic=1/Benign=0) ---")
    print(
        f"{'Regime':<13} {'Slice':<20} {'Genes':>5} {'Vars':>5} "
        f"{'AUROC(g)':>9} {'AUROC(p)':>9} {'AUPRC(g)':>9} {'Sp(g)':>9}"
    )
    for r_name in active_regimes:
        for sl in ("all", "unseen_fold_only", "unseen_strict_30pct"):
            c = report["regimes"][r_name]["clinvar_disjoint_50"][sl]
            print(
                f"{r_name:<13} {sl:<20} {c['num_genes']:5d} {c['num_variants']:5d} "
                f"{_fmt(c['auroc_per_gene_mean']):>9} {_fmt(c['auroc_pooled']):>9} "
                f"{_fmt(c['auprc_per_gene_mean']):>9} {_fmt(c['spearman_per_gene_mean']):>9}"
            )

    gate = report.get("v12_gate")
    if isinstance(gate, dict):
        print(
            f"\n--- v1.2 Promotion Gate: core_passed={gate.get('core_passed')} "
            f"full_promotion_passed={gate.get('full_promotion_passed')} ---"
        )
        for ck_name, ck_info in gate.get("checks", {}).items():
            print(f"  {ck_name:<52} {ck_info.get('status')}")


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a PVVEP .pvvep binary or .pt checkpoint on the non-ProteinGym Disjoint Mutation Dev Set."
    )
    parser.add_argument(
        "--dev-dir",
        required=True,
        help="Path to vep_disjoint_dev directory containing manifest.json, CSVs, and pvvshd01/ or pvvshd02/",
    )
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--pvvep", default=None, help="Exported zero-copy .pvvep binary (zero PyTorch required)")
    grp.add_argument("--checkpoint", default=None, help="PyTorch .pt checkpoint (uses EMA weights by default)")
    grp.add_argument("--model", default=None, help="Auto-dispatch .pvvep or .pt by file extension")
    parser.add_argument(
        "--evo-checkpoint",
        default=None,
        help="Optional PVVEP02 EvoTowerV2 .pt checkpoint paired with --checkpoint (pvvep02_struct3d) for RMS late fusion",
    )
    parser.add_argument(
        "--pvvshd-subdir",
        choices=("auto", "pvvshd01", "pvvshd02"),
        default="auto",
        help="Shard subdirectory inside --dev-dir (auto resolves pvvshd02 for pvvep02_* and pvvshd01 otherwise)",
    )
    parser.add_argument(
        "--fusion-weight",
        type=float,
        default=0.75,
        help="Late-fusion weight w for paired PVVEP02 Struct3dTowerV2 + EvoTowerV2 scoring (default: 0.75)",
    )
    parser.add_argument(
        "--fusion-mode",
        choices=("global", "per_residue_convex"),
        default="global",
        help="Zero-parameter fusion mode for paired PVVEP02 scoring: global | per_residue_convex (default: global)",
    )
    parser.add_argument("--use-raw-weights", action="store_true", help="For .pt checkpoints: use raw weights instead of EMA")
    parser.add_argument("--device", default="auto", help="For .pt checkpoints: auto | cpu | cuda")
    parser.add_argument("--amp", choices=("none", "bf16"), default="none", help="For .pt checkpoints: autocast mode")
    parser.add_argument("--max-tokens", type=int, default=8_192, help="For .pt checkpoints: padded token budget per batch")
    parser.add_argument(
        "--baseline-json",
        default=None,
        help="Optional prior eval_disjoint_dev JSON report for v1.2 baseline dominance/regression checks",
    )
    parser.add_argument(
        "--eval-json",
        default=None,
        help="Optional evaluate.py JSON report supplying monotonicity_gate.passed for v1.2 promotion gate",
    )
    parser.add_argument("--out-json", default=None, help="Optional path to write full JSON metrics report")
    parser.add_argument("--out-preds-csv", default=None, help="Optional path to write per-variant delta_e CSV")
    parser.add_argument("--json", action="store_true", help="Print JSON report to stdout instead of summary table")
    args = parser.parse_args()

    pvvep_p = args.pvvep
    ckpt_p = args.checkpoint
    if args.model is not None:
        if str(args.model).endswith(".pvvep"):
            pvvep_p = args.model
        else:
            ckpt_p = args.model

    report = evaluate_disjoint_dev(
        dev_dir=args.dev_dir,
        pvvep_path=pvvep_p,
        checkpoint_path=ckpt_p,
        evo_checkpoint_path=args.evo_checkpoint,
        pvvshd_subdir=args.pvvshd_subdir,
        fusion_weight=args.fusion_weight,
        fusion_mode=args.fusion_mode,
        use_raw_weights=args.use_raw_weights,
        device=args.device,
        amp=args.amp,
        max_tokens=args.max_tokens,
        out_preds_csv=args.out_preds_csv,
        baseline_json=args.baseline_json,
        eval_json=args.eval_json,
    )
    if args.out_json is not None:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_summary_table(report)


if __name__ == "__main__":
    _cli()
