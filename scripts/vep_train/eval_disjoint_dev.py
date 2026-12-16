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
    PVVEP07_INDEL_MODE_UNIFIED_MDI,
    PVVEP07_MAGIC,
    PVVEP07_STRUCT3D_NODE_IN_DIM,
    StructureModality,
    compute_evo_v4_shell_conservation_from_node_feat_numpy,
)
from .dataset import PvvshdCorpus
from .fold_override import (
    FoldOverrideMap,
    load_fold_override,
    validate_fold_override_sha256_match,
)
from .export_pvvep import (
    MmapPvvep07Model,
    MmapPvvepModel,
    _parse_pvvep07_indel_mode,
    compute_pvvep07_afdb_packing_c3d_numpy,
    load_checkpoint_weights_for_export,
    numpy_blend_evo_with_prod_gemme,
    numpy_infer_pvvep,
    numpy_infer_pvvep07_evo,
    numpy_infer_pvvep07_struct3d,
    numpy_pvvep07_fuse_3d_pillar,
    numpy_pvvep07_fuse_msa_pillar,
    numpy_pvvep07_fuse_towers,
    numpy_pvvep07_single_mutant_delta_e,
    numpy_pvvep07_tower_rms_scale,
    numpy_single_mutant_delta_e,
    quarantine_struct3d_query_edges_numpy,
    score_pvvep07_fused_indel_edit_unified_mdi_numpy,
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
PM07_MIN_R_H_GNN_VS_SKIPS: float = -0.05
PM07_MAX_J_RMS_SHARE: float = 0.60
PM08_LOW_PLDDT_C3D_THRESHOLD: float = 0.70
VALID_FUSION_MODES: tuple[str, ...] = (
    "global",
    "per_residue_convex",
    "c3d_gated_additive",
    "c3d_gated_additive_cons",
)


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
class ClinVarV2Mutation:
    accession: str
    gene: str
    wt_aa: str
    pos_1based: int
    mut_aa: str
    label: int  # 1 = Pathogenic, 0 = Benign
    star_tier: int
    in_v1_clinvar_50: bool
    is_multi_domain_idr: bool


@dataclass(frozen=True)
class MaveDbMutation:
    accession: str
    urn: str
    target_name: str
    license_spdx: str
    wt_aa: str
    pos_1based: int
    mut_aa: str
    fitness_score: float  # Oriented: higher = higher fitness/stability/activity
    orientation_sign: int


@dataclass(frozen=True)
class IndelDevVariant:
    """In-frame indel / delins dev variant evaluated on the unified `nats` scale."""

    accession: str
    gene_or_assay: str
    del_start: int | None
    del_end: int | None
    ins_aa: str
    mutated_sequence: str | None
    target_score: float  # Continuous fitness (higher=better) OR binary ClinVar label (1=Path, 0=Benign)
    is_binary_pathogenicity: bool
    indel_kind: str = "indel"


@dataclass(frozen=True)
class DevV2GateVerdict:
    """Typed Stage 1 / Stage 2 promotion gate verdict for `vep_disjoint_dev_v2`."""

    r_h_gnn_vs_skips: float | None
    j_rms_share: float | None
    pm07_passed: bool | None
    v1_metrics: dict[str, Any]
    v2_idr_clinvar_metrics: dict[str, Any]
    v2_mavedb_dms_metrics: dict[str, Any]
    pm08_idr_calibration: dict[str, Any]
    indels_dev_metrics: dict[str, Any] | None
    giant_clinvar_metrics: dict[str, Any] | None
    checks: dict[str, dict[str, Any]]
    stage_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "r_h_gnn_vs_skips": self.r_h_gnn_vs_skips,
            "j_rms_share": self.j_rms_share,
            "pm07_passed": self.pm07_passed,
            "v1_metrics": self.v1_metrics,
            "v2_idr_clinvar_metrics": self.v2_idr_clinvar_metrics,
            "v2_mavedb_dms_metrics": self.v2_mavedb_dms_metrics,
            "pm08_idr_calibration": self.pm08_idr_calibration,
            "indels_dev_metrics": self.indels_dev_metrics,
            "giant_clinvar_metrics": self.giant_clinvar_metrics,
            "checks": self.checks,
            "stage_passed": self.stage_passed,
        }


@dataclass(frozen=True)
class DisjointDevDataset:
    dev_dir: Path
    pvvshd01_dir: Path
    manifest: dict[str, Any]
    proteins: dict[str, DevProteinMeta]
    s669_mutations: tuple[S669Mutation, ...]
    clinvar_mutations: tuple[ClinVarMutation, ...]
    pvvshd_dir: Path | None = None
    is_v2: bool = False
    clinvar_v2_mutations: tuple[ClinVarV2Mutation, ...] = ()
    mavedb_mutations: tuple[MaveDbMutation, ...] = ()
    indel_variants: tuple[IndelDevVariant, ...] = ()

    def __post_init__(self) -> None:
        if self.pvvshd_dir is None:
            object.__setattr__(self, "pvvshd_dir", self.pvvshd01_dir)


def load_disjoint_dev_dataset(
    dev_dir: str | Path,
    pvvshd_subdir: str | None = None,
) -> DisjointDevDataset:
    """Loads v1 (`manifest.json`, `dev_proteins.csv`, `s669_disjoint.csv`, `clinvar_disjoint_50.csv`)
    and optional v2 (`manifest_v2.json`, `clinvar_v2_idr.csv`, `mavedb_dms_v2.csv`) dev panels.

    Resolves `pvvshd_subdir` (`pvvshd01` when `None`, or explicit e.g. `pvvshd02`) BEFORE validating
    `(shard_dir / "manifest.json").is_file()`, so `pvvshd02`-only workspaces succeed without `pvvshd01/`.
    """
    root = Path(dev_dir)
    manifest_v2_path = root / "manifest_v2.json"
    manifest_path = manifest_v2_path if manifest_v2_path.is_file() else (root / "manifest.json")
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

    clin_v2_muts: list[ClinVarV2Mutation] = []
    clin_v2_csv = root / "clinvar_v2_idr.csv"
    if clin_v2_csv.is_file():
        with clin_v2_csv.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                clin_v2_muts.append(
                    ClinVarV2Mutation(
                        accession=row["accession"].strip(),
                        gene=row["gene"].strip(),
                        wt_aa=row["wt_aa"].strip().upper(),
                        pos_1based=int(row["pos_1based"]),
                        mut_aa=row["mut_aa"].strip().upper(),
                        label=int(row["label"]),
                        star_tier=int(row.get("star_tier", 1)),
                        in_v1_clinvar_50=bool(int(row.get("in_v1_clinvar_50", 0))),
                        is_multi_domain_idr=bool(int(row.get("is_multi_domain_idr", 0))),
                    )
                )

    mavedb_muts: list[MaveDbMutation] = []
    mavedb_csv = root / "mavedb_dms_v2.csv"
    if mavedb_csv.is_file():
        with mavedb_csv.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                mavedb_muts.append(
                    MaveDbMutation(
                        accession=row["accession"].strip(),
                        urn=row["urn"].strip(),
                        target_name=row["target_name"].strip(),
                        license_spdx=row["license_spdx"].strip(),
                        wt_aa=row["wt_aa"].strip().upper(),
                        pos_1based=int(row["pos_1based"]),
                        mut_aa=row["mut_aa"].strip().upper(),
                        fitness_score=float(row["fitness_score"]),
                        orientation_sign=int(row.get("orientation_sign", 1)),
                    )
                )

    indel_vars: list[IndelDevVariant] = []
    uniprot_to_acc = {pm.uniprot_ac: acc for acc, pm in proteins.items() if pm.uniprot_ac}
    for indel_csv_name in ("indels_dev.csv", "all_indels.csv"):
        indel_csv = root / indel_csv_name
        if not indel_csv.is_file():
            continue
        with indel_csv.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                acc_raw = (row.get("accession") or "").strip()
                if not acc_raw:
                    uac = (row.get("UniProt_ID") or row.get("uniprot_ac") or "").strip()
                    acc_raw = uniprot_to_acc.get(uac, uac)
                if not acc_raw:
                    continue
                mut_seq = (row.get("mutated_sequence") or "").strip().upper() or None
                ds_raw = (row.get("del_start") or "").strip()
                de_raw = (row.get("del_end") or "").strip()
                del_s = int(ds_raw) if ds_raw else None
                del_e = int(de_raw) if de_raw else None
                ins_s = (row.get("ins_aa") or "").strip().upper()
                if "clinvar_label" in row and (row.get("clinvar_label") or "").strip() != "":
                    tgt_val = float(row["clinvar_label"])
                    is_bin = True
                elif "label" in row and (row.get("label") or "").strip() != "":
                    tgt_val = float(row["label"])
                    is_bin = True
                elif "fitness_score" in row and (row.get("fitness_score") or "").strip() != "":
                    tgt_val = float(row["fitness_score"])
                    is_bin = False
                elif "score" in row and (row.get("score") or "").strip() != "":
                    tgt_val = float(row["score"])
                    is_bin = False
                else:
                    continue
                indel_vars.append(
                    IndelDevVariant(
                        accession=acc_raw,
                        gene_or_assay=(
                            row.get("gene_symbol") or row.get("gene") or row.get("DMS_id") or acc_raw
                        ).strip(),
                        del_start=del_s,
                        del_end=del_e,
                        ins_aa=ins_s,
                        mutated_sequence=mut_seq,
                        target_score=tgt_val,
                        is_binary_pathogenicity=is_bin,
                        indel_kind=(row.get("indel_kind") or "indel").strip(),
                    )
                )
        break

    is_v2 = (
        manifest.get("schema_version") == "VEP_DISJOINT_DEV_MANIFEST_V2"
        or bool(clin_v2_muts)
        or bool(mavedb_muts)
        or bool(indel_vars)
    )

    return DisjointDevDataset(
        dev_dir=root,
        pvvshd01_dir=pvvshd_dir,
        pvvshd_dir=pvvshd_dir,
        manifest=manifest,
        proteins=proteins,
        s669_mutations=tuple(s669_muts),
        clinvar_mutations=tuple(clin_muts),
        is_v2=is_v2,
        clinvar_v2_mutations=tuple(clin_v2_muts),
        mavedb_mutations=tuple(mavedb_muts),
        indel_variants=tuple(indel_vars),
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
    ckpt_fo_sha = payload.get("fold_override_sha256") or (payload.get("train_config") or {}).get(
        "fold_override_sha256"
    )
    model_arch = payload.get("model_arch") or (payload.get("model_config") or {}).get("model_arch")
    if model_arch == "dual_tower_v2":
        from .model_dual_tower import load_dual_tower_checkpoint_for_eval

        m_dt, d_dt, meta_dt = load_dual_tower_checkpoint_for_eval(
            ckpt_path,
            payload=payload,
            use_raw_weights=use_raw_weights,
            device_str=device_str,
            amp_mode=amp_mode,
        )
        if ckpt_fo_sha is not None:
            meta_dt["fold_override_sha256"] = ckpt_fo_sha
        return m_dt, d_dt, meta_dt
    if model_arch in (
        "pvvep02_struct3d",
        "pvvep07_struct3d",
        "pvvep08_struct3d",
        "pvvep02_evo",
        "pvvep04_evo",
        "pvvep07_evo",
        "pvvep08_evo",
    ):
        from .model_v2 import load_v2_tower_checkpoint_for_eval

        m_v2, d_v2, meta_v2 = load_v2_tower_checkpoint_for_eval(
            ckpt_path,
            payload=payload,
            use_raw_weights=use_raw_weights,
            device_str=device_str,
            amp_mode=amp_mode,
        )
        if ckpt_fo_sha is not None:
            meta_v2["fold_override_sha256"] = ckpt_fo_sha
        return m_v2, d_v2, meta_v2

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
        "fold_override_sha256": ckpt_fo_sha,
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


def _score_evo_v2_samples_with_rms_and_pm07(
    model: Any,
    device: Any,
    samples: list[Any],
    *,
    amp_mode: str = "none",
    max_tokens: int = 8_192,
    fusion_mode: str = "per_residue_convex",
    drop_hopfield: bool = False,
) -> tuple[
    dict[str, tuple[np.ndarray, np.ndarray]],
    dict[str, float],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, Any],
]:
    """Single-pass `EvoTowerV2` evaluator returning:
      - `score_map`: `{acc: (delta_e[L, 20], aa_u8[L])}`
      - `sigma_map`: `{acc: sigma_evo}` (exact `V2FusionMode` site-weighted RMS)
      - `de_h_gnn_map`: `{acc: delta_e_h_gnn[L, 20]}` (for exact variant-level `PM-07` `r_h_gnn_vs_skips`)
      - `de_h_skip_map`: `{acc: delta_e_h_skip[L, 20]}`
      - `site_pm07`: site-level `h_gnn_rms`, `h_skip_rms`, `h_i_rms`, `j_rms`, `cond_total_rms`,
        `j_rms_share`, `j_rms_over_total`, `j_var_share`, `r_h_gnn_vs_skips_all_sites`.
    """
    import torch

    from .model import potts_conditional_logits, score_single_mutant_delta_e
    from .model_v2 import (
        EVO_V4_OFF_HAS_MSA_COL,
        EvoTowerV4,
        V2FusionMode,
        collate_evo_v2_batch,
        collate_evo_v4_batch,
        compute_evo_v4_conditional_and_rms_padded,
        compute_tower_rms_scale,
    )

    is_v4_evo = isinstance(model, EvoTowerV4)
    mode = V2FusionMode(str(fusion_mode))
    use_conf_rms = mode in (
        V2FusionMode.C3D_GATED_ADDITIVE,
        V2FusionMode.C3D_GATED_ADDITIVE_CONS,
    )

    ordered = sorted(samples, key=lambda s: s.seq_len)
    batches: list[list[Any]] = []
    cur: list[Any] = []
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
    score_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    sigma_map: dict[str, float] = {}
    de_h_gnn_map: dict[str, np.ndarray] = {}
    de_h_skip_map: dict[str, np.ndarray] = {}

    sum_sq_h_gnn = 0.0
    sum_sq_h_skip = 0.0
    sum_sq_h_i = 0.0
    sum_sq_j = 0.0
    sum_sq_total = 0.0
    sum_prod_gnn_skip = 0.0
    total_aa_entries = 0

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for b_samples in batches:
                if hasattr(b_samples[0], "blosum_pca4_edge"):
                    from .pvvep08 import collate_evo_v6_batch

                    batch_cpu = collate_evo_v6_batch(b_samples)
                elif hasattr(b_samples[0], "gauss_dca_edge_stats"):
                    from .evo_v5 import collate_evo_v5_batch

                    batch_cpu = collate_evo_v5_batch(b_samples)
                else:
                    batch_cpu = collate_evo_v4_batch(b_samples) if is_v4_evo else collate_evo_v2_batch(b_samples)
                batch = {
                    k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                    for k, v in batch_cpu.items()
                }
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    outputs = (
                        model(batch, return_aux=False, materialize_dense_j=True)
                        if is_v4_evo
                        else model(batch, return_aux=False)
                    )

                h_i = outputs.h_i.to(torch.float32)
                j_ij = outputs.J_ij.to(torch.float32)
                h_gnn = (
                    outputs.h_gnn.to(torch.float32)
                    if outputs.h_gnn is not None
                    else h_i
                )
                h_skip = (
                    outputs.h_skip.to(torch.float32)
                    if outputs.h_skip is not None
                    else torch.zeros_like(h_i)
                )
                nbr_idx = batch["nbr_idx"].to(torch.long)
                edge_mask = batch["edge_mask"].to(torch.bool)
                aa_u8 = batch["aa_u8"].to(torch.long)
                res_mask = batch["res_mask"].to(torch.bool)

                col_flag_idx = EVO_V4_OFF_HAS_MSA_COL if is_v4_evo else 71
                site_w = (
                    (batch["node_feat"][..., col_flag_idx] > 0.5).to(torch.float32)
                    if use_conf_rms
                    else None
                )
                if is_v4_evo:
                    cond_total, de_t, sig_t = compute_evo_v4_conditional_and_rms_padded(
                        outputs, batch, site_weights=site_w, drop_hopfield=drop_hopfield
                    )
                    de_batch = de_t.cpu().numpy()
                    sigmas = sig_t.cpu().tolist()
                else:
                    de_batch = score_single_mutant_delta_e(
                        h_i, j_ij, nbr_idx, edge_mask, aa_u8
                    ).cpu().numpy()
                    sigmas = compute_tower_rms_scale(
                        h_i,
                        j_ij,
                        nbr_idx,
                        edge_mask,
                        aa_u8,
                        res_mask,
                        site_weights=site_w,
                    ).cpu().tolist()
                    cond_total = potts_conditional_logits(h_i, j_ij, nbr_idx, edge_mask, aa_u8)

                # Exact PM-07 conditional logit decomposition in fp32
                z_total = cond_total - cond_total.mean(dim=-1, keepdim=True)
                cond_j = cond_total - h_i
                z_j = cond_j - cond_j.mean(dim=-1, keepdim=True)
                z_gnn = h_gnn - h_gnn.mean(dim=-1, keepdim=True)
                z_skip = h_skip - h_skip.mean(dim=-1, keepdim=True)
                z_hi = h_i - h_i.mean(dim=-1, keepdim=True)

                rm_f = res_mask.unsqueeze(-1).to(torch.float32)
                sum_sq_h_gnn += float(((z_gnn * z_gnn) * rm_f).sum().item())
                sum_sq_h_skip += float(((z_skip * z_skip) * rm_f).sum().item())
                sum_sq_h_i += float(((z_hi * z_hi) * rm_f).sum().item())
                sum_sq_j += float(((z_j * z_j) * rm_f).sum().item())
                sum_sq_total += float(((z_total * z_total) * rm_f).sum().item())
                sum_prod_gnn_skip += float(((z_gnn * z_skip) * rm_f).sum().item())
                total_aa_entries += int(res_mask.sum().item()) * NUM_AA_CHANNELS

                # Single-mutant delta-E for h_gnn and h_skip separately
                wt_safe = aa_u8.clamp(0, NUM_AA_CHANNELS - 1).unsqueeze(-1)
                wt_gnn = h_gnn.gather(dim=-1, index=wt_safe)
                wt_skip = h_skip.gather(dim=-1, index=wt_safe)
                de_gnn_b = (h_gnn - wt_gnn).cpu().numpy()
                de_skip_b = (h_skip - wt_skip).cpu().numpy()

                for bi, s in enumerate(b_samples):
                    score_map[s.accession] = (de_batch[bi, : s.seq_len].copy(), s.aa_u8.copy())
                    sigma_map[s.accession] = float(sigmas[bi])
                    de_h_gnn_map[s.accession] = de_gnn_b[bi, : s.seq_len].copy()
                    de_h_skip_map[s.accession] = de_skip_b[bi, : s.seq_len].copy()
    finally:
        if was_training:
            model.train()

    denom_n = float(max(total_aa_entries, 1))
    h_gnn_rms = math.sqrt(sum_sq_h_gnn / denom_n)
    h_skip_rms = math.sqrt(sum_sq_h_skip / denom_n)
    h_i_rms = math.sqrt(sum_sq_h_i / denom_n)
    j_rms = math.sqrt(sum_sq_j / denom_n)
    cond_total_rms = math.sqrt(sum_sq_total / denom_n)

    j_rms_share = (j_rms / (h_i_rms + j_rms)) if (h_i_rms + j_rms) > 1e-12 else 0.0
    j_rms_over_total = (j_rms / cond_total_rms) if cond_total_rms > 1e-12 else 0.0
    j_var_share = (
        (j_rms * j_rms) / (h_i_rms * h_i_rms + j_rms * j_rms)
        if (h_i_rms * h_i_rms + j_rms * j_rms) > 1e-12
        else 0.0
    )
    if sum_sq_h_gnn > 1e-12 and sum_sq_h_skip > 1e-12:
        r_all_sites: float | None = float(
            np.clip(sum_prod_gnn_skip / math.sqrt(sum_sq_h_gnn * sum_sq_h_skip), -1.0, 1.0)
        )
    else:
        r_all_sites = None

    site_pm07: dict[str, Any] = {
        "num_sites_evaluated": int(total_aa_entries // NUM_AA_CHANNELS),
        "h_gnn_rms": round(h_gnn_rms, 6),
        "h_skip_rms": round(h_skip_rms, 6),
        "h_i_rms": round(h_i_rms, 6),
        "j_rms": round(j_rms, 6),
        "cond_total_rms": round(cond_total_rms, 6),
        "j_rms_share": round(j_rms_share, 6),
        "j_rms_over_total": round(j_rms_over_total, 6),
        "j_var_share": round(j_var_share, 6),
        "r_h_gnn_vs_skips_all_sites": round(r_all_sites, 6) if r_all_sites is not None else None,
    }
    return score_map, sigma_map, de_h_gnn_map, de_h_skip_map, site_pm07


def compute_pm07_diagnostics(
    ds: DisjointDevDataset,
    allowed_accs: set[str],
    de_h_gnn_map: dict[str, np.ndarray],
    de_h_skip_map: dict[str, np.ndarray],
    site_pm07: dict[str, Any],
) -> dict[str, Any]:
    """Computes variant-level `r_h_gnn_vs_skips` across evaluated dev variants and merges `PM-07` gate."""
    gnn_vals: list[float] = []
    skip_vals: list[float] = []
    seen_muts: set[tuple[str, int, str]] = set()

    def _collect(acc: str, pos_1based: int, mut_aa: str) -> None:
        if acc not in allowed_accs or acc not in de_h_gnn_map or acc not in de_h_skip_map:
            return
        pos0 = pos_1based - 1
        mi = AA_TO_IDX.get(mut_aa, -1)
        if mi < 0 or not (0 <= pos0 < de_h_gnn_map[acc].shape[0]):
            return
        mkey = (acc, pos0, mut_aa)
        if mkey in seen_muts:
            return
        seen_muts.add(mkey)
        gnn_vals.append(float(de_h_gnn_map[acc][pos0, mi]))
        skip_vals.append(float(de_h_skip_map[acc][pos0, mi]))

    for m in ds.s669_mutations:
        _collect(m.accession, m.pos_1based, m.mut_aa)
    for m in ds.clinvar_mutations:
        _collect(m.accession, m.pos_1based, m.mut_aa)
    for m in ds.clinvar_v2_mutations:
        _collect(m.accession, m.pos_1based, m.mut_aa)
    for m in ds.mavedb_mutations:
        _collect(m.accession, m.pos_1based, m.mut_aa)

    r_var = compute_pearson_numpy(
        np.asarray(gnn_vals, dtype=np.float64),
        np.asarray(skip_vals, dtype=np.float64),
    )
    j_share = float(site_pm07["j_rms_share"])
    r_ok = (r_var is not None) and (r_var >= PM07_MIN_R_H_GNN_VS_SKIPS)
    j_ok = math.isfinite(j_share) and (j_share <= PM07_MAX_J_RMS_SHARE)
    return {
        **site_pm07,
        "num_variants_evaluated": len(gnn_vals),
        "r_h_gnn_vs_skips": round(r_var, 6) if r_var is not None else None,
        "min_r_h_gnn_vs_skips_threshold": PM07_MIN_R_H_GNN_VS_SKIPS,
        "max_j_rms_share_threshold": PM07_MAX_J_RMS_SHARE,
        "r_h_gnn_vs_skips_passed": bool(r_ok),
        "j_rms_share_passed": bool(j_ok),
        "pm07_passed": bool(r_ok and j_ok),
    }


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


def _evaluate_mavedb_slice(
    mutations: list[MaveDbMutation],
    score_map: dict[str, tuple[np.ndarray, np.ndarray]],
    allowed_accs: set[str],
) -> dict[str, Any]:
    """Evaluates MaveDB DMS assays (`+delta_e` vs oriented `fitness_score`, higher = fitter)."""
    by_assay: dict[str, list[tuple[float, float]]] = defaultdict(list)
    meta_by_assay: dict[str, tuple[str, str, str, int]] = {}
    pooled_pred: list[float] = []
    pooled_fit: list[float] = []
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
        by_assay[m.accession].append((pred, m.fitness_score))
        meta_by_assay[m.accession] = (m.urn, m.target_name, m.license_spdx, m.orientation_sign)
        pooled_pred.append(pred)
        pooled_fit.append(m.fitness_score)

    if wt_mismatches > 0:
        raise ValueError(f"MaveDB WT residue mismatch count={wt_mismatches} (must be 0)")

    p_arr = np.asarray(pooled_pred, dtype=np.float64)
    y_arr = np.asarray(pooled_fit, dtype=np.float64)

    per_assay_rho: list[float] = []
    per_assay_r: list[float] = []
    per_assay_detail: list[dict[str, Any]] = []
    for acc in sorted(by_assay.keys()):
        pairs = by_assay[acc]
        px = np.asarray([u[0] for u in pairs], dtype=np.float64)
        py = np.asarray([u[1] for u in pairs], dtype=np.float64)
        rho = compute_spearman_numpy(px, py)
        rr = compute_pearson_numpy(px, py)
        if rho is not None:
            per_assay_rho.append(rho)
        if rr is not None:
            per_assay_r.append(rr)
        urn, tname, lic, sign = meta_by_assay[acc]
        per_assay_detail.append(
            {
                "accession": acc,
                "urn": urn,
                "target_name": tname,
                "license_spdx": lic,
                "orientation_sign": sign,
                "num_variants": len(pairs),
                "spearman": round(rho, 6) if rho is not None else None,
                "pearson": round(rr, 6) if rr is not None else None,
            }
        )

    return {
        "num_assays": len(by_assay),
        "num_assays_evaluable": len(per_assay_rho),
        "num_variants": int(p_arr.size),
        "spearman_per_assay_mean": float(np.mean(per_assay_rho)) if per_assay_rho else None,
        "spearman_pooled": compute_spearman_numpy(p_arr, y_arr),
        "pearson_per_assay_mean": float(np.mean(per_assay_r)) if per_assay_r else None,
        "pearson_pooled": compute_pearson_numpy(p_arr, y_arr),
        "per_assay": per_assay_detail,
    }


def _evaluate_pm08_idr_calibration(
    mutations: list[ClinVarMutation] | list[ClinVarV2Mutation],
    score_map: dict[str, tuple[np.ndarray, np.ndarray]],
    c3d_by_acc: dict[str, np.ndarray],
    idr_accs: set[str],
    *,
    low_plddt_threshold: float = PM08_LOW_PLDDT_C3D_THRESHOLD,
) -> dict[str, Any]:
    """Computes mechanistic `PM-08` IDR-vs-domain `ΔE` calibration on multi-domain IDR ClinVar genes.

    Measures mean/std `ΔE` across `(benign/pathogenic) x (low_plddt/high_c3d)` strata, the cross-region
    gap `mean(ΔE | benign, low_plddt) - mean(ΔE | pathogenic, high_c3d)`, cross-region AUROC
    separating pathogenic high-c3d from benign low-pLDDT using `-ΔE`, and per-gene/pooled AUROC
    on the `multi_domain_idr` stratum.
    """
    buckets: dict[str, list[float]] = {
        "benign_low_plddt": [],
        "pathogenic_low_plddt": [],
        "benign_high_c3d": [],
        "pathogenic_high_c3d": [],
    }
    by_gene: dict[str, list[tuple[float, int]]] = defaultdict(list)
    pooled_path_score: list[float] = []
    pooled_label: list[int] = []

    for m in mutations:
        if m.accession not in idr_accs or m.accession not in score_map or m.accession not in c3d_by_acc:
            continue
        de_mat, aa_u8 = score_map[m.accession]
        c3d_arr = c3d_by_acc[m.accession]
        pos0 = m.pos_1based - 1
        wt_idx = AA_TO_IDX.get(m.wt_aa, -1)
        mut_idx = AA_TO_IDX.get(m.mut_aa, -1)
        if not (0 <= pos0 < de_mat.shape[0]) or wt_idx < 0 or mut_idx < 0:
            continue
        if int(aa_u8[pos0]) != wt_idx:
            continue
        de_val = float(de_mat[pos0, mut_idx])
        c3d_val = float(c3d_arr[pos0])
        is_low = c3d_val < low_plddt_threshold
        if m.label == 0:
            buckets["benign_low_plddt" if is_low else "benign_high_c3d"].append(de_val)
        else:
            buckets["pathogenic_low_plddt" if is_low else "pathogenic_high_c3d"].append(de_val)
        by_gene[m.accession].append((-de_val, m.label))
        pooled_path_score.append(-de_val)
        pooled_label.append(m.label)

    def _bucket_stats(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"count": 0, "mean_delta_e": None, "std_delta_e": None}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(arr.size),
            "mean_delta_e": round(float(arr.mean()), 6),
            "std_delta_e": round(float(arr.std()), 6),
        }

    b_stats = {k: _bucket_stats(v) for k, v in buckets.items()}
    m_ben_low = b_stats["benign_low_plddt"]["mean_delta_e"]
    m_pat_hi = b_stats["pathogenic_high_c3d"]["mean_delta_e"]
    gap = (
        round(float(m_ben_low - m_pat_hi), 6)
        if (m_ben_low is not None and m_pat_hi is not None)
        else None
    )

    cross_scores = np.asarray(
        [-x for x in buckets["benign_low_plddt"]] + [-x for x in buckets["pathogenic_high_c3d"]],
        dtype=np.float64,
    )
    cross_labels = np.asarray(
        [0] * len(buckets["benign_low_plddt"]) + [1] * len(buckets["pathogenic_high_c3d"]),
        dtype=np.int64,
    )
    auroc_cross = compute_auroc_numpy(cross_scores, cross_labels)

    per_gene_auroc: list[float] = []
    for pairs in by_gene.values():
        auc = compute_auroc_numpy(
            np.asarray([u[0] for u in pairs], dtype=np.float64),
            np.asarray([u[1] for u in pairs], dtype=np.int64),
        )
        if auc is not None:
            per_gene_auroc.append(auc)

    return {
        "low_plddt_c3d_threshold": float(low_plddt_threshold),
        "num_idr_genes": len(by_gene),
        "num_idr_genes_evaluable_auroc": len(per_gene_auroc),
        "num_variants": len(pooled_label),
        "auroc_per_gene_mean": float(np.mean(per_gene_auroc)) if per_gene_auroc else None,
        "auroc_pooled": compute_auroc_numpy(
            np.asarray(pooled_path_score, dtype=np.float64),
            np.asarray(pooled_label, dtype=np.int64),
        ),
        "benign_low_minus_path_high_delta_e": gap,
        "auroc_benign_low_vs_path_high": round(auroc_cross, 6) if auroc_cross is not None else None,
        "strata": b_stats,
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


def compute_dev_v2_stage1_gate(
    regime_results: dict[str, Any],
    *,
    pm07_diagnostics: dict[str, Any] | None = None,
    baseline_v12_report: dict[str, Any] | None = None,
    baseline_v20_report: dict[str, Any] | None = None,
    indels_dev_metrics: dict[str, Any] | None = None,
    giant_clinvar_metrics: dict[str, Any] | None = None,
) -> DevV2GateVerdict:
    """Computes typed `DevV2GateVerdict` for `vep_disjoint_dev_v2` Stage 1 / Stage 2 promotion."""
    checks: dict[str, dict[str, Any]] = {}

    r_gnn_skip: float | None = None
    j_share: float | None = None
    pm07_passed: bool | None = None
    if pm07_diagnostics is not None:
        r_raw = pm07_diagnostics.get("r_h_gnn_vs_skips")
        j_raw = pm07_diagnostics.get("j_rms_share")
        r_gnn_skip = float(r_raw) if isinstance(r_raw, (int, float)) and math.isfinite(float(r_raw)) else None
        j_share = float(j_raw) if isinstance(j_raw, (int, float)) and math.isfinite(float(j_raw)) else None
        r_ok = (r_gnn_skip is not None) and (r_gnn_skip >= PM07_MIN_R_H_GNN_VS_SKIPS)
        j_ok = (j_share is not None) and (j_share <= PM07_MAX_J_RMS_SHARE)
        checks["pm07_r_h_gnn_vs_skips"] = {
            "status": "pass" if r_ok else "fail",
            "value": r_gnn_skip,
            "threshold_min": PM07_MIN_R_H_GNN_VS_SKIPS,
        }
        checks["pm07_j_rms_share"] = {
            "status": "pass" if j_ok else "fail",
            "value": j_share,
            "threshold_max": PM07_MAX_J_RMS_SHARE,
        }
        pm07_passed = bool(r_ok and j_ok)
    else:
        checks["pm07_r_h_gnn_vs_skips"] = {"status": "not_applicable"}
        checks["pm07_j_rms_share"] = {"status": "not_applicable"}

    has_msa = "msa_only" in regime_results
    has_dual = "3d_plus_msa" in regime_results

    if baseline_v12_report is not None and has_msa:
        base_v12_regimes = _walk_nested(baseline_v12_report, "regimes")
        checks["stage1_msa_only_beats_v12_clinvar_50"] = _check_slice_strict_gt(
            regime_results,
            base_v12_regimes,
            regime_a="msa_only",
            regime_b="msa_only",
            axis="clinvar_disjoint_50",
            slice_name="all",
            metric_key="auroc_per_gene_mean",
            count_keys=("num_genes", "num_variants"),
        )
        checks["stage1_msa_only_beats_v12_s669"] = _check_slice_strict_gt(
            regime_results,
            base_v12_regimes,
            regime_a="msa_only",
            regime_b="msa_only",
            axis="s669",
            slice_name="all",
            metric_key="spearman_per_protein_mean",
            count_keys=("num_proteins", "num_mutations"),
        )
    else:
        checks["stage1_msa_only_beats_v12_clinvar_50"] = {
            "status": "not_provided" if baseline_v12_report is None else "skipped_single_tower"
        }
        checks["stage1_msa_only_beats_v12_s669"] = {
            "status": "not_provided" if baseline_v12_report is None else "skipped_single_tower"
        }

    if baseline_v20_report is not None and has_dual:
        base_v20_regimes = _walk_nested(baseline_v20_report, "regimes")
        checks["stage1_fused_beats_v20_idr_clinvar"] = _check_slice_strict_gt(
            regime_results,
            base_v20_regimes,
            regime_a="3d_plus_msa",
            regime_b="3d_plus_msa",
            axis="clinvar_v2_idr",
            slice_name="multi_domain_idr",
            metric_key="auroc_per_gene_mean",
            count_keys=("num_genes", "num_variants"),
        )
    else:
        checks["stage1_fused_beats_v20_idr_clinvar"] = {
            "status": "not_provided" if baseline_v20_report is None else "skipped_single_tower"
        }

    primary_regime = "3d_plus_msa" if has_dual else ("msa_only" if has_msa else "3d_only")
    prim = regime_results.get(primary_regime, {})

    v1_summary = {
        "primary_regime": primary_regime,
        "s669_all_spearman_mean": _extract_finite_metric(prim, "s669", "all", "spearman_per_protein_mean"),
        "s669_all_spearman_pooled": _extract_finite_metric(prim, "s669", "all", "spearman_pooled"),
        "clinvar_50_all_auroc_gene": _extract_finite_metric(prim, "clinvar_disjoint_50", "all", "auroc_per_gene_mean"),
        "clinvar_50_all_auroc_pooled": _extract_finite_metric(prim, "clinvar_disjoint_50", "all", "auroc_pooled"),
    }
    v2_idr_summary = {
        "primary_regime": primary_regime,
        "all_auroc_gene": _extract_finite_metric(prim, "clinvar_v2_idr", "all", "auroc_per_gene_mean"),
        "all_auroc_pooled": _extract_finite_metric(prim, "clinvar_v2_idr", "all", "auroc_pooled"),
        "net_new_auroc_gene": _extract_finite_metric(prim, "clinvar_v2_idr", "net_new", "auroc_per_gene_mean"),
        "multi_domain_idr_auroc_gene": _extract_finite_metric(prim, "clinvar_v2_idr", "multi_domain_idr", "auroc_per_gene_mean"),
        "multi_domain_idr_auroc_pooled": _extract_finite_metric(prim, "clinvar_v2_idr", "multi_domain_idr", "auroc_pooled"),
    }
    v2_mavedb_summary = {
        "primary_regime": primary_regime,
        "num_assays": _extract_positive_count(prim, "mavedb_dms_v2", "all", "num_assays"),
        "num_variants": _extract_positive_count(prim, "mavedb_dms_v2", "all", "num_variants"),
        "spearman_per_assay_mean": _extract_finite_metric(prim, "mavedb_dms_v2", "all", "spearman_per_assay_mean"),
        "spearman_pooled": _extract_finite_metric(prim, "mavedb_dms_v2", "all", "spearman_pooled"),
    }
    pm08_cal = prim.get("pm08_idr_calibration", {}) if isinstance(prim, dict) else {}

    required_statuses = [
        ck["status"]
        for ck in checks.values()
        if ck["status"] not in ("not_provided", "not_applicable", "skipped_single_tower")
    ]
    stage_passed = bool(required_statuses) and all(st == "pass" for st in required_statuses)

    return DevV2GateVerdict(
        r_h_gnn_vs_skips=r_gnn_skip,
        j_rms_share=j_share,
        pm07_passed=pm07_passed,
        v1_metrics=v1_summary,
        v2_idr_clinvar_metrics=v2_idr_summary,
        v2_mavedb_dms_metrics=v2_mavedb_summary,
        pm08_idr_calibration=pm08_cal,
        indels_dev_metrics=indels_dev_metrics,
        giant_clinvar_metrics=giant_clinvar_metrics,
        checks=checks,
        stage_passed=stage_passed,
    )


def _indel_mode_name(mode_u32: int) -> str:
    if int(mode_u32) == PVVEP07_INDEL_MODE_UNIFIED_MDI:
        return "unified_mdi"
    raise ValueError(
        f"Retired/unsupported PVVEP07 indel_mode={mode_u32} (only UnifiedMdi=2 is supported)"
    )


def _summary_quantiles_f64(values: list[float] | np.ndarray) -> dict[str, float | int | None]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "q05": None,
            "q25": None,
            "q50": None,
            "q75": None,
            "q95": None,
        }
    q05, q25, q50, q75, q95 = np.quantile(arr, [0.05, 0.25, 0.50, 0.75, 0.95]).tolist()
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "q05": float(q05),
        "q25": float(q25),
        "q50": float(q50),
        "q75": float(q75),
        "q95": float(q95),
    }


def _diff_wt_to_edit_span(wt_aa: np.ndarray, mut_seq: str) -> tuple[int, int, np.ndarray]:
    """Trims common prefix & suffix between WT `aa_u8` and `mut_seq` to `(del_start, del_end, ins_aa_u8)`."""
    wt_u8 = np.asarray(wt_aa, dtype=np.int64)
    mut_u8 = np.array([AA_TO_IDX.get(ch, NUM_AA_CHANNELS) for ch in mut_seq], dtype=np.int64)
    l_wt = int(wt_u8.size)
    l_mut = int(mut_u8.size)
    pref = 0
    lim = min(l_wt, l_mut)
    while pref < lim and int(wt_u8[pref]) == int(mut_u8[pref]):
        pref += 1
    wt_end = l_wt
    mut_end = l_mut
    while wt_end > pref and mut_end > pref and int(wt_u8[wt_end - 1]) == int(mut_u8[mut_end - 1]):
        wt_end -= 1
        mut_end -= 1
    return pref, wt_end, mut_u8[pref:mut_end]


def _score_pvvep07_regime_edit_span(
    *,
    wt_aa: np.ndarray,
    del_start: int,
    del_end: int,
    ins_aa: np.ndarray,
    fused_single_de: np.ndarray,
    alpha_3d: np.ndarray,
    beta_evo: np.ndarray,
    s3d_tower: dict[str, Any] | None,
    evo_tower: dict[str, Any] | None,
    indel_mode: int,
    rms_min_scale: float,
    indel_reg_beta: float = 0.5,
    indel_reg_half_win: int = 3,
) -> float:
    """Scores a single edit span on the unified `nats` scale under `UnifiedMdi` (sole `PVVEP07` indel engine)."""
    if int(indel_mode) != PVVEP07_INDEL_MODE_UNIFIED_MDI:
        raise ValueError(
            f"Retired/unsupported PVVEP07 indel_mode={indel_mode} (only UnifiedMdi=2 is supported)"
        )
    return score_pvvep07_fused_indel_edit_unified_mdi_numpy(
        wt_aa=wt_aa,
        del_start=del_start,
        del_end=del_end,
        ins_aa=ins_aa,
        fused_single_de=fused_single_de,
        alpha_3d=alpha_3d,
        beta_evo=beta_evo,
        s3d_tower=s3d_tower,
        evo_tower=evo_tower,
        indel_reg_beta=indel_reg_beta,
        indel_reg_half_win=indel_reg_half_win,
        rms_min_scale=rms_min_scale,
    )


def evaluate_unified_mdi_scale_diagnostics(
    *,
    regime_smap: dict[str, tuple[np.ndarray, np.ndarray]],
    s3d_towers: dict[str, dict[str, Any]] | None,
    evo_towers: dict[str, dict[str, Any]] | None,
    fusion_weights: dict[str, tuple[np.ndarray, np.ndarray]],
    c3d_by_acc: dict[str, np.ndarray],
    coord_mask_by_acc: dict[str, np.ndarray],
    indel_mode: int = PVVEP07_INDEL_MODE_UNIFIED_MDI,
    rms_min_scale: float = 1.0e-3,
    indel_reg_beta: float = 0.5,
    indel_reg_half_win: int = 3,
) -> dict[str, Any]:
    """Computes unified `nats` scale parity diagnostics: sub quantiles, 1-site del quantiles, and IDR/tail vs core del1."""
    sub_vals: list[np.ndarray] = []
    del1_all: list[float] = []
    del1_idr_tail: list[float] = []
    del1_core: list[float] = []
    ins1_idr_tail: list[float] = []
    ins1_core: list[float] = []
    empty_ins = np.zeros((0,), dtype=np.int64)
    ala_ins = np.array([0], dtype=np.int64)

    for acc in sorted(regime_smap.keys()):
        fused_de, wt_aa = regime_smap[acc]
        seq_len = int(len(wt_aa))
        if seq_len == 0:
            continue
        s3d_t = s3d_towers.get(acc) if s3d_towers is not None else None
        evo_t = evo_towers.get(acc) if evo_towers is not None else None
        if s3d_t is None and evo_t is None:
            continue
        alpha_3d, beta_evo = fusion_weights[acc]

        # Collect canonical non-WT single substitution scores in unified nats
        wt_i64 = np.asarray(wt_aa, dtype=np.int64)
        valid_pos = (wt_i64 >= 0) & (wt_i64 < NUM_AA_CHANNELS)
        if bool(valid_pos.any()):
            idx_v = np.flatnonzero(valid_pos)
            aa_grid = np.arange(NUM_AA_CHANNELS, dtype=np.int64)[None, :]
            non_wt = aa_grid != wt_i64[idx_v, None]
            sub_vals.append(np.asarray(fused_de[idx_v], dtype=np.float64)[non_wt])

        c3d = np.asarray(c3d_by_acc.get(acc, np.ones(seq_len, dtype=np.float32)), dtype=np.float64)
        cm = np.asarray(coord_mask_by_acc.get(acc, np.ones(seq_len, dtype=np.bool_)), dtype=np.bool_)
        pos_arr = np.arange(seq_len)
        idr_tail_mask = (~cm) | (c3d < PM08_LOW_PLDDT_C3D_THRESHOLD)
        if seq_len > 10:
            core_mask = cm & (c3d >= 0.85) & (pos_arr >= 5) & (pos_arr < seq_len - 5)
            if not bool(core_mask.any()):
                core_mask = cm & (c3d >= PM08_LOW_PLDDT_C3D_THRESHOLD) & (pos_arr >= 5) & (pos_arr < seq_len - 5)
        else:
            core_mask = cm & (c3d >= PM08_LOW_PLDDT_C3D_THRESHOLD)

        for i in range(seq_len):
            sc_del = _score_pvvep07_regime_edit_span(
                wt_aa=wt_i64,
                del_start=i,
                del_end=i + 1,
                ins_aa=empty_ins,
                fused_single_de=fused_de,
                alpha_3d=alpha_3d,
                beta_evo=beta_evo,
                s3d_tower=s3d_t,
                evo_tower=evo_t,
                indel_mode=indel_mode,
                rms_min_scale=rms_min_scale,
                indel_reg_beta=indel_reg_beta,
                indel_reg_half_win=indel_reg_half_win,
            )
            del1_all.append(sc_del)
            if idr_tail_mask[i]:
                del1_idr_tail.append(sc_del)
                ins1_idr_tail.append(
                    _score_pvvep07_regime_edit_span(
                        wt_aa=wt_i64,
                        del_start=i,
                        del_end=i,
                        ins_aa=ala_ins,
                        fused_single_de=fused_de,
                        alpha_3d=alpha_3d,
                        beta_evo=beta_evo,
                        s3d_tower=s3d_t,
                        evo_tower=evo_t,
                        indel_mode=indel_mode,
                        rms_min_scale=rms_min_scale,
                        indel_reg_beta=indel_reg_beta,
                        indel_reg_half_win=indel_reg_half_win,
                    )
                )
            elif core_mask[i]:
                del1_core.append(sc_del)
                ins1_core.append(
                    _score_pvvep07_regime_edit_span(
                        wt_aa=wt_i64,
                        del_start=i,
                        del_end=i,
                        ins_aa=ala_ins,
                        fused_single_de=fused_de,
                        alpha_3d=alpha_3d,
                        beta_evo=beta_evo,
                        s3d_tower=s3d_t,
                        evo_tower=evo_t,
                        indel_mode=indel_mode,
                        rms_min_scale=rms_min_scale,
                        indel_reg_beta=indel_reg_beta,
                        indel_reg_half_win=indel_reg_half_win,
                    )
                )

    sub_cat = np.concatenate(sub_vals, axis=0) if sub_vals else np.zeros((0,), dtype=np.float64)
    sub_q = _summary_quantiles_f64(sub_cat)
    del1_q = _summary_quantiles_f64(del1_all)
    idr_q = _summary_quantiles_f64(del1_idr_tail)
    core_q = _summary_quantiles_f64(del1_core)
    ins_idr_q = _summary_quantiles_f64(ins1_idr_tail)
    ins_core_q = _summary_quantiles_f64(ins1_core)

    idr_minus_core = (
        float(idr_q["mean"]) - float(core_q["mean"])
        if (idr_q["mean"] is not None and core_q["mean"] is not None)
        else None
    )
    del_minus_sub_med = (
        float(del1_q["q50"]) - float(sub_q["q50"])
        if (del1_q["q50"] is not None and sub_q["q50"] is not None)
        else None
    )
    sub_iqr = (
        float(sub_q["q75"]) - float(sub_q["q25"])
        if (sub_q["q75"] is not None and sub_q["q25"] is not None)
        else None
    )
    del_iqr = (
        float(del1_q["q75"]) - float(del1_q["q25"])
        if (del1_q["q75"] is not None and del1_q["q25"] is not None)
        else None
    )
    iqr_ratio = (
        float(del_iqr / sub_iqr)
        if (del_iqr is not None and sub_iqr is not None and sub_iqr > 1.0e-12)
        else None
    )

    return {
        "indel_mode": _indel_mode_name(indel_mode),
        "substitution_quantiles": sub_q,
        "del1_quantiles": del1_q,
        "idr_tail_del1_mean": idr_q["mean"],
        "idr_tail_del1_median": idr_q["q50"],
        "idr_tail_del1_count": idr_q["count"],
        "core_del1_mean": core_q["mean"],
        "core_del1_median": core_q["q50"],
        "core_del1_count": core_q["count"],
        "idr_minus_core_del1_delta": idr_minus_core,
        "del1_median_minus_sub_median": del_minus_sub_med,
        "del1_to_sub_iqr_ratio": iqr_ratio,
        "idr_tail_ins1_mean": ins_idr_q["mean"],
        "core_ins1_mean": ins_core_q["mean"],
    }


def _evaluate_indel_variants_slice(
    indel_variants: list[IndelDevVariant],
    regime_smap: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    s3d_towers: dict[str, dict[str, Any]] | None,
    evo_towers: dict[str, dict[str, Any]] | None,
    fusion_weights: dict[str, tuple[np.ndarray, np.ndarray]],
    indel_mode: int = PVVEP07_INDEL_MODE_UNIFIED_MDI,
    rms_min_scale: float = 1.0e-3,
    indel_reg_beta: float = 0.5,
    indel_reg_half_win: int = 3,
    mavedb_mutations: list[MaveDbMutation] | None = None,
) -> dict[str, Any]:
    """Scores `IndelDevVariant` panel on the unified `nats` scale, reporting Spearman, AUROC, and combined sub+indel Spearman."""
    by_group: dict[str, list[tuple[float, float, bool]]] = defaultdict(list)
    all_scores: list[float] = []
    all_targets: list[float] = []
    bin_scores: list[float] = []
    bin_labels: list[int] = []
    cont_by_acc: dict[str, list[tuple[float, float]]] = defaultdict(list)

    for v in indel_variants:
        if v.accession not in regime_smap:
            continue
        fused_de, wt_aa = regime_smap[v.accession]
        s3d_t = s3d_towers.get(v.accession) if s3d_towers is not None else None
        evo_t = evo_towers.get(v.accession) if evo_towers is not None else None
        if s3d_t is None and evo_t is None:
            continue
        alpha_3d, beta_evo = fusion_weights[v.accession]
        if v.del_start is not None and v.del_end is not None:
            ds0, de0 = int(v.del_start), int(v.del_end)
            ins_arr = np.array([AA_TO_IDX.get(ch, NUM_AA_CHANNELS) for ch in v.ins_aa], dtype=np.int64)
        elif v.mutated_sequence is not None:
            ds0, de0, ins_arr = _diff_wt_to_edit_span(wt_aa, v.mutated_sequence)
        else:
            continue
        sc = _score_pvvep07_regime_edit_span(
            wt_aa=wt_aa,
            del_start=ds0,
            del_end=de0,
            ins_aa=ins_arr,
            fused_single_de=fused_de,
            alpha_3d=alpha_3d,
            beta_evo=beta_evo,
            s3d_tower=s3d_t,
            evo_tower=evo_t,
            indel_mode=indel_mode,
            rms_min_scale=rms_min_scale,
            indel_reg_beta=indel_reg_beta,
            indel_reg_half_win=indel_reg_half_win,
        )
        all_scores.append(sc)
        all_targets.append(float(v.target_score))
        by_group[v.gene_or_assay].append((sc, float(v.target_score), v.is_binary_pathogenicity))
        if v.is_binary_pathogenicity:
            bin_scores.append(-sc)
            bin_labels.append(int(round(v.target_score)))
        else:
            cont_by_acc[v.accession].append((sc, float(v.target_score)))

    per_group_sp: list[float] = []
    per_group_auc: list[float] = []
    for grp_rows in by_group.values():
        sc_arr = np.array([r[0] for r in grp_rows], dtype=np.float64)
        tg_arr = np.array([r[1] for r in grp_rows], dtype=np.float64)
        is_bin_g = all(r[2] for r in grp_rows)
        sp_val = compute_spearman_numpy(-sc_arr if is_bin_g else sc_arr, tg_arr)
        if sp_val is not None:
            per_group_sp.append(sp_val)
        if is_bin_g:
            auc_val = compute_auroc_numpy(-sc_arr, (tg_arr > 0.5).astype(np.int64))
            if auc_val is not None:
                per_group_auc.append(auc_val)

    all_is_bin = bool(bin_labels) and len(bin_labels) == len(all_scores)
    sp_pooled = compute_spearman_numpy(
        np.array(bin_scores, dtype=np.float64) if all_is_bin else np.array(all_scores, dtype=np.float64),
        np.array(bin_labels if all_is_bin else all_targets, dtype=np.float64),
    )
    auc_pooled = (
        compute_auroc_numpy(np.array(bin_scores, dtype=np.float64), np.array(bin_labels, dtype=np.int64))
        if bin_labels
        else None
    )

    combined_sub_indel_sp: float | None = None
    if mavedb_mutations and cont_by_acc:
        comb_preds: list[float] = []
        comb_tgts: list[float] = []
        for acc, rows in cont_by_acc.items():
            for sc, tg in rows:
                comb_preds.append(sc)
                comb_tgts.append(tg)
        for m in mavedb_mutations:
            if m.accession in cont_by_acc and m.accession in regime_smap:
                fused_de, _ = regime_smap[m.accession]
                pos0 = m.pos_1based - 1
                mi = AA_TO_IDX.get(m.mut_aa, -1)
                if 0 <= pos0 < fused_de.shape[0] and 0 <= mi < NUM_AA_CHANNELS:
                    comb_preds.append(float(fused_de[pos0, mi]))
                    comb_tgts.append(float(m.fitness_score))
        if len(comb_preds) >= 2:
            combined_sub_indel_sp = compute_spearman_numpy(
                np.array(comb_preds, dtype=np.float64), np.array(comb_tgts, dtype=np.float64)
            )

    return {
        "indel_mode": _indel_mode_name(indel_mode),
        "num_groups": len(by_group),
        "num_variants": len(all_scores),
        "spearman_pooled": sp_pooled,
        "spearman_per_group_mean": float(np.mean(per_group_sp)) if per_group_sp else None,
        "auroc_pooled": auc_pooled,
        "auroc_per_gene_mean": float(np.mean(per_group_auc)) if per_group_auc else None,
        "combined_sub_plus_indel_spearman_pooled": combined_sub_indel_sp,
        "score_quantiles": _summary_quantiles_f64(all_scores),
    }


def evaluate_disjoint_dev(
    *,
    dev_dir: str | Path,
    pvvep_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    evo_checkpoint_path: str | Path | None = None,
    pvvshd_subdir: str = "auto",
    fusion_weight: float | None = None,
    fusion_mode: str | None = None,
    fusion_cons_lambda: float | None = None,
    fusion_gemme_alpha: float | None = None,
    boltz_wt_gamma0: float | None = None,
    indel_mode: str | int | None = None,
    drop_hopfield: bool = False,
    prod_gemme_npz: str | Path | None = None,
    use_raw_weights: bool = False,
    device: str = "auto",
    amp: str = "none",
    max_tokens: int = 8_192,
    out_preds_csv: str | Path | None = None,
    baseline_json: str | Path | None = None,
    baseline_v20_json: str | Path | None = None,
    eval_json: str | Path | None = None,
    fold_override: FoldOverrideMap | str | Path | None = None,
) -> dict[str, Any]:
    """Runs disjoint-dev evaluation across v1 (S669 + Disjoint ClinVar 50) and optional v2
    (`clinvar_v2_idr` + `mavedb_dms_v2` + mechanistic `PM-07/08` diagnostics) on the bimodal cohort.

    Supports `.pvvep` binaries (`PVVEP01` & `PVVEP07`), `v1` / `dual_tower_v2` `.pt` checkpoints,
    single-tower `pvvep02_struct3d` / `pvvep07_struct3d` / `pvvep02_evo` / `pvvep04_evo` checkpoints, and paired
    `pvvep02_struct3d|pvvep07_struct3d` + `--evo-checkpoint pvvep02_evo|pvvep04_evo` WT-free RMS late fusion.
    """
    if (pvvep_path is None) == (checkpoint_path is None):
        raise ValueError("Provide exactly one of `pvvep_path` or `checkpoint_path`")
    if pvvshd_subdir not in ("auto", "pvvshd01", "pvvshd02", "pvvshd03", "pvvshd04"):
        raise ValueError(
            f"pvvshd_subdir must be one of ('auto', 'pvvshd01', 'pvvshd02', 'pvvshd03', 'pvvshd04'), got {pvvshd_subdir!r}"
        )
    if boltz_wt_gamma0 is not None and ((not math.isfinite(float(boltz_wt_gamma0))) or float(boltz_wt_gamma0) < 0.0):
        raise ValueError(f"boltz_wt_gamma0 must be finite >= 0.0, got {boltz_wt_gamma0!r}")
    if fusion_weight is not None and ((not math.isfinite(float(fusion_weight))) or float(fusion_weight) < 0.0):
        raise ValueError(f"fusion_weight must be finite >= 0.0, got {fusion_weight!r}")
    if fusion_mode is not None and fusion_mode not in VALID_FUSION_MODES:
        raise ValueError(f"fusion_mode must be one of {VALID_FUSION_MODES}, got {fusion_mode!r}")
    if fusion_cons_lambda is not None and (
        (not math.isfinite(float(fusion_cons_lambda)))
        or float(fusion_cons_lambda) < 0.0
        or float(fusion_cons_lambda) > 1.0
    ):
        raise ValueError(f"fusion_cons_lambda must be finite in [0.0, 1.0], got {fusion_cons_lambda!r}")
    if fusion_gemme_alpha is not None and (
        (not math.isfinite(float(fusion_gemme_alpha)))
        or float(fusion_gemme_alpha) < 0.0
        or float(fusion_gemme_alpha) > 1.0
    ):
        raise ValueError(f"fusion_gemme_alpha must be finite in [0.0, 1.0], got {fusion_gemme_alpha!r}")
    if evo_checkpoint_path is not None and pvvep_path is not None:
        raise ValueError("--evo-checkpoint cannot be combined with --pvvep")

    active_fold_override: FoldOverrideMap | None = None
    if fold_override is not None:
        active_fold_override = (
            fold_override
            if isinstance(fold_override, FoldOverrideMap)
            else load_fold_override(fold_override)
        )

    prod_gemme_by_acc: dict[str, np.ndarray] = {}
    if prod_gemme_npz is not None:
        with np.load(Path(prod_gemme_npz), allow_pickle=False) as zf:
            for k in zf.files:
                prod_gemme_by_acc[str(k)] = np.asarray(zf[k], dtype=np.float32)

    t0 = time.perf_counter()

    # Load model metadata BEFORE loading shards so `auto` resolves pvvshd01/pvvshd02 lazily
    # and invalid checkpoint pairings fail closed before reading any shard files.
    torch_model: Any = None
    evo_model: Any = None
    torch_device: Any = None
    mmap_model: MmapPvvepModel | None = None
    mmap_v5_model: MmapPvvep07Model | None = None
    graph_cfg: DualGraphConfig | None = None
    eff_boltz_gamma0: float = 0.0 if boltz_wt_gamma0 is None else float(boltz_wt_gamma0)
    eff_fusion_weight: float = 0.75 if fusion_weight is None else float(fusion_weight)
    eff_fusion_mode: str = "global" if fusion_mode is None else str(fusion_mode)
    eff_fusion_cons_lambda: float = 0.5 if fusion_cons_lambda is None else float(fusion_cons_lambda)
    eff_fusion_gemme_alpha: float = 0.0 if fusion_gemme_alpha is None else float(fusion_gemme_alpha)
    eff_neff_ramp_k: float = 16.0
    eff_rms_eps: float = 1.0e-6
    eff_rms_min_scale: float = 1.0e-3
    eff_fusion_gemme_neff_mid: float = 16.0
    eff_fusion_gemme_gap_power: float = 0.0
    eff_fusion_phys_ddg_alpha: float = 0.0
    eff_fusion_msa_ic_floor: float = 1.0
    eff_fusion_afdb_pack_k: float = 0.0
    eff_indel_mode: int = (
        _parse_pvvep07_indel_mode(indel_mode)
        if indel_mode is not None
        else PVVEP07_INDEL_MODE_UNIFIED_MDI
    )
    eff_indel_reg_beta: float = 0.5
    eff_indel_reg_half_win: int = 3

    dev_root_path = Path(dev_dir)
    if pvvep_path is not None:
        with Path(pvvep_path).open("rb") as _magic_fh:
            _magic8 = _magic_fh.read(8)
        if _magic8 == PVVEP07_MAGIC:
            mmap_v5_model = MmapPvvep07Model(pvvep_path)
            hdr5 = mmap_v5_model.header
            eff_boltz_gamma0 = float(hdr5.boltz_wt_gamma0) if boltz_wt_gamma0 is None else float(boltz_wt_gamma0)
            eff_fusion_weight = float(hdr5.fusion_weight) if fusion_weight is None else float(fusion_weight)
            eff_fusion_mode = "c3d_gated_additive_cons" if fusion_mode is None else str(fusion_mode)
            eff_fusion_cons_lambda = (
                float(hdr5.fusion_cons_lambda) if fusion_cons_lambda is None else float(fusion_cons_lambda)
            )
            eff_fusion_gemme_alpha = (
                float(hdr5.fusion_gemme_alpha_max) if fusion_gemme_alpha is None else float(fusion_gemme_alpha)
            )
            eff_neff_ramp_k = float(hdr5.neff_ramp_k)
            eff_rms_eps = float(hdr5.rms_eps)
            eff_rms_min_scale = float(hdr5.rms_min_scale)
            eff_fusion_gemme_neff_mid = float(hdr5.fusion_gemme_neff_mid)
            eff_fusion_gemme_gap_power = float(hdr5.fusion_gemme_gap_power)
            eff_fusion_phys_ddg_alpha = float(hdr5.fusion_phys_ddg_alpha)
            eff_fusion_msa_ic_floor = float(hdr5.fusion_msa_ic_floor)
            eff_fusion_afdb_pack_k = float(hdr5.fusion_afdb_pack_k)
            eff_indel_mode = (
                int(hdr5.default_indel_mode)
                if indel_mode is None
                else _parse_pvvep07_indel_mode(indel_mode)
            )
            eff_indel_reg_beta = float(hdr5.indel_reg_beta)
            eff_indel_reg_half_win = int(hdr5.indel_reg_half_win)
            model_meta = {
                "backend": "pvvep07_numpy_mmap",
                "model_arch": "pvvep07_binary",
                "path": str(Path(pvvep_path)),
                "has_struct3d": hdr5.has_struct3d,
                "has_evo": hdr5.has_evo,
                "evo_use_gauss_dca_skip": hdr5.evo_use_gauss_dca_skip,
                "num_members_3d": hdr5.num_members_3d,
                "num_members_evo": hdr5.num_members_evo,
                "fusion_weight": eff_fusion_weight,
                "fusion_mode": eff_fusion_mode,
                "fusion_cons_lambda": eff_fusion_cons_lambda,
                "neff_ramp_k": eff_neff_ramp_k,
                "rms_eps": eff_rms_eps,
                "rms_min_scale": eff_rms_min_scale,
                "boltz_wt_gamma0": eff_boltz_gamma0,
                "fusion_gemme_alpha_max": eff_fusion_gemme_alpha,
                "fusion_gemme_neff_mid": eff_fusion_gemme_neff_mid,
                "fusion_gemme_gap_power": eff_fusion_gemme_gap_power,
                "fusion_phys_ddg_alpha": eff_fusion_phys_ddg_alpha,
                "fusion_msa_ic_floor": eff_fusion_msa_ic_floor,
                "fusion_afdb_pack_k": eff_fusion_afdb_pack_k,
                "default_indel_mode": int(hdr5.default_indel_mode),
                "eval_indel_mode": _indel_mode_name(eff_indel_mode),
                "payload_sha256_hex": hdr5.payload_sha256.hex(),
            }
            if pvvshd_subdir == "auto":
                if (dev_root_path / "pvvshd04" / "manifest.json").is_file():
                    resolved_subdir = "pvvshd04"
                elif (dev_root_path / "pvvshd03" / "manifest.json").is_file():
                    resolved_subdir = "pvvshd03"
                else:
                    resolved_subdir = "pvvshd02"
            else:
                resolved_subdir = pvvshd_subdir
        else:
            mmap_model = MmapPvvepModel(pvvep_path)
            hdr = mmap_model.header
            graph_cfg = DualGraphConfig.for_k(
                k_neighbors=hdr.k_neighbors,
                num_rbf=hdr.num_rbf,
                max_rel_pos=hdr.max_rel_pos,
            )
            model_meta = {
                "backend": "pvvep01_numpy_mmap",
                "path": str(Path(pvvep_path)),
                "num_members": hdr.num_members,
                "hidden_dim": hdr.hidden_dim,
                "num_layers": hdr.num_layers,
                "k_neighbors": hdr.k_neighbors,
                "payload_sha256_hex": hdr.payload_sha256.hex(),
            }
            if pvvshd_subdir == "auto":
                resolved_subdir = (
                    "pvvshd01"
                    if (dev_root_path / "pvvshd01" / "manifest.json").is_file()
                    else ("pvvshd02" if (dev_root_path / "pvvshd02" / "manifest.json").is_file() else "pvvshd01")
                )
            else:
                resolved_subdir = pvvshd_subdir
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
            if arch not in ("pvvep02_struct3d", "pvvep07_struct3d", "pvvep08_struct3d"):
                raise ValueError(
                    "--evo-checkpoint requires --checkpoint with model_arch in "
                    f"('pvvep02_struct3d', 'pvvep07_struct3d', 'pvvep08_struct3d'), got {arch!r}"
                )
            evo_model, _, evo_meta = _load_pytorch_checkpoint_model(
                Path(evo_checkpoint_path),
                use_raw_weights=use_raw_weights,
                device_str=str(torch_device),
                amp_mode=amp,
            )
            if evo_meta.get("model_arch") not in ("pvvep02_evo", "pvvep04_evo", "pvvep07_evo", "pvvep08_evo"):
                raise ValueError(
                    "--evo-checkpoint must have model_arch in "
                    f"('pvvep02_evo', 'pvvep04_evo', 'pvvep07_evo', 'pvvep08_evo'), got {evo_meta.get('model_arch')!r}"
                )
            model_meta = dict(model_meta)
            model_meta["backend"] = (
                "pytorch_pvvep08_paired_late_fusion"
                if (arch == "pvvep08_struct3d" or evo_meta.get("model_arch") == "pvvep08_evo")
                else (
                    "pytorch_pvvep07_paired_late_fusion"
                    if (arch == "pvvep07_struct3d" or evo_meta.get("model_arch") in ("pvvep04_evo", "pvvep07_evo"))
                    else "pytorch_pvvep02_paired_late_fusion"
                )
            )
            model_meta["fusion_weight"] = eff_fusion_weight
            model_meta["fusion_mode"] = eff_fusion_mode
            if eff_fusion_mode == "c3d_gated_additive_cons":
                model_meta["fusion_cons_lambda"] = eff_fusion_cons_lambda
            if eff_fusion_gemme_alpha > 0.0:
                model_meta["fusion_gemme_alpha"] = eff_fusion_gemme_alpha
            if evo_meta.get("model_arch") in ("pvvep04_evo", "pvvep07_evo", "pvvep08_evo"):
                model_meta["boltz_wt_gamma0"] = eff_boltz_gamma0
            model_meta["evo_model"] = evo_meta
        elif arch in ("pvvep04_evo", "pvvep07_evo", "pvvep08_evo"):
            model_meta = dict(model_meta)
            model_meta["boltz_wt_gamma0"] = eff_boltz_gamma0

        if pvvshd_subdir == "auto":
            evo_arch_eff = (
                (model_meta.get("evo_model") or {}).get("model_arch")
                if evo_model is not None
                else arch
            )
            if evo_arch_eff in ("pvvep04_evo", "pvvep07_evo", "pvvep08_evo") or arch in ("pvvep07_struct3d", "pvvep08_struct3d"):
                if (dev_root_path / "pvvshd04" / "manifest.json").is_file():
                    resolved_subdir = "pvvshd04"
                elif (dev_root_path / "pvvshd03" / "manifest.json").is_file():
                    resolved_subdir = "pvvshd03"
                else:
                    resolved_subdir = "pvvshd02"
            elif arch in ("pvvep02_struct3d", "pvvep02_evo"):
                target_evo_cfg = (
                    evo_model.cfg if evo_model is not None else (torch_model.cfg if arch == "pvvep02_evo" else None)
                )
                wants_v3 = bool(getattr(target_evo_cfg, "use_gemme_wtfree", False))
                has_v3_dir = (dev_root_path / "pvvshd03" / "manifest.json").is_file()
                has_v2_dir = (dev_root_path / "pvvshd02" / "manifest.json").is_file()
                if wants_v3 and has_v3_dir:
                    resolved_subdir = "pvvshd03"
                elif has_v2_dir:
                    resolved_subdir = "pvvshd02"
                elif has_v3_dir:
                    resolved_subdir = "pvvshd03"
                else:
                    resolved_subdir = "pvvshd02"
            elif (dev_root_path / "pvvshd01" / "manifest.json").is_file():
                resolved_subdir = "pvvshd01"
            elif (dev_root_path / "pvvshd02" / "manifest.json").is_file():
                resolved_subdir = "pvvshd02"
            elif (dev_root_path / "pvvshd03" / "manifest.json").is_file():
                resolved_subdir = "pvvshd03"
            elif (dev_root_path / "pvvshd04" / "manifest.json").is_file():
                resolved_subdir = "pvvshd04"
            else:
                resolved_subdir = "pvvshd01"
        else:
            resolved_subdir = pvvshd_subdir

        if arch not in (
            "pvvep02_struct3d",
            "pvvep07_struct3d",
            "pvvep08_struct3d",
            "pvvep02_evo",
            "pvvep04_evo",
            "pvvep07_evo",
            "pvvep08_evo",
        ):
            ref_cfg = model_meta["model_config"]
            graph_cfg = DualGraphConfig.for_k(
                k_neighbors=int(ref_cfg["k_neighbors"]),
                num_rbf=int(ref_cfg["num_rbf"]),
                max_rel_pos=int(ref_cfg["max_rel_pos"]),
            )

    try:
        if active_fold_override is not None:
            if checkpoint_path is not None:
                validate_fold_override_sha256_match(
                    model_meta.get("fold_override_sha256"),
                    active_fold_override.sha256_hex,
                    context="--fold-override vs checkpoint",
                )
            if evo_checkpoint_path is not None:
                evo_meta_dict = model_meta.get("evo_model")
                evo_fo_sha = (
                    evo_meta_dict.get("fold_override_sha256")
                    if isinstance(evo_meta_dict, dict)
                    else None
                )
                validate_fold_override_sha256_match(
                    evo_fo_sha,
                    active_fold_override.sha256_hex,
                    context="--fold-override vs evo_checkpoint",
                )

        ds = load_disjoint_dev_dataset(dev_dir, pvvshd_subdir=resolved_subdir)
        if active_fold_override is not None:
            validate_fold_override_sha256_match(
                ds.manifest.get("fold_override_sha256"),
                active_fold_override.sha256_hex,
                context="--fold-override vs dev manifest",
            )
    except Exception:
        if mmap_model is not None:
            mmap_model.close()
        if mmap_v5_model is not None:
            mmap_v5_model.close()
        raise

    arch = model_meta.get("model_arch")
    is_pvvep07_bin = mmap_v5_model is not None
    is_v2_paired = (arch in ("pvvep02_struct3d", "pvvep07_struct3d", "pvvep08_struct3d")) and (evo_model is not None)
    is_v2_single_3d = (arch in ("pvvep02_struct3d", "pvvep07_struct3d", "pvvep08_struct3d")) and (evo_model is None)
    is_v2_single_evo = arch in ("pvvep02_evo", "pvvep04_evo", "pvvep07_evo", "pvvep08_evo")
    is_evo_v6_active = (
        arch == "pvvep08_evo"
        or (evo_model is not None and (model_meta.get("evo_model") or {}).get("model_arch") == "pvvep08_evo")
    )
    is_evo_v5_active = (
        is_pvvep07_bin
        or arch == "pvvep07_evo"
        or (evo_model is not None and (model_meta.get("evo_model") or {}).get("model_arch") == "pvvep07_evo")
    )
    is_evo_v4_active = (
        is_evo_v6_active
        or is_evo_v5_active
        or arch == "pvvep04_evo"
        or (evo_model is not None and (model_meta.get("evo_model") or {}).get("model_arch") == "pvvep04_evo")
    )
    is_v2 = is_v2_paired or is_v2_single_3d or is_v2_single_evo or is_pvvep07_bin
    is_dual_tower = arch == "dual_tower_v2"

    if is_pvvep07_bin:
        assert mmap_v5_model is not None
        h5 = mmap_v5_model.header
        if h5.has_struct3d and h5.has_evo:
            evaluated_regimes: tuple[str, ...] = ("3d_plus_msa", "3d_only", "msa_only")
            single_tower_mode = False
        elif h5.has_struct3d:
            evaluated_regimes = ("3d_only",)
            single_tower_mode = True
        else:
            evaluated_regimes = ("msa_only",)
            single_tower_mode = True
    elif is_v2_single_3d:
        evaluated_regimes = ("3d_only",)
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
    v4_build_evo: Any = None
    v5_build_evo: Any = None
    v2_score_3d: Any = None
    v2_fuse_fn: Any = None
    v2_local_weights_fn: Any = None
    v2_c3d_additive_weights_fn: Any = None
    v2_c3d_additive_cons_weights_fn: Any = None
    v2_shell_cons_fn: Any = None
    s3d_v5_cfg_obj: Any = None
    evo_v4_cfg_obj: Any = None
    if is_v2:
        from .evo_v5 import EvoTowerV5Config, build_evo_v5_sample_numpy as v5_build_evo
        from .model_v2 import (
            EvoTowerV4Config,
            Struct3dTowerV2Config,
            build_evo_v2_sample_numpy as v2_build_evo,
            build_evo_v4_sample_numpy as v4_build_evo,
            build_struct3d_v2_sample_numpy as v2_build_3d,
            compute_shell_conservation_from_sample_numpy as v2_shell_cons_fn,
            compute_v2_c3d_gated_additive_cons_fusion_weights as v2_c3d_additive_cons_weights_fn,
            compute_v2_c3d_gated_additive_fusion_weights as v2_c3d_additive_weights_fn,
            compute_v2_per_residue_fusion_weights as v2_local_weights_fn,
            score_independent_v2_late_fusion as v2_fuse_fn,
            score_struct3d_v2_samples_with_rms as v2_score_3d,
        )
        if is_pvvep07_bin:
            assert mmap_v5_model is not None
            h5 = mmap_v5_model.header
            if h5.has_struct3d:
                s3d_v5_cfg_obj = Struct3dTowerV2Config(
                    hidden_dim=h5.s3d_hidden_dim,
                    msg_dim=h5.s3d_msg_dim,
                    ffn_dim=h5.s3d_ffn_dim,
                    j_head_hidden=h5.s3d_j_head_hidden,
                    global_ctx_bottleneck=h5.s3d_global_ctx_bottleneck,
                    num_layers=h5.s3d_num_layers,
                    k_neighbors=h5.s3d_k_neighbors,
                    partner_k_neighbors=h5.s3d_partner_k_neighbors,
                    max_partner_nodes=h5.s3d_max_partner_nodes,
                    num_rbf=h5.s3d_num_rbf,
                    max_rel_pos=h5.s3d_max_rel_pos,
                    ln_eps=h5.s3d_ln_eps,
                    use_gnm_dynamics=(h5.s3d_node_in_dim == PVVEP07_STRUCT3D_NODE_IN_DIM),
                )
            if h5.has_evo:
                evo_v4_cfg_obj = EvoTowerV5Config(
                    hidden_dim=h5.evo_hidden_dim,
                    msg_dim=h5.evo_msg_dim,
                    ffn_dim=h5.evo_ffn_dim,
                    j_head_hidden=h5.evo_j_head_hidden,
                    global_ctx_bottleneck=h5.evo_global_ctx_bottleneck,
                    num_layers=h5.evo_num_layers,
                    k_neighbors=h5.evo_k_neighbors,
                    max_rel_pos=h5.evo_max_rel_pos,
                    ln_eps=h5.evo_ln_eps,
                    j_low_rank=h5.evo_j_low_rank,
                    hopfield_rank=h5.evo_hopfield_rank,
                    use_gauss_dca_skip=h5.evo_use_gauss_dca_skip,
                    ctmc_k=h5.evo_ctmc_k,
                    js_shrink_k=h5.evo_js_shrink_k,
                    use_priv3d_aux=False,
                )

    bimodal_accs: set[str] = set()
    high_neff_accs: set[str] = set()
    neff_by_acc: dict[str, float] = {}
    c3d_by_acc: dict[str, np.ndarray] = {}
    coord_mask_by_acc: dict[str, np.ndarray] = {}
    phys_ddg_by_acc: dict[str, np.ndarray] = {}
    gap_frac_by_acc: dict[str, np.ndarray] = {}
    shell_cons_by_acc: dict[str, np.ndarray] = {}
    has_msa_col_by_acc: dict[str, np.ndarray] = {}
    idr_accs: set[str] = set()
    local_fusion_weights_by_acc: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    samples_by_regime: dict[str, list[Any]] = {r: [] for r in evaluated_regimes}
    v2_samples_3d: list[Any] = []
    v2_samples_evo: list[Any] = []
    drop_cfg = ModalityDropoutConfig()

    shard_dir_active = ds.pvvshd_dir if ds.pvvshd_dir is not None else ds.pvvshd01_dir
    pm07_diagnostics: dict[str, Any] | None = None

    try:
        with PvvshdCorpus(shard_dir_active) as corpus:
            if is_v2 and corpus.format_version not in (2, 3, 4):
                raise ValueError(
                    f"PVVEP02/04 independent towers require PVVSHD02/03/04 (format_version in (2, 3, 4)) shards, "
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

                    # Extract per-residue c_3d & AFDB multi-domain IDR status for PM-08 diagnostics
                    cm_bool = np.asarray(view.coord_mask_u8, dtype=np.uint8) > 0
                    cm = cm_bool.astype(np.float32)
                    modality = int(view.record["modality"])
                    q_raw_arr: np.ndarray | None = None
                    if modality == int(StructureModality.ALPHAFOLD) and view.coord_qual_f16 is not None:
                        q_raw_arr = np.nan_to_num(
                            np.asarray(view.coord_qual_f16, dtype=np.float32),
                            nan=0.0,
                            posinf=100.0,
                            neginf=0.0,
                        )
                        valid_q = q_raw_arr[cm_bool]
                        if valid_q.size > 0:
                            q_clip = np.clip(valid_q, 0.0, 100.0)
                            q_std = float(q_clip.std())
                            frac_lo = float((q_clip < 70.0).mean())
                            frac_hi = float((q_clip >= 70.0).mean())
                            if q_std >= 15.0 or (frac_lo >= 0.15 and frac_hi >= 0.15):
                                idr_accs.add(acc)
                    if is_pvvep07_bin:
                        coords_raw = view.coord_n_ca_c_o_f32
                        if coords_raw is not None:
                            coords_f32 = np.asarray(coords_raw, dtype=np.float32).reshape(len(cm_bool), 4, 3)
                            valid_12 = cm_bool & np.all(np.isfinite(coords_f32.reshape(len(cm_bool), 12)), axis=-1)
                            ca_xyz = coords_f32[:, 1, :]
                        else:
                            valid_12 = cm_bool.copy()
                            ca_xyz = None
                        coord_mask_by_acc[acc] = valid_12
                        c3d = compute_pvvep07_afdb_packing_c3d_numpy(
                            ca_xyz,
                            valid_12,
                            modality=modality,
                            plddt=q_raw_arr,
                            fusion_afdb_pack_k=eff_fusion_afdb_pack_k,
                        )
                        if (flags & int(AuxPresenceFlags.HAS_PHYS_DDG)) != 0 and view.phys_ddg_f16 is not None:
                            phys_ddg_by_acc[acc] = np.asarray(view.phys_ddg_f16, dtype=np.float32)
                        sc_full_v5 = view.tier_scalars_f16(MsaDepthTier.FULL)
                        if sc_full_v5 is not None:
                            gap_frac_by_acc[acc] = np.asarray(sc_full_v5[:, 2], dtype=np.float32)
                    elif q_raw_arr is not None:
                        c3d = cm * np.clip(q_raw_arr / 100.0, 0.0, 1.0)
                    else:
                        c3d = cm
                    c3d_by_acc[acc] = c3d

                    if is_v2:
                        need_3d_sample = (
                            is_v2_paired
                            or is_v2_single_3d
                            or (is_pvvep07_bin and s3d_v5_cfg_obj is not None)
                        )
                        need_evo_sample = (
                            is_v2_paired
                            or is_v2_single_evo
                            or (is_pvvep07_bin and evo_v4_cfg_obj is not None)
                        )
                        need_paired_fusion = (
                            is_v2_paired
                            or (is_pvvep07_bin and s3d_v5_cfg_obj is not None and evo_v4_cfg_obj is not None)
                        )
                        built_evo_rec: Any = None
                        if need_3d_sample:
                            s3d_cfg_use = s3d_v5_cfg_obj if is_pvvep07_bin else torch_model.cfg
                            v2_samples_3d.append(
                                v2_build_3d(
                                    view,
                                    is_training=False,
                                    model_cfg=s3d_cfg_use,
                                    dropout_cfg=drop_cfg,
                                    partner_dropout_prob=0.0,
                                    pocket_dropout_prob=0.0,
                                )
                            )
                        if need_evo_sample:
                            if is_evo_v4_active:
                                evo_cfg_use = (
                                    evo_v4_cfg_obj
                                    if is_pvvep07_bin
                                    else (evo_model.cfg if is_v2_paired else torch_model.cfg)
                                )
                                if is_evo_v6_active:
                                    from .pvvep08 import build_evo_v6_sample_numpy as v6_build_evo

                                    built_evo_rec = v6_build_evo(
                                        view,
                                        is_training=False,
                                        model_cfg=evo_cfg_use,
                                        dropout_cfg=drop_cfg,
                                    )
                                else:
                                    evo_builder = v5_build_evo if is_evo_v5_active else v4_build_evo
                                    built_evo_rec = evo_builder(
                                        view,
                                        is_training=False,
                                        model_cfg=evo_cfg_use,
                                        dropout_cfg=drop_cfg,
                                        boltz_wt_gamma0=eff_boltz_gamma0,
                                    )
                            else:
                                evo_cfg_use = evo_model.cfg if is_v2_paired else torch_model.cfg
                                built_evo_rec = v2_build_evo(
                                    view,
                                    is_training=False,
                                    model_cfg=evo_cfg_use,
                                    dropout_cfg=drop_cfg,
                                )
                            v2_samples_evo.append(built_evo_rec)
                            if is_pvvep07_bin and built_evo_rec is not None:
                                shell_cons_by_acc[acc] = compute_evo_v4_shell_conservation_from_node_feat_numpy(
                                    built_evo_rec.node_feat
                                )
                                has_msa_col_by_acc[acc] = np.asarray(built_evo_rec.node_feat[:, 115] > 0.5, dtype=np.bool_)

                        if need_paired_fusion and not is_pvvep07_bin and eff_fusion_mode == "per_residue_convex":
                            sc_full = view.tier_scalars_f16(MsaDepthTier.FULL)
                            gap_f = sc_full[:, 2] if sc_full is not None else None
                            local_fusion_weights_by_acc[acc] = v2_local_weights_fn(
                                coord_mask=view.coord_mask_u8,
                                coord_qual_f16=view.coord_qual_f16,
                                modality=modality,
                                gap_frac=gap_f,
                                n_eff_full=neff_by_acc[acc],
                                has_msa=True,
                                fusion_weight=eff_fusion_weight,
                            )
                        elif need_paired_fusion and not is_pvvep07_bin and eff_fusion_mode == "c3d_gated_additive":
                            local_fusion_weights_by_acc[acc] = v2_c3d_additive_weights_fn(
                                coord_mask=view.coord_mask_u8,
                                coord_qual_f16=view.coord_qual_f16,
                                modality=modality,
                                n_eff_full=neff_by_acc[acc],
                                has_msa=True,
                                fusion_weight=eff_fusion_weight,
                            )
                        elif need_paired_fusion and not is_pvvep07_bin and eff_fusion_mode == "c3d_gated_additive_cons":
                            shell_cons = (
                                compute_evo_v4_shell_conservation_from_node_feat_numpy(built_evo_rec.node_feat)
                                if (is_evo_v4_active and built_evo_rec is not None)
                                else v2_shell_cons_fn(view)
                            )
                            local_fusion_weights_by_acc[acc] = v2_c3d_additive_cons_weights_fn(
                                coord_mask=view.coord_mask_u8,
                                coord_qual_f16=view.coord_qual_f16,
                                modality=modality,
                                shell_cons=shell_cons,
                                n_eff_full=neff_by_acc[acc],
                                has_msa=True,
                                fusion_weight=eff_fusion_weight,
                                fusion_cons_lambda=eff_fusion_cons_lambda,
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

        # Optional v2 ClinVar IDR & MaveDB DMS slices
        clin_v2_accs_all = {m.accession for m in ds.clinvar_v2_mutations if m.accession in bimodal_accs}
        clin_v2_accs_net_new = {
            m.accession for m in ds.clinvar_v2_mutations if m.accession in bimodal_accs and not m.in_v1_clinvar_50
        }
        clin_v2_accs_idr = {
            m.accession
            for m in ds.clinvar_v2_mutations
            if m.accession in bimodal_accs and (m.is_multi_domain_idr or m.accession in idr_accs)
        }
        clin_v2_accs_idr_net_new = clin_v2_accs_idr & clin_v2_accs_net_new
        clin_v2_slices = {
            "all": clin_v2_accs_all,
            "net_new": clin_v2_accs_net_new,
            "multi_domain_idr": clin_v2_accs_idr,
            "multi_domain_idr_net_new": clin_v2_accs_idr_net_new,
        }
        mavedb_accs_bimodal = {m.accession for m in ds.mavedb_mutations if m.accession in bimodal_accs}

        pm08_mutations: list[ClinVarMutation] | list[ClinVarV2Mutation] = (
            list(ds.clinvar_v2_mutations) if ds.clinvar_v2_mutations else list(ds.clinvar_mutations)
        )
        pm08_idr_accs: set[str] = (
            clin_v2_accs_idr
            if ds.clinvar_v2_mutations
            else (clin_slices["all"] & idr_accs)
        )

        regime_results: dict[str, Any] = {}
        regime_score_maps: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}

        def _pack_regime_result(
            smap: dict[str, tuple[np.ndarray, np.ndarray]],
            elapsed: float,
        ) -> dict[str, Any]:
            packed: dict[str, Any] = {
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
            if ds.clinvar_v2_mutations:
                packed["clinvar_v2_idr"] = {
                    sl_name: _evaluate_clinvar_slice(
                        [
                            ClinVarMutation(
                                accession=m.accession,
                                gene=m.gene,
                                wt_aa=m.wt_aa,
                                pos_1based=m.pos_1based,
                                mut_aa=m.mut_aa,
                                label=m.label,
                                star_tier=m.star_tier,
                            )
                            for m in ds.clinvar_v2_mutations
                        ],
                        smap,
                        sl_accs,
                    )
                    for sl_name, sl_accs in clin_v2_slices.items()
                }
            if ds.mavedb_mutations:
                packed["mavedb_dms_v2"] = {
                    "all": _evaluate_mavedb_slice(
                        list(ds.mavedb_mutations), smap, mavedb_accs_bimodal
                    ),
                }
            if ds.is_v2 or pm08_idr_accs:
                packed["pm08_idr_calibration"] = _evaluate_pm08_idr_calibration(
                    pm08_mutations, smap, c3d_by_acc, pm08_idr_accs
                )
            return packed

        if is_v2:
            smap_3d: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            sigma_3d_map: dict[str, float] = {}
            smap_evo: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            sigma_evo_map: dict[str, float] = {}
            use_conf_rms = eff_fusion_mode in ("c3d_gated_additive", "c3d_gated_additive_cons")

            if is_pvvep07_bin:
                assert mmap_v5_model is not None
                h5 = mmap_v5_model.header
                raw_de_3d: dict[str, np.ndarray] = {}
                raw_de_evo: dict[str, np.ndarray] = {}
                s3d_tower_map: dict[str, dict[str, Any]] = {}
                evo_tower_map: dict[str, dict[str, Any]] = {}
                if h5.has_struct3d:
                    t_3d = time.perf_counter()
                    w_3d_only: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                    for s in v2_samples_3d:
                        h_np, j_np, hmm_3d, ins_3d = numpy_infer_pvvep07_struct3d(
                            mmap_v5_model,
                            base_node_feat=s.base_node_feat,
                            coord_n_ca_c_o=s.coord_n_ca_c_o,
                            coord_mask=s.coord_mask,
                            torsion_pair_contig=s.torsion_pair_contig,
                            query_len=s.query_len,
                            nbr_idx=s.nbr_idx,
                            edge_mask=s.edge_mask,
                            has_3d_edge=s.has_3d_edge,
                            rev_edge_slot=s.rev_edge_slot,
                            same_chain=s.same_chain,
                        )
                        nbr_q, em_q, _ = quarantine_struct3d_query_edges_numpy(
                            nbr_idx=s.nbr_idx,
                            edge_mask=s.edge_mask,
                            rev_edge_slot=s.rev_edge_slot,
                            same_chain=s.same_chain,
                            query_len=s.query_len,
                            k_query=h5.s3d_k_neighbors,
                        )
                        cond_3d, de_3d = numpy_pvvep07_single_mutant_delta_e(h_np, j_np, nbr_q, em_q, s.aa_u8)
                        c3d_acc = c3d_by_acc[s.accession]
                        sw_3d = c3d_acc if use_conf_rms else None
                        sig_3d = numpy_pvvep07_tower_rms_scale(
                            cond_3d, site_weights=sw_3d, eps=eff_rms_eps, min_scale=eff_rms_min_scale
                        )
                        s_3d_pillar, _, _, _ = numpy_pvvep07_fuse_3d_pillar(
                            de_3d,
                            c_3d=c3d_acc,
                            coord_mask=coord_mask_by_acc[s.accession],
                            phys_ddg=phys_ddg_by_acc.get(s.accession),
                            fusion_phys_ddg_alpha=eff_fusion_phys_ddg_alpha,
                            rms_eps=eff_rms_eps,
                            rms_min_scale=eff_rms_min_scale,
                            sigma_3d=sig_3d,
                        )
                        raw_de_3d[s.accession] = de_3d
                        smap_3d[s.accession] = (s_3d_pillar, s.aa_u8.copy())
                        sigma_3d_map[s.accession] = sig_3d
                        s3d_tower_map[s.accession] = {
                            "h_i": h_np,
                            "j_ij": j_np,
                            "nbr_idx": nbr_q,
                            "edge_mask": em_q,
                            "indel_hmm_logits": hmm_3d,
                            "ins_aa_logits": ins_3d,
                            "cond_logits": cond_3d,
                            "sigma": sig_3d,
                        }
                        w_3d_only[s.accession] = (
                            np.ones((s.query_len,), dtype=np.float32),
                            np.zeros((s.query_len,), dtype=np.float32),
                        )
                    dt_3d = time.perf_counter() - t_3d
                    regime_score_maps["3d_only"] = smap_3d
                    res_3d = _pack_regime_result(smap_3d, dt_3d)
                    res_3d["unified_scale_diagnostics"] = evaluate_unified_mdi_scale_diagnostics(
                        regime_smap=smap_3d,
                        s3d_towers=s3d_tower_map,
                        evo_towers=None,
                        fusion_weights=w_3d_only,
                        c3d_by_acc=c3d_by_acc,
                        coord_mask_by_acc=coord_mask_by_acc,
                        indel_mode=eff_indel_mode,
                        rms_min_scale=eff_rms_min_scale,
                        indel_reg_beta=eff_indel_reg_beta,
                        indel_reg_half_win=eff_indel_reg_half_win,
                    )
                    if ds.indel_variants:
                        res_3d["indels_dev"] = _evaluate_indel_variants_slice(
                            list(ds.indel_variants),
                            smap_3d,
                            s3d_towers=s3d_tower_map,
                            evo_towers=None,
                            fusion_weights=w_3d_only,
                            indel_mode=eff_indel_mode,
                            rms_min_scale=eff_rms_min_scale,
                            indel_reg_beta=eff_indel_reg_beta,
                            indel_reg_half_win=eff_indel_reg_half_win,
                            mavedb_mutations=list(ds.mavedb_mutations) if ds.mavedb_mutations else None,
                        )
                    regime_results["3d_only"] = res_3d

                if h5.has_evo:
                    t_evo = time.perf_counter()
                    w_evo_only: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                    for s in v2_samples_evo:
                        h_np, j_np, hop_w, hop_g, hmm_e, ins_e = numpy_infer_pvvep07_evo(
                            mmap_v5_model,
                            node_feat=s.node_feat,
                            nbr_idx=s.nbr_idx,
                            edge_mask=s.edge_mask,
                            rev_edge_slot=s.rev_edge_slot,
                            apc_mi_val=s.apc_mi_val,
                            gauss_dca_frob=s.gauss_dca_frob,
                            is_local_seq=s.is_local_seq,
                            gauss_dca_edge_stats=getattr(s, "gauss_dca_edge_stats", None),
                            gdca_u=s.gdca_u,
                            gdca_v=s.gdca_v,
                            gdca_k_fwd=s.gdca_k_fwd,
                            gdca_k_rev=s.gdca_k_rev,
                            gdca_j=s.gdca_j,
                        )
                        hop_w_eff = None if drop_hopfield else hop_w
                        hop_g_eff = None if drop_hopfield else hop_g
                        cond_e, de_e = numpy_pvvep07_single_mutant_delta_e(
                            h_np,
                            j_np,
                            s.nbr_idx,
                            s.edge_mask,
                            s.aa_u8,
                            hopfield_w=hop_w_eff,
                            hopfield_gamma_eff=hop_g_eff,
                        )
                        hmc_acc = has_msa_col_by_acc.get(s.accession, s.node_feat[:, 115] > 0.5)
                        sw_e = hmc_acc.astype(np.float32) if use_conf_rms else None
                        sig_e = numpy_pvvep07_tower_rms_scale(
                            cond_e, site_weights=sw_e, eps=eff_rms_eps, min_scale=eff_rms_min_scale
                        )
                        s_msa_pillar, _, _, _ = numpy_pvvep07_fuse_msa_pillar(
                            de_e,
                            has_msa_col=hmc_acc,
                            neff=neff_by_acc.get(s.accession, 0.0),
                            gap_frac=gap_frac_by_acc.get(s.accession),
                            prod_gemme_delta_e=prod_gemme_by_acc.get(s.accession),
                            fusion_gemme_alpha_max=eff_fusion_gemme_alpha,
                            fusion_gemme_neff_mid=eff_fusion_gemme_neff_mid,
                            fusion_gemme_gap_power=eff_fusion_gemme_gap_power,
                            rms_eps=eff_rms_eps,
                            rms_min_scale=eff_rms_min_scale,
                            sigma_evo=sig_e,
                        )
                        raw_de_evo[s.accession] = de_e
                        smap_evo[s.accession] = (s_msa_pillar, s.aa_u8.copy())
                        sigma_evo_map[s.accession] = sig_e
                        evo_tower_map[s.accession] = {
                            "h_i": h_np,
                            "j_ij": j_np,
                            "nbr_idx": s.nbr_idx,
                            "edge_mask": s.edge_mask,
                            "indel_hmm_logits": hmm_e,
                            "ins_aa_logits": ins_e,
                            "cond_logits": cond_e,
                            "sigma": sig_e,
                            "hopfield_w": hop_w_eff,
                            "hopfield_gamma_eff": hop_g_eff,
                        }
                        w_evo_only[s.accession] = (
                            np.zeros((s.seq_len,), dtype=np.float32),
                            np.ones((s.seq_len,), dtype=np.float32),
                        )
                    dt_evo = time.perf_counter() - t_evo
                    regime_score_maps["msa_only"] = smap_evo
                    res_evo = _pack_regime_result(smap_evo, dt_evo)
                    res_evo["unified_scale_diagnostics"] = evaluate_unified_mdi_scale_diagnostics(
                        regime_smap=smap_evo,
                        s3d_towers=None,
                        evo_towers=evo_tower_map,
                        fusion_weights=w_evo_only,
                        c3d_by_acc=c3d_by_acc,
                        coord_mask_by_acc=coord_mask_by_acc,
                        indel_mode=eff_indel_mode,
                        rms_min_scale=eff_rms_min_scale,
                        indel_reg_beta=eff_indel_reg_beta,
                        indel_reg_half_win=eff_indel_reg_half_win,
                    )
                    if ds.indel_variants:
                        res_evo["indels_dev"] = _evaluate_indel_variants_slice(
                            list(ds.indel_variants),
                            smap_evo,
                            s3d_towers=None,
                            evo_towers=evo_tower_map,
                            fusion_weights=w_evo_only,
                            indel_mode=eff_indel_mode,
                            rms_min_scale=eff_rms_min_scale,
                            indel_reg_beta=eff_indel_reg_beta,
                            indel_reg_half_win=eff_indel_reg_half_win,
                            mavedb_mutations=list(ds.mavedb_mutations) if ds.mavedb_mutations else None,
                        )
                    regime_results["msa_only"] = res_evo

                if h5.has_struct3d and h5.has_evo:
                    t_fus = time.perf_counter()
                    smap_dual: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                    w_dual: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                    for acc in sorted(bimodal_accs):
                        _, aa_u8 = smap_3d[acc]
                        fused_v5 = numpy_pvvep07_fuse_towers(
                            de_3d=raw_de_3d[acc],
                            de_evo=raw_de_evo[acc],
                            c_3d=c3d_by_acc[acc],
                            coord_mask=coord_mask_by_acc[acc],
                            phys_ddg=phys_ddg_by_acc.get(acc),
                            shell_cons=shell_cons_by_acc.get(acc),
                            has_msa_col=has_msa_col_by_acc.get(acc),
                            gap_frac=gap_frac_by_acc.get(acc),
                            prod_gemme_delta_e=prod_gemme_by_acc.get(acc),
                            neff=neff_by_acc.get(acc, 0.0),
                            fusion_weight=eff_fusion_weight,
                            neff_ramp_k=eff_neff_ramp_k,
                            rms_eps=eff_rms_eps,
                            rms_min_scale=eff_rms_min_scale,
                            fusion_cons_lambda=eff_fusion_cons_lambda,
                            fusion_gemme_alpha_max=eff_fusion_gemme_alpha,
                            fusion_gemme_neff_mid=eff_fusion_gemme_neff_mid,
                            fusion_gemme_gap_power=eff_fusion_gemme_gap_power,
                            fusion_phys_ddg_alpha=eff_fusion_phys_ddg_alpha,
                            fusion_msa_ic_floor=eff_fusion_msa_ic_floor,
                            sigma_3d=sigma_3d_map[acc],
                            sigma_evo=sigma_evo_map[acc],
                        )
                        smap_dual[acc] = (np.asarray(fused_v5["fused_single_de"], dtype=np.float32), aa_u8)
                        w_dual[acc] = (
                            np.asarray(fused_v5["alpha_3d"], dtype=np.float32),
                            np.asarray(fused_v5["beta_evo"], dtype=np.float32),
                        )
                    dt_fus = time.perf_counter() - t_fus
                    regime_score_maps["3d_plus_msa"] = smap_dual
                    res_dual = _pack_regime_result(smap_dual, dt_fus)
                    res_dual["unified_scale_diagnostics"] = evaluate_unified_mdi_scale_diagnostics(
                        regime_smap=smap_dual,
                        s3d_towers=s3d_tower_map,
                        evo_towers=evo_tower_map,
                        fusion_weights=w_dual,
                        c3d_by_acc=c3d_by_acc,
                        coord_mask_by_acc=coord_mask_by_acc,
                        indel_mode=eff_indel_mode,
                        rms_min_scale=eff_rms_min_scale,
                        indel_reg_beta=eff_indel_reg_beta,
                        indel_reg_half_win=eff_indel_reg_half_win,
                    )
                    if ds.indel_variants:
                        res_dual["indels_dev"] = _evaluate_indel_variants_slice(
                            list(ds.indel_variants),
                            smap_dual,
                            s3d_towers=s3d_tower_map,
                            evo_towers=evo_tower_map,
                            fusion_weights=w_dual,
                            indel_mode=eff_indel_mode,
                            rms_min_scale=eff_rms_min_scale,
                            indel_reg_beta=eff_indel_reg_beta,
                            indel_reg_half_win=eff_indel_reg_half_win,
                            mavedb_mutations=list(ds.mavedb_mutations) if ds.mavedb_mutations else None,
                        )
                    regime_results["3d_plus_msa"] = res_dual
            else:
                if is_v2_paired or is_v2_single_3d:
                    t_3d = time.perf_counter()
                    smap_3d, sigma_3d_map = v2_score_3d(
                        torch_model,
                        torch_device,
                        v2_samples_3d,
                        amp_mode=amp,
                        max_tokens=max_tokens,
                        fusion_mode=eff_fusion_mode,
                    )
                    dt_3d = time.perf_counter() - t_3d
                    regime_score_maps["3d_only"] = smap_3d
                    regime_results["3d_only"] = _pack_regime_result(smap_3d, dt_3d)

                if is_v2_paired or is_v2_single_evo:
                    t_evo = time.perf_counter()
                    target_evo_model = evo_model if is_v2_paired else torch_model
                    (
                        smap_evo,
                        sigma_evo_map,
                        de_h_gnn_map,
                        de_h_skip_map,
                        site_pm07,
                    ) = _score_evo_v2_samples_with_rms_and_pm07(
                        target_evo_model,
                        torch_device,
                        v2_samples_evo,
                        amp_mode=amp,
                        max_tokens=max_tokens,
                        fusion_mode=eff_fusion_mode,
                        drop_hopfield=drop_hopfield,
                    )
                    pm07_diagnostics = compute_pm07_diagnostics(
                        ds, bimodal_accs, de_h_gnn_map, de_h_skip_map, site_pm07
                    )
                    smap_msa_eval = smap_evo
                    if eff_fusion_gemme_alpha > 0.0 and prod_gemme_by_acc:
                        col_idx_e = 115 if is_evo_v4_active else 71
                        smap_msa_eval = {}
                        for s in v2_samples_evo:
                            acc = s.accession
                            de_e, aa_u8 = smap_evo[acc]
                            sig_e = sigma_evo_map[acc]
                            evo_sw = (
                                (np.asarray(s.node_feat, dtype=np.float32)[:, col_idx_e] > 0.5).astype(np.float32)
                                if use_conf_rms
                                else None
                            )
                            de_eff, sig_eff, _, _ = numpy_blend_evo_with_prod_gemme(
                                de_e,
                                sig_e,
                                prod_gemme_by_acc.get(acc),
                                aa_u8,
                                fusion_gemme_alpha=eff_fusion_gemme_alpha,
                                site_weights=evo_sw,
                            )
                            smap_evo[acc] = (de_eff, aa_u8)
                            sigma_evo_map[acc] = sig_eff
                            z_eff = (de_eff / np.float32(max(sig_eff, 1.0e-3))).astype(np.float32)
                            smap_msa_eval[acc] = (z_eff, aa_u8)
                    dt_evo = time.perf_counter() - t_evo
                    regime_score_maps["msa_only"] = smap_msa_eval
                    regime_results["msa_only"] = _pack_regime_result(smap_msa_eval, dt_evo)

                if is_v2_paired:
                    t_fus = time.perf_counter()
                    smap_dual = {}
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
                            fusion_weight=eff_fusion_weight,
                            fusion_mode=eff_fusion_mode,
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
        if mmap_v5_model is not None:
            mmap_v5_model.close()

    if out_preds_csv is not None:
        _write_predictions_csv(Path(out_preds_csv), ds, bimodal_accs, regime_score_maps)

    baseline_report: dict[str, Any] | None = None
    if baseline_json is not None:
        baseline_report = json.loads(Path(baseline_json).read_text(encoding="utf-8"))
    baseline_v20_report: dict[str, Any] | None = None
    if baseline_v20_json is not None:
        baseline_v20_report = json.loads(Path(baseline_v20_json).read_text(encoding="utf-8"))
    eval_report: dict[str, Any] | None = None
    if eval_json is not None:
        eval_report = json.loads(Path(eval_json).read_text(encoding="utf-8"))
    v12_gate = compute_v12_gate(
        regime_results,
        baseline_report=baseline_report,
        eval_report=eval_report,
        evaluated_regimes=evaluated_regimes if single_tower_mode else None,
    )

    cohort_counts: dict[str, int] = {
        "s669_all": len(s669_slices["all"]),
        "s669_high_neff": len(s669_slices["high_neff"]),
        "s669_unseen_fold_only": len(s669_slices["unseen_fold_only"]),
        "s669_unseen_strict_30pct": len(s669_slices["unseen_strict_30pct"]),
        "clinvar_all": len(clin_slices["all"]),
        "clinvar_unseen_fold_only": len(clin_slices["unseen_fold_only"]),
        "clinvar_unseen_strict_30pct": len(clin_slices["unseen_strict_30pct"]),
    }
    if ds.is_v2:
        cohort_counts["clinvar_v2_all"] = len(clin_v2_slices["all"])
        cohort_counts["clinvar_v2_net_new"] = len(clin_v2_slices["net_new"])
        cohort_counts["clinvar_v2_multi_domain_idr"] = len(clin_v2_slices["multi_domain_idr"])
        cohort_counts["clinvar_v2_multi_domain_idr_net_new"] = len(clin_v2_slices["multi_domain_idr_net_new"])
        cohort_counts["mavedb_dms_v2_bimodal"] = len(mavedb_accs_bimodal)

    report: dict[str, Any] = {
        "schema_version": "VEP_DISJOINT_DEV_EVAL_V2" if ds.is_v2 else "VEP_DISJOINT_DEV_EVAL_V1",
        "dev_dir": str(ds.dev_dir),
        "pvvshd_subdir": resolved_subdir,
        "model": model_meta,
        "evaluated_regimes": list(evaluated_regimes),
        "single_tower_mode": single_tower_mode,
        "fold_override": active_fold_override.to_metadata_dict() if active_fold_override is not None else None,
        "strictly_non_proteingym": True,
        "max_id_to_proteingym_overall": ds.manifest.get("max_id_to_proteingym_overall"),
        "bimodal_cohort_counts": cohort_counts,
        "sign_conventions": ds.manifest.get("sign_conventions", {}),
        "total_elapsed_secs": round(time.perf_counter() - t0, 3),
        "regimes": regime_results,
        "v12_gate": v12_gate,
    }
    if pm07_diagnostics is not None:
        report["pm07_diagnostics"] = pm07_diagnostics
    if ds.is_v2 or pm07_diagnostics is not None:
        prim_r = "3d_plus_msa" if "3d_plus_msa" in regime_results else (
            "msa_only" if "msa_only" in regime_results else "3d_only"
        )
        prim_indels = regime_results.get(prim_r, {}).get("indels_dev")
        verdict = compute_dev_v2_stage1_gate(
            regime_results,
            pm07_diagnostics=pm07_diagnostics,
            baseline_v12_report=baseline_report,
            baseline_v20_report=baseline_v20_report,
            indels_dev_metrics=prim_indels,
        )
        report["dev_v2_gate"] = verdict.to_dict()
    return report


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
        for m in ds.clinvar_v2_mutations:
            if m.accession not in bimodal_accs or m.in_v1_clinvar_50:
                continue
            pm = ds.proteins[m.accession]
            pos0 = m.pos_1based - 1
            mi = AA_TO_IDX[m.mut_aa]
            w.writerow([
                "clinvar_v2", m.accession, pm.gene_or_protein, f"{m.wt_aa}{m.pos_1based}{m.mut_aa}",
                str(m.label), pm.pvvshd01_fold, int(pm.is_fold_held_out), int(pm.is_unseen_strict),
                *_fmt_regime_vals(m.accession, pos0, mi),
            ])
        for m in ds.mavedb_mutations:
            if m.accession not in bimodal_accs:
                continue
            pm = ds.proteins[m.accession]
            pos0 = m.pos_1based - 1
            mi = AA_TO_IDX[m.mut_aa]
            w.writerow([
                "mavedb_dms_v2", m.accession, pm.gene_or_protein, f"{m.wt_aa}{m.pos_1based}{m.mut_aa}",
                f"{m.fitness_score:.5f}", pm.pvvshd01_fold, int(pm.is_fold_held_out), int(pm.is_unseen_strict),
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

    if active_regimes and "clinvar_v2_idr" in report["regimes"][active_regimes[0]]:
        print("\n--- Axis 2v2: Expanded Disjoint ClinVar Shard Tier (32<=L<=2048, Multi-Domain IDR) ---")
        print(
            f"{'Regime':<13} {'Slice':<24} {'Genes':>5} {'Vars':>5} "
            f"{'AUROC(g)':>9} {'AUROC(p)':>9} {'AUPRC(g)':>9} {'Sp(g)':>9}"
        )
        for r_name in active_regimes:
            for sl in ("all", "net_new", "multi_domain_idr", "multi_domain_idr_net_new"):
                c = report["regimes"][r_name]["clinvar_v2_idr"][sl]
                print(
                    f"{r_name:<13} {sl:<24} {c['num_genes']:5d} {c['num_variants']:5d} "
                    f"{_fmt(c['auroc_per_gene_mean']):>9} {_fmt(c['auroc_pooled']):>9} "
                    f"{_fmt(c['auprc_per_gene_mean']):>9} {_fmt(c['spearman_per_gene_mean']):>9}"
                )

    if active_regimes and "mavedb_dms_v2" in report["regimes"][active_regimes[0]]:
        print("\n--- Axis 3: Post-2023 Commercial-Permissive MaveDB DMS (+delta_e vs fitness) ---")
        print(
            f"{'Regime':<13} {'Assays':>6} {'Vars':>7} "
            f"{'Sp(mean)':>9} {'Sp(pool)':>9} {'r(mean)':>9} {'r(pool)':>9}"
        )
        for r_name in active_regimes:
            mv = report["regimes"][r_name]["mavedb_dms_v2"]["all"]
            print(
                f"{r_name:<13} {mv['num_assays']:6d} {mv['num_variants']:7d} "
                f"{_fmt(mv['spearman_per_assay_mean']):>9} {_fmt(mv['spearman_pooled']):>9} "
                f"{_fmt(mv['pearson_per_assay_mean']):>9} {_fmt(mv['pearson_pooled']):>9}"
            )

    if active_regimes and "pm08_idr_calibration" in report["regimes"][active_regimes[0]]:
        print("\n--- Mechanistic PM-08 IDR-vs-Domain Calibration ---")
        print(
            f"{'Regime':<13} {'IDR-G':>5} {'AUROC(g)':>9} {'AUROC(p)':>9} "
            f"{'BenLo-PatHi':>12} {'AUC(LoVsHi)':>12}"
        )
        for r_name in active_regimes:
            p8 = report["regimes"][r_name]["pm08_idr_calibration"]
            print(
                f"{r_name:<13} {p8['num_idr_genes']:5d} "
                f"{_fmt(p8['auroc_per_gene_mean']):>9} {_fmt(p8['auroc_pooled']):>9} "
                f"{_fmt(p8['benign_low_minus_path_high_delta_e']):>12} "
                f"{_fmt(p8['auroc_benign_low_vs_path_high']):>12}"
            )

    if active_regimes and "unified_scale_diagnostics" in report["regimes"][active_regimes[0]]:
        print("\n--- UnifiedMdi Scale Parity Diagnostics (nats) ---")
        print(
            f"{'Regime':<13} {'Mode':<12} {'Sub(q50)':>9} {'Del1(q50)':>10} "
            f"{'IDR-Del1':>9} {'Core-Del1':>10} {'IDR-Core':>9} {'IQR-Rat':>8}"
        )
        for r_name in active_regimes:
            u = report["regimes"][r_name].get("unified_scale_diagnostics")
            if not isinstance(u, dict):
                continue
            sq50 = (u.get("substitution_quantiles") or {}).get("q50")
            dq50 = (u.get("del1_quantiles") or {}).get("q50")
            print(
                f"{r_name:<13} {str(u.get('indel_mode', '-')):<12} "
                f"{_fmt(sq50):>9} {_fmt(dq50):>10} "
                f"{_fmt(u.get('idr_tail_del1_mean')):>9} {_fmt(u.get('core_del1_mean')):>10} "
                f"{_fmt(u.get('idr_minus_core_del1_delta')):>9} {_fmt(u.get('del1_to_sub_iqr_ratio')):>8}"
            )

    if active_regimes and "indels_dev" in report["regimes"][active_regimes[0]]:
        print("\n--- Disjoint Indels Dev (Unified nats) ---")
        print(f"{'Regime':<13} {'Groups':>6} {'Vars':>6} {'Sp(pool)':>9} {'Sp(mean)':>9} {'AUROC(p)':>9} {'Sub+IndSp':>10}")
        for r_name in active_regimes:
            ind = report["regimes"][r_name].get("indels_dev")
            if not isinstance(ind, dict):
                continue
            print(
                f"{r_name:<13} {ind['num_groups']:6d} {ind['num_variants']:6d} "
                f"{_fmt(ind.get('spearman_pooled')):>9} {_fmt(ind.get('spearman_per_group_mean')):>9} "
                f"{_fmt(ind.get('auroc_pooled')):>9} {_fmt(ind.get('combined_sub_plus_indel_spearman_pooled')):>10}"
            )

    pm07 = report.get("pm07_diagnostics")
    if isinstance(pm07, dict):
        print(
            f"\n--- Mechanistic PM-07 EvoTowerV2 Diagnostics (pm07_passed={pm07.get('pm07_passed')}) ---\n"
            f"  r_h_gnn_vs_skips={_fmt(pm07.get('r_h_gnn_vs_skips'))} (min {PM07_MIN_R_H_GNN_VS_SKIPS:+.2f}), "
            f"j_rms_share={_fmt(pm07.get('j_rms_share'))} (max {PM07_MAX_J_RMS_SHARE:.2f}), "
            f"h_gnn_rms={_fmt(pm07.get('h_gnn_rms'))}, h_skip_rms={_fmt(pm07.get('h_skip_rms'))}, "
            f"j_rms={_fmt(pm07.get('j_rms'))}"
        )

    gate = report.get("v12_gate")
    if isinstance(gate, dict):
        print(
            f"\n--- v1.2 Promotion Gate: core_passed={gate.get('core_passed')} "
            f"full_promotion_passed={gate.get('full_promotion_passed')} ---"
        )
        for ck_name, ck_info in gate.get("checks", {}).items():
            print(f"  {ck_name:<52} {ck_info.get('status')}")

    v2_gate = report.get("dev_v2_gate")
    if isinstance(v2_gate, dict):
        print(f"\n--- v2.1 Stage 1 Dev Gate: stage_passed={v2_gate.get('stage_passed')} ---")
        for ck_name, ck_info in v2_gate.get("checks", {}).items():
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
        choices=("auto", "pvvshd01", "pvvshd02", "pvvshd03", "pvvshd04"),
        default="auto",
        help="Shard subdirectory inside --dev-dir (auto resolves pvvshd04 for pvvep04_*, pvvshd03/02 for pvvep02_*)",
    )
    parser.add_argument(
        "--fusion-weight",
        type=float,
        default=None,
        help="Late-fusion weight w (default: PVVEP07 binary header, or 0.75 for paired .pt checkpoints)",
    )
    parser.add_argument(
        "--fusion-mode",
        choices=VALID_FUSION_MODES,
        default=None,
        help="Zero-parameter fusion mode: global | per_residue_convex | c3d_gated_additive | c3d_gated_additive_cons (default: c3d_gated_additive_cons for PVVEP07, global for .pt)",
    )
    parser.add_argument(
        "--fusion-cons-lambda",
        type=float,
        default=None,
        help="Conservation-gating lambda in [0.0, 1.0] (default: PVVEP07 binary header, or 0.5 for .pt)",
    )
    parser.add_argument(
        "--fusion-gemme-alpha",
        type=float,
        default=None,
        help="Hybrid Prod Rust GEMME + EvoTower blend weight alpha in [0.0, 1.0] (default: PVVEP07 binary header, or 0.0 for .pt)",
    )
    parser.add_argument(
        "--boltz-wt-gamma0",
        type=float,
        default=None,
        help="Optional inference-time Bayesian WT prior gamma0 for PVVEP04 EvoTowerV4 (default: 0.0 / binary header)",
    )
    parser.add_argument(
        "--sweep-boltz-gamma0",
        default=None,
        help="Optional comma-separated gamma0 values to sweep on disjoint dev (e.g. '0.0,0.25,0.5,1.0,2.0')",
    )
    parser.add_argument(
        "--indel-mode",
        default=None,
        help="PVVEP07 indel scoring mode (unified_mdi | 2; legacy pure_potts/hybrid_s2 retired)",
    )
    parser.add_argument(
        "--drop-hopfield",
        action="store_true",
        help="For PVVEP04 EvoTowerV4: zero global Hopfield clade de-confounder at inference (dHop=0)",
    )
    parser.add_argument(
        "--prod-gemme-npz",
        default=None,
        help="Optional .npz mapping accession -> [L, 20] float32 Prod Rust GEMME delta_e_combined for --fusion-gemme-alpha",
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
        "--baseline-v20-json",
        default=None,
        help="Optional v2.0 eval_disjoint_dev JSON report for v2.1 Stage 1 IDR ClinVar comparison",
    )
    parser.add_argument(
        "--eval-json",
        default=None,
        help="Optional evaluate.py JSON report supplying monotonicity_gate.passed for v1.2 promotion gate",
    )
    parser.add_argument(
        "--fold-override",
        default=None,
        help="Optional PVVSHD_FOLD_OVERRIDE_V2 JSON path for fail-closed fold-split provenance verification",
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

    if args.sweep_boltz_gamma0:
        gamma_vals = [float(x.strip()) for x in str(args.sweep_boltz_gamma0).split(",") if x.strip()]
        sweep_rows: list[dict[str, Any]] = []
        for g0 in gamma_vals:
            rep_g = evaluate_disjoint_dev(
                dev_dir=args.dev_dir,
                pvvep_path=pvvep_p,
                checkpoint_path=ckpt_p,
                evo_checkpoint_path=args.evo_checkpoint,
                pvvshd_subdir=args.pvvshd_subdir,
                fusion_weight=args.fusion_weight,
                fusion_mode=args.fusion_mode,
                fusion_cons_lambda=args.fusion_cons_lambda,
                fusion_gemme_alpha=args.fusion_gemme_alpha,
                boltz_wt_gamma0=g0,
                indel_mode=args.indel_mode,
                drop_hopfield=args.drop_hopfield,
                prod_gemme_npz=args.prod_gemme_npz,
                use_raw_weights=args.use_raw_weights,
                device=args.device,
                amp=args.amp,
                max_tokens=args.max_tokens,
                baseline_json=args.baseline_json,
                baseline_v20_json=args.baseline_v20_json,
                eval_json=args.eval_json,
                fold_override=args.fold_override,
            )
            primary_reg = "3d_plus_msa" if "3d_plus_msa" in rep_g["regimes"] else next(iter(rep_g["regimes"]))
            reg_d = rep_g["regimes"][primary_reg]
            sweep_rows.append(
                {
                    "boltz_wt_gamma0": g0,
                    "primary_regime": primary_reg,
                    "s669_all_spearman_mean": reg_d["s669"]["all"]["spearman_per_protein_mean"],
                    "clinvar50_all_auroc_mean": reg_d["clinvar_disjoint_50"]["all"]["auroc_per_gene_mean"],
                    "mavedb_spearman_mean": (
                        reg_d["mavedb_dms_v2"]["all"]["spearman_per_assay_mean"]
                        if "mavedb_dms_v2" in reg_d
                        else None
                    ),
                }
            )
        sweep_report = {"sweep_boltz_wt_gamma0": sweep_rows}
        if args.out_json is not None:
            out_p = Path(args.out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(sweep_report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(sweep_report, indent=2))
        return

    report = evaluate_disjoint_dev(
        dev_dir=args.dev_dir,
        pvvep_path=pvvep_p,
        checkpoint_path=ckpt_p,
        evo_checkpoint_path=args.evo_checkpoint,
        pvvshd_subdir=args.pvvshd_subdir,
        fusion_weight=args.fusion_weight,
        fusion_mode=args.fusion_mode,
        fusion_cons_lambda=args.fusion_cons_lambda,
        fusion_gemme_alpha=args.fusion_gemme_alpha,
        boltz_wt_gamma0=args.boltz_wt_gamma0,
        indel_mode=args.indel_mode,
        drop_hopfield=args.drop_hopfield,
        prod_gemme_npz=args.prod_gemme_npz,
        use_raw_weights=args.use_raw_weights,
        device=args.device,
        amp=args.amp,
        max_tokens=args.max_tokens,
        out_preds_csv=args.out_preds_csv,
        baseline_json=args.baseline_json,
        baseline_v20_json=args.baseline_v20_json,
        eval_json=args.eval_json,
        fold_override=args.fold_override,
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
