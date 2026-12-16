# SPDX-License-Identifier: AGPL-3.0-or-later
"""Inline `dev_v5_oof` diagnostic evaluator (S669, ClinVar, MegaScale subs with exact 2-body `J_ij` epistasis)."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray

from ..constants import (
    AA_ALPHABET,
    NUM_AA_CHANNELS,
    PVVSHD_V4_VERSION,
    AuxPresenceFlags,
    MsaDepthTier,
    TowerKind,
)
from ..data.batching import collate_evo_v6_padded, collate_struct3d_batch
from ..data.evo_features import EvoV6SampleRecord, build_evo_v6_sample_numpy
from ..data.shards import PvvshdCorpus
from ..data.struct3d_features import (
    DEFAULT_MODALITY_DROPOUT,
    Struct3dSampleRecord,
    build_struct3d_v4_sample_numpy,
)
from ..models.evo import EvoTowerV6, EvoV6Config
from ..models.layers import potts_conditional_logits_multi
from ..models.struct3d import Struct3dTowerV4, Struct3dV4Config, quarantine_struct3d_query_edges
from ..physics.fusion import eval_sqrtw_mm_epistasis_raw_nats_numpy
from .losses import padded_lowrank_and_gdca_cond_logits

AA_TO_IDX: Final[dict[str, int]] = {aa: i for i, aa in enumerate(AA_ALPHABET)}
S669_HIGH_NEFF_THRESHOLD: Final[float] = 100.0
_FORBIDDEN_DEV_TOKENS: Final[tuple[str, ...]] = ("proteingym", "blind_test")


def _assert_no_blind_path(path: Path) -> None:
    low = str(path.resolve()).lower()
    for tok in _FORBIDDEN_DEV_TOKENS:
        if tok in low:
            raise ValueError(f"Scientific firewall violation: forbidden path token {tok!r} in {path}")


def _resolve_dev_pvvshd_dir(dev_root: Path, dev_pvvshd_dir: str | Path | None) -> Path:
    if dev_pvvshd_dir is not None:
        p = Path(dev_pvvshd_dir)
        _assert_no_blind_path(p)
        if not p.is_dir():
            raise FileNotFoundError(f"--dev-pvvshd-dir does not exist: {p}")
        return p
    for cand in (
        dev_root / "pvvshd04",
        dev_root.parent / "vep_disjoint_dev_v5_oof" / "pvvshd04",
        dev_root.parent / "vep_disjoint_dev_v4_oof" / "pvvshd04",
        dev_root.parent / "dev_v5_oof" / "pvvshd04",
        dev_root.parent / "dev_v4_oof" / "pvvshd04",
        dev_root / "pvvshd03",
        dev_root / "pvvshd02",
    ):
        if cand.is_dir() and any(cand.glob("*.pvvshd")):
            return cand
    raise FileNotFoundError(f"No PVVSHD04 shard directory found under {dev_root} (pass --dev-pvvshd-dir)")


def _parse_megascale_mutant_spec(spec: str) -> tuple[tuple[int, int], ...]:
    out: list[tuple[int, int]] = []
    for tok in spec.strip().split(":"):
        t = tok.strip()
        if len(t) < 3:
            continue
        wt_aa, mut_aa = t[0].upper(), t[-1].upper()
        if wt_aa not in AA_TO_IDX or mut_aa not in AA_TO_IDX:
            return ()
        try:
            pos0 = int(t[1:-1]) - 1
        except ValueError:
            return ()
        if pos0 < 0:
            return ()
        out.append((pos0, AA_TO_IDX[mut_aa]))
    return tuple(out)


def _binary_auroc(labels: NDArray[np.int32], scores: NDArray[np.float64]) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_s = scores[order]
    sorted_y = labels[order]
    ranks = np.empty_like(sorted_s, dtype=np.float64)
    i = 0
    n = sorted_s.size
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        ranks[i:j] = 0.5 * float(i + j + 1)
        i = j
    n_pos = float(pos.size)
    n_neg = float(neg.size)
    rank_sum = float(np.sum(ranks[sorted_y == 1]))
    return (rank_sum - 0.5 * n_pos * (n_pos + 1.0)) / (n_pos * n_neg)


def _average_ranks(x: NDArray[np.float64]) -> NDArray[np.float64]:
    order = np.argsort(x, kind="mergesort")
    sx = x[order]
    ranks = np.empty_like(sx, dtype=np.float64)
    i, n = 0, sx.size
    while i < n:
        j = i + 1
        while j < n and sx[j] == sx[i]:
            j += 1
        ranks[i:j] = 0.5 * float(i + j + 1)
        i = j
    out = np.empty_like(ranks)
    out[order] = ranks
    return out


def _spearman_safe(a: list[float], b: list[float]) -> float:
    if len(a) < 3:
        return float("nan")
    ra = _average_ranks(np.asarray(a, dtype=np.float64))
    rb = _average_ranks(np.asarray(b, dtype=np.float64))
    ra_c, rb_c = ra - float(np.mean(ra)), rb - float(np.mean(rb))
    den = math.sqrt(float(np.dot(ra_c, ra_c)) * float(np.dot(rb_c, rb_c)))
    if den <= 0.0:
        return float("nan")
    val = float(np.dot(ra_c, rb_c)) / den
    return val if math.isfinite(val) else float("nan")


@dataclass(frozen=True, slots=True)
class PreloadedDevPanel:
    """Startup-preloaded disjoint dev panel records and variant tables."""

    tower_kind: TowerKind
    s669_rows: dict[str, tuple[tuple[int, int, float], ...]]
    clinvar_rows: dict[str, tuple[tuple[int, int, int], ...]]
    megascale_subs: dict[str, tuple[tuple[tuple[tuple[int, int], ...], int, float], ...]]
    megascale_origin: dict[str, str]
    high_neff_accs: frozenset[str]
    samples: tuple[Struct3dSampleRecord | EvoV6SampleRecord, ...]


def preload_dev_panel(
    dev_dir: str | Path,
    *,
    tower_kind: TowerKind,
    model_cfg: Struct3dV4Config | EvoV6Config,
    dev_pvvshd_dir: str | Path | None = None,
) -> PreloadedDevPanel:
    """Fail-fast preload of S669, ClinVar, and MegaScale subs (3D-only DeNovo admission on `STRUCT_3D`)."""
    dev_root = Path(dev_dir)
    _assert_no_blind_path(dev_root)
    shard_dir = _resolve_dev_pvvshd_dir(dev_root, dev_pvvshd_dir)

    s669_rows: dict[str, list[tuple[int, int, float]]] = {}
    s669_csv = dev_root / "s669_disjoint.csv"
    if s669_csv.is_file():
        with s669_csv.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                acc = row["accession"].strip()
                mut = row.get("mut_aa", "").strip().upper()
                if mut not in AA_TO_IDX:
                    continue
                if "pos_1based" in row and row["pos_1based"].strip():
                    pos0 = int(row["pos_1based"]) - 1
                elif "pos0" in row and row["pos0"].strip():
                    pos0 = int(row["pos0"])
                else:
                    pos0 = int(row.get("pos1", "1")) - 1
                ddg_exp_s = row.get("ddg_exp")
                ddg_raw = ddg_exp_s if (ddg_exp_s is not None and ddg_exp_s.strip()) else row["ddg"]
                s669_rows.setdefault(acc, []).append((pos0, AA_TO_IDX[mut], float(ddg_raw)))

    clinvar_rows: dict[str, list[tuple[int, int, int]]] = {}
    for cv_name in ("clinvar_v4_oof_stratified.csv", "clinvar_v4_oof.csv", "clinvar_disjoint_50.csv", "clinvar_disjoint.csv"):
        cv_csv = dev_root / cv_name
        if cv_csv.is_file():
            with cv_csv.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    if int(row.get("is_giant", "0") or "0") != 0:
                        continue
                    acc = row["accession"].strip()
                    mut = row.get("mut_aa", "").strip().upper()
                    if mut not in AA_TO_IDX:
                        continue
                    if "pos_1based" in row and row["pos_1based"].strip():
                        pos0 = int(row["pos_1based"]) - 1
                    elif "pos0" in row and row["pos0"].strip():
                        pos0 = int(row["pos0"])
                    else:
                        pos0 = int(row.get("pos1", "1")) - 1
                    lbl = int(row["label"])
                    clinvar_rows.setdefault(acc, []).append((pos0, AA_TO_IDX[mut], lbl))
            break

    ms_subs: dict[str, list[tuple[tuple[tuple[int, int], ...], int, float]]] = {}
    ms_origin: dict[str, str] = {}
    ms_csv = dev_root / "megascale_disjoint_subs.csv"
    if tower_kind is TowerKind.STRUCT3D_V4 and ms_csv.is_file():
        with ms_csv.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                acc = row["accession"].strip()
                ms_origin[acc] = row.get("domain_origin", "").strip().lower()
                muts = _parse_megascale_mutant_spec(row.get("mutant", ""))
                if muts:
                    ms_subs.setdefault(acc, []).append((muts, len(muts), float(row["ddg_ml"])))

    panel_accs = set(s669_rows) | set(clinvar_rows)
    high_neff: set[str] = set()
    samples: list[Struct3dSampleRecord | EvoV6SampleRecord] = []

    with PvvshdCorpus(shard_dir) as corpus:
        fmt_ver = corpus.shards[0].format_version if corpus.shards else 0
        if fmt_ver < PVVSHD_V4_VERSION:
            raise ValueError(f"--dev-dir requires PVVSHD04 (version >= 4), got {fmt_ver} in {shard_dir}")
        for idx in range(len(corpus)):
            view = corpus[idx]
            acc = view.accession
            flags = int(view.record["aux_flags"])
            has_3d = (flags & int(AuxPresenceFlags.HAS_3D_COORDS)) != 0
            has_msa = (flags & int(AuxPresenceFlags.HAS_MSA)) != 0
            in_panel = (acc in panel_accs) or (acc in ms_subs)
            admit = (in_panel and has_3d) if tower_kind is TowerKind.STRUCT3D_V4 else (acc in panel_accs and has_3d and has_msa)
            if not admit:
                continue
            if has_msa:
                neff = float(view.record["n_eff_tier_f16"][int(MsaDepthTier.FULL)])
                if math.isfinite(neff) and neff >= S669_HIGH_NEFF_THRESHOLD:
                    high_neff.add(acc)
            if tower_kind is TowerKind.STRUCT3D_V4:
                assert isinstance(model_cfg, Struct3dV4Config)
                samples.append(
                    build_struct3d_v4_sample_numpy(
                        view,
                        is_training=False,
                        k_neighbors=model_cfg.k_neighbors,
                        partner_k_neighbors=model_cfg.partner_k_neighbors,
                        max_partner_nodes=model_cfg.max_partner_nodes,
                        dropout_cfg=DEFAULT_MODALITY_DROPOUT,
                        partner_dropout_prob=0.0,
                        pocket_dropout_prob=0.0,
                    )
                )
            else:
                assert isinstance(model_cfg, EvoV6Config)
                samples.append(
                    build_evo_v6_sample_numpy(
                        view,
                        is_training=False,
                        k_neighbors=model_cfg.k_neighbors,
                        dropout_cfg=DEFAULT_MODALITY_DROPOUT,
                        use_gauss_dca_skip=model_cfg.use_gauss_dca_skip,
                        use_blosum_pca4_edge=model_cfg.use_blosum_pca4_edge,
                    )
                )

    return PreloadedDevPanel(
        tower_kind=tower_kind,
        s669_rows={k: tuple(v) for k, v in s669_rows.items()},
        clinvar_rows={k: tuple(v) for k, v in clinvar_rows.items()},
        megascale_subs={k: tuple(v) for k, v in ms_subs.items()},
        megascale_origin=ms_origin,
        high_neff_accs=frozenset(high_neff),
        samples=tuple(samples),
    )


@torch.no_grad()
def evaluate_dev_panel(
    model: Struct3dTowerV4 | EvoTowerV6,
    panel: PreloadedDevPanel,
    *,
    device: torch.device,
    use_bf16: bool = False,
) -> dict[str, Any]:
    """Evaluates S669, ClinVar, and MegaScale subs (exact 2-body `J_ij` epistasis on doubles)."""
    was_training = model.training
    model.eval()
    try:
        s669_all: list[float] = []
        s669_hi: list[float] = []
        cv_labels: list[int] = []
        cv_scores: list[float] = []
        cv_gene_aucs: list[float] = []
        ms_all: list[float] = []
        ms_nat: list[float] = []
        ms_denovo: list[float] = []
        ms_doubles: list[float] = []

        for sample in panel.samples:
            acc = sample.accession
            if panel.tower_kind is TowerKind.STRUCT3D_V4:
                assert isinstance(sample, Struct3dSampleRecord) and isinstance(model, Struct3dTowerV4)
                batch_s3d = collate_struct3d_batch([sample])
                b_dev: dict[str, Any] = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch_s3d.items()}
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(b_dev)
                assert out.j_ij is not None
                nbr_q, em_q, _ = quarantine_struct3d_query_edges(
                    nbr_idx=b_dev["nbr_idx"], edge_mask=b_dev["edge_mask"],
                    rev_edge_slot=b_dev["rev_edge_slot"], same_chain=b_dev["same_chain"],
                    query_lengths=b_dev["query_lengths"], k_query=int(out.j_ij.shape[2]),
                )
                aa = b_dev["aa_u8"].to(torch.long)
                cond = potts_conditional_logits_multi(out.h_i.float(), out.j_ij.float(), nbr_q, em_q, aa.unsqueeze(1))[0, 0]
                cond_np = cond.detach().cpu().numpy().astype(np.float64, copy=False)
                wt_np = sample.aa_u8.astype(np.int64, copy=False)
                j_np: NDArray[np.float32] | None = out.j_ij[0].detach().float().cpu().numpy()
                nbr_np: NDArray[np.int32] | None = nbr_q[0].detach().cpu().numpy().astype(np.int32)
                em_np: NDArray[np.bool_] | None = em_q[0].detach().cpu().numpy().astype(np.bool_)
            else:
                assert isinstance(sample, EvoV6SampleRecord) and isinstance(model, EvoTowerV6)
                batch_evo = collate_evo_v6_padded([sample])
                e_dev: dict[str, Any] = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch_evo.items()}
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(e_dev, materialize_dense_j=False)
                assert out.j_u_dc is not None and out.j_c_p is not None
                aa = e_dev["aa_u8"].to(torch.long)
                wt_v = e_dev["res_mask"].to(torch.bool) & (aa < NUM_AA_CHANNELS)
                cond = padded_lowrank_and_gdca_cond_logits(
                    out.h_i.float(), out.j_u_dc.float(), out.j_c_p.float(),
                    e_dev["pair_b"], e_dev["pair_u"], e_dev["pair_v"], e_dev["pair_mask"],
                    aa.unsqueeze(1), wt_v.unsqueeze(1),
                    gdca_b=e_dev["gdca_b"], gdca_u=e_dev["gdca_u"], gdca_v=e_dev["gdca_v"],
                    gdca_j=e_dev["gdca_j"], gdca_pair_scale_eff=out.gdca_pair_scale_eff,
                    hopfield_w=out.hopfield_w, hopfield_gamma_eff=out.hopfield_gamma_eff,
                )[0, 0]
                cond_np = cond.detach().cpu().numpy().astype(np.float64, copy=False)
                wt_np = sample.aa_u8.astype(np.int64, copy=False)
                j_np, nbr_np, em_np = None, None, None

            l_seq = int(wt_np.shape[0])
            wt_logits = np.array([cond_np[i, wt_np[i]] if wt_np[i] < NUM_AA_CHANNELS else 0.0 for i in range(l_seq)], dtype=np.float64)
            delta_mat = cond_np - wt_logits[:, None]

            if acc in panel.s669_rows:
                preds, obs = [], []
                for pos0, mut_i, ddg in panel.s669_rows[acc]:
                    if 0 <= pos0 < l_seq:
                        preds.append(float(delta_mat[pos0, mut_i]))
                        obs.append(ddg)
                rho = _spearman_safe(preds, obs)
                if math.isfinite(rho):
                    s669_all.append(rho)
                    if acc in panel.high_neff_accs:
                        s669_hi.append(rho)

            if acc in panel.clinvar_rows:
                g_y, g_s = [], []
                for pos0, mut_i, lbl in panel.clinvar_rows[acc]:
                    if 0 <= pos0 < l_seq:
                        sc = -float(delta_mat[pos0, mut_i])
                        cv_labels.append(lbl)
                        cv_scores.append(sc)
                        g_y.append(lbl)
                        g_s.append(sc)
                g_auc = _binary_auroc(np.asarray(g_y, dtype=np.int32), np.asarray(g_s, dtype=np.float64))
                if math.isfinite(g_auc):
                    cv_gene_aucs.append(g_auc)

            if acc in panel.megascale_subs and j_np is not None and nbr_np is not None and em_np is not None:
                p_all, o_all, p_dbl, o_dbl = [], [], [], []
                w_ones = np.ones((l_seq,), dtype=np.float32)
                for muts, n_m, ddg in panel.megascale_subs[acc]:
                    if any(pos0 >= l_seq for pos0, _ in muts):
                        continue
                    sc = float(sum(delta_mat[pos0, mut_i] for pos0, mut_i in muts))
                    if n_m >= 2:
                        sc += float(eval_sqrtw_mm_epistasis_raw_nats_numpy(j_np, nbr_np, em_np, w_ones, wt_np, muts))
                        p_dbl.append(sc)
                        o_dbl.append(ddg)
                    p_all.append(sc)
                    o_all.append(ddg)
                rho_m = _spearman_safe(p_all, o_all)
                if math.isfinite(rho_m):
                    ms_all.append(rho_m)
                    if panel.megascale_origin.get(acc) in ("de_novo", "denovo"):
                        ms_denovo.append(rho_m)
                    else:
                        ms_nat.append(rho_m)
                rho_d = _spearman_safe(p_dbl, o_dbl)
                if math.isfinite(rho_d):
                    ms_doubles.append(rho_d)

        return {
            "num_proteins": len(panel.samples),
            "s669_mean_rho": float(np.mean(s669_all)) if s669_all else float("nan"),
            "s669_high_neff_rho": float(np.mean(s669_hi)) if s669_hi else float("nan"),
            "clinvar_pooled_auroc": _binary_auroc(np.asarray(cv_labels, dtype=np.int32), np.asarray(cv_scores, dtype=np.float64)),
            "clinvar_mean_gene_auroc": float(np.mean(cv_gene_aucs)) if cv_gene_aucs else float("nan"),
            "megascale_all_rho": float(np.mean(ms_all)) if ms_all else float("nan"),
            "megascale_natural_rho": float(np.mean(ms_nat)) if ms_nat else float("nan"),
            "megascale_denovo_rho": float(np.mean(ms_denovo)) if ms_denovo else float("nan"),
            "megascale_doubles_rho": float(np.mean(ms_doubles)) if ms_doubles else float("nan"),
        }
    finally:
        if was_training:
            model.train()
