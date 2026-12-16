# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cohesive `PVVEP07` `EvoTowerV5` (Option 1A: `4L, d=128, m=256, ffn=512, k=24, r=16`,
`edge_in_dim=75` with 4D WT-free `GaussDCA` coupling edge scalars, `RM-186`).

Keeps `EvoTowerV5Config`, `EvoTowerV5`, PyTorch padded/packed edge featurization,
`EvoV5SampleRecord`, collators, and synthetic parity-sample generation in a single
cohesive module rather than bloating `model_v2.py` or `export_pvvep.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .constants import (
    NUM_AA_CHANNELS,
    NUM_GNM_DYNAMICS_CHANNELS,
    NUM_INDEL_HMM_CHANNELS,
    NUM_KINGDOM_RATE_CHANNELS,
    NUM_PHYLO_SHELLS_V4,
    NUM_PVTOPO_STATES,
    PVVEP07_DEFAULT_BOLTZ_SKIP_HIDDEN,
    PVVEP07_DEFAULT_BOLTZ_SKIP_MAX_SCALE,
    PVVEP07_DEFAULT_CLADE_SKIP_HIDDEN,
    PVVEP07_DEFAULT_CLADE_SKIP_MAX_SCALE,
    PVVEP07_DEFAULT_CTMC_K,
    PVVEP07_DEFAULT_GAUSS_DCA_SKIP_HIDDEN,
    PVVEP07_DEFAULT_GAUSS_DCA_SKIP_MAX_SCALE,
    PVVEP07_DEFAULT_HOPFIELD_RANK,
    PVVEP07_DEFAULT_J_LOW_RANK,
    PVVEP07_DEFAULT_JS_SHRINK_K,
    PVVEP07_DEFAULT_PSSM_SKIP_EPS,
    PVVEP07_DEFAULT_PSSM_SKIP_HIDDEN,
    PVVEP07_DEFAULT_PSSM_SKIP_MAX_SCALE,
    PVVEP07_EVO_DEFAULT_K_NEIGHBORS,
    PVVEP07_EVO_DEFAULT_NUM_LAYERS,
    PVVEP07_EVO_EDGE_SCALAR_DIM,
    PVVEP07_EVO_GAUSS_DCA_EDGE_STATS_DIM,
    PVVEP07_EVO_NODE_IN_DIM,
    PVVEP_DEFAULT_LN_EPS,
    VEP_DEFAULT_MAX_REL_POS,
    compute_pvvep07_evo_edge_in_dim,
)
from .dataset import PvvshdSampleView
from .features import (
    ModalityDropoutConfig,
    build_evo_v5_gauss_dca_edge_stats_numpy,
    compute_evo_v5_edge_features_numpy,
    compute_gauss_dca_j_edge_stats_batch_numpy,
    compute_gauss_dca_j_edge_stats_single_numpy,
)
from .model_v2 import (
    EVO_V4_OFF_HAS_MSA_COL,
    EVO_V5_MODEL_ARCH,
    EvoTowerV4,
    EvoTowerV4Config,
    EvoV4SampleRecord,
    IndependentTowerKind,
    _build_evo_v4_sample_with_ctx_numpy,
    collate_evo_v4_batch,
    collate_evo_v4_packed,
    compute_evo_v4_edge_features_packed_torch,
    compute_evo_v4_edge_features_torch,
)

EVO_V5_NODE_IN_DIM: int = PVVEP07_EVO_NODE_IN_DIM  # 238
EVO_V5_GAUSS_DCA_EDGE_STATS_DIM: int = PVVEP07_EVO_GAUSS_DCA_EDGE_STATS_DIM  # 4
EVO_V5_EDGE_SCALAR_DIM: int = PVVEP07_EVO_EDGE_SCALAR_DIM  # 10 (6 base + 4 GaussDCA J stats)
EVO_V5_EDGE_IN_DIM: int = compute_pvvep07_evo_edge_in_dim(VEP_DEFAULT_MAX_REL_POS)  # 75

__all__ = [
    "EVO_V5_EDGE_IN_DIM",
    "EVO_V5_EDGE_SCALAR_DIM",
    "EVO_V5_GAUSS_DCA_EDGE_STATS_DIM",
    "EVO_V5_MODEL_ARCH",
    "EVO_V5_NODE_IN_DIM",
    "EvoTowerV5",
    "EvoTowerV5Config",
    "EvoV5SampleRecord",
    "build_evo_v5_gauss_dca_edge_stats_numpy",
    "build_evo_v5_sample_numpy",
    "build_synthetic_evo_v5_sample",
    "collate_evo_v5_batch",
    "collate_evo_v5_packed",
    "compute_evo_v5_edge_features_numpy",
    "compute_evo_v5_edge_features_packed_torch",
    "compute_evo_v5_edge_features_torch",
    "compute_gauss_dca_j_edge_stats_batch_numpy",
    "compute_gauss_dca_j_edge_stats_single_numpy",
]


@dataclass(frozen=True)
class EvoTowerV5Config(EvoTowerV4Config):
    """Typed BLIS-aligned Option 1A configuration for `PVVEP07` `EvoTowerV5` (`model_arch = 'pvvep07_evo'`).

    Defaults implement Option 1A (`RM-186`):
        `4L, hidden_dim=128, msg_dim=256, ffn_dim=512, j_head_hidden=256, global_ctx_bottleneck=16`,
        `k_neighbors=24 (12 local + 12 coev)`, `j_low_rank=16`, `hopfield_rank=8`,
        `node_in_dim=238`, `edge_in_dim=75` (`65` rel-pos + `6` base + `4` WT-free `GaussDCA` J scalars).
    """

    num_layers: int = PVVEP07_EVO_DEFAULT_NUM_LAYERS  # 4
    k_neighbors: int = PVVEP07_EVO_DEFAULT_K_NEIGHBORS  # 24
    j_low_rank: int = PVVEP07_DEFAULT_J_LOW_RANK  # 16

    @classmethod
    def for_hidden_dim(
        cls,
        hidden_dim: int = 128,
        *,
        num_layers: int = PVVEP07_EVO_DEFAULT_NUM_LAYERS,
        k_neighbors: int = PVVEP07_EVO_DEFAULT_K_NEIGHBORS,
        max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
        dropout: float = 0.1,
        j_low_rank: int = PVVEP07_DEFAULT_J_LOW_RANK,
        hopfield_rank: int = PVVEP07_DEFAULT_HOPFIELD_RANK,
        use_gauss_dca_skip: bool = False,
        use_priv3d_aux: bool = True,
        ctmc_k: float = PVVEP07_DEFAULT_CTMC_K,
        js_shrink_k: float = PVVEP07_DEFAULT_JS_SHRINK_K,
    ) -> EvoTowerV5Config:
        return cls(
            hidden_dim=hidden_dim,
            msg_dim=hidden_dim * 2,
            ffn_dim=hidden_dim * 4,
            j_head_hidden=hidden_dim * 2,
            global_ctx_bottleneck=16,
            num_layers=num_layers,
            k_neighbors=k_neighbors,
            max_rel_pos=max_rel_pos,
            dropout=dropout,
            j_low_rank=j_low_rank,
            hopfield_rank=hopfield_rank,
            use_gauss_dca_skip=use_gauss_dca_skip,
            use_priv3d_aux=use_priv3d_aux,
            ctmc_k=ctmc_k,
            js_shrink_k=js_shrink_k,
        )

    @property
    def edge_in_dim(self) -> int:
        return compute_pvvep07_evo_edge_in_dim(self.max_rel_pos)

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d["model_arch"] = EVO_V5_MODEL_ARCH
        d["tower_kind"] = IndependentTowerKind.EVO_V5.value
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvoTowerV5Config:
        return cls(
            hidden_dim=int(data["hidden_dim"]),
            msg_dim=int(data["msg_dim"]),
            ffn_dim=int(data["ffn_dim"]),
            j_head_hidden=int(data["j_head_hidden"]),
            global_ctx_bottleneck=int(data["global_ctx_bottleneck"]),
            num_layers=int(data.get("num_layers", PVVEP07_EVO_DEFAULT_NUM_LAYERS)),
            k_neighbors=int(data.get("k_neighbors", PVVEP07_EVO_DEFAULT_K_NEIGHBORS)),
            max_rel_pos=int(data.get("max_rel_pos", VEP_DEFAULT_MAX_REL_POS)),
            dropout=float(data.get("dropout", 0.1)),
            ln_eps=float(data.get("ln_eps", PVVEP_DEFAULT_LN_EPS)),
            j_low_rank=int(data.get("j_low_rank", PVVEP07_DEFAULT_J_LOW_RANK)),
            hopfield_rank=int(data.get("hopfield_rank", PVVEP07_DEFAULT_HOPFIELD_RANK)),
            pssm_skip_eps=float(data.get("pssm_skip_eps", PVVEP07_DEFAULT_PSSM_SKIP_EPS)),
            pssm_skip_max_scale=float(data.get("pssm_skip_max_scale", PVVEP07_DEFAULT_PSSM_SKIP_MAX_SCALE)),
            pssm_skip_hidden=int(data.get("pssm_skip_hidden", PVVEP07_DEFAULT_PSSM_SKIP_HIDDEN)),
            clade_skip_max_scale=float(data.get("clade_skip_max_scale", PVVEP07_DEFAULT_CLADE_SKIP_MAX_SCALE)),
            clade_skip_hidden=int(data.get("clade_skip_hidden", PVVEP07_DEFAULT_CLADE_SKIP_HIDDEN)),
            boltz_skip_max_scale=float(data.get("boltz_skip_max_scale", PVVEP07_DEFAULT_BOLTZ_SKIP_MAX_SCALE)),
            boltz_skip_hidden=int(data.get("boltz_skip_hidden", PVVEP07_DEFAULT_BOLTZ_SKIP_HIDDEN)),
            use_gauss_dca_skip=bool(data.get("use_gauss_dca_skip", False)),
            gauss_dca_skip_hidden=int(data.get("gauss_dca_skip_hidden", PVVEP07_DEFAULT_GAUSS_DCA_SKIP_HIDDEN)),
            gauss_dca_skip_max_scale=float(
                data.get("gauss_dca_skip_max_scale", PVVEP07_DEFAULT_GAUSS_DCA_SKIP_MAX_SCALE)
            ),
            ctmc_k=float(data.get("ctmc_k", PVVEP07_DEFAULT_CTMC_K)),
            js_shrink_k=float(data.get("js_shrink_k", PVVEP07_DEFAULT_JS_SHRINK_K)),
            use_priv3d_aux=bool(data.get("use_priv3d_aux", True)),
        )


def compute_evo_v5_edge_features_torch(
    nbr_idx: Tensor,  # [B, L, K] long
    edge_mask: Tensor,  # [B, L, K] bool
    rev_edge_slot: Tensor,  # [B, L, K] long
    apc_mi_val: Tensor,  # [B, L, K] float32
    gauss_dca_frob: Tensor,  # [B, L, K] float32
    is_local_seq: Tensor,  # [B, L, K] float32
    gauss_dca_edge_stats: Tensor | None = None,  # [B, L, K, 4] float32
    *,
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
) -> Tensor:
    """Computes fp32 `EvoTowerV5` edge features `[B, L, K, 75]` (`65` rel-pos + `6` base + `4` `GaussDCA` J stats)."""
    device = nbr_idx.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        base = compute_evo_v4_edge_features_torch(
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            rev_edge_slot=rev_edge_slot,
            apc_mi_val=apc_mi_val,
            gauss_dca_frob=gauss_dca_frob,
            is_local_seq=is_local_seq,
            max_rel_pos=max_rel_pos,
        )
        em = edge_mask.to(torch.bool).unsqueeze(-1)
        if gauss_dca_edge_stats is not None:
            st = torch.nan_to_num(gauss_dca_edge_stats.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
            st = torch.where(em, st, torch.zeros_like(st))
        else:
            bsz, seq_len, k = nbr_idx.shape
            st = torch.zeros((bsz, seq_len, k, EVO_V5_GAUSS_DCA_EDGE_STATS_DIM), device=device, dtype=torch.float32)
        return torch.cat([base, st], dim=-1)


def compute_evo_v5_edge_features_packed_torch(
    local_pos: Tensor,  # [N_pad] long
    nbr_local_idx: Tensor,  # [N_pad, K] long
    edge_mask: Tensor,  # [N_pad, K] bool
    rev_edge_slot: Tensor,  # [N_pad, K] long
    apc_mi_val: Tensor,  # [N_pad, K] float32
    gauss_dca_frob: Tensor,  # [N_pad, K] float32
    is_local_seq: Tensor,  # [N_pad, K] float32
    gauss_dca_edge_stats: Tensor | None = None,  # [N_pad, K, 4] float32
    *,
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
) -> Tensor:
    """Computes fp32 packed `EvoTowerV5` edge features `[N_pad, K, 75]` matching padded bit-for-bit."""
    device = nbr_local_idx.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        base = compute_evo_v4_edge_features_packed_torch(
            local_pos=local_pos,
            nbr_local_idx=nbr_local_idx,
            edge_mask=edge_mask,
            rev_edge_slot=rev_edge_slot,
            apc_mi_val=apc_mi_val,
            gauss_dca_frob=gauss_dca_frob,
            is_local_seq=is_local_seq,
            max_rel_pos=max_rel_pos,
        )
        em = edge_mask.to(torch.bool).unsqueeze(-1)
        if gauss_dca_edge_stats is not None:
            st = torch.nan_to_num(gauss_dca_edge_stats.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
            st = torch.where(em, st, torch.zeros_like(st))
        else:
            n_pad, k = nbr_local_idx.shape
            st = torch.zeros((n_pad, k, EVO_V5_GAUSS_DCA_EDGE_STATS_DIM), device=device, dtype=torch.float32)
        return torch.cat([base, st], dim=-1)


class EvoTowerV5(EvoTowerV4):
    """`PVVEP07` `EvoTowerV5` (`4L, d=128, k=24, r=16, edge_in_dim=75` with 4D WT-free `GaussDCA` edges)."""

    cfg: EvoTowerV5Config

    def __init__(self, cfg: EvoTowerV5Config) -> None:
        if not isinstance(cfg, EvoTowerV5Config):
            raise TypeError(f"EvoTowerV5 requires EvoTowerV5Config, got {type(cfg).__name__}")
        super().__init__(cfg)

    def _encode_edge_features(
        self,
        *,
        nbr_idx: Tensor,
        edge_mask: Tensor,
        rev_edge_slot: Tensor,
        apc_mi_val: Tensor,
        gauss_dca_frob: Tensor,
        is_local_seq: Tensor,
        gauss_dca_edge_stats: Tensor | None = None,
        blosum_pca4_edge: Tensor | None = None,
    ) -> Tensor:
        del blosum_pca4_edge
        return compute_evo_v5_edge_features_torch(
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            rev_edge_slot=rev_edge_slot,
            apc_mi_val=apc_mi_val,
            gauss_dca_frob=gauss_dca_frob,
            is_local_seq=is_local_seq,
            gauss_dca_edge_stats=gauss_dca_edge_stats,
            max_rel_pos=self.cfg.max_rel_pos,
        )

    def _encode_edge_features_packed(
        self,
        *,
        local_pos: Tensor,
        nbr_local_idx: Tensor,
        edge_mask: Tensor,
        rev_edge_slot: Tensor,
        apc_mi_val: Tensor,
        gauss_dca_frob: Tensor,
        is_local_seq: Tensor,
        gauss_dca_edge_stats: Tensor | None = None,
        blosum_pca4_edge: Tensor | None = None,
    ) -> Tensor:
        del blosum_pca4_edge
        return compute_evo_v5_edge_features_packed_torch(
            local_pos=local_pos,
            nbr_local_idx=nbr_local_idx,
            edge_mask=edge_mask,
            rev_edge_slot=rev_edge_slot,
            apc_mi_val=apc_mi_val,
            gauss_dca_frob=gauss_dca_frob,
            is_local_seq=is_local_seq,
            gauss_dca_edge_stats=gauss_dca_edge_stats,
            max_rel_pos=self.cfg.max_rel_pos,
        )


@dataclass(frozen=True)
class EvoV5SampleRecord(EvoV4SampleRecord):
    """Pure-MSA `PVVSHD04` sample record for `EvoTowerV5` (`238` node / `75` edge, 4D WT-free `GaussDCA` stats)."""

    gauss_dca_edge_stats: np.ndarray  # [L, K, 4] float32


_EVO_V4_FIELD_NAMES: tuple[str, ...] = tuple(f.name for f in fields(EvoV4SampleRecord))


def build_evo_v5_sample_numpy(
    sample: PvvshdSampleView,
    *,
    is_training: bool,
    model_cfg: EvoTowerV5Config = EvoTowerV5Config(),
    dropout_cfg: ModalityDropoutConfig = ModalityDropoutConfig(),
    rng: np.random.Generator | None = None,
    homolog_k_sub: int = 8,
    decoupled_masking: bool = True,
    masked_view_prob: float = 0.50,
    boltz_wt_gamma0: float = 0.0,
    eval_msa_col_mask_prob: float = 0.0,
) -> EvoV5SampleRecord:
    """Builds a pure-MSA `PVVSHD04` `EvoV5SampleRecord` (`238` node / `75` edge, 4D `GaussDCA` J stats)."""
    base_rec, crop_start, col_active, gdca_active = _build_evo_v4_sample_with_ctx_numpy(
        sample,
        is_training=is_training,
        model_cfg=model_cfg,
        dropout_cfg=dropout_cfg,
        rng=rng,
        homolog_k_sub=homolog_k_sub,
        decoupled_masking=decoupled_masking,
        masked_view_prob=masked_view_prob,
        boltz_wt_gamma0=boltz_wt_gamma0,
        eval_msa_col_mask_prob=eval_msa_col_mask_prob,
        skip_gdca_pairs=True,
    )
    edge_stats, gdca_u, gdca_v, gdca_kf, gdca_kr, gdca_j = build_evo_v5_gauss_dca_edge_stats_numpy(
        seq_len=base_rec.seq_len,
        nbr_idx=base_rec.nbr_idx,
        edge_mask=base_rec.edge_mask,
        col_active=col_active,
        gauss_dca_j_pairs=sample.gauss_dca_j_pairs,
        gdca_active=gdca_active,
        crop_start=crop_start,
        collect_arm_b_pairs=bool(model_cfg.use_gauss_dca_skip),
    )
    kwargs = {name: getattr(base_rec, name) for name in _EVO_V4_FIELD_NAMES}
    kwargs["gdca_u"] = gdca_u
    kwargs["gdca_v"] = gdca_v
    kwargs["gdca_k_fwd"] = gdca_kf
    kwargs["gdca_k_rev"] = gdca_kr
    kwargs["gdca_j"] = gdca_j
    kwargs["gauss_dca_edge_stats"] = edge_stats
    return EvoV5SampleRecord(**kwargs)


def collate_evo_v5_batch(items: list[EvoV5SampleRecord]) -> dict[str, Any]:
    """Collates `EvoV5SampleRecord`s into contiguous padded `[B, L_max, ...]` tensors incl. `gauss_dca_edge_stats`."""
    batch = collate_evo_v4_batch(items)  # type: ignore[arg-type]
    bsz = len(items)
    l_max = max(it.seq_len for it in items)
    k = int(items[0].nbr_idx.shape[1])
    st = np.zeros((bsz, l_max, k, EVO_V5_GAUSS_DCA_EDGE_STATS_DIM), dtype=np.float32)
    for b, it in enumerate(items):
        st[b, : it.seq_len] = it.gauss_dca_edge_stats
    batch["gauss_dca_edge_stats"] = torch.from_numpy(st)
    return batch


def collate_evo_v5_packed(
    items: list[EvoV5SampleRecord],
    *,
    pad_multiple: int = 256,
) -> dict[str, Any]:
    """WA-1 uncapped block-diagonal packed collator for `EvoV5SampleRecord` incl. `gauss_dca_edge_stats`."""
    batch = collate_evo_v4_packed(items, pad_multiple=pad_multiple)  # type: ignore[arg-type]
    n_pad = int(batch["res_mask"].shape[0])
    k = int(items[0].nbr_idx.shape[1])
    st = np.zeros((n_pad, k, EVO_V5_GAUSS_DCA_EDGE_STATS_DIM), dtype=np.float32)
    offset = 0
    for it in items:
        l = it.seq_len
        st[offset : offset + l] = it.gauss_dca_edge_stats
        offset += l
    batch["gauss_dca_edge_stats"] = torch.from_numpy(st)
    return batch


def build_synthetic_evo_v5_sample(cfg_dict: dict[str, Any], *, seed: int = 2027) -> EvoV5SampleRecord:
    """Deterministic synthetic `EvoV5SampleRecord` (with active 4D `GaussDCA` edge stats) for export parity."""
    rng = np.random.default_rng(seed)
    seq_len = 24
    k = int(cfg_dict.get("k_neighbors", PVVEP07_EVO_DEFAULT_K_NEIGHBORS))
    nf = np.zeros((seq_len, EVO_V5_NODE_IN_DIM), dtype=np.float32)
    for sh in range(NUM_PHYLO_SHELLS_V4):
        raw_p = rng.dirichlet(np.ones(NUM_AA_CHANNELS), size=seq_len).astype(np.float32)
        nf[:, sh * NUM_AA_CHANNELS : (sh + 1) * NUM_AA_CHANNELS] = np.sqrt(raw_p)
        nf[:, 100 + sh] = 1.0
        nf[:, 105 + sh] = np.float32(math.log1p(25.0 + 10.0 * sh) / 6.0)
    nf[:, 110] = np.float32(math.log1p(128.0) / 6.0)
    nf[:, 111] = rng.uniform(0.1, 0.9, size=seq_len).astype(np.float32)
    nf[:, 112] = rng.uniform(0.1, 0.8, size=seq_len).astype(np.float32)
    nf[:, 113] = rng.uniform(0.0, 0.2, size=seq_len).astype(np.float32)
    nf[:, 114] = rng.uniform(0.4, 1.0, size=seq_len).astype(np.float32)
    nf[:, EVO_V4_OFF_HAS_MSA_COL] = 1.0
    nf[:, 116] = 1.0
    nf[:, 117:121] = rng.uniform(0.0, 0.5, size=(seq_len, 4)).astype(np.float32)
    nf[:, 121:125] = rng.uniform(-0.3, 0.3, size=(seq_len, 4)).astype(np.float32)
    nf[:, 125:129] = rng.uniform(0.0, 0.5, size=(seq_len, 4)).astype(np.float32)
    nf[:, 129:169] = rng.uniform(0.0, 1.0, size=(seq_len, 40)).astype(np.float32)
    nf[:, 169:229] = rng.normal(0.0, 1.2, size=(seq_len, 60)).astype(np.float32)
    nf[:, 229] = 1.0
    nf[:, 230] = 0.8
    nf[:, 231] = 0.4
    nf[:, 232:238] = rng.uniform(0.0, 1.0, size=(seq_len, 6)).astype(np.float32)

    nbr = np.zeros((seq_len, k), dtype=np.int32)
    em = np.zeros((seq_len, k), dtype=np.bool_)
    rev = np.full((seq_len, k), -1, dtype=np.int16)
    apc = np.zeros((seq_len, k), dtype=np.float32)
    gfrob = np.zeros((seq_len, k), dtype=np.float32)
    is_loc = np.zeros((seq_len, k), dtype=np.float32)
    for i in range(seq_len):
        cands = [j for j in range(seq_len) if j != i]
        cands.sort(key=lambda j, i_val=i: (abs(j - i_val), j))
        cands = cands[:k]
        for s_idx, j in enumerate(cands):
            nbr[i, s_idx] = j
            em[i, s_idx] = True
            if abs(j - i) <= 6:
                is_loc[i, s_idx] = 1.0
            else:
                apc[i, s_idx] = float(rng.uniform(0.05, 0.6))
                gfrob[i, s_idx] = float(rng.uniform(0.1, 0.9))
    for i in range(seq_len):
        for s_idx in range(k):
            if not em[i, s_idx]:
                continue
            j = int(nbr[i, s_idx])
            hits = np.nonzero(em[j] & (nbr[j] == i))[0]
            if hits.size > 0:
                rev[i, s_idx] = int(hits[0])

    # Populate synthetic double-centered GaussDCA blocks -> 4D edge stats (both Arm A & Arm B)
    edge_stats = np.zeros((seq_len, k, EVO_V5_GAUSS_DCA_EDGE_STATS_DIM), dtype=np.float32)
    gdca_u_l: list[int] = []
    gdca_v_l: list[int] = []
    gdca_kf_l: list[int] = []
    gdca_kr_l: list[int] = []
    gdca_j_l: list[np.ndarray] = []
    use_gdca_skip = bool(cfg_dict.get("use_gauss_dca_skip", False))
    for i in range(seq_len):
        for s_idx in range(k):
            if em[i, s_idx] and rev[i, s_idx] >= 0 and i < int(nbr[i, s_idx]) and abs(int(nbr[i, s_idx]) - i) >= 6:
                j_idx = int(nbr[i, s_idx])
                kr_idx = int(rev[i, s_idx])
                j_raw = rng.normal(0.0, 0.25, size=(NUM_AA_CHANNELS, NUM_AA_CHANNELS)).astype(np.float32)
                j_raw -= j_raw.mean(axis=-1, keepdims=True)
                j_raw -= j_raw.mean(axis=-2, keepdims=True)
                st = compute_gauss_dca_j_edge_stats_single_numpy(j_raw)
                edge_stats[i, s_idx, :] = st
                edge_stats[j_idx, kr_idx, :] = st
                if use_gdca_skip and len(gdca_u_l) < 8:
                    gdca_u_l.append(i)
                    gdca_v_l.append(j_idx)
                    gdca_kf_l.append(s_idx)
                    gdca_kr_l.append(kr_idx)
                    gdca_j_l.append(j_raw)
    if gdca_u_l:
        gdca_u = np.asarray(gdca_u_l, dtype=np.int32)
        gdca_v = np.asarray(gdca_v_l, dtype=np.int32)
        gdca_kf = np.asarray(gdca_kf_l, dtype=np.int16)
        gdca_kr = np.asarray(gdca_kr_l, dtype=np.int16)
        gdca_j = np.stack(gdca_j_l, axis=0).astype(np.float32)
    else:
        gdca_u = np.zeros((0,), dtype=np.int32)
        gdca_v = np.zeros((0,), dtype=np.int32)
        gdca_kf = np.zeros((0,), dtype=np.int16)
        gdca_kr = np.zeros((0,), dtype=np.int16)
        gdca_j = np.zeros((0, NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=np.float32)

    return EvoV5SampleRecord(
        accession="SYNTH_EVO_V5",
        stratum=0,
        aux_flags=0,
        has_msa=True,
        n_eff_full=128.0,
        seq_len=seq_len,
        node_feat=nf,
        nbr_idx=nbr,
        edge_mask=em,
        rev_edge_slot=rev,
        apc_mi_val=apc,
        gauss_dca_frob=gfrob,
        is_local_seq=is_loc,
        gdca_u=gdca_u,
        gdca_v=gdca_v,
        gdca_k_fwd=gdca_kf,
        gdca_k_rev=gdca_kr,
        gdca_j=gdca_j,
        aa_u8=rng.integers(0, NUM_AA_CHANNELS, size=seq_len, dtype=np.uint8),
        homolog_aa_u8=rng.integers(0, NUM_AA_CHANNELS, size=(4, seq_len), dtype=np.uint8),
        homolog_valid=np.ones((4,), dtype=np.bool_),
        deep_aa_target=np.full((seq_len, NUM_AA_CHANNELS), 0.05, dtype=np.float32),
        deep_msa_valid=np.ones((seq_len,), dtype=np.bool_),
        deep_t_jet=np.full((seq_len,), 0.5, dtype=np.float32),
        indel_hmm_trans=np.full((seq_len, NUM_INDEL_HMM_CHANNELS), 0.05, dtype=np.float32),
        indel_hmm_valid=np.full((seq_len,), 0x0F, dtype=np.uint8),
        indel_ins_aa_u8=np.full((seq_len, NUM_AA_CHANNELS), 12, dtype=np.uint8),
        aux_site_flags=np.zeros((seq_len,), dtype=np.uint16),
        msa_col_masked=np.zeros((seq_len,), dtype=np.bool_),
        is_superres_tier=False,
        is_masked_view=False,
        aux_cont=np.zeros((seq_len, 4), dtype=np.float32),
        pvtopo_target=np.zeros((seq_len, NUM_PVTOPO_STATES), dtype=np.float32),
        phylo_kingdom_rate=np.zeros((seq_len, NUM_KINGDOM_RATE_CHANNELS), dtype=np.float32),
        burial_hse_target=np.zeros((seq_len, 2), dtype=np.float32),
        dssp_ss_target=np.zeros((seq_len,), dtype=np.uint8),
        coord_mask_3d=np.zeros((seq_len,), dtype=np.bool_),
        gnm_dynamics_target=np.zeros((seq_len, NUM_GNM_DYNAMICS_CHANNELS), dtype=np.float32),
        phys_ddg_target=np.zeros((seq_len, NUM_AA_CHANNELS), dtype=np.float32),
        gauss_dca_edge_stats=edge_stats,
    )
