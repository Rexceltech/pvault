# SPDX-License-Identifier: AGPL-3.0-or-later
"""Factorized Residual Dual-Tower Potts GNN (`PVVEP02-Phase1`) with strict
bidirectional modality isolation, column-mask-invariant active-tier `N_eff`
gating (`g(0) == 0`), exact two-graph additive Potts Hamiltonian & `indel_logits`
fusion, and zero-leakage dual-graph sample featurization.

Supports two clean ablation arms via `DualTowerFusionMode`:
  - `FACTORIZED_PURE` (`"factorized_pure"`, Arm 1): strictly orthogonal
    `Struct3dTower` (3D-only on `G_3d`) + 3D-free `EvoTower` (on `G_evo_msa`)
    with parameter-free ramp `g_p = neff / (neff + 8.0)`.
  - `FACTORIZED_CROSSMODAL` (`"factorized_crossmodal"`, Arm 2): `Struct3dTower`
    on `G_3d` + `EvoTower` on `G_evo_dual` with detached `z_3d.detach()` context
    in `DUAL_3D_MSA` and strictly 3D-free `G_evo_msa` anchor in `MSA_ONLY`, with
    learned bounded gate `g_p = r(neff) * (0.25 + 1.0 * sigmoid(mlp(shell_log1p)))`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .constants import (
    AuxPresenceFlags,
    MAX_HOMOLOGS,
    ModalityRegime,
    MsaDepthTier,
    NO_TIER_SLOT,
    NUM_AA_CHANNELS,
    NUM_AUX_CONT_CHANNELS,
    NUM_DEPTH_TIERS,
    NUM_KINGDOM_RATE_CHANNELS,
    NUM_PHYLO_SHELLS,
    NUM_PVTOPO_STATES,
    NUM_TIER_SCALAR_CHANNELS,
    ResidueAuxBits,
    SHALLOWEST_PHYLO_SHELL_IDX,
    STATE3DI_UNMODELED_CODE,
    StructureModality,
    UNKNOWN_OR_GAP_AA_U8,
    VEP_BASE_NODE_DIM,
)
from .dataset import ApcMiCsrView, PvvshdSampleView
from .features import (
    DualGraphConfig,
    ModalityDropoutConfig,
    _sample_msa_col_mask_numpy,
    _select_msa_tier,
    _thin_shell_profile_multinomial_numpy,
    apply_symmetric_3d_edge_dropout_numpy,
    build_dual_graph_numpy,
    compute_geom_features_torch,
)
from .model import (
    VepAuxOutputs,
    VepModelConfig,
    VepPottsGnn,
    VepPottsOutputs,
    _build_flat_edge_idx,
    potts_conditional_logits,
    potts_total_energy,
    score_multi_mutant_delta_e,
    score_single_mutant_delta_e,
    symmetrize_and_gauge_potts,
)

DUAL_TOWER_MODEL_ARCH: str = "dual_tower_v2"
DUAL_TOWER_NEFF_RAMP_K: float = 8.0

# Exact channel slices inside `base_node_feat[..., 117]` (matching `features.py`).
NODE_3D_END: int = 35
NODE_MSA_START: int = 35
NODE_MSA_END: int = 108
NODE_POS_START: int = 108
NODE_POS_END: int = 114
NODE_REGIME_START: int = 114
NODE_REGIME_END: int = 117


class DualTowerFusionMode(str, Enum):
    """Ablation arm discriminant for Factorized Residual Dual-Tower Potts GNN."""

    FACTORIZED_PURE = "factorized_pure"
    FACTORIZED_CROSSMODAL = "factorized_crossmodal"


FUSION_MODE_CHOICES: tuple[str, ...] = tuple(m.value for m in DualTowerFusionMode)


@dataclass(frozen=True)
class DualTowerConfig:
    """Typed architecture config for `DualTowerPottsModel` (`dual_tower_v2`)."""

    fusion_mode: DualTowerFusionMode = DualTowerFusionMode.FACTORIZED_PURE
    tower_cfg: VepModelConfig = VepModelConfig()
    neff_ramp_k: float = DUAL_TOWER_NEFF_RAMP_K
    gate_hidden_dim: int = 16
    gate_min_scale: float = 0.25
    gate_scale_range: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.fusion_mode, DualTowerFusionMode):
            raise ValueError(
                f"fusion_mode must be DualTowerFusionMode, got {self.fusion_mode!r}"
            )
        if not math.isfinite(self.neff_ramp_k) or self.neff_ramp_k <= 0.0:
            raise ValueError(f"neff_ramp_k must be finite > 0, got {self.neff_ramp_k}")
        if self.gate_hidden_dim < 4:
            raise ValueError(f"gate_hidden_dim must be >= 4, got {self.gate_hidden_dim}")
        if not math.isfinite(self.gate_min_scale) or self.gate_min_scale < 0.0:
            raise ValueError(f"gate_min_scale must be finite >= 0, got {self.gate_min_scale}")
        if not math.isfinite(self.gate_scale_range) or self.gate_scale_range < 0.0:
            raise ValueError(f"gate_scale_range must be finite >= 0, got {self.gate_scale_range}")

    @classmethod
    def for_hidden_dim(
        cls,
        fusion_mode: DualTowerFusionMode | str = DualTowerFusionMode.FACTORIZED_PURE,
        hidden_dim: int = 128,
        *,
        num_layers: int = 4,
        k_neighbors: int = 32,
        num_rbf: int = 16,
        max_rel_pos: int = 32,
        dropout: float = 0.1,
        neff_ramp_k: float = DUAL_TOWER_NEFF_RAMP_K,
        gate_hidden_dim: int = 16,
    ) -> DualTowerConfig:
        mode = (
            fusion_mode
            if isinstance(fusion_mode, DualTowerFusionMode)
            else DualTowerFusionMode(str(fusion_mode))
        )
        return cls(
            fusion_mode=mode,
            tower_cfg=VepModelConfig.for_hidden_dim(
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                k_neighbors=k_neighbors,
                num_rbf=num_rbf,
                max_rel_pos=max_rel_pos,
                dropout=dropout,
            ),
            neff_ramp_k=neff_ramp_k,
            gate_hidden_dim=gate_hidden_dim,
        )

    @property
    def hidden_dim(self) -> int:
        return self.tower_cfg.hidden_dim

    @property
    def num_layers(self) -> int:
        return self.tower_cfg.num_layers

    @property
    def k_neighbors(self) -> int:
        return self.tower_cfg.k_neighbors

    @property
    def num_rbf(self) -> int:
        return self.tower_cfg.num_rbf

    @property
    def max_rel_pos(self) -> int:
        return self.tower_cfg.max_rel_pos

    def to_dict(self) -> dict[str, Any]:
        td = self.tower_cfg.to_dict()
        return {
            "model_arch": DUAL_TOWER_MODEL_ARCH,
            "fusion_mode": self.fusion_mode.value,
            "neff_ramp_k": self.neff_ramp_k,
            "gate_hidden_dim": self.gate_hidden_dim,
            "gate_min_scale": self.gate_min_scale,
            "gate_scale_range": self.gate_scale_range,
            "tower_cfg": td,
            # Convenience top-level fields matching `eval_disjoint_dev` expectations
            "hidden_dim": td["hidden_dim"],
            "msg_dim": td["msg_dim"],
            "ffn_dim": td["ffn_dim"],
            "j_head_hidden": td["j_head_hidden"],
            "global_ctx_bottleneck": td["global_ctx_bottleneck"],
            "num_layers": td["num_layers"],
            "k_neighbors": td["k_neighbors"],
            "num_rbf": td["num_rbf"],
            "max_rel_pos": td["max_rel_pos"],
            "dropout": td["dropout"],
            "ln_eps": td["ln_eps"],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DualTowerConfig:
        tower_raw = data.get("tower_cfg", data)
        return cls(
            fusion_mode=DualTowerFusionMode(str(data["fusion_mode"])),
            tower_cfg=VepModelConfig.from_dict(tower_raw),
            neff_ramp_k=float(data.get("neff_ramp_k", DUAL_TOWER_NEFF_RAMP_K)),
            gate_hidden_dim=int(data.get("gate_hidden_dim", 16)),
            gate_min_scale=float(data.get("gate_min_scale", 0.25)),
            gate_scale_range=float(data.get("gate_scale_range", 1.0)),
        )


@dataclass(frozen=True)
class TowerPottsOutputs:
    """Single-tower Potts, indel, backbone latent, and optional aux outputs."""

    h_i: Tensor  # [B, L, 20] fp32
    J_ij: Tensor  # [B, L, K, 20, 20] fp32
    indel_logits: Tensor  # [B, L, 2] fp32
    z_node: Tensor  # [B, L, D]
    aux: VepAuxOutputs | None = None

    def as_vep_potts_outputs(self) -> VepPottsOutputs:
        return VepPottsOutputs(
            h_i=self.h_i,
            J_ij=self.J_ij,
            indel_logits=self.indel_logits,
            aux=self.aux,
        )


@dataclass(frozen=True)
class DualTowerEvalOutputs:
    """Two-graph inference outputs for a fixed evaluation regime."""

    regime: ModalityRegime
    out_3d: TowerPottsOutputs | None
    out_evo: TowerPottsOutputs | None
    gate: Tensor  # [B] fp32
    indel_logits: Tensor  # [B, L, 2] fp32
    aux: VepAuxOutputs | None


# ---------------------------------------------------------------------------
# Strict Bidirectional Input Sanitizers (`INV-DT-ISOLATION-2`)
# ---------------------------------------------------------------------------


def sanitize_struct3d_node_feat(base_node_feat: Tensor, res_mask: Tensor) -> Tensor:
    """Returns `[B, L, 117]` fp32 with strictly zeroed MSA channels `[35:108]` and
    canonical `ModalityRegime.STRUCT_3D_ONLY` one-hot `[114:117]`."""
    bsz, seq_len, _ = base_node_feat.shape
    device = base_node_feat.device
    src = base_node_feat.to(torch.float32)
    zeros_msa = torch.zeros(
        (bsz, seq_len, NODE_MSA_END - NODE_MSA_START),
        device=device,
        dtype=torch.float32,
    )
    reg_oh = torch.zeros((bsz, seq_len, 3), device=device, dtype=torch.float32)
    reg_oh[:, :, int(ModalityRegime.STRUCT_3D_ONLY)] = 1.0
    out = torch.cat(
        [
            src[:, :, :NODE_3D_END],
            zeros_msa,
            src[:, :, NODE_POS_START:NODE_POS_END],
            reg_oh,
        ],
        dim=-1,
    )
    return out * res_mask.unsqueeze(-1).to(torch.float32)


def sanitize_evo_node_feat(
    base_node_feat: Tensor,
    res_mask: Tensor,
    is_3d_free: Tensor,  # [B] bool
) -> Tensor:
    """Returns `[B, L, 117]` fp32 with strictly zeroed 3D channels `[0:35]` and
    canonical `MSA_ONLY` one-hot on every `is_3d_free` sample, and canonical
    `DUAL_3D_MSA` one-hot on cross-modal samples."""
    bsz, seq_len, _ = base_node_feat.shape
    device = base_node_feat.device
    src = base_node_feat.to(torch.float32)
    keep_3d_b = (~is_3d_free)[:, None, None]
    raw_3d = src[:, :, :NODE_3D_END]
    block_3d = torch.where(keep_3d_b, raw_3d, torch.zeros_like(raw_3d))
    block_msa = src[:, :, NODE_MSA_START:NODE_MSA_END]
    block_pos = src[:, :, NODE_POS_START:NODE_POS_END]

    reg_oh = torch.zeros((bsz, seq_len, 3), device=device, dtype=torch.float32)
    free_f = is_3d_free.to(torch.float32)[:, None]
    dual_f = (~is_3d_free).to(torch.float32)[:, None]
    reg_oh[:, :, int(ModalityRegime.DUAL_3D_MSA)] = dual_f
    reg_oh[:, :, int(ModalityRegime.MSA_ONLY)] = free_f

    out = torch.cat([block_3d, block_msa, block_pos, reg_oh], dim=-1)
    return out * res_mask.unsqueeze(-1).to(torch.float32)


# ---------------------------------------------------------------------------
# Dedicated Towers & Smooth Active-Tier `N_eff` Gate (`INV-DT-GATE-3`)
# ---------------------------------------------------------------------------


class NeffGate(nn.Module):
    """Active-tier `N_eff` fusion gate guaranteeing exact `g(0) == 0.0` (`INV-DT-GATE-3`).

    - `FACTORIZED_PURE` (Arm 1): fixed parameter-free ramp
      `g_p = neff / (neff + k)` in `[0, 1)`.
    - `FACTORIZED_CROSSMODAL` (Arm 2): learned bounded multiplier
      `g_p = (neff / (neff + k)) * (min_scale + scale_range * sigmoid(mlp(shell_log1p)))`
      in `[0, min_scale + scale_range)`, strictly `0.0` whenever `neff == 0` or `!has_msa`.
    """

    def __init__(self, cfg: DualTowerConfig) -> None:
        super().__init__()
        self.fusion_mode = cfg.fusion_mode
        self.neff_ramp_k = float(cfg.neff_ramp_k)
        self.gate_min_scale = float(cfg.gate_min_scale)
        self.gate_scale_range = float(cfg.gate_scale_range)

        if self.fusion_mode is DualTowerFusionMode.FACTORIZED_CROSSMODAL:
            fc1 = nn.Linear(NUM_PHYLO_SHELLS, cfg.gate_hidden_dim)
            fc2 = nn.Linear(cfg.gate_hidden_dim, 1)
            # Zero-init final projection -> initial multiplier `0.25 + 1.0 * 0.5 = 0.75`.
            nn.init.zeros_(fc2.weight)
            nn.init.zeros_(fc2.bias)
            self.mlp: nn.Sequential | None = nn.Sequential(fc1, nn.GELU(), fc2)
        else:
            self.mlp = None

    def forward(
        self,
        active_tier_neff: Tensor,  # [B] float32
        active_shell_log1p_neff: Tensor,  # [B, 3] float32
        has_msa: Tensor | None = None,  # [B] bool
    ) -> Tensor:
        device = active_tier_neff.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            neff32 = active_tier_neff.to(torch.float32)
            valid = torch.isfinite(neff32)
            if has_msa is not None:
                valid = valid & has_msa.to(device=device, dtype=torch.bool)
            neff_pos = torch.where(valid, neff32.clamp_min(0.0), torch.zeros_like(neff32))
            ramp = neff_pos / (neff_pos + self.neff_ramp_k)

            if self.mlp is None:
                return ramp

            sh32 = active_shell_log1p_neff.to(torch.float32)
            sh_clean = torch.where(
                torch.isfinite(sh32),
                sh32.clamp(0.0, 12.0),
                torch.zeros_like(sh32),
            )
            if has_msa is not None:
                sh_clean = sh_clean * has_msa.to(device=device, dtype=torch.float32).unsqueeze(-1)
            logit = self.mlp(sh_clean / 6.0).squeeze(-1)
            scale = self.gate_min_scale + self.gate_scale_range * torch.sigmoid(logit)
            return ramp * scale


class Struct3dTower(nn.Module):
    """Dedicated pure-3D inverse-folding tower operating strictly on `G_3d` with zeroed MSA."""

    def __init__(self, tower_cfg: VepModelConfig) -> None:
        super().__init__()
        self.core = VepPottsGnn(tower_cfg)

    def forward(
        self,
        base_node_feat: Tensor,  # [B, L, 117]
        coord_n_ca_c_o: Tensor,  # [B, L, 4, 3]
        coord_mask: Tensor,  # [B, L] bool
        nbr_idx_3d: Tensor,  # [B, L, K] long
        res_mask: Tensor,  # [B, L] bool
        edge_mask_3d: Tensor,  # [B, L, K] bool
        has_3d_edge_3d: Tensor,  # [B, L, K] bool
        rev_edge_slot_3d: Tensor,  # [B, L, K] long
        *,
        return_aux: bool = False,
    ) -> TowerPottsOutputs:
        bsz = int(base_node_feat.shape[0])
        device = base_node_feat.device

        clean_node = sanitize_struct3d_node_feat(base_node_feat, res_mask)
        canon_regimes = torch.full(
            (bsz,),
            int(ModalityRegime.STRUCT_3D_ONLY),
            dtype=torch.long,
            device=device,
        )
        zero_apc = torch.zeros(
            nbr_idx_3d.shape,
            dtype=torch.float32,
            device=device,
        )

        h_out, e_out = self.core.encode_backbone(
            base_node_feat=clean_node,
            coord_n_ca_c_o=coord_n_ca_c_o,
            coord_mask=coord_mask,
            regimes=canon_regimes,
            nbr_idx=nbr_idx_3d,
            res_mask=res_mask,
            edge_mask=edge_mask_3d,
            has_3d_edge=has_3d_edge_3d,
            rev_edge_slot=rev_edge_slot_3d,
            apc_mi_val=zero_apc,
        )

        h_raw = self.core.head_h(h_out)
        j_raw = self.core.head_j2(F.gelu(self.core.head_j1(e_out)))
        h_i, j_ij = symmetrize_and_gauge_potts(
            h_raw=h_raw,
            j_raw=j_raw,
            nbr_idx=nbr_idx_3d,
            rev_edge_slot=rev_edge_slot_3d,
            res_mask=res_mask,
            edge_mask=edge_mask_3d,
        )

        with torch.amp.autocast(device_type=device.type, enabled=False):
            res_f = res_mask.unsqueeze(-1).to(torch.float32)
            h32 = h_out.to(torch.float32)
            indel_logits = self.core.head_indel(h32) * res_f

            aux_out: VepAuxOutputs | None = None
            if return_aux:
                aux_out = VepAuxOutputs(
                    interface_logits=(self.core.aux_interface(h32).squeeze(-1) * res_mask.to(torch.float32)),
                    func_site_logits=(self.core.aux_func_sites(h32) * res_f),
                    dynamics_pred=(self.core.aux_dynamics(h32) * res_f),
                    pvtopo_logits=(self.core.aux_pvtopo(h32) * res_f),
                    phylo_rate_pred=(self.core.aux_phylo_rate(h32) * res_f),
                )

        return TowerPottsOutputs(
            h_i=h_i,
            J_ij=j_ij,
            indel_logits=indel_logits,
            z_node=h_out,
            aux=aux_out,
        )


class EvoTower(nn.Module):
    """Dedicated evolutionary tower on `G_evo` with strict 3D-free isolation on
    every Arm 1 pass and every Arm 2 `MSA_ONLY` pass."""

    def __init__(self, cfg: DualTowerConfig) -> None:
        super().__init__()
        self.fusion_mode = cfg.fusion_mode
        self.core = VepPottsGnn(cfg.tower_cfg)
        # Training-only privileged aux heads live exclusively on `Struct3dTower`.
        for name, param in self.core.named_parameters():
            if name.startswith("aux_"):
                param.requires_grad_(False)

        if self.fusion_mode is DualTowerFusionMode.FACTORIZED_CROSSMODAL:
            d = cfg.tower_cfg.hidden_dim
            self.z3d_proj: nn.Linear | None = nn.Linear(d, d, bias=False)
            nn.init.normal_(self.z3d_proj.weight, mean=0.0, std=0.02)
        else:
            self.z3d_proj = None

    def forward(
        self,
        base_node_feat: Tensor,  # [B, L, 117]
        coord_n_ca_c_o: Tensor,  # [B, L, 4, 3]
        coord_mask: Tensor,  # [B, L] bool
        nbr_idx_evo: Tensor,  # [B, L, K] long
        res_mask: Tensor,  # [B, L] bool
        edge_mask_evo: Tensor,  # [B, L, K] bool
        has_3d_edge_evo: Tensor,  # [B, L, K] bool
        rev_edge_slot_evo: Tensor,  # [B, L, K] long
        apc_mi_val_evo: Tensor,  # [B, L, K] float32
        is_3d_free: Tensor,  # [B] bool
        z_3d: Tensor | None = None,  # optional [B, L, D] (strictly detached)
    ) -> TowerPottsOutputs:
        bsz = int(base_node_feat.shape[0])
        device = base_node_feat.device

        # Arm 1 (`FACTORIZED_PURE`) is unconditionally 3D-free on EVERY pass.
        if self.fusion_mode is DualTowerFusionMode.FACTORIZED_PURE:
            eff_3d_free = torch.ones((bsz,), dtype=torch.bool, device=device)
        else:
            eff_3d_free = is_3d_free.to(device=device, dtype=torch.bool)

        keep_3d = ~eff_3d_free  # [B] bool
        clean_node = sanitize_evo_node_feat(base_node_feat, res_mask, eff_3d_free)
        clean_coords = torch.where(
            keep_3d[:, None, None, None],
            coord_n_ca_c_o.to(torch.float32),
            torch.zeros((), device=device, dtype=torch.float32),
        )
        clean_cmask = coord_mask.to(torch.bool) & keep_3d[:, None]
        clean_has_3d_edge = has_3d_edge_evo.to(torch.bool) & keep_3d[:, None, None]
        canon_regimes = torch.where(
            eff_3d_free,
            torch.full((bsz,), int(ModalityRegime.MSA_ONLY), dtype=torch.long, device=device),
            torch.full((bsz,), int(ModalityRegime.DUAL_3D_MSA), dtype=torch.long, device=device),
        )

        torsions, edge_in = compute_geom_features_torch(
            coord_n_ca_c_o=clean_coords,
            coord_mask=clean_cmask,
            nbr_idx=nbr_idx_evo,
            edge_mask=edge_mask_evo,
            has_3d_edge=clean_has_3d_edge,
            rev_edge_slot=rev_edge_slot_evo,
            apc_mi_val=apc_mi_val_evo,
            num_rbf=self.core.cfg.num_rbf,
            max_rel_pos=self.core.cfg.max_rel_pos,
            pair_src_atoms=self.core._pair_src_atoms,
            pair_dst_atoms=self.core._pair_dst_atoms,
            rbf_mu=self.core._rbf_mu,
        )

        res_mask_f32 = res_mask.unsqueeze(-1).to(torch.float32)
        edge_mask_f32 = edge_mask_evo.unsqueeze(-1).to(torch.float32)
        node_in = torch.cat([clean_node, torsions], dim=-1) * res_mask_f32
        edge_in = edge_in * edge_mask_f32

        mod_emb = self.core.modality_emb(canon_regimes).unsqueeze(1)
        node_sum = self.core.node_proj(node_in) + mod_emb

        if self.z3d_proj is not None and z_3d is not None:
            # Hard stop-grad + NaN-safe exact zero masking on every `is_3d_free` sample.
            z3d_clean = torch.where(
                keep_3d[:, None, None],
                z_3d.detach().to(dtype=node_sum.dtype),
                torch.zeros_like(node_sum),
            )
            node_sum = node_sum + torch.where(
                keep_3d[:, None, None] & res_mask.unsqueeze(-1),
                self.z3d_proj(z3d_clean),
                torch.zeros_like(node_sum),
            )

        h = self.core.node_ln(node_sum) * res_mask.unsqueeze(-1).to(mod_emb.dtype)
        e = self.core.edge_ln(self.core.edge_proj(edge_in)) * edge_mask_evo.unsqueeze(-1).to(mod_emb.dtype)

        flat_edge_idx = _build_flat_edge_idx(nbr_idx_evo, edge_mask_evo)
        for layer in self.core.layers:
            h, e = layer(h, e, nbr_idx_evo, res_mask, edge_mask_evo, flat_edge_idx=flat_edge_idx)

        h_out = self.core.out_node_ln(h) * res_mask.unsqueeze(-1).to(h.dtype)
        e_out = self.core.out_edge_ln(e) * edge_mask_evo.unsqueeze(-1).to(e.dtype)

        h_raw = self.core.head_h(h_out)
        j_raw = self.core.head_j2(F.gelu(self.core.head_j1(e_out)))
        h_i, j_ij = symmetrize_and_gauge_potts(
            h_raw=h_raw,
            j_raw=j_raw,
            nbr_idx=nbr_idx_evo,
            rev_edge_slot=rev_edge_slot_evo,
            res_mask=res_mask,
            edge_mask=edge_mask_evo,
        )

        with torch.amp.autocast(device_type=device.type, enabled=False):
            indel_logits = self.core.head_indel(h_out.to(torch.float32)) * res_mask_f32

        return TowerPottsOutputs(
            h_i=h_i,
            J_ij=j_ij,
            indel_logits=indel_logits,
            z_node=h_out,
            aux=None,
        )


class DualTowerPottsModel(nn.Module):
    """Factorized Residual Dual-Tower Potts Model (`PVVEP02-Phase1`, `dual_tower_v2`)."""

    def __init__(self, cfg: DualTowerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.struct_tower = Struct3dTower(cfg.tower_cfg)
        self.evo_tower = EvoTower(cfg)
        self.neff_gate = NeffGate(cfg)

    def struct_tower_parameters(self) -> tuple[nn.Parameter, ...]:
        return tuple(p for p in self.struct_tower.parameters() if p.requires_grad)

    def evo_and_gate_parameters(self) -> tuple[nn.Parameter, ...]:
        params = [p for p in self.evo_tower.parameters() if p.requires_grad]
        params.extend(p for p in self.neff_gate.parameters() if p.requires_grad)
        return tuple(params)

    def forward_struct3d(
        self,
        batch: dict[str, Any],
        *,
        return_aux: bool = False,
    ) -> TowerPottsOutputs:
        return self.struct_tower(
            base_node_feat=batch["base_node_feat"],
            coord_n_ca_c_o=batch["coord_n_ca_c_o"],
            coord_mask=batch["coord_mask"],
            nbr_idx_3d=batch["nbr_idx_3d"],
            res_mask=batch["res_mask"],
            edge_mask_3d=batch["edge_mask_3d"],
            has_3d_edge_3d=batch["has_3d_edge_3d"],
            rev_edge_slot_3d=batch["rev_edge_slot_3d"],
            return_aux=return_aux,
        )

    def forward_evo(
        self,
        batch: dict[str, Any],
        *,
        z_3d: Tensor | None = None,
    ) -> TowerPottsOutputs:
        return self.evo_tower(
            base_node_feat=batch["base_node_feat"],
            coord_n_ca_c_o=batch["coord_n_ca_c_o"],
            coord_mask=batch["coord_mask"],
            nbr_idx_evo=batch["nbr_idx_evo"],
            res_mask=batch["res_mask"],
            edge_mask_evo=batch["edge_mask_evo"],
            has_3d_edge_evo=batch["has_3d_edge_evo"],
            rev_edge_slot_evo=batch["rev_edge_slot_evo"],
            apc_mi_val_evo=batch["apc_mi_val_evo"],
            is_3d_free=batch["evo_is_3d_free"],
            z_3d=z_3d.detach() if z_3d is not None else None,
        )

    def compute_gate(
        self,
        active_tier_neff: Tensor,
        active_shell_log1p_neff: Tensor,
        has_msa: Tensor | None = None,
    ) -> Tensor:
        return self.neff_gate(active_tier_neff, active_shell_log1p_neff, has_msa=has_msa)

    def forward_eval(
        self,
        batch: dict[str, Any],
        *,
        regime: ModalityRegime,
        return_aux: bool = False,
    ) -> DualTowerEvalOutputs:
        """Evaluates the exact regime-specific forward path (`STRUCT_3D_ONLY`, `MSA_ONLY`, or `DUAL_3D_MSA`)."""
        device = batch["base_node_feat"].device
        bsz = int(batch["base_node_feat"].shape[0])

        if regime is ModalityRegime.STRUCT_3D_ONLY:
            out_3d = self.forward_struct3d(batch, return_aux=return_aux)
            zero_gate = torch.zeros((bsz,), device=device, dtype=torch.float32)
            return DualTowerEvalOutputs(
                regime=regime,
                out_3d=out_3d,
                out_evo=None,
                gate=zero_gate,
                indel_logits=out_3d.indel_logits,
                aux=out_3d.aux,
            )

        if regime is ModalityRegime.MSA_ONLY:
            # Force strictly 3D-free MSA-only pass regardless of fusion mode.
            evo_batch = dict(batch)
            evo_batch["evo_is_3d_free"] = torch.ones((bsz,), device=device, dtype=torch.bool)
            out_evo = self.forward_evo(evo_batch, z_3d=None)
            one_gate = torch.ones((bsz,), device=device, dtype=torch.float32)
            return DualTowerEvalOutputs(
                regime=regime,
                out_3d=None,
                out_evo=out_evo,
                gate=one_gate,
                indel_logits=out_evo.indel_logits,
                aux=None,
            )

        # DUAL_3D_MSA: run both towers on their distinct graphs and fuse additively.
        out_3d = self.forward_struct3d(batch, return_aux=return_aux)
        z_3d_det = (
            out_3d.z_node.detach()
            if self.cfg.fusion_mode is DualTowerFusionMode.FACTORIZED_CROSSMODAL
            else None
        )
        out_evo = self.forward_evo(batch, z_3d=z_3d_det)
        gate = self.compute_gate(
            batch["active_tier_neff"],
            batch["active_shell_log1p_neff"],
            has_msa=batch["has_msa"],
        )
        with torch.amp.autocast(device_type=device.type, enabled=False):
            indel_dual = out_3d.indel_logits.detach().to(torch.float32) + (
                gate[:, None, None] * out_evo.indel_logits.to(torch.float32)
            )
        return DualTowerEvalOutputs(
            regime=ModalityRegime.DUAL_3D_MSA,
            out_3d=out_3d,
            out_evo=out_evo,
            gate=gate,
            indel_logits=indel_dual,
            aux=out_3d.aux,
        )


def count_dual_tower_parameters(model: nn.Module) -> dict[str, int]:
    """Counts total, inference, aux, struct_3d, evo, and gate parameters cleanly."""
    unwrapped = getattr(model, "_orig_mod", model)
    total = 0
    aux = 0
    struct_p = 0
    evo_p = 0
    gate_p = 0
    trainable = 0
    for name, p in unwrapped.named_parameters():
        clean = name.replace("._orig_mod.", ".")
        n = int(p.numel())
        total += n
        if p.requires_grad:
            trainable += n
        if ".aux_" in clean or clean.startswith("aux_"):
            aux += n
        if clean.startswith("struct_tower."):
            struct_p += n
        elif clean.startswith("evo_tower."):
            evo_p += n
        elif clean.startswith("neff_gate."):
            gate_p += n
    return {
        "total_params": total,
        "trainable_params": trainable,
        "inference_params": total - aux,
        "aux_params": aux,
        "struct_3d_params": struct_p,
        "evo_params": evo_p,
        "gate_params": gate_p,
    }


# ---------------------------------------------------------------------------
# Exact Two-Graph Additive Potts Energy, Conditional Logits & Delta-E
# ---------------------------------------------------------------------------


def dual_tower_conditional_logits(
    eval_out: DualTowerEvalOutputs,
    batch: dict[str, Any],
    seq_aa: Tensor,  # [B, L] long
) -> Tensor:
    """Exact fp32 conditional logits `ell_3d(x; G_3d) + g_p * ell_evo(x; G_evo)`."""
    if eval_out.regime is ModalityRegime.STRUCT_3D_ONLY:
        assert eval_out.out_3d is not None
        return potts_conditional_logits(
            eval_out.out_3d.h_i,
            eval_out.out_3d.J_ij,
            batch["nbr_idx_3d"],
            batch["edge_mask_3d"],
            seq_aa,
        )
    if eval_out.regime is ModalityRegime.MSA_ONLY:
        assert eval_out.out_evo is not None
        return potts_conditional_logits(
            eval_out.out_evo.h_i,
            eval_out.out_evo.J_ij,
            batch["nbr_idx_evo"],
            batch["edge_mask_evo"],
            seq_aa,
        )
    assert eval_out.out_3d is not None and eval_out.out_evo is not None
    cond_3d = potts_conditional_logits(
        eval_out.out_3d.h_i,
        eval_out.out_3d.J_ij,
        batch["nbr_idx_3d"],
        batch["edge_mask_3d"],
        seq_aa,
    )
    cond_evo = potts_conditional_logits(
        eval_out.out_evo.h_i,
        eval_out.out_evo.J_ij,
        batch["nbr_idx_evo"],
        batch["edge_mask_evo"],
        seq_aa,
    )
    return cond_3d + eval_out.gate[:, None, None].to(torch.float32) * cond_evo


def dual_tower_total_energy(
    eval_out: DualTowerEvalOutputs,
    batch: dict[str, Any],
    seq_aa: Tensor,  # [B, L] long
) -> Tensor:
    """Exact fp32 additive Potts energy `E_3d(x; G_3d) + g_p * E_evo(x; G_evo)`."""
    res_mask = batch["res_mask"]
    if eval_out.regime is ModalityRegime.STRUCT_3D_ONLY:
        assert eval_out.out_3d is not None
        return potts_total_energy(
            eval_out.out_3d.h_i,
            eval_out.out_3d.J_ij,
            batch["nbr_idx_3d"],
            res_mask,
            batch["edge_mask_3d"],
            seq_aa,
        )
    if eval_out.regime is ModalityRegime.MSA_ONLY:
        assert eval_out.out_evo is not None
        return potts_total_energy(
            eval_out.out_evo.h_i,
            eval_out.out_evo.J_ij,
            batch["nbr_idx_evo"],
            res_mask,
            batch["edge_mask_evo"],
            seq_aa,
        )
    assert eval_out.out_3d is not None and eval_out.out_evo is not None
    e_3d = potts_total_energy(
        eval_out.out_3d.h_i,
        eval_out.out_3d.J_ij,
        batch["nbr_idx_3d"],
        res_mask,
        batch["edge_mask_3d"],
        seq_aa,
    )
    e_evo = potts_total_energy(
        eval_out.out_evo.h_i,
        eval_out.out_evo.J_ij,
        batch["nbr_idx_evo"],
        res_mask,
        batch["edge_mask_evo"],
        seq_aa,
    )
    return e_3d + eval_out.gate.to(torch.float32) * e_evo


def dual_tower_single_mutant_delta_e(
    eval_out: DualTowerEvalOutputs,
    batch: dict[str, Any],
    wt_aa: Tensor,  # [B, L] long
) -> Tensor:
    """Exact fp32 `[B, L, 20]` single-mutant Delta-E = `de_3d + g_p * de_evo`."""
    if eval_out.regime is ModalityRegime.STRUCT_3D_ONLY:
        assert eval_out.out_3d is not None
        return score_single_mutant_delta_e(
            eval_out.out_3d.h_i,
            eval_out.out_3d.J_ij,
            batch["nbr_idx_3d"],
            batch["edge_mask_3d"],
            wt_aa,
        )
    if eval_out.regime is ModalityRegime.MSA_ONLY:
        assert eval_out.out_evo is not None
        return score_single_mutant_delta_e(
            eval_out.out_evo.h_i,
            eval_out.out_evo.J_ij,
            batch["nbr_idx_evo"],
            batch["edge_mask_evo"],
            wt_aa,
        )
    assert eval_out.out_3d is not None and eval_out.out_evo is not None
    de_3d = score_single_mutant_delta_e(
        eval_out.out_3d.h_i,
        eval_out.out_3d.J_ij,
        batch["nbr_idx_3d"],
        batch["edge_mask_3d"],
        wt_aa,
    )
    de_evo = score_single_mutant_delta_e(
        eval_out.out_evo.h_i,
        eval_out.out_evo.J_ij,
        batch["nbr_idx_evo"],
        batch["edge_mask_evo"],
        wt_aa,
    )
    return de_3d + eval_out.gate[:, None, None].to(torch.float32) * de_evo


def dual_tower_multi_mutant_delta_e(
    eval_out: DualTowerEvalOutputs,
    batch: dict[str, Any],
    wt_aa: Tensor,  # [L] long
    mutations: list[tuple[int, int]],
    *,
    batch_idx: int = 0,
) -> float:
    """Exact multi-mutant Delta-E `delta_e_3d(M; G_3d) + g_p * delta_e_evo(M; G_evo)`."""
    if not mutations:
        return 0.0
    if eval_out.regime is ModalityRegime.STRUCT_3D_ONLY:
        assert eval_out.out_3d is not None
        return score_multi_mutant_delta_e(
            eval_out.out_3d.h_i[batch_idx],
            eval_out.out_3d.J_ij[batch_idx],
            batch["nbr_idx_3d"][batch_idx],
            batch["edge_mask_3d"][batch_idx],
            wt_aa,
            mutations,
        )
    if eval_out.regime is ModalityRegime.MSA_ONLY:
        assert eval_out.out_evo is not None
        return score_multi_mutant_delta_e(
            eval_out.out_evo.h_i[batch_idx],
            eval_out.out_evo.J_ij[batch_idx],
            batch["nbr_idx_evo"][batch_idx],
            batch["edge_mask_evo"][batch_idx],
            wt_aa,
            mutations,
        )
    assert eval_out.out_3d is not None and eval_out.out_evo is not None
    de_3d = score_multi_mutant_delta_e(
        eval_out.out_3d.h_i[batch_idx],
        eval_out.out_3d.J_ij[batch_idx],
        batch["nbr_idx_3d"][batch_idx],
        batch["edge_mask_3d"][batch_idx],
        wt_aa,
        mutations,
    )
    de_evo = score_multi_mutant_delta_e(
        eval_out.out_evo.h_i[batch_idx],
        eval_out.out_evo.J_ij[batch_idx],
        batch["nbr_idx_evo"][batch_idx],
        batch["edge_mask_evo"][batch_idx],
        wt_aa,
        mutations,
    )
    g_p = float(eval_out.gate[batch_idx].item())
    return de_3d + g_p * de_evo


# ---------------------------------------------------------------------------
# Additive Dual-Graph + Column-Mask-Invariant Active-Tier `N_eff` Sample Builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DualTowerSampleRecord:
    """Compact CPU-emitted dual-graph protein record (at most 2 graphs: `G_3d` + one `G_evo`)."""

    accession: str
    stratum: int
    has_3d: bool
    has_msa: bool
    has_3d_avail: bool
    has_msa_avail: bool
    evo_is_3d_free: bool
    evo_w_msa_direct: float
    evo_w_dual_fused: float
    active_tier_neff: float
    active_shell_log1p_neff: np.ndarray  # [3] float32
    aux_flags: int
    seq_len: int
    base_node_feat: np.ndarray  # [L, 117] float32
    coord_n_ca_c_o: np.ndarray  # [L, 4, 3] float32
    coord_mask: np.ndarray  # [L] bool
    # Graph 1: G_3d (32 spatial 3D kNN, zero APC-MI)
    nbr_idx_3d: np.ndarray  # [L, K] int32
    edge_mask_3d: np.ndarray  # [L, K] bool
    has_3d_edge_3d: np.ndarray  # [L, K] bool
    rev_edge_slot_3d: np.ndarray  # [L, K] int16
    # Graph 2: G_evo (12+20 MSA-only OR 24+8 Arm 2 cross-modal)
    nbr_idx_evo: np.ndarray  # [L, K] int32
    edge_mask_evo: np.ndarray  # [L, K] bool
    has_3d_edge_evo: np.ndarray  # [L, K] bool
    rev_edge_slot_evo: np.ndarray  # [L, K] int16
    apc_mi_val_evo: np.ndarray  # [L, K] float32
    # Targets (NEVER passed to encoder!)
    aa_u8: np.ndarray  # [L] uint8
    homolog_aa_u8: np.ndarray  # [MAX_HOMOLOGS, L] uint8
    homolog_valid: np.ndarray  # [MAX_HOMOLOGS] bool
    deep_aa_target: np.ndarray  # [L, 20] float32
    deep_msa_valid: np.ndarray  # [L] bool
    aux_site_flags: np.ndarray  # [L] uint16
    aux_cont: np.ndarray  # [L, 4] float32
    pvtopo_target: np.ndarray  # [L, 13] float32
    phylo_kingdom_rate: np.ndarray  # [L, 2] float32
    msa_col_masked: np.ndarray  # [L] bool
    is_superres_tier: bool
    deep_t_jet: np.ndarray  # [L] float32


def build_dual_tower_sample_numpy(
    sample: PvvshdSampleView,
    *,
    fusion_mode: DualTowerFusionMode,
    is_training: bool,
    forced_regime: ModalityRegime | None = None,
    graph_cfg: DualGraphConfig = DualGraphConfig(),
    dropout_cfg: ModalityDropoutConfig = ModalityDropoutConfig(),
    rng: np.random.Generator | None = None,
    eval_msa_col_mask_prob: float = 0.0,
) -> DualTowerSampleRecord:
    """Builds a zero-WT-leakage dual-tower sample with at most 2 graphs (`G_3d` + one `G_evo`)
    and column-mask-invariant active-tier `N_eff` (`INV-DT-ISOLATION-2`)."""
    rec = sample.record
    orig_len = int(rec["seq_len"])
    aux_flags = int(rec["aux_flags"])
    stratum = int(rec["stratum"])
    modality = int(rec["modality"])
    k = graph_cfg.k_neighbors

    has_3d_avail = (sample.coord_n_ca_c_o_f32 is not None) and (
        (aux_flags & int(AuxPresenceFlags.HAS_3D_COORDS)) != 0
    )
    has_msa_avail = (sample.deep_aa_target_f16 is not None) and (
        (aux_flags & int(AuxPresenceFlags.HAS_MSA)) != 0
    )

    # ---- Per-Sample Routing (`INV-DT-ISOLATION-2`) ----
    if forced_regime is not None:
        use_3d = has_3d_avail and forced_regime in (
            ModalityRegime.DUAL_3D_MSA,
            ModalityRegime.STRUCT_3D_ONLY,
        )
        use_msa = has_msa_avail and forced_regime in (
            ModalityRegime.DUAL_3D_MSA,
            ModalityRegime.MSA_ONLY,
        )
        if forced_regime is ModalityRegime.MSA_ONLY or fusion_mode is DualTowerFusionMode.FACTORIZED_PURE:
            evo_is_3d_free = True
        else:
            evo_is_3d_free = not use_3d
        evo_w_msa_direct = 1.0 if (use_msa and not use_3d) else 0.0
        evo_w_dual_fused = 1.0 if (use_msa and use_3d) else 0.0
    elif is_training:
        # 100% of has_3d samples supervise Struct3dTower; 100% of has_msa supervise EvoTower.
        use_3d = has_3d_avail
        use_msa = has_msa_avail
        if use_msa and use_3d:
            if fusion_mode is DualTowerFusionMode.FACTORIZED_PURE:
                evo_is_3d_free = True
                evo_w_msa_direct = 0.5
                evo_w_dual_fused = 0.5
            else:
                # Arm 2: 50% DUAL_CROSSMODAL (G_evo_dual + z_3d.detach), 50% 3D-free MSA_ONLY anchor.
                route_dual = (float(rng.random()) < 0.5) if rng is not None else True
                if route_dual:
                    evo_is_3d_free = False
                    evo_w_msa_direct = 0.0
                    evo_w_dual_fused = 1.0
                else:
                    evo_is_3d_free = True
                    evo_w_msa_direct = 1.0
                    evo_w_dual_fused = 0.0
        elif use_msa:
            evo_is_3d_free = True
            evo_w_msa_direct = 1.0
            evo_w_dual_fused = 0.0
        else:
            evo_is_3d_free = True
            evo_w_msa_direct = 0.0
            evo_w_dual_fused = 0.0
    else:
        # Unforced eval defaults to full available modalities.
        use_3d = has_3d_avail
        use_msa = has_msa_avail
        evo_is_3d_free = (fusion_mode is DualTowerFusionMode.FACTORIZED_PURE) or (not use_3d)
        evo_w_msa_direct = 1.0 if (use_msa and not use_3d) else 0.0
        evo_w_dual_fused = 1.0 if (use_msa and use_3d) else 0.0

    # ---- Contiguous Crop (`<= 512` train, uncropped eval) ----
    if is_training and orig_len > dropout_cfg.max_train_crop_len:
        crop_len = dropout_cfg.max_train_crop_len
        crop_start = int(rng.integers(0, orig_len - crop_len + 1)) if rng is not None else 0
    else:
        crop_len = orig_len
        crop_start = 0
    crop_end = crop_start + crop_len
    sl = slice(crop_start, crop_end)

    # ---- 3D Backbone Coordinates ----
    if use_3d and sample.coord_n_ca_c_o_f32 is not None and sample.coord_mask_u8 is not None:
        num_conf = int(rec["num_conformers"])
        if (
            is_training
            and dropout_cfg.sample_random_conformer
            and rng is not None
            and num_conf > 1
            and sample.sec_conf_n_ca_c_o_f32 is not None
            and sample.sec_conf_mask_u8 is not None
        ):
            conf_idx = int(rng.integers(0, num_conf))
            if conf_idx == 0:
                raw_coord = np.array(sample.coord_n_ca_c_o_f32[sl], dtype=np.float32, copy=True)
                raw_cmask = np.array(sample.coord_mask_u8[sl], dtype=np.bool_, copy=True)
            else:
                raw_coord = np.array(sample.sec_conf_n_ca_c_o_f32[conf_idx - 1, sl], dtype=np.float32, copy=True)
                raw_cmask = np.array(sample.sec_conf_mask_u8[conf_idx - 1, sl], dtype=np.bool_, copy=True)
        else:
            raw_coord = np.array(sample.coord_n_ca_c_o_f32[sl], dtype=np.float32, copy=True)
            raw_cmask = np.array(sample.coord_mask_u8[sl], dtype=np.bool_, copy=True)

        coords = raw_coord.reshape(crop_len, 4, 3)
        finite_coord = np.all(np.isfinite(coords), axis=(1, 2))
        coord_mask = raw_cmask & finite_coord
        coords = np.where(coord_mask[:, None, None], coords, 0.0).astype(np.float32)

        if is_training and rng is not None and dropout_cfg.coord_noise_max_angstrom > 0.0:
            lo = max(dropout_cfg.coord_noise_min_angstrom, 1.0e-6)
            hi = max(dropout_cfg.coord_noise_max_angstrom, lo)
            sigma = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
            noise = rng.normal(0.0, sigma, size=coords.shape).astype(np.float32)
            coords = np.where(coord_mask[:, None, None], coords + noise, 0.0)
    else:
        coords = np.zeros((crop_len, 4, 3), dtype=np.float32)
        coord_mask = np.zeros(crop_len, dtype=np.bool_)

    # ---- Base Node Features [L, 117] ----
    base_node = np.zeros((crop_len, VEP_BASE_NODE_DIM), dtype=np.float32)
    off = 0

    # Block 1: 3D local geometry (35 channels)
    if use_3d and np.any(coord_mask):
        cm_f = coord_mask.astype(np.float32)
        if sample.dssp_3di_u8 is not None:
            packed = sample.dssp_3di_u8[sl]
            dssp_code = np.where(coord_mask, packed & 0x03, 0)
            s3di_code = np.where(
                coord_mask,
                np.minimum((packed >> 2) & 0x1F, STATE3DI_UNMODELED_CODE),
                STATE3DI_UNMODELED_CODE,
            )
        else:
            dssp_code = np.zeros(crop_len, dtype=np.uint8)
            s3di_code = np.full(crop_len, STATE3DI_UNMODELED_CODE, dtype=np.uint8)

        if is_training and rng is not None and dropout_cfg.token_3di_drop_prob > 0.0:
            drop_3di = coord_mask & (rng.random(crop_len) < dropout_cfg.token_3di_drop_prob)
            dssp_code = np.where(drop_3di, 0, dssp_code)
            s3di_code = np.where(drop_3di, STATE3DI_UNMODELED_CODE, s3di_code)

        rows_idx = np.arange(crop_len)
        base_node[rows_idx, off + dssp_code] = cm_f
        off += 4
        base_node[rows_idx, off + s3di_code] = cm_f
        off += 22

        if sample.hse_up_down_f16 is not None:
            hse = np.nan_to_num(sample.hse_up_down_f16[sl].astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
            base_node[:, off : off + 2] = np.clip(hse, 0.0, 1.0) * cm_f[:, None]
        off += 2

        if modality == int(StructureModality.ALPHAFOLD) and sample.coord_qual_f16 is not None:
            plddt = np.nan_to_num(sample.coord_qual_f16[sl].astype(np.float32), nan=0.0, posinf=100.0, neginf=0.0)
            base_node[:, off] = np.clip(plddt / 100.0, 0.0, 1.0) * cm_f
            base_node[:, off + 1] = cm_f
        off += 2

        mod_clamped = modality if 0 <= modality <= 2 else 0
        base_node[:, off + mod_clamped] = cm_f
        off += 3
        if modality == int(StructureModality.EXPERIMENTAL):
            res_h = int(rec["resolution_hundredths"])
            if res_h > 0:
                base_node[:, off] = min(float(res_h) / 400.0, 1.0) * cm_f
        off += 1
        base_node[:, off] = cm_f
        off += 1
    else:
        off += 35

    # Block 2: Phylogenetic MSA Node Features (73 channels) + Column-Mask-Invariant Active-Tier N_eff
    msa_tier = (
        _select_msa_tier(rec, is_training=is_training, dropout_cfg=dropout_cfg, rng=rng)
        if use_msa
        else MsaDepthTier.FULL
    )
    apc_csr: ApcMiCsrView | None = None
    msa_col_masked = np.zeros(crop_len, dtype=np.bool_)
    is_superres_tier = False
    active_tier_neff = 0.0
    active_shell_log1p_neff = np.zeros(NUM_PHYLO_SHELLS, dtype=np.float32)

    if use_msa:
        col_flags = sample.aux_site_flags_u16[sl]
        col_valid = (col_flags & int(ResidueAuxBits.HAS_MSA_COL)) != 0
        if is_training and rng is not None and dropout_cfg.msa_col_mask_prob > 0.0:
            raw_col_masked = _sample_msa_col_mask_numpy(
                crop_len=crop_len,
                mask_prob=dropout_cfg.msa_col_mask_prob,
                span_mask_frac=dropout_cfg.msa_span_mask_frac,
                rng=rng,
            )
            col_active = col_valid & (~raw_col_masked)
            msa_col_masked = col_valid & raw_col_masked
        elif (not is_training) and rng is not None and eval_msa_col_mask_prob > 0.0:
            raw_col_masked = rng.random(crop_len) < eval_msa_col_mask_prob
            col_active = col_valid & (~raw_col_masked)
            msa_col_masked = col_valid & raw_col_masked
        else:
            col_active = col_valid
        col_f = col_active.astype(np.float32)

        drop_shallow_shell = (
            is_training
            and rng is not None
            and dropout_cfg.shallow_shell_drop_prob > 0.0
            and float(rng.random()) < dropout_cfg.shallow_shell_drop_prob
        )

        t_idx = int(msa_tier)
        dt_idx = int(rec["tier_dedup_map"][t_idx])
        full_dt_idx = int(rec["tier_dedup_map"][int(MsaDepthTier.FULL)])
        is_superres_tier = bool(
            msa_tier != MsaDepthTier.FULL
            and dt_idx != NO_TIER_SLOT
            and full_dt_idx != NO_TIER_SLOT
            and dt_idx != full_dt_idx
        )
        shell_log1p_all = np.nan_to_num(
            np.asarray(rec["shell_log1p_neff_f16"], dtype=np.float32),
            nan=0.0,
            posinf=12.0,
            neginf=0.0,
        )
        tier_neff = float(
            np.nan_to_num(np.float32(rec["n_eff_tier_f16"][t_idx]), nan=0.0, posinf=1e4, neginf=0.0)
        )
        has_dt_slot = dt_idx != NO_TIER_SLOT and 0 <= dt_idx < NUM_DEPTH_TIERS
        shell_log1p_eff = [
            max(float(shell_log1p_all[dt_idx * NUM_PHYLO_SHELLS + sh]), 0.0) if has_dt_slot else 0.0
            for sh in range(NUM_PHYLO_SHELLS)
        ]

        thin_shell_draws: list[int] | None = None
        tier_neff_eff = max(tier_neff, 0.0)
        if (
            is_training
            and rng is not None
            and dropout_cfg.msa_depth_thin_prob > 0.0
            and tier_neff_eff > 4.0
            and float(rng.random()) < dropout_cfg.msa_depth_thin_prob
        ):
            n_sub = float(math.exp(rng.uniform(math.log(2.0), math.log(tier_neff_eff))))
            thin_ratio = n_sub / tier_neff_eff
            tier_neff_eff = n_sub
            thin_shell_draws = []
            for sh in range(NUM_PHYLO_SHELLS):
                sh_neff_orig = math.expm1(shell_log1p_eff[sh])
                if sh_neff_orig > 0.0:
                    n_draw = int(round(sh_neff_orig * thin_ratio))
                    thin_shell_draws.append(n_draw)
                    if n_draw > 0:
                        shell_log1p_eff[sh] = math.log1p(float(n_draw))
                    else:
                        shell_log1p_eff[sh] = 0.0
                else:
                    thin_shell_draws.append(int(round(n_sub)))

        # Column-mask-invariant shell population check (AFTER shallow-shell drop, BEFORE column mask).
        shell_present_unmasked = [False, False, False]
        shell_present_base = off + NUM_PHYLO_SHELLS * NUM_AA_CHANNELS
        for sh in range(NUM_PHYLO_SHELLS):
            if not (drop_shallow_shell and sh == SHALLOWEST_PHYLO_SHELL_IDX):
                sh_prof = sample.shell_profile_u8(msa_tier, sh)
                if sh_prof is not None:
                    sh_slice = sh_prof[sl]
                    row_pos = sh_slice.sum(axis=1) > 0
                    shell_present_unmasked[sh] = bool(np.any(row_pos & col_valid))
                    prof_f = sh_slice.astype(np.float32) * (1.0 / 255.0)
                    sh_has = row_pos & col_active
                    if thin_shell_draws is not None and rng is not None and thin_shell_draws[sh] > 0:
                        prof_f = _thin_shell_profile_multinomial_numpy(
                            prof_f, sh_has, thin_shell_draws[sh], rng
                        )
                    base_node[:, off : off + NUM_AA_CHANNELS] = prof_f * col_f[:, None]
                    base_node[:, shell_present_base + sh] = sh_has.astype(np.float32)
            off += NUM_AA_CHANNELS

        # Compute column-mask-invariant active-tier `N_eff` & `active_shell_log1p_neff`.
        any_visible_shell = False
        if has_dt_slot:
            for sh in range(NUM_PHYLO_SHELLS):
                if drop_shallow_shell and sh == SHALLOWEST_PHYLO_SHELL_IDX:
                    continue
                if shell_present_unmasked[sh]:
                    any_visible_shell = True
                    active_shell_log1p_neff[sh] = np.float32(max(shell_log1p_eff[sh], 0.0))

        if not any_visible_shell or not has_dt_slot:
            active_tier_neff = 0.0
            active_shell_log1p_neff[:] = 0.0
        elif drop_shallow_shell:
            surviving_neff = float(
                sum(math.expm1(float(v)) for v in active_shell_log1p_neff.tolist() if v > 0.0)
            )
            total_shell_neff = float(
                sum(math.expm1(float(v)) for v in shell_log1p_eff if v > 0.0)
            )
            if total_shell_neff > 0.0 and surviving_neff > 0.0:
                active_tier_neff = max(tier_neff_eff * (surviving_neff / total_shell_neff), 0.0)
            else:
                active_tier_neff = 0.0
                active_shell_log1p_neff[:] = 0.0
        else:
            active_tier_neff = max(tier_neff_eff, 0.0)

        tier_log1p_scaled = min(math.log1p(max(active_tier_neff, 0.0)) / 6.0, 2.0)

        # Advance past shell_present (3)
        off += NUM_PHYLO_SHELLS
        # shell_log1p_neff (3)
        if has_dt_slot:
            for sh in range(NUM_PHYLO_SHELLS):
                val = float(active_shell_log1p_neff[sh])
                if val > 0.0:
                    base_node[:, off + sh] = min(val / 6.0, 2.0) * col_f
        off += NUM_PHYLO_SHELLS
        # tier_log1p_neff (1)
        base_node[:, off] = tier_log1p_scaled * col_f
        off += 1
        # tier_scalars (4)
        t_scalars = sample.tier_scalars_f16(msa_tier)
        if t_scalars is not None:
            sc_f = np.nan_to_num(t_scalars[sl].astype(np.float32), nan=0.0, posinf=5.0, neginf=0.0)
            base_node[:, off : off + NUM_TIER_SCALAR_CHANNELS] = np.clip(sc_f, -5.0, 5.0) * col_f[:, None]
        off += NUM_TIER_SCALAR_CHANNELS
        # has_msa_col (1) + has_msa_protein (1)
        base_node[:, off] = col_f
        base_node[:, off + 1] = 1.0
        off += 2

        apc_csr = sample.apc_mi_csr(msa_tier)
    else:
        off += 73

    # Block 3: 1D Full-Sequence Positional Encodings + Placeholder Regime One-Hot (sanitized per tower!)
    pos_orig = np.arange(crop_start, crop_end, dtype=np.float32)
    dist_c = np.float32(max(orig_len - 1, 1)) - pos_orig
    base_node[:, off + 0] = np.exp(-pos_orig / 10.0)
    base_node[:, off + 1] = np.exp(-pos_orig / 40.0)
    base_node[:, off + 2] = np.exp(-dist_c / 10.0)
    base_node[:, off + 3] = np.exp(-dist_c / 40.0)
    base_node[:, off + 4] = pos_orig / np.float32(max(orig_len - 1, 1))
    base_node[:, off + 5] = np.float32(math.log1p(orig_len) / 8.0)
    if use_3d and use_msa:
        base_node[:, off + 6 + int(ModalityRegime.DUAL_3D_MSA)] = 1.0
    elif use_3d:
        base_node[:, off + 6 + int(ModalityRegime.STRUCT_3D_ONLY)] = 1.0
    else:
        base_node[:, off + 6 + int(ModalityRegime.MSA_ONLY)] = 1.0
    off += 9
    assert off == VEP_BASE_NODE_DIM

    # ---- Graph 1: G_3d (32 spatial 3D kNN, zero APC-MI) ----
    if use_3d:
        nbr_3d, mask_3d, h3d_3d, rev_3d, _ = build_dual_graph_numpy(
            seq_len=crop_len,
            regime=ModalityRegime.STRUCT_3D_ONLY,
            ca_coords=coords[:, 1, :],
            coord_mask=coord_mask,
            apc_csr=None,
            crop_start=crop_start,
            graph_cfg=graph_cfg,
        )
        if is_training and rng is not None and dropout_cfg.edge_3d_drop_prob > 0.0:
            zero_apc = np.zeros((crop_len, k), dtype=np.float32)
            nbr_3d, mask_3d, h3d_3d, rev_3d, _ = apply_symmetric_3d_edge_dropout_numpy(
                nbr_3d, mask_3d, h3d_3d, rev_3d, zero_apc, dropout_cfg.edge_3d_drop_prob, rng
            )
    else:
        nbr_3d = np.zeros((crop_len, k), dtype=np.int32)
        mask_3d = np.zeros((crop_len, k), dtype=np.bool_)
        h3d_3d = np.zeros((crop_len, k), dtype=np.bool_)
        rev_3d = np.full((crop_len, k), -1, dtype=np.int16)

    # ---- Graph 2: G_evo (at most ONE evolutionary graph per protein!) ----
    if use_msa:
        if evo_is_3d_free:
            nbr_evo, mask_evo, h3d_evo, rev_evo, apc_evo = build_dual_graph_numpy(
                seq_len=crop_len,
                regime=ModalityRegime.MSA_ONLY,
                ca_coords=None,
                coord_mask=None,
                apc_csr=apc_csr,
                crop_start=crop_start,
                graph_cfg=graph_cfg,
            )
        else:
            nbr_evo, mask_evo, h3d_evo, rev_evo, apc_evo = build_dual_graph_numpy(
                seq_len=crop_len,
                regime=ModalityRegime.DUAL_3D_MSA,
                ca_coords=coords[:, 1, :],
                coord_mask=coord_mask,
                apc_csr=apc_csr,
                crop_start=crop_start,
                graph_cfg=graph_cfg,
            )
            if is_training and rng is not None and dropout_cfg.edge_3d_drop_prob > 0.0:
                nbr_evo, mask_evo, h3d_evo, rev_evo, apc_evo = apply_symmetric_3d_edge_dropout_numpy(
                    nbr_evo, mask_evo, h3d_evo, rev_evo, apc_evo, dropout_cfg.edge_3d_drop_prob, rng
                )
    else:
        nbr_evo = np.zeros((crop_len, k), dtype=np.int32)
        mask_evo = np.zeros((crop_len, k), dtype=np.bool_)
        h3d_evo = np.zeros((crop_len, k), dtype=np.bool_)
        rev_evo = np.full((crop_len, k), -1, dtype=np.int16)
        apc_evo = np.zeros((crop_len, k), dtype=np.float32)

    # ---- Targets (strictly segregated from encoder inputs!) ----
    aa_u8 = np.array(sample.aa_u8[sl], dtype=np.uint8, copy=True)
    homolog_aa = np.full((MAX_HOMOLOGS, crop_len), UNKNOWN_OR_GAP_AA_U8, dtype=np.uint8)
    homolog_valid = np.zeros(MAX_HOMOLOGS, dtype=np.bool_)
    if sample.homolog_aa_u8 is not None and sample.homolog_aa_u8.shape[0] > 0:
        n_h = min(int(sample.homolog_aa_u8.shape[0]), MAX_HOMOLOGS)
        homolog_aa[:n_h] = sample.homolog_aa_u8[:n_h, sl]
        homolog_valid[:n_h] = True

    aux_site_flags = np.array(sample.aux_site_flags_u16[sl], dtype=np.uint16, copy=True)
    aux_cont = sample.aux_cont_f16[sl].astype(np.float32)
    if sample.deep_aa_target_f16 is not None:
        deep_aa = np.nan_to_num(sample.deep_aa_target_f16[sl].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        deep_aa = np.clip(deep_aa, 0.0, 1.0)
        deep_sum = deep_aa.sum(axis=-1)
        deep_valid = (
            ((aux_flags & int(AuxPresenceFlags.HAS_MSA)) != 0)
            & ((aux_site_flags & int(ResidueAuxBits.HAS_MSA_COL)) != 0)
            & (deep_sum > 0.5)
        )
        deep_aa = np.where(deep_valid[:, None], deep_aa / np.maximum(deep_sum[:, None], 1.0e-8), 0.0).astype(
            np.float32
        )
    else:
        deep_aa = np.zeros((crop_len, NUM_AA_CHANNELS), dtype=np.float32)
        deep_valid = np.zeros(crop_len, dtype=np.bool_)

    if sample.pvtopo_posteriors_f16 is not None:
        pvtopo = np.nan_to_num(sample.pvtopo_posteriors_f16[sl].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        pvtopo = np.clip(pvtopo, 0.0, 1.0)
        pv_sum = pvtopo.sum(axis=-1, keepdims=True)
        pvtopo = np.where(pv_sum > 0.5, pvtopo / np.maximum(pv_sum, 1.0e-8), 0.0).astype(np.float32)
    else:
        pvtopo = np.zeros((crop_len, NUM_PVTOPO_STATES), dtype=np.float32)

    if sample.phylo_kingdom_rate_f16 is not None:
        krate = sample.phylo_kingdom_rate_f16[sl].astype(np.float32)
    else:
        krate = np.zeros((crop_len, NUM_KINGDOM_RATE_CHANNELS), dtype=np.float32)

    deep_t_jet = np.zeros(crop_len, dtype=np.float32)
    if (aux_flags & int(AuxPresenceFlags.HAS_MSA)) != 0:
        full_scalars = sample.tier_scalars_f16(MsaDepthTier.FULL)
        if full_scalars is not None:
            raw_tjet = full_scalars[sl, 0].astype(np.float32)
            has_msa_col = (aux_site_flags & int(ResidueAuxBits.HAS_MSA_COL)) != 0
            tjet_valid = has_msa_col & np.isfinite(raw_tjet)
            safe_tjet = np.where(tjet_valid, raw_tjet, 0.0)
            deep_t_jet = np.clip(safe_tjet, 0.0, 1.0).astype(np.float32)

    return DualTowerSampleRecord(
        accession=sample.accession,
        stratum=stratum,
        has_3d=use_3d,
        has_msa=use_msa,
        has_3d_avail=has_3d_avail,
        has_msa_avail=has_msa_avail,
        evo_is_3d_free=evo_is_3d_free,
        evo_w_msa_direct=float(evo_w_msa_direct),
        evo_w_dual_fused=float(evo_w_dual_fused),
        active_tier_neff=float(active_tier_neff),
        active_shell_log1p_neff=active_shell_log1p_neff,
        aux_flags=aux_flags,
        seq_len=crop_len,
        base_node_feat=base_node,
        coord_n_ca_c_o=coords,
        coord_mask=coord_mask,
        nbr_idx_3d=nbr_3d,
        edge_mask_3d=mask_3d,
        has_3d_edge_3d=h3d_3d,
        rev_edge_slot_3d=rev_3d,
        nbr_idx_evo=nbr_evo,
        edge_mask_evo=mask_evo,
        has_3d_edge_evo=h3d_evo,
        rev_edge_slot_evo=rev_evo,
        apc_mi_val_evo=apc_evo,
        aa_u8=aa_u8,
        homolog_aa_u8=homolog_aa,
        homolog_valid=homolog_valid,
        deep_aa_target=deep_aa,
        deep_msa_valid=deep_valid,
        aux_site_flags=aux_site_flags,
        aux_cont=aux_cont,
        pvtopo_target=pvtopo,
        phylo_kingdom_rate=krate,
        msa_col_masked=msa_col_masked,
        is_superres_tier=is_superres_tier,
        deep_t_jet=deep_t_jet,
    )


def collate_dual_tower_batch(items: list[DualTowerSampleRecord]) -> dict[str, Any]:
    """Collates dual-graph CPU-emitted records into contiguous padded PyTorch tensors."""
    bsz = len(items)
    if bsz == 0:
        raise ValueError("Cannot collate empty dual-tower batch")
    l_max = max(item.seq_len for item in items)
    k = items[0].nbr_idx_3d.shape[1]

    base_node = np.zeros((bsz, l_max, VEP_BASE_NODE_DIM), dtype=np.float32)
    coords = np.zeros((bsz, l_max, 4, 3), dtype=np.float32)
    coord_mask = np.zeros((bsz, l_max), dtype=np.bool_)
    res_mask = np.zeros((bsz, l_max), dtype=np.bool_)

    nbr_3d = np.zeros((bsz, l_max, k), dtype=np.int64)
    edge_3d = np.zeros((bsz, l_max, k), dtype=np.bool_)
    h3d_3d = np.zeros((bsz, l_max, k), dtype=np.bool_)
    rev_3d = np.full((bsz, l_max, k), -1, dtype=np.int64)

    nbr_evo = np.zeros((bsz, l_max, k), dtype=np.int64)
    edge_evo = np.zeros((bsz, l_max, k), dtype=np.bool_)
    h3d_evo = np.zeros((bsz, l_max, k), dtype=np.bool_)
    rev_evo = np.full((bsz, l_max, k), -1, dtype=np.int64)
    apc_evo = np.zeros((bsz, l_max, k), dtype=np.float32)

    aa_u8 = np.full((bsz, l_max), UNKNOWN_OR_GAP_AA_U8, dtype=np.int64)
    homolog_aa = np.full((bsz, MAX_HOMOLOGS, l_max), UNKNOWN_OR_GAP_AA_U8, dtype=np.int64)
    homolog_valid = np.zeros((bsz, MAX_HOMOLOGS), dtype=np.bool_)
    deep_aa = np.zeros((bsz, l_max, NUM_AA_CHANNELS), dtype=np.float32)
    deep_msa_valid = np.zeros((bsz, l_max), dtype=np.bool_)
    aux_site_flags = np.zeros((bsz, l_max), dtype=np.int32)
    aux_cont = np.zeros((bsz, l_max, NUM_AUX_CONT_CHANNELS), dtype=np.float32)
    pvtopo_target = np.zeros((bsz, l_max, NUM_PVTOPO_STATES), dtype=np.float32)
    phylo_krate = np.zeros((bsz, l_max, NUM_KINGDOM_RATE_CHANNELS), dtype=np.float32)
    msa_col_masked = np.zeros((bsz, l_max), dtype=np.bool_)
    is_superres_tier = np.zeros(bsz, dtype=np.bool_)
    deep_t_jet = np.zeros((bsz, l_max), dtype=np.float32)

    has_3d = np.zeros(bsz, dtype=np.bool_)
    has_msa = np.zeros(bsz, dtype=np.bool_)
    has_3d_avail = np.zeros(bsz, dtype=np.bool_)
    has_msa_avail = np.zeros(bsz, dtype=np.bool_)
    evo_is_3d_free = np.zeros(bsz, dtype=np.bool_)
    evo_w_msa_direct = np.zeros(bsz, dtype=np.float32)
    evo_w_dual_fused = np.zeros(bsz, dtype=np.float32)
    active_tier_neff = np.zeros(bsz, dtype=np.float32)
    active_shell_log1p_neff = np.zeros((bsz, NUM_PHYLO_SHELLS), dtype=np.float32)

    aux_flags = np.zeros(bsz, dtype=np.int64)
    strata = np.zeros(bsz, dtype=np.int64)
    lengths = np.zeros(bsz, dtype=np.int64)
    accessions: list[str] = []

    for b, it in enumerate(items):
        l = it.seq_len
        base_node[b, :l] = it.base_node_feat
        coords[b, :l] = it.coord_n_ca_c_o
        coord_mask[b, :l] = it.coord_mask
        res_mask[b, :l] = True

        nbr_3d[b, :l] = it.nbr_idx_3d
        edge_3d[b, :l] = it.edge_mask_3d
        h3d_3d[b, :l] = it.has_3d_edge_3d
        rev_3d[b, :l] = it.rev_edge_slot_3d

        nbr_evo[b, :l] = it.nbr_idx_evo
        edge_evo[b, :l] = it.edge_mask_evo
        h3d_evo[b, :l] = it.has_3d_edge_evo
        rev_evo[b, :l] = it.rev_edge_slot_evo
        apc_evo[b, :l] = it.apc_mi_val_evo

        aa_u8[b, :l] = it.aa_u8
        homolog_aa[b, :, :l] = it.homolog_aa_u8
        homolog_valid[b] = it.homolog_valid
        deep_aa[b, :l] = it.deep_aa_target
        deep_msa_valid[b, :l] = it.deep_msa_valid
        aux_site_flags[b, :l] = it.aux_site_flags.astype(np.int32)
        aux_cont[b, :l] = it.aux_cont
        pvtopo_target[b, :l] = it.pvtopo_target
        phylo_krate[b, :l] = it.phylo_kingdom_rate
        msa_col_masked[b, :l] = it.msa_col_masked[:l]
        is_superres_tier[b] = it.is_superres_tier
        deep_t_jet[b, :l] = it.deep_t_jet[:l]

        has_3d[b] = it.has_3d
        has_msa[b] = it.has_msa
        has_3d_avail[b] = it.has_3d_avail
        has_msa_avail[b] = it.has_msa_avail
        evo_is_3d_free[b] = it.evo_is_3d_free
        evo_w_msa_direct[b] = it.evo_w_msa_direct
        evo_w_dual_fused[b] = it.evo_w_dual_fused
        active_tier_neff[b] = it.active_tier_neff
        active_shell_log1p_neff[b] = it.active_shell_log1p_neff

        aux_flags[b] = int(it.aux_flags)
        strata[b] = int(it.stratum)
        lengths[b] = l
        accessions.append(it.accession)

    return {
        "accessions": accessions,
        "lengths": torch.from_numpy(lengths),
        "strata": torch.from_numpy(strata),
        "aux_flags": torch.from_numpy(aux_flags),
        "has_3d": torch.from_numpy(has_3d),
        "has_msa": torch.from_numpy(has_msa),
        "has_3d_avail": torch.from_numpy(has_3d_avail),
        "has_msa_avail": torch.from_numpy(has_msa_avail),
        "evo_is_3d_free": torch.from_numpy(evo_is_3d_free),
        "evo_w_msa_direct": torch.from_numpy(evo_w_msa_direct),
        "evo_w_dual_fused": torch.from_numpy(evo_w_dual_fused),
        "active_tier_neff": torch.from_numpy(active_tier_neff),
        "active_shell_log1p_neff": torch.from_numpy(active_shell_log1p_neff),
        "res_mask": torch.from_numpy(res_mask),
        "base_node_feat": torch.from_numpy(base_node),
        "coord_n_ca_c_o": torch.from_numpy(coords),
        "coord_mask": torch.from_numpy(coord_mask),
        "nbr_idx_3d": torch.from_numpy(nbr_3d),
        "edge_mask_3d": torch.from_numpy(edge_3d),
        "has_3d_edge_3d": torch.from_numpy(h3d_3d),
        "rev_edge_slot_3d": torch.from_numpy(rev_3d),
        "nbr_idx_evo": torch.from_numpy(nbr_evo),
        "edge_mask_evo": torch.from_numpy(edge_evo),
        "has_3d_edge_evo": torch.from_numpy(h3d_evo),
        "rev_edge_slot_evo": torch.from_numpy(rev_evo),
        "apc_mi_val_evo": torch.from_numpy(apc_evo),
        "aa_u8": torch.from_numpy(aa_u8),
        "homolog_aa_u8": torch.from_numpy(homolog_aa),
        "homolog_valid": torch.from_numpy(homolog_valid),
        "deep_aa_target": torch.from_numpy(deep_aa),
        "deep_msa_valid": torch.from_numpy(deep_msa_valid),
        "aux_site_flags": torch.from_numpy(aux_site_flags),
        "aux_cont": torch.from_numpy(aux_cont),
        "pvtopo_target": torch.from_numpy(pvtopo_target),
        "phylo_kingdom_rate": torch.from_numpy(phylo_krate),
        "msa_col_masked": torch.from_numpy(msa_col_masked),
        "is_superres_tier": torch.from_numpy(is_superres_tier),
        "deep_t_jet": torch.from_numpy(deep_t_jet),
    }


# ---------------------------------------------------------------------------
# Checkpoint Loading & `eval_disjoint_dev` Two-Graph Scoring Helpers
# ---------------------------------------------------------------------------


def clean_dual_tower_state_dict(raw_sd: dict[str, Tensor]) -> dict[str, Tensor]:
    """Strips any `torch.compile` `_orig_mod.` prefixes cleanly."""
    cleaned: dict[str, Tensor] = {}
    for k, v in raw_sd.items():
        nk = k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k
        nk = nk.replace("._orig_mod.", ".")
        cleaned[nk] = v
    return cleaned


def load_dual_tower_checkpoint_for_eval(
    ckpt_path: str | Path,
    *,
    payload: dict[str, Any] | None = None,
    use_raw_weights: bool = False,
    device_str: str = "auto",
    amp_mode: str = "none",
) -> tuple[DualTowerPottsModel, torch.device, dict[str, Any]]:
    """Loads a `dual_tower_v2` `.pt` checkpoint (EMA weights by default) for evaluation."""
    cp = Path(ckpt_path)
    if payload is None:
        payload = torch.load(cp, map_location="cpu", weights_only=False)

    arch = payload.get("model_arch") or payload.get("model_config", {}).get("model_arch")
    if arch != DUAL_TOWER_MODEL_ARCH:
        raise ValueError(f"Expected model_arch={DUAL_TOWER_MODEL_ARCH!r}, got {arch!r}")

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    cfg = DualTowerConfig.from_dict(payload["model_config"])
    model = DualTowerPottsModel(cfg)

    if use_raw_weights or payload.get("ema_state_dict") is None:
        raw_sd = payload["model_state_dict"]
        weights_source = "raw" if use_raw_weights else str(payload.get("weights_source", "raw"))
    else:
        raw_sd = payload["ema_state_dict"]
        weights_source = "ema"

    sd = clean_dual_tower_state_dict(raw_sd)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    non_aux_missing = [k for k in missing if ".aux_" not in k and not k.startswith("aux_")]
    if non_aux_missing or unexpected:
        raise ValueError(
            f"Dual-tower checkpoint mismatch: missing={non_aux_missing}, unexpected={unexpected}"
        )
    model.to(device)
    model.eval()

    model_meta: dict[str, Any] = {
        "backend": "pytorch_dual_tower_v2",
        "model_arch": DUAL_TOWER_MODEL_ARCH,
        "fusion_mode": cfg.fusion_mode.value,
        "path": str(cp),
        "weights_source": weights_source,
        "epoch": payload.get("epoch"),
        "global_step": payload.get("global_step"),
        "device": str(device),
        "amp": amp_mode,
        "model_config": cfg.to_dict(),
    }
    return model, device, model_meta


@torch.no_grad()
def score_dual_tower_samples_for_dev(
    model: DualTowerPottsModel,
    device: torch.device,
    samples: list[DualTowerSampleRecord],
    *,
    regime: ModalityRegime,
    amp_mode: str = "none",
    max_tokens: int = 8_192,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Scores length-sorted token-budgeted batches on a fixed regime returning `{acc: (delta_e[L,20], aa_u8[L])}`."""
    ordered = sorted(samples, key=lambda s: s.seq_len)
    batches: list[list[DualTowerSampleRecord]] = []
    cur: list[DualTowerSampleRecord] = []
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
    was_training = model.training
    model.eval()
    try:
        for b_samples in batches:
            batch_cpu = collate_dual_tower_batch(b_samples)
            batch = {
                k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in batch_cpu.items()
            }
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                eval_out = model.forward_eval(batch, regime=regime, return_aux=False)
            de_batch = dual_tower_single_mutant_delta_e(eval_out, batch, batch["aa_u8"]).cpu().numpy()
            for bi, s in enumerate(b_samples):
                out[s.accession] = (de_batch[bi, : s.seq_len].copy(), s.aa_u8.copy())
    finally:
        if was_training:
            model.train()
    return out
