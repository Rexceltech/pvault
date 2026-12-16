# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cohesive `PVVEP08` (`v8.0`) Zero-OOF Dual-Tower Models, Wire Format, Pure-NumPy Inference,
2-Pass Analytical Convex LoP Fusion (`D3-eq` & `D4-div-k1`), and Exporter.

Implements:
- `Struct3dTowerV4` (`80D` node + `483D` edge + decoupled WT-free Miyazawa-Jernigan Table 3
  1-body/2-body & DSSP helix/sheet/positive-phi Glycine skips; zero `phys_ddg_f16` input;
  zero physical skip on `head_ins_aa`; fixed post-softplus L2 anchor `mu_anchor = 1e-2`).
- `EvoTowerV6` (`4L d=160`, clean `218D` dropping `#33`/`#34`, `boltz_gate_fc2: 3 -> 2`,
  Shell-0 / cross-clade dropout augmentation, 1-flag fixed BLOSUM62 PCA-4 `U^T J U` `91D` edge).
- Additive `PVVEP08` `512 B` zero-OOF wire header (`RawPvvep08Header` parity), `MmapPvvep08Model`,
  pure-NumPy inference, 2-pass Convex LoP fusion (`D3-eq` & `D4-div-k1`), and `export_pvvep08_binary`.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import struct
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .constants import (
    EVO_V8_NODE_IN_DIM,
    EVO_V8_OFF_GAUSS_DCA_SUMMARY,
    EVO_V8_OFF_POS,
    HELIX_BASIS_KCAL_F32,
    MJ_1BODY_R_MINUS_MU_F32,
    MJ_2BODY_J_DC_F32,
    NUM_AA_CHANNELS,
    NUM_GNM_DYNAMICS_CHANNELS,
    NUM_INDEL_HMM_CHANNELS,
    NUM_KINGDOM_RATE_CHANNELS,
    NUM_PHYLO_SHELLS_V4,
    NUM_PVTOPO_STATES,
    POS_PHI_GLY_BASIS_KCAL_F32,
    PVVEP07_DEFAULT_BOLTZ_SKIP_HIDDEN,
    PVVEP07_DEFAULT_BOLTZ_SKIP_MAX_SCALE,
    PVVEP07_DEFAULT_CLADE_SKIP_HIDDEN,
    PVVEP07_DEFAULT_CLADE_SKIP_MAX_SCALE,
    PVVEP07_DEFAULT_CTMC_K,
    PVVEP07_DEFAULT_FUSION_INDEL_PHYS3D_ALPHA,
    PVVEP07_DEFAULT_GAUSS_DCA_SKIP_HIDDEN,
    PVVEP07_DEFAULT_GAUSS_DCA_SKIP_MAX_SCALE,
    PVVEP07_DEFAULT_HOPFIELD_RANK,
    PVVEP07_DEFAULT_INDEL_REG_HALF_WIN,
    PVVEP07_DEFAULT_J_LOW_RANK,
    PVVEP07_DEFAULT_JS_SHRINK_K,
    PVVEP07_DEFAULT_POTTS_TEMP,
    PVVEP07_DEFAULT_PSSM_SKIP_EPS,
    PVVEP07_DEFAULT_PSSM_SKIP_HIDDEN,
    PVVEP07_DEFAULT_PSSM_SKIP_MAX_SCALE,
    PVVEP07_DEFAULT_RMS_EPS,
    PVVEP07_DEFAULT_RMS_MIN_SCALE,
    PVVEP07_ENSEMBLE_MEAN_POTTS,
    PVVEP07_EVO_DEFAULT_K_NEIGHBORS,
    PVVEP07_EVO_DEFAULT_NUM_LAYERS,
    PVVEP07_FLAG_EVO_USE_GAUSS_DCA_SKIP,
    PVVEP07_FLAG_HAS_EVO,
    PVVEP07_FLAG_HAS_STRUCT3D,
    PVVEP07_KNOWN_FLAGS_MASK,
    PVVEP07_MAX_FILE_BYTES,
    PVVEP07_MAX_MEMBERS,
    PVVEP07_MAX_POTTS_TEMP,
    PVVEP07_STRUCT3D_NODE_IN_DIM,
    PVVEP07_WEIGHT_DTYPE_FP32_BLIS,
    PVVEP08_ALIGN,
    PVVEP08_DIV_SHELL_WEIGHTS,
    PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM,
    PVVEP08_EVO_BOLTZ_GATE_OUT_DIM,
    PVVEP08_EVO_DEFAULT_D_MODEL,
    PVVEP08_EVO_DEFAULT_NUM_LAYERS,
    PVVEP08_EVO_NODE_IN_DIM,
    PVVEP08_HEADER_BYTES,
    PVVEP08_HEADER_RESERVED_BYTES,
    PVVEP08_MAGIC,
    PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN,
    PVVEP08_S3D_PHYS_SKIP_SLAB_FLOATS,
    PVVEP08_VERSION,
    PVVEP_DEFAULT_LN_EPS,
    S3D_V4_CB_CUTOFF_SQ,
    S3D_V4_PHYS_SKIP_INIT_TUPLE,
    S3D_V4_PHYS_SKIP_L2_ANCHOR,
    S3D_V4_SIN_15_DEG,
    SHEET_BASIS_KCAL_F32,
    VEP_DEFAULT_MAX_REL_POS,
    Pvvep08FusionMode,
    compute_pvvep07_struct3d_edge_in_dim,
    compute_pvvep08_evo_edge_in_dim,
    crc32c,
)
from .dataset import PvvshdSampleView
from .evo_v5 import (
    EvoTowerV5,
    EvoTowerV5Config,
    EvoV5SampleRecord,
    compute_evo_v5_edge_features_packed_torch,
    compute_evo_v5_edge_features_torch,
)
from .features import (
    ModalityDropoutConfig,
    build_evo_v6_gauss_dca_edge_features_numpy,
    compute_blosum62_pca4_bilinear_single_numpy,
    compute_evo_v6_edge_features_numpy,
    compute_gauss_dca_j_edge_stats_single_numpy,
)
from .indel_math import (
    _numpy_tower_cond_and_single_de,
    compute_pvvep08_tower_cond_w_numpy,
    eval_pvvep08_sqrtw_mm_epistasis_raw_nats_numpy,
    score_pvvep08_fused_indel_edit_unified_mdi_nats_numpy,
)
from .model import symmetrize_and_gauge_potts
from .model_v2 import (
    EVO_V4_OFF_HAS_MSA_COL,
    EVO_V6_MODEL_ARCH,
    STRUCT3D_V4_MODEL_ARCH,
    EvoV4SampleRecord,
    IndependentTowerKind,
    Struct3dTowerV3,
    Struct3dTowerV3Config,
    TowerV2Outputs,
    _S3D_OFF_CLOSURE_SS,
    _build_evo_v4_sample_with_ctx_numpy,
    collate_evo_v4_batch,
    collate_evo_v4_packed,
    quarantine_struct3d_query_edges,
)

EVO_V6_NODE_IN_DIM: int = EVO_V8_NODE_IN_DIM  # 218
PVVEP08_DEFAULT_FUSION_INDEL_PHYS3D_ALPHA: float = 1.0
_LN_20_F64: float = math.log(float(NUM_AA_CHANNELS))


def _inv_softplus(val: float) -> float:
    return math.log(math.expm1(float(val))) if float(val) < 20.0 else float(val)


def _softplus_np_f32(raw: np.ndarray) -> np.ndarray:
    x = np.asarray(raw, dtype=np.float64)
    return np.where(x > 20.0, x, np.log1p(np.exp(x))).astype(np.float32)


# ============================================================================
# 1. Struct3dTowerV4 (Decoupled WT-Free MJ Table 3 + DSSP/Pos-Phi-Gly Skips)
# ============================================================================


@dataclass(frozen=True)
class Struct3dTowerV4Config(Struct3dTowerV3Config):
    """Typed BLIS-aligned configuration for `PVVEP08` `Struct3dTowerV4` (`model_arch = 'pvvep08_struct3d'`)."""

    use_gnm_dynamics: bool = True
    phys_skip_l2_anchor: float = S3D_V4_PHYS_SKIP_L2_ANCHOR  # 1e-2

    @property
    def model_arch(self) -> str:
        return STRUCT3D_V4_MODEL_ARCH

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d["model_arch"] = STRUCT3D_V4_MODEL_ARCH
        d["use_gnm_dynamics"] = True
        d["phys_skip_l2_anchor"] = float(self.phys_skip_l2_anchor)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Struct3dTowerV4Config:
        base = Struct3dTowerV3Config.from_dict(data)
        return cls(
            hidden_dim=base.hidden_dim,
            msg_dim=base.msg_dim,
            ffn_dim=base.ffn_dim,
            j_head_hidden=base.j_head_hidden,
            global_ctx_bottleneck=base.global_ctx_bottleneck,
            num_layers=base.num_layers,
            k_neighbors=base.k_neighbors,
            partner_k_neighbors=base.partner_k_neighbors,
            max_partner_nodes=base.max_partner_nodes,
            partner_cutoff_angstrom=base.partner_cutoff_angstrom,
            num_rbf=base.num_rbf,
            max_rel_pos=base.max_rel_pos,
            dropout=base.dropout,
            ln_eps=base.ln_eps,
            use_gnm_dynamics=True,
            gpu_coord_noise_min=base.gpu_coord_noise_min,
            gpu_coord_noise_max=base.gpu_coord_noise_max,
            phys_skip_l2_anchor=float(data.get("phys_skip_l2_anchor", S3D_V4_PHYS_SKIP_L2_ANCHOR)),
        )


class Struct3dTowerV4(Struct3dTowerV3):
    """`PVVEP08` `Struct3dTowerV4`: `Struct3dTowerV3` (80D + RM-184) + strictly WT-free decoupled
    Miyazawa-Jernigan Table 3 (1-body burial + 2-body double-centered over mutual `<= 8 A` virtual-Cb
    edges) + DSSP helix/sheet & positive-phi Glycine skips (`INV-V80-S3D-WTFREE-PHYS-SKIP-3`).

    Strictly NEVER reads `phys_ddg_f16` (`#43`) and NEVER adds any physical skip to `head_ins_aa`.
    Trained at 0% physics-skip dropout with standard GNN `cfg.dropout = 0.1` and a fixed
    post-softplus L2 anchor (`mu_anchor = 1e-2`) toward physical init.
    """

    cfg: Struct3dTowerV4Config

    def __init__(self, cfg: Struct3dTowerV4Config | None = None) -> None:
        cfg_eff = Struct3dTowerV4Config() if cfg is None else cfg
        super().__init__(cfg_eff)
        init_raw = torch.tensor(
            [_inv_softplus(v) for v in S3D_V4_PHYS_SKIP_INIT_TUPLE],
            dtype=torch.float32,
        )
        self.phys_skip_weight_raw = nn.Parameter(init_raw)
        self.register_buffer(
            "_phys_skip_init_vals",
            torch.tensor(S3D_V4_PHYS_SKIP_INIT_TUPLE, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_mj_1body_r_minus_mu",
            torch.from_numpy(MJ_1BODY_R_MINUS_MU_F32.copy()),
            persistent=False,
        )
        self.register_buffer(
            "_mj_2body_j_dc",
            torch.from_numpy(MJ_2BODY_J_DC_F32.copy()),
            persistent=False,
        )
        self.register_buffer(
            "_helix_basis_kcal",
            torch.from_numpy(HELIX_BASIS_KCAL_F32.copy()),
            persistent=False,
        )
        self.register_buffer(
            "_sheet_basis_kcal",
            torch.from_numpy(SHEET_BASIS_KCAL_F32.copy()),
            persistent=False,
        )
        self.register_buffer(
            "_pos_phi_gly_basis_kcal",
            torch.from_numpy(POS_PHI_GLY_BASIS_KCAL_F32.copy()),
            persistent=False,
        )

    def effective_phys_skip_weights(self) -> Tensor:
        """Returns 5 positive decoupled physical skip scalars `[lam_MJ_h, lam_MJ_J, lam_helix, lam_sheet, lam_pos_phi]`."""
        return F.softplus(self.phys_skip_weight_raw.to(torch.float32))

    def compute_phys_skip_l2_anchor_loss(self) -> Tensor:
        """Fixed post-softplus L2 anchor `mu_anchor * ||softplus(raw) - init||_2^2` (`INV-V80-S3D-WTFREE-PHYS-SKIP-3`)."""
        lam = self.effective_phys_skip_weights()
        diff = lam - self._phys_skip_init_vals.to(device=lam.device, dtype=torch.float32)
        return float(self.cfg.phys_skip_l2_anchor) * (diff * diff).sum()

    def forward(
        self,
        batch: dict[str, Any],
        *,
        return_aux: bool = False,
    ) -> TowerV2Outputs:
        """Pure-3D forward with WT-free MJ Table 3 + DSSP/Pos-Phi-Gly skips (0% skip dropout, zero `phys_ddg_f16`)."""
        query_mask = batch["query_mask"].to(torch.bool)
        partner_mask = batch["partner_mask"].to(torch.bool)
        nbr_idx = batch["nbr_idx"]
        edge_mask = batch["edge_mask"].to(torch.bool)
        has_3d_edge = batch["has_3d_edge"].to(torch.bool)
        rev_edge_slot = batch["rev_edge_slot"]
        same_chain = batch["same_chain"]
        query_lengths = batch["query_lengths"]

        l_q_max = nbr_idx.shape[1]
        k_q = int(self.cfg.k_neighbors)
        query_mask_q = query_mask[:, :l_q_max]

        h_out_q, e_out_all, _, torsions_q, cb_xyz_q = self.encode_backbone(  # type: ignore[misc]
            base_node_feat=batch["base_node_feat"],
            coord_n_ca_c_o=batch["coord_n_ca_c_o"],
            coord_mask=batch["coord_mask"],
            torsion_pair_contig=batch["torsion_pair_contig"],
            query_mask=query_mask,
            partner_mask=partner_mask,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            has_3d_edge=has_3d_edge,
            rev_edge_slot=rev_edge_slot,
            same_chain=same_chain,
            return_geom_extras=True,
        )

        nbr_q, q_edge_mask, rev_q = quarantine_struct3d_query_edges(
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            rev_edge_slot=rev_edge_slot,
            same_chain=same_chain,
            query_lengths=query_lengths,
            k_query=k_q,
        )
        e_out_q = e_out_all[:, :, :k_q] * q_edge_mask.unsqueeze(-1).to(e_out_all.dtype)

        h_raw = self.head_h(h_out_q)
        j_raw = self.head_j2(F.gelu(self.head_j1(e_out_q)))
        h_i, j_ij = symmetrize_and_gauge_potts(
            h_raw=h_raw,
            j_raw=j_raw,
            nbr_idx=nbr_q,
            rev_edge_slot=rev_q,
            res_mask=query_mask_q,
            edge_mask=q_edge_mask,
        )

        with torch.amp.autocast(device_type=h_out_q.device.type, enabled=False):
            device = h_out_q.device
            bsz = nbr_q.shape[0]
            q_f = query_mask_q.unsqueeze(-1).to(torch.float32)
            cmask_q = batch["coord_mask"][:, :l_q_max].to(device=device, dtype=torch.bool) & query_mask_q
            base_q = batch["base_node_feat"][:, :l_q_max].to(device=device, dtype=torch.float32)
            cb_q = cb_xyz_q.to(device=device, dtype=torch.float32)
            cb_finite_q = torch.isfinite(cb_q).all(dim=-1)
            valid_3d_q = cmask_q & cb_finite_q
            tor_q = torsions_q.to(device=device, dtype=torch.float32)

            # Exact mutual k=32 <= 8 A uniform virtual-Cb adjacency A_ij (coord_mask + finite Cb gated, matching Rust)
            has_3d_q = has_3d_edge[:, :, :k_q].to(device=device, dtype=torch.bool)
            rev_ok = q_edge_mask & (rev_q >= 0)
            safe_j = torch.where(rev_ok, nbr_q.to(torch.long), torch.zeros_like(nbr_q, dtype=torch.long)).clamp(
                0, max(l_q_max - 1, 0)
            )
            safe_rev = torch.where(rev_ok, rev_q.to(torch.long), torch.zeros_like(rev_q, dtype=torch.long)).clamp(
                0, max(k_q - 1, 0)
            )
            b_idx = torch.arange(bsz, device=device, dtype=torch.long)[:, None, None]
            has_3d_rev = has_3d_q[b_idx, safe_j, safe_rev]
            valid_3d_j = valid_3d_q[b_idx, safe_j]
            pos_i = torch.arange(l_q_max, device=device, dtype=torch.long)[None, :, None]
            seq_sep_ok = (safe_j - pos_i).abs() >= 2
            cb_safe = torch.where(valid_3d_q.unsqueeze(-1), cb_q, torch.zeros_like(cb_q))
            cb_diff = cb_safe.unsqueeze(2) - cb_safe[b_idx, safe_j]
            dist_sq = (cb_diff * cb_diff).sum(dim=-1)
            a_ij = (
                rev_ok
                & has_3d_q
                & has_3d_rev
                & valid_3d_q.unsqueeze(-1)
                & valid_3d_j
                & seq_sep_ok
                & (dist_sq <= S3D_V4_CB_CUTOFF_SQ)
            ).to(torch.float32)
            deg_8a = a_ij.sum(dim=-1)  # [B, L_q]

            # Backbone-only unary indicators (explicitly coord_mask-gated for defense-in-depth parity with Rust)
            is_helix = ((base_q[..., 1] > 0.5) & cmask_q).to(torch.float32)
            is_sheet = ((base_q[..., 2] > 0.5) & cmask_q).to(torch.float32)
            is_pos_phi = ((tor_q[..., 6] > 0.5) & (tor_q[..., 0] > S3D_V4_SIN_15_DEG) & cmask_q).to(torch.float32)

            lam = self.effective_phys_skip_weights()
            h_phys = (
                (lam[0] * deg_8a).unsqueeze(-1) * self._mj_1body_r_minus_mu
                + (lam[2] * is_helix).unsqueeze(-1) * self._helix_basis_kcal
                + (lam[3] * is_sheet).unsqueeze(-1) * self._sheet_basis_kcal
                + (lam[4] * is_pos_phi).unsqueeze(-1) * self._pos_phi_gly_basis_kcal
            ) * q_f
            h_i = (h_i.to(torch.float32) + h_phys) * q_f
            j_ij = j_ij.to(torch.float32) + (lam[1] * a_ij).unsqueeze(-1).unsqueeze(-1) * self._mj_2body_j_dc

            h32 = h_out_q.to(torch.float32)
            indel_hmm_raw_out = self.head_indel_hmm(h32)
            if self.indel_hb_weight_raw is not None:
                w_hb = F.softplus(self.indel_hb_weight_raw.to(torch.float32))
                hb_cv = (
                    0.5
                    * (base_q[..., _S3D_OFF_CLOSURE_SS + 3] + base_q[..., _S3D_OFF_CLOSURE_SS + 4])
                    * base_q[..., _S3D_OFF_CLOSURE_SS + 2]
                )
                zero_hb = torch.zeros_like(hb_cv)
                hb_delta = torch.stack((-w_hb[0] * hb_cv, zero_hb, -w_hb[1] * hb_cv, zero_hb), dim=-1)
                indel_hmm_raw_out = indel_hmm_raw_out + hb_delta
            indel_hmm_logits = indel_hmm_raw_out * q_f
            # Strictly NO physical skip on head_ins_aa!
            ins_aa_logits = self.head_ins_aa(h32) * q_f

            aux_dict: dict[str, Tensor] = {}
            if return_aux:
                aux_dict = {
                    "interface_logits": self.aux_interface(h32).squeeze(-1) * query_mask_q.to(torch.float32),
                    "func_site_logits": self.aux_func_sites(h32) * q_f,
                    "dynamics_pred": self.aux_dynamics(h32) * q_f,
                    "pvtopo_logits": self.aux_pvtopo(h32) * q_f,
                    "phylo_rate_pred": self.aux_phylo_rate(h32) * q_f,
                    "phys_ddg_pred": self.head_aux_phys_ddg(h32) * q_f,
                }

        return TowerV2Outputs(
            h_i=h_i,
            J_ij=j_ij,
            indel_hmm_logits=indel_hmm_logits,
            ins_aa_logits=ins_aa_logits,
            aux=aux_dict,
        )


# ============================================================================
# 2. EvoTowerV6 (4L d=160, Clean 218D, Shell-0 Dropout, Optional BLOSUM62 PCA-4)
# ============================================================================


@dataclass(frozen=True)
class EvoTowerV6Config(EvoTowerV5Config):
    """Typed BLIS-aligned configuration for `PVVEP08` `EvoTowerV6` (`model_arch = 'pvvep08_evo'`).

    Defaults: `4L, hidden_dim=160, msg_dim=320, ffn_dim=640, j_head_hidden=320, k_neighbors=24`,
    `j_low_rank=16, hopfield_rank=8, node_in_dim=218 (clean, #34 dropped), boltz_gate_out_dim=2`,
    `edge_in_dim=75` (`use_blosum_pca4_edge=False`) or `91` (`use_blosum_pca4_edge=True`).
    """

    hidden_dim: int = PVVEP08_EVO_DEFAULT_D_MODEL  # 160
    msg_dim: int = PVVEP08_EVO_DEFAULT_D_MODEL * 2  # 320
    ffn_dim: int = PVVEP08_EVO_DEFAULT_D_MODEL * 4  # 640
    j_head_hidden: int = PVVEP08_EVO_DEFAULT_D_MODEL * 2  # 320
    num_layers: int = PVVEP08_EVO_DEFAULT_NUM_LAYERS  # 4
    k_neighbors: int = PVVEP07_EVO_DEFAULT_K_NEIGHBORS  # 24
    j_low_rank: int = PVVEP07_DEFAULT_J_LOW_RANK  # 16
    use_blosum_pca4_edge: bool = False

    @classmethod
    def for_hidden_dim(  # type: ignore[override]
        cls,
        hidden_dim: int = PVVEP08_EVO_DEFAULT_D_MODEL,
        *,
        num_layers: int = PVVEP08_EVO_DEFAULT_NUM_LAYERS,
        k_neighbors: int = PVVEP07_EVO_DEFAULT_K_NEIGHBORS,
        max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
        dropout: float = 0.1,
        j_low_rank: int = PVVEP07_DEFAULT_J_LOW_RANK,
        hopfield_rank: int = PVVEP07_DEFAULT_HOPFIELD_RANK,
        use_gauss_dca_skip: bool = False,
        use_blosum_pca4_edge: bool = False,
        use_priv3d_aux: bool = True,
        ctmc_k: float = PVVEP07_DEFAULT_CTMC_K,
        js_shrink_k: float = PVVEP07_DEFAULT_JS_SHRINK_K,
    ) -> EvoTowerV6Config:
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
            use_blosum_pca4_edge=use_blosum_pca4_edge,
            use_priv3d_aux=use_priv3d_aux,
            ctmc_k=ctmc_k,
            js_shrink_k=js_shrink_k,
        )

    @property
    def node_in_dim(self) -> int:
        return PVVEP08_EVO_NODE_IN_DIM  # 218

    @property
    def edge_in_dim(self) -> int:
        return compute_pvvep08_evo_edge_in_dim(self.max_rel_pos, use_blosum_pca4=self.use_blosum_pca4_edge)

    @property
    def boltz_gate_out_dim(self) -> int:
        return PVVEP08_EVO_BOLTZ_GATE_OUT_DIM  # 2

    @property
    def gdca_summary_off(self) -> int:
        return EVO_V8_OFF_GAUSS_DCA_SUMMARY  # 209

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d["model_arch"] = EVO_V6_MODEL_ARCH
        d["tower_kind"] = IndependentTowerKind.EVO_V6.value
        d["use_blosum_pca4_edge"] = bool(self.use_blosum_pca4_edge)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvoTowerV6Config:
        base = EvoTowerV5Config.from_dict(data)
        return cls(
            hidden_dim=base.hidden_dim,
            msg_dim=base.msg_dim,
            ffn_dim=base.ffn_dim,
            j_head_hidden=base.j_head_hidden,
            global_ctx_bottleneck=base.global_ctx_bottleneck,
            num_layers=base.num_layers,
            k_neighbors=base.k_neighbors,
            max_rel_pos=base.max_rel_pos,
            dropout=base.dropout,
            ln_eps=base.ln_eps,
            j_low_rank=base.j_low_rank,
            hopfield_rank=base.hopfield_rank,
            pssm_skip_eps=base.pssm_skip_eps,
            pssm_skip_max_scale=base.pssm_skip_max_scale,
            pssm_skip_hidden=base.pssm_skip_hidden,
            clade_skip_max_scale=base.clade_skip_max_scale,
            clade_skip_hidden=base.clade_skip_hidden,
            boltz_skip_max_scale=base.boltz_skip_max_scale,
            boltz_skip_hidden=base.boltz_skip_hidden,
            use_gauss_dca_skip=base.use_gauss_dca_skip,
            gauss_dca_skip_hidden=base.gauss_dca_skip_hidden,
            gauss_dca_skip_max_scale=base.gauss_dca_skip_max_scale,
            ctmc_k=base.ctmc_k,
            js_shrink_k=base.js_shrink_k,
            use_priv3d_aux=base.use_priv3d_aux,
            use_blosum_pca4_edge=bool(data.get("use_blosum_pca4_edge", False)),
        )


def compute_evo_v6_edge_features_torch(
    nbr_idx: Tensor,
    edge_mask: Tensor,
    rev_edge_slot: Tensor,
    apc_mi_val: Tensor,
    gauss_dca_frob: Tensor,
    is_local_seq: Tensor,
    gauss_dca_edge_stats: Tensor | None = None,
    blosum_pca4_edge: Tensor | None = None,
    *,
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
    use_blosum_pca4: bool = False,
) -> Tensor:
    """Computes fp32 `EvoTowerV6` edge features `[B, L, K, 75 or 91]`."""
    device = nbr_idx.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        base = compute_evo_v5_edge_features_torch(
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            rev_edge_slot=rev_edge_slot,
            apc_mi_val=apc_mi_val,
            gauss_dca_frob=gauss_dca_frob,
            is_local_seq=is_local_seq,
            gauss_dca_edge_stats=gauss_dca_edge_stats,
            max_rel_pos=max_rel_pos,
        )
        if not use_blosum_pca4:
            return base
        em = edge_mask.to(torch.bool).unsqueeze(-1)
        if blosum_pca4_edge is not None:
            pca = torch.nan_to_num(blosum_pca4_edge.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
            pca = torch.where(em, pca, torch.zeros_like(pca))
        else:
            bsz, seq_len, k = nbr_idx.shape
            pca = torch.zeros((bsz, seq_len, k, PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM), device=device, dtype=torch.float32)
        return torch.cat([base, pca], dim=-1)


def compute_evo_v6_edge_features_packed_torch(
    local_pos: Tensor,
    nbr_local_idx: Tensor,
    edge_mask: Tensor,
    rev_edge_slot: Tensor,
    apc_mi_val: Tensor,
    gauss_dca_frob: Tensor,
    is_local_seq: Tensor,
    gauss_dca_edge_stats: Tensor | None = None,
    blosum_pca4_edge: Tensor | None = None,
    *,
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
    use_blosum_pca4: bool = False,
) -> Tensor:
    """Computes fp32 packed `EvoTowerV6` edge features `[N_pad, K, 75 or 91]` matching padded bit-for-bit."""
    device = nbr_local_idx.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        base = compute_evo_v5_edge_features_packed_torch(
            local_pos=local_pos,
            nbr_local_idx=nbr_local_idx,
            edge_mask=edge_mask,
            rev_edge_slot=rev_edge_slot,
            apc_mi_val=apc_mi_val,
            gauss_dca_frob=gauss_dca_frob,
            is_local_seq=is_local_seq,
            gauss_dca_edge_stats=gauss_dca_edge_stats,
            max_rel_pos=max_rel_pos,
        )
        if not use_blosum_pca4:
            return base
        em = edge_mask.to(torch.bool).unsqueeze(-1)
        if blosum_pca4_edge is not None:
            pca = torch.nan_to_num(blosum_pca4_edge.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
            pca = torch.where(em, pca, torch.zeros_like(pca))
        else:
            n_pad, k = nbr_local_idx.shape
            pca = torch.zeros((n_pad, k, PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM), device=device, dtype=torch.float32)
        return torch.cat([base, pca], dim=-1)


class EvoTowerV6(EvoTowerV5):
    """`PVVEP08` `EvoTowerV6` (`4L d=160`, clean `218D`, `boltz_gate_fc2=2`, optional 16D BLOSUM62 PCA-4 edge)."""

    cfg: EvoTowerV6Config

    def __init__(self, cfg: EvoTowerV6Config) -> None:
        if not isinstance(cfg, EvoTowerV6Config):
            raise TypeError(f"EvoTowerV6 requires EvoTowerV6Config, got {type(cfg).__name__}")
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
        return compute_evo_v6_edge_features_torch(
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            rev_edge_slot=rev_edge_slot,
            apc_mi_val=apc_mi_val,
            gauss_dca_frob=gauss_dca_frob,
            is_local_seq=is_local_seq,
            gauss_dca_edge_stats=gauss_dca_edge_stats,
            blosum_pca4_edge=blosum_pca4_edge,
            max_rel_pos=self.cfg.max_rel_pos,
            use_blosum_pca4=self.cfg.use_blosum_pca4_edge,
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
        return compute_evo_v6_edge_features_packed_torch(
            local_pos=local_pos,
            nbr_local_idx=nbr_local_idx,
            edge_mask=edge_mask,
            rev_edge_slot=rev_edge_slot,
            apc_mi_val=apc_mi_val,
            gauss_dca_frob=gauss_dca_frob,
            is_local_seq=is_local_seq,
            gauss_dca_edge_stats=gauss_dca_edge_stats,
            blosum_pca4_edge=blosum_pca4_edge,
            max_rel_pos=self.cfg.max_rel_pos,
            use_blosum_pca4=self.cfg.use_blosum_pca4_edge,
        )


@dataclass(frozen=True)
class EvoV6SampleRecord(EvoV5SampleRecord):
    """Pure-MSA `PVVSHD04` sample record for `EvoTowerV6` (`218D` node, `75D/91D` edge)."""

    blosum_pca4_edge: np.ndarray | None = None  # [L, K, 16] float32 or None


_EVO_V4_FIELD_NAMES: tuple[str, ...] = tuple(f.name for f in fields(EvoV4SampleRecord))


def build_evo_v6_sample_numpy(
    sample: PvvshdSampleView,
    *,
    is_training: bool,
    model_cfg: EvoTowerV6Config = EvoTowerV6Config(),
    dropout_cfg: ModalityDropoutConfig = ModalityDropoutConfig(),
    rng: np.random.Generator | None = None,
    homolog_k_sub: int = 8,
    decoupled_masking: bool = True,
    masked_view_prob: float = 0.50,
    boltz_wt_gamma0: float = 0.0,
    eval_msa_col_mask_prob: float = 0.0,
    shell0_dropout_prob: float = 0.0,
) -> EvoV6SampleRecord:
    """Builds a clean `218D` `EvoV6SampleRecord` with optional Shell-0 dropout & 16D BLOSUM62 PCA-4 edge."""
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
        shell0_dropout_prob=shell0_dropout_prob,
        drop_e_ind=True,
    )
    edge_stats, pca4_edge, gdca_u, gdca_v, gdca_kf, gdca_kr, gdca_j = build_evo_v6_gauss_dca_edge_features_numpy(
        seq_len=base_rec.seq_len,
        nbr_idx=base_rec.nbr_idx,
        edge_mask=base_rec.edge_mask,
        col_active=col_active,
        gauss_dca_j_pairs=sample.gauss_dca_j_pairs,
        gdca_active=gdca_active,
        crop_start=crop_start,
        collect_arm_b_pairs=bool(model_cfg.use_gauss_dca_skip),
        use_blosum_pca4=bool(model_cfg.use_blosum_pca4_edge),
    )
    kwargs = {name: getattr(base_rec, name) for name in _EVO_V4_FIELD_NAMES}
    kwargs["gdca_u"] = gdca_u
    kwargs["gdca_v"] = gdca_v
    kwargs["gdca_k_fwd"] = gdca_kf
    kwargs["gdca_k_rev"] = gdca_kr
    kwargs["gdca_j"] = gdca_j
    kwargs["gauss_dca_edge_stats"] = edge_stats
    kwargs["blosum_pca4_edge"] = pca4_edge
    return EvoV6SampleRecord(**kwargs)


def collate_evo_v6_batch(items: list[EvoV6SampleRecord]) -> dict[str, Any]:
    """Collates `EvoV6SampleRecord`s into contiguous padded `[B, L_max, ...]` tensors."""
    batch = collate_evo_v4_batch(items)  # type: ignore[arg-type]
    bsz = len(items)
    l_max = max(it.seq_len for it in items)
    k = int(items[0].nbr_idx.shape[1])
    st = np.zeros((bsz, l_max, k, 4), dtype=np.float32)
    has_pca4 = any(it.blosum_pca4_edge is not None for it in items)
    pca = np.zeros((bsz, l_max, k, PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM), dtype=np.float32) if has_pca4 else None
    for b, it in enumerate(items):
        st[b, : it.seq_len] = it.gauss_dca_edge_stats
        if pca is not None and it.blosum_pca4_edge is not None:
            pca[b, : it.seq_len] = it.blosum_pca4_edge
    batch["gauss_dca_edge_stats"] = torch.from_numpy(st)
    if pca is not None:
        batch["blosum_pca4_edge"] = torch.from_numpy(pca)
    return batch


def collate_evo_v6_packed(items: list[EvoV6SampleRecord], *, pad_multiple: int = 256) -> dict[str, Any]:
    """WA-1 block-diagonal packed collator for `EvoV6SampleRecord`."""
    batch = collate_evo_v4_packed(items, pad_multiple=pad_multiple)  # type: ignore[arg-type]
    n_pad = int(batch["res_mask"].shape[0])
    k = int(items[0].nbr_idx.shape[1])
    st = np.zeros((n_pad, k, 4), dtype=np.float32)
    has_pca4 = any(it.blosum_pca4_edge is not None for it in items)
    pca = np.zeros((n_pad, k, PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM), dtype=np.float32) if has_pca4 else None
    offset = 0
    for it in items:
        l = it.seq_len
        st[offset : offset + l] = it.gauss_dca_edge_stats
        if pca is not None and it.blosum_pca4_edge is not None:
            pca[offset : offset + l] = it.blosum_pca4_edge
        offset += l
    batch["gauss_dca_edge_stats"] = torch.from_numpy(st)
    if pca is not None:
        batch["blosum_pca4_edge"] = torch.from_numpy(pca)
    return batch


def build_synthetic_evo_v6_sample(cfg_dict: dict[str, Any], *, seed: int = 2028) -> EvoV6SampleRecord:
    """Deterministic synthetic `218D` `EvoV6SampleRecord` (with active 4D & optional 16D PCA-4 edges)."""
    rng = np.random.default_rng(seed)
    seq_len = 24
    k = int(cfg_dict.get("k_neighbors", PVVEP07_EVO_DEFAULT_K_NEIGHBORS))
    use_pca4 = bool(cfg_dict.get("use_blosum_pca4_edge", False))
    nf = np.zeros((seq_len, PVVEP08_EVO_NODE_IN_DIM), dtype=np.float32)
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
    nf[:, 117:121] = rng.uniform(0.0, 0.3, size=(seq_len, 4)).astype(np.float32)
    nf[:, 121:125] = rng.uniform(-0.2, 0.2, size=(seq_len, 4)).astype(np.float32)
    nf[:, 125:129] = rng.uniform(-2.0, 0.5, size=(seq_len, 4)).astype(np.float32)
    nf[:, 129:149] = rng.uniform(0.0, 1.0, size=(seq_len, 20)).astype(np.float32)
    nf[:, 149:169] = rng.uniform(0.0, 1.0, size=(seq_len, 20)).astype(np.float32)
    nf[:, 169:189] = rng.normal(0.0, 0.8, size=(seq_len, 20)).astype(np.float32)
    nf[:, 189:209] = rng.normal(0.0, 0.8, size=(seq_len, 20)).astype(np.float32)
    # Clean 218D layout: gdca summary at [209..212), pos at [212..218)
    nf[:, EVO_V8_OFF_GAUSS_DCA_SUMMARY] = 1.0
    nf[:, EVO_V8_OFF_GAUSS_DCA_SUMMARY + 1] = 0.8
    nf[:, EVO_V8_OFF_GAUSS_DCA_SUMMARY + 2] = 0.4
    pos = np.arange(seq_len, dtype=np.float32)
    dist_c = np.float32(seq_len - 1) - pos
    nf[:, EVO_V8_OFF_POS + 0] = np.exp(-pos / 10.0)
    nf[:, EVO_V8_OFF_POS + 1] = np.exp(-pos / 40.0)
    nf[:, EVO_V8_OFF_POS + 2] = np.exp(-dist_c / 10.0)
    nf[:, EVO_V8_OFF_POS + 3] = np.exp(-dist_c / 40.0)
    nf[:, EVO_V8_OFF_POS + 4] = pos / np.float32(max(seq_len - 1, 1))
    nf[:, EVO_V8_OFF_POS + 5] = np.float32(math.log1p(seq_len) / 8.0)

    nbr_idx = np.zeros((seq_len, k), dtype=np.int32)
    edge_mask = np.zeros((seq_len, k), dtype=np.bool_)
    apc_mi_val = np.zeros((seq_len, k), dtype=np.float32)
    gdca_frob = np.zeros((seq_len, k), dtype=np.float32)
    is_local = np.zeros((seq_len, k), dtype=np.float32)
    edge_stats = np.zeros((seq_len, k, 4), dtype=np.float32)
    pca4_edge = (
        np.zeros((seq_len, k, PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM), dtype=np.float32) if use_pca4 else None
    )
    for i in range(seq_len):
        cands = [j for j in range(seq_len) if j != i][:k]
        for s_idx, j in enumerate(cands):
            nbr_idx[i, s_idx] = j
            edge_mask[i, s_idx] = True
            is_local[i, s_idx] = 1.0 if abs(j - i) <= 6 else 0.0
            apc_mi_val[i, s_idx] = 0.05 + 0.02 * ((i + j) % 5)
            gdca_frob[i, s_idx] = 0.1 + 0.03 * ((i * 3 + j) % 7)

    rev_slot = np.full((seq_len, k), -1, dtype=np.int32)
    for i in range(seq_len):
        for s_idx in range(k):
            if not edge_mask[i, s_idx]:
                continue
            j = int(nbr_idx[i, s_idx])
            for t_idx in range(k):
                if edge_mask[j, t_idx] and int(nbr_idx[j, t_idx]) == i:
                    rev_slot[i, s_idx] = t_idx
                    break

    gdca_u_l, gdca_v_l, gdca_kf_l, gdca_kr_l, gdca_j_l = [], [], [], [], []
    for i in range(seq_len):
        for s_idx in range(k):
            if not edge_mask[i, s_idx]:
                continue
            j = int(nbr_idx[i, s_idx])
            rev = int(rev_slot[i, s_idx])
            if i < j and rev >= 0 and ((i + j) % 3 == 0):
                raw_j = rng.normal(0.0, 0.25, size=(NUM_AA_CHANNELS, NUM_AA_CHANNELS)).astype(np.float64)
                raw_j -= raw_j.mean(axis=0, keepdims=True)
                raw_j -= raw_j.mean(axis=1, keepdims=True)
                jb = raw_j.astype(np.float32)
                st = compute_gauss_dca_j_edge_stats_single_numpy(jb)
                edge_stats[i, s_idx] = st
                edge_stats[j, rev] = st
                if pca4_edge is not None:
                    b_fwd = compute_blosum62_pca4_bilinear_single_numpy(jb)
                    b_rev = b_fwd.reshape(4, 4).T.reshape(16)
                    pca4_edge[i, s_idx] = b_fwd
                    pca4_edge[j, rev] = b_rev
                gdca_u_l.append(i)
                gdca_v_l.append(j)
                gdca_kf_l.append(s_idx)
                gdca_kr_l.append(rev)
                gdca_j_l.append(jb)

    aa_u8 = rng.integers(0, NUM_AA_CHANNELS, size=(seq_len,), dtype=np.uint8)
    deep_aa = rng.dirichlet(np.ones(NUM_AA_CHANNELS), size=seq_len).astype(np.float32)
    return EvoV6SampleRecord(
        accession="SYNTH_EVO_V6",
        stratum=0,
        aux_flags=0,
        has_msa=True,
        n_eff_full=128.0,
        seq_len=seq_len,
        node_feat=nf,
        nbr_idx=nbr_idx,
        edge_mask=edge_mask,
        rev_edge_slot=rev_slot,
        apc_mi_val=apc_mi_val,
        gauss_dca_frob=gdca_frob,
        is_local_seq=is_local,
        gdca_u=np.asarray(gdca_u_l, dtype=np.int32),
        gdca_v=np.asarray(gdca_v_l, dtype=np.int32),
        gdca_k_fwd=np.asarray(gdca_kf_l, dtype=np.int16),
        gdca_k_rev=np.asarray(gdca_kr_l, dtype=np.int16),
        gdca_j=np.stack(gdca_j_l, axis=0).astype(np.float32) if gdca_j_l else np.zeros((0, 20, 20), dtype=np.float32),
        aa_u8=aa_u8,
        homolog_aa_u8=rng.integers(0, NUM_AA_CHANNELS, size=(4, seq_len), dtype=np.uint8),
        homolog_valid=np.ones((4,), dtype=np.bool_),
        deep_aa_target=deep_aa,
        deep_msa_valid=np.ones((seq_len,), dtype=np.bool_),
        deep_t_jet=np.full((seq_len,), 0.5, dtype=np.float32),
        indel_hmm_trans=np.full((seq_len, NUM_INDEL_HMM_CHANNELS), 0.1, dtype=np.float32),
        indel_hmm_valid=np.full(seq_len, 0x0F, dtype=np.uint8),
        indel_ins_aa_u8=np.full((seq_len, NUM_AA_CHANNELS), 12, dtype=np.uint8),
        aux_site_flags=np.zeros((seq_len,), dtype=np.uint16),
        msa_col_masked=np.zeros(seq_len, dtype=np.bool_),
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
        blosum_pca4_edge=pca4_edge,
    )


# ============================================================================
# 3. PVVEP08 512 B Zero-OOF Wire Format (Bit-Exact Parity with Rust `pvvep08_format.rs`)
# ============================================================================

# Prefix [0..104): 8s 2I 6Q 2I 32s = 104 B
# S3D    [104..184): 16I 4f = 80 B
# Evo    [184..288): 18I 8f = 104 B
# Fusion [288..324): 3I 2B 2s 5f = 36 B
# Tail   [324..512): 188s = 188 B
_PVVEP08_HEADER_STRUCT = struct.Struct("<8s2I6Q2I32s16I4f18I8f3I2B2s5f188s")
assert _PVVEP08_HEADER_STRUCT.size == PVVEP08_HEADER_BYTES


def compute_pvvep08_header_crc32c(header_bytes: bytes) -> int:
    """508-byte CRC-32C over `header[0..68] || header[72..512]` matching Rust `compute_pvvep08_header_crc32c`."""
    if len(header_bytes) != PVVEP08_HEADER_BYTES:
        raise ValueError(f"Expected {PVVEP08_HEADER_BYTES} header bytes, got {len(header_bytes)}")
    return crc32c(header_bytes[:68] + header_bytes[72:])


@dataclass(frozen=True)
class Pvvep08Header:
    """Typed `PVVEP08` 512-byte zero-OOF wire header matching Rust `RawPvvep08Header` byte-for-byte."""

    magic: bytes
    version: int
    flags: int
    payload_offset: int
    payload_bytes: int
    s3d_payload_offset: int
    s3d_member_stride_bytes: int
    evo_payload_offset: int
    evo_member_stride_bytes: int
    payload_crc32c: int
    header_crc32c: int
    payload_sha256: bytes
    # Struct3dTowerV4 [104..184)
    num_members_3d: int
    s3d_hidden_dim: int
    s3d_msg_dim: int
    s3d_ffn_dim: int
    s3d_j_head_hidden: int
    s3d_global_ctx_bottleneck: int
    s3d_num_layers: int
    s3d_k_neighbors: int
    s3d_partner_k_neighbors: int
    s3d_max_partner_nodes: int
    s3d_num_rbf: int
    s3d_max_rel_pos: int
    s3d_node_in_dim: int
    s3d_edge_in_dim: int
    s3d_num_indel_hmm_channels: int
    s3d_aux_exported: int
    s3d_rbf_d_min: float
    s3d_rbf_d_max: float
    s3d_partner_cutoff_angstrom: float
    s3d_ln_eps: float
    # EvoTowerV6 [184..288)
    num_members_evo: int
    evo_hidden_dim: int
    evo_msg_dim: int
    evo_ffn_dim: int
    evo_j_head_hidden: int
    evo_global_ctx_bottleneck: int
    evo_num_layers: int
    evo_k_neighbors: int
    evo_node_in_dim: int
    evo_edge_in_dim: int
    evo_max_rel_pos: int
    evo_j_low_rank: int
    evo_hopfield_rank: int
    evo_pssm_skip_hidden: int
    evo_clade_skip_hidden: int
    evo_boltz_skip_hidden: int
    evo_gauss_dca_skip_hidden: int
    evo_aux_exported: int
    evo_ln_eps: float
    evo_pssm_skip_eps: float
    evo_pssm_skip_max_scale: float
    evo_clade_skip_max_scale: float
    evo_boltz_skip_max_scale: float
    evo_gauss_dca_skip_max_scale: float
    evo_ctmc_k: float
    evo_js_shrink_k: float
    # Zero-OOF Fusion & Indel [288..324)
    ensemble_combine_mode: int
    weight_dtype: int
    indel_reg_half_win: int
    fusion_mode: int
    evo_use_blosum_pca4_edge: int
    rms_eps: float
    rms_min_scale: float
    fusion_indel_phys3d_alpha: float
    s3d_potts_temp: float
    evo_potts_temp: float

    @property
    def has_struct3d(self) -> bool:
        return (self.flags & PVVEP07_FLAG_HAS_STRUCT3D) != 0

    @property
    def has_evo(self) -> bool:
        return (self.flags & PVVEP07_FLAG_HAS_EVO) != 0

    @property
    def evo_use_gauss_dca_skip(self) -> bool:
        return (self.flags & PVVEP07_FLAG_EVO_USE_GAUSS_DCA_SKIP) != 0

    @property
    def evo_blosum_pca4_enabled(self) -> bool:
        return int(self.evo_use_blosum_pca4_edge) != 0

    def pack(self) -> bytes:
        raw_zero = _PVVEP08_HEADER_STRUCT.pack(
            self.magic,
            self.version,
            self.flags,
            self.payload_offset,
            self.payload_bytes,
            self.s3d_payload_offset,
            self.s3d_member_stride_bytes,
            self.evo_payload_offset,
            self.evo_member_stride_bytes,
            self.payload_crc32c,
            0,
            self.payload_sha256,
            self.num_members_3d,
            self.s3d_hidden_dim,
            self.s3d_msg_dim,
            self.s3d_ffn_dim,
            self.s3d_j_head_hidden,
            self.s3d_global_ctx_bottleneck,
            self.s3d_num_layers,
            self.s3d_k_neighbors,
            self.s3d_partner_k_neighbors,
            self.s3d_max_partner_nodes,
            self.s3d_num_rbf,
            self.s3d_max_rel_pos,
            self.s3d_node_in_dim,
            self.s3d_edge_in_dim,
            self.s3d_num_indel_hmm_channels,
            self.s3d_aux_exported,
            float(self.s3d_rbf_d_min),
            float(self.s3d_rbf_d_max),
            float(self.s3d_partner_cutoff_angstrom),
            float(self.s3d_ln_eps),
            self.num_members_evo,
            self.evo_hidden_dim,
            self.evo_msg_dim,
            self.evo_ffn_dim,
            self.evo_j_head_hidden,
            self.evo_global_ctx_bottleneck,
            self.evo_num_layers,
            self.evo_k_neighbors,
            self.evo_node_in_dim,
            self.evo_edge_in_dim,
            self.evo_max_rel_pos,
            self.evo_j_low_rank,
            self.evo_hopfield_rank,
            self.evo_pssm_skip_hidden,
            self.evo_clade_skip_hidden,
            self.evo_boltz_skip_hidden,
            self.evo_gauss_dca_skip_hidden,
            self.evo_aux_exported,
            float(self.evo_ln_eps),
            float(self.evo_pssm_skip_eps),
            float(self.evo_pssm_skip_max_scale),
            float(self.evo_clade_skip_max_scale),
            float(self.evo_boltz_skip_max_scale),
            float(self.evo_gauss_dca_skip_max_scale),
            float(self.evo_ctmc_k),
            float(self.evo_js_shrink_k),
            self.ensemble_combine_mode,
            self.weight_dtype,
            self.indel_reg_half_win,
            int(self.fusion_mode),
            int(self.evo_use_blosum_pca4_edge),
            b"\x00\x00",
            float(self.rms_eps),
            float(self.rms_min_scale),
            float(self.fusion_indel_phys3d_alpha),
            float(self.s3d_potts_temp),
            float(self.evo_potts_temp),
            b"\x00" * PVVEP08_HEADER_RESERVED_BYTES,
        )
        hcrc = compute_pvvep08_header_crc32c(raw_zero)
        return raw_zero[:68] + struct.pack("<I", hcrc) + raw_zero[72:]

    @classmethod
    def unpack_checked(cls, data: bytes | memoryview) -> Pvvep08Header:
        if len(data) < PVVEP08_HEADER_BYTES:
            raise ValueError(f"PVVEP08 buffer too short: {len(data)} < {PVVEP08_HEADER_BYTES}")
        hb = bytes(data[:PVVEP08_HEADER_BYTES])
        vals = _PVVEP08_HEADER_STRUCT.unpack(hb)
        if vals[0] != PVVEP08_MAGIC:
            raise ValueError(f"Invalid PVVEP08 magic: {vals[0]!r}")
        if vals[1] != PVVEP08_VERSION:
            raise ValueError(f"Unsupported PVVEP08 version: {vals[1]}")
        if (vals[2] & ~PVVEP07_KNOWN_FLAGS_MASK) != 0:
            raise ValueError(f"Unknown PVVEP08 header flags: 0x{vals[2]:x}")
        actual_hcrc = compute_pvvep08_header_crc32c(hb)
        if actual_hcrc != vals[10]:
            raise ValueError(f"PVVEP08 header CRC32C mismatch: stored=0x{vals[10]:08x}, actual=0x{actual_hcrc:08x}")
        if vals[63] != b"\x00\x00" or any(b != 0 for b in vals[69]):
            raise ValueError("Non-zero config_pad or reserved tail bytes in PVVEP08 header")
        if vals[61] not in (0, 1):
            raise ValueError(f"Unsupported PVVEP08 fusion_mode: {vals[61]}")
        if vals[62] not in (0, 1):
            raise ValueError(f"Unsupported PVVEP08 evo_use_blosum_pca4_edge: {vals[62]}")
        return cls(
            magic=vals[0],
            version=vals[1],
            flags=vals[2],
            payload_offset=vals[3],
            payload_bytes=vals[4],
            s3d_payload_offset=vals[5],
            s3d_member_stride_bytes=vals[6],
            evo_payload_offset=vals[7],
            evo_member_stride_bytes=vals[8],
            payload_crc32c=vals[9],
            header_crc32c=vals[10],
            payload_sha256=vals[11],
            num_members_3d=vals[12],
            s3d_hidden_dim=vals[13],
            s3d_msg_dim=vals[14],
            s3d_ffn_dim=vals[15],
            s3d_j_head_hidden=vals[16],
            s3d_global_ctx_bottleneck=vals[17],
            s3d_num_layers=vals[18],
            s3d_k_neighbors=vals[19],
            s3d_partner_k_neighbors=vals[20],
            s3d_max_partner_nodes=vals[21],
            s3d_num_rbf=vals[22],
            s3d_max_rel_pos=vals[23],
            s3d_node_in_dim=vals[24],
            s3d_edge_in_dim=vals[25],
            s3d_num_indel_hmm_channels=vals[26],
            s3d_aux_exported=vals[27],
            s3d_rbf_d_min=vals[28],
            s3d_rbf_d_max=vals[29],
            s3d_partner_cutoff_angstrom=vals[30],
            s3d_ln_eps=vals[31],
            num_members_evo=vals[32],
            evo_hidden_dim=vals[33],
            evo_msg_dim=vals[34],
            evo_ffn_dim=vals[35],
            evo_j_head_hidden=vals[36],
            evo_global_ctx_bottleneck=vals[37],
            evo_num_layers=vals[38],
            evo_k_neighbors=vals[39],
            evo_node_in_dim=vals[40],
            evo_edge_in_dim=vals[41],
            evo_max_rel_pos=vals[42],
            evo_j_low_rank=vals[43],
            evo_hopfield_rank=vals[44],
            evo_pssm_skip_hidden=vals[45],
            evo_clade_skip_hidden=vals[46],
            evo_boltz_skip_hidden=vals[47],
            evo_gauss_dca_skip_hidden=vals[48],
            evo_aux_exported=vals[49],
            evo_ln_eps=vals[50],
            evo_pssm_skip_eps=vals[51],
            evo_pssm_skip_max_scale=vals[52],
            evo_clade_skip_max_scale=vals[53],
            evo_boltz_skip_max_scale=vals[54],
            evo_gauss_dca_skip_max_scale=vals[55],
            evo_ctmc_k=vals[56],
            evo_js_shrink_k=vals[57],
            ensemble_combine_mode=vals[58],
            weight_dtype=vals[59],
            indel_reg_half_win=vals[60],
            fusion_mode=vals[61],
            evo_use_blosum_pca4_edge=vals[62],
            rms_eps=vals[64],
            rms_min_scale=vals[65],
            fusion_indel_phys3d_alpha=vals[66],
            s3d_potts_temp=vals[67],
            evo_potts_temp=vals[68],
        )


class MmapPvvep08Model:
    """Zero-copy memory-mapped `PVVEP08` dual-tower model loader (zero PyTorch required)."""

    def _load_and_validate_members(self, mm: mmap.mmap, view: memoryview) -> None:
        from .export_pvvep import (
            _read_member_view,
            _tensor_specs_for_pvvep02_struct3d,
            _tensor_specs_for_pvvep07_evo,
            compute_member_layout,
        )

        self.header = Pvvep08Header.unpack_checked(view)
        hdr = self.header
        expected_size = hdr.payload_offset + hdr.payload_bytes
        if len(mm) != expected_size:
            raise ValueError(f"PVVEP08 size mismatch: actual={len(mm)}, expected={expected_size}")
        payload_mv = view[hdr.payload_offset : expected_size]
        try:
            actual_crc = crc32c(payload_mv)
            if actual_crc != hdr.payload_crc32c:
                raise ValueError("PVVEP08 payload CRC32C mismatch")
            if hashlib.sha256(payload_mv).digest() != hdr.payload_sha256:
                raise ValueError("PVVEP08 payload SHA-256 mismatch")
        finally:
            payload_mv.release()

        if hdr.has_struct3d:
            s3d_specs = _tensor_specs_for_pvvep02_struct3d(
                hidden_dim=hdr.s3d_hidden_dim,
                msg_dim=hdr.s3d_msg_dim,
                ffn_dim=hdr.s3d_ffn_dim,
                j_head_hidden=hdr.s3d_j_head_hidden,
                global_ctx_bottleneck=hdr.s3d_global_ctx_bottleneck,
                num_layers=hdr.s3d_num_layers,
                node_in_dim=hdr.s3d_node_in_dim,
                edge_in_dim=hdr.s3d_edge_in_dim,
                include_indel_hb_weights=True,
                include_phys_skip_weights=True,
            )
            _, stride = compute_member_layout(s3d_specs)
            if stride != hdr.s3d_member_stride_bytes:
                raise ValueError(f"PVVEP08 s3d stride mismatch: {stride} != {hdr.s3d_member_stride_bytes}")
            for m in range(hdr.num_members_3d):
                base = hdr.s3d_payload_offset + m * stride
                mv = _read_member_view(
                    mm,
                    view,
                    base,
                    stride,
                    s3d_specs,
                    self.path.name,
                    f"struct3d member {m}",
                )
                if bool(np.any(mv.tensors["indel_hb_weights"] < 0.0)):
                    raise ValueError(f"{self.path}: struct3d member {m} has negative indel_hb_weights")
                pw = mv.tensors["s3d_phys_skip_weights"]
                if bool(np.any(pw[:PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN] < 0.0)):
                    raise ValueError(f"{self.path}: struct3d member {m} has negative s3d_phys_skip_weights")
                if bool(np.any(pw[PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN:] != 0.0)):
                    raise ValueError(f"{self.path}: struct3d member {m} has non-zero s3d_phys_skip_weights padding")
                self.s3d_members.append(mv)

        if hdr.has_evo:
            evo_specs = _tensor_specs_for_pvvep07_evo(
                hidden_dim=hdr.evo_hidden_dim,
                msg_dim=hdr.evo_msg_dim,
                ffn_dim=hdr.evo_ffn_dim,
                j_head_hidden=hdr.evo_j_head_hidden,
                global_ctx_bottleneck=hdr.evo_global_ctx_bottleneck,
                num_layers=hdr.evo_num_layers,
                node_in_dim=hdr.evo_node_in_dim,
                edge_in_dim=hdr.evo_edge_in_dim,
                j_low_rank=hdr.evo_j_low_rank,
                hopfield_rank=hdr.evo_hopfield_rank,
                pssm_skip_hidden=hdr.evo_pssm_skip_hidden,
                clade_skip_hidden=hdr.evo_clade_skip_hidden,
                boltz_skip_hidden=hdr.evo_boltz_skip_hidden,
                boltz_gate_out_dim=PVVEP08_EVO_BOLTZ_GATE_OUT_DIM,
                use_gauss_dca_skip=hdr.evo_use_gauss_dca_skip,
                gauss_dca_skip_hidden=hdr.evo_gauss_dca_skip_hidden,
            )
            _, stride = compute_member_layout(evo_specs)
            if stride != hdr.evo_member_stride_bytes:
                raise ValueError(f"PVVEP08 evo stride mismatch: {stride} != {hdr.evo_member_stride_bytes}")
            for m in range(hdr.num_members_evo):
                base = hdr.evo_payload_offset + m * stride
                mv = _read_member_view(
                    mm,
                    view,
                    base,
                    stride,
                    evo_specs,
                    self.path.name,
                    f"evo member {m}",
                )
                self.evo_members.append(mv)

    def __init__(self, path: str | Path) -> None:
        from .export_pvvep import PvvepMemberView

        self.path = Path(path)
        self._fp = self.path.open("rb")
        self._mm: mmap.mmap | None = None
        self.s3d_members: list[PvvepMemberView] = []
        self.evo_members: list[PvvepMemberView] = []
        try:
            mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
            self._mm = mm
            view = memoryview(mm)
            try:
                self._load_and_validate_members(mm, view)
            finally:
                view.release()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self.s3d_members = []
        self.evo_members = []
        if getattr(self, "_fp", None) is not None:
            self._fp.close()
            self._fp = None  # type: ignore[assignment]
        if getattr(self, "_mm", None) is not None:
            try:
                self._mm.close()
            except BufferError:
                pass
            self._mm = None

    def __enter__(self) -> MmapPvvep08Model:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _compute_s3d_v4_phys_skip_numpy(
    *,
    base_node_feat: np.ndarray,  # [N_tot, 71]
    torsions_q: np.ndarray,  # [L_q, 9]
    coord_n_ca_c_o: np.ndarray,  # [N_tot, 4, 3]
    coord_mask: np.ndarray,  # [N_tot]
    query_len: int,
    nbr_idx: np.ndarray,  # [L_q, K_tot]
    edge_mask: np.ndarray,  # [L_q, K_tot]
    has_3d_edge: np.ndarray,  # [L_q, K_tot]
    rev_edge_slot: np.ndarray,  # [L_q, K_tot]
    same_chain: np.ndarray,  # [L_q, K_tot]
    k_q: int,
    phys_w: np.ndarray,  # [5+] float32
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy exact mirror of `Struct3dTowerV4` WT-free MJ Table 3 + DSSP/Pos-Phi-Gly skips."""
    cmask_q = np.asarray(coord_mask[:query_len], dtype=np.bool_)
    coords = np.asarray(coord_n_ca_c_o[:query_len], dtype=np.float32)
    n_xyz = coords[:, 0, :]
    ca_xyz = coords[:, 1, :]
    c_xyz = coords[:, 2, :]
    b_vec = ca_xyz - n_xyz
    c_vec = c_xyz - ca_xyz
    a_vec = np.cross(b_vec, c_vec)
    cb_q = (
        np.float32(-0.5827343) * a_vec
        + np.float32(0.5680283) * b_vec
        - np.float32(0.5406747) * c_vec
        + ca_xyz
    ).astype(np.float32)
    valid_3d_q = cmask_q & np.all(np.isfinite(cb_q), axis=-1)

    nbr_q = np.asarray(nbr_idx[:, :k_q], dtype=np.int64)
    em_q = np.asarray(edge_mask[:, :k_q], dtype=np.bool_) & (np.asarray(same_chain[:, :k_q], dtype=np.float32) > 0.5) & (nbr_q < query_len)
    rev_q = np.where(em_q, np.asarray(rev_edge_slot[:, :k_q], dtype=np.int64), -1)
    h3d_q = np.asarray(has_3d_edge[:, :k_q], dtype=np.bool_)

    a_ij = np.zeros((query_len, k_q), dtype=np.float32)
    for i in range(query_len):
        if not valid_3d_q[i]:
            continue
        for s in range(k_q):
            if not em_q[i, s] or not h3d_q[i, s]:
                continue
            r = int(rev_q[i, s])
            j = int(nbr_q[i, s])
            if r < 0 or r >= k_q or j < 0 or j >= query_len or abs(i - j) < 2:
                continue
            if not valid_3d_q[j] or not h3d_q[j, r]:
                continue
            d = cb_q[i] - cb_q[j]
            if float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) <= S3D_V4_CB_CUTOFF_SQ:
                a_ij[i, s] = 1.0

    deg_8a = a_ij.sum(axis=-1)
    base_q = np.asarray(base_node_feat[:query_len], dtype=np.float32)
    tor_q = np.asarray(torsions_q[:query_len], dtype=np.float32)
    is_helix = ((base_q[:, 1] > 0.5) & cmask_q).astype(np.float32)
    is_sheet = ((base_q[:, 2] > 0.5) & cmask_q).astype(np.float32)
    is_pos_phi = ((tor_q[:, 6] > 0.5) & (tor_q[:, 0] > S3D_V4_SIN_15_DEG) & cmask_q).astype(np.float32)

    lam = np.asarray(phys_w[:PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN], dtype=np.float32)
    h_phys = (
        (lam[0] * deg_8a)[:, None] * MJ_1BODY_R_MINUS_MU_F32[None, :]
        + (lam[2] * is_helix)[:, None] * HELIX_BASIS_KCAL_F32[None, :]
        + (lam[3] * is_sheet)[:, None] * SHEET_BASIS_KCAL_F32[None, :]
        + (lam[4] * is_pos_phi)[:, None] * POS_PHI_GLY_BASIS_KCAL_F32[None, :]
    ).astype(np.float32)
    j_phys = (lam[1] * a_ij)[:, :, None, None] * MJ_2BODY_J_DC_F32[None, None, :, :]
    return h_phys, j_phys.astype(np.float32)


def numpy_infer_pvvep08_struct3d(
    model: MmapPvvep08Model,
    *,
    base_node_feat: np.ndarray,
    coord_n_ca_c_o: np.ndarray,
    coord_mask: np.ndarray,
    torsion_pair_contig: np.ndarray,
    query_len: int,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    has_3d_edge: np.ndarray,
    rev_edge_slot: np.ndarray,
    same_chain: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy zero-PyTorch `PVVEP08` `Struct3dTowerV4` inference -> `(h_i, J_ij, indel_hmm, ins_aa)`."""
    from .export_pvvep import _infer_single_pvvep02_struct3d_member_numpy, compute_struct3d_v2_geom_numpy

    hdr = model.header
    if not hdr.has_struct3d:
        raise ValueError("PVVEP08 binary does not contain a Struct3dTowerV4 tower")
    bnf = np.asarray(base_node_feat, dtype=np.float32)
    torsions, edge_in = compute_struct3d_v2_geom_numpy(
        coord_n_ca_c_o=coord_n_ca_c_o,
        coord_mask=coord_mask,
        torsion_pair_contig=torsion_pair_contig,
        nbr_idx=nbr_idx,
        edge_mask=edge_mask,
        has_3d_edge=has_3d_edge,
        rev_edge_slot=rev_edge_slot,
        same_chain=same_chain,
        num_rbf=hdr.s3d_num_rbf,
        max_rel_pos=hdr.s3d_max_rel_pos,
        rbf_d_min=hdr.s3d_rbf_d_min,
        rbf_d_max=hdr.s3d_rbf_d_max,
    )
    node_in = np.concatenate([bnf, torsions], axis=-1).astype(np.float32)
    n_m = len(model.s3d_members)
    h_acc = None
    j_acc = None
    hmm_acc = None
    ins_acc = None
    inv_m = 1.0 / float(n_m)
    for member in model.s3d_members:
        hm, jm, hmmm, insm = _infer_single_pvvep02_struct3d_member_numpy(
            member,  # type: ignore[arg-type]
            hdr,  # type: ignore[arg-type]
            node_in=node_in,
            edge_in=edge_in,
            query_len=query_len,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            rev_edge_slot=rev_edge_slot,
            same_chain=same_chain,
        )
        h_phys, j_phys = _compute_s3d_v4_phys_skip_numpy(
            base_node_feat=bnf,
            torsions_q=torsions[:query_len],
            coord_n_ca_c_o=coord_n_ca_c_o,
            coord_mask=coord_mask,
            query_len=query_len,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            has_3d_edge=has_3d_edge,
            rev_edge_slot=rev_edge_slot,
            same_chain=same_chain,
            k_q=hdr.s3d_k_neighbors,
            phys_w=member.tensors["s3d_phys_skip_weights"],
        )
        hm = (hm + h_phys).astype(np.float32)
        jm = (jm + j_phys).astype(np.float32)
        if h_acc is None:
            h_acc = hm.astype(np.float64) * inv_m
            j_acc = jm.astype(np.float64) * inv_m
            hmm_acc = hmmm.astype(np.float64) * inv_m
            ins_acc = insm.astype(np.float64) * inv_m
        else:
            assert j_acc is not None and hmm_acc is not None and ins_acc is not None
            h_acc += hm.astype(np.float64) * inv_m
            j_acc += jm.astype(np.float64) * inv_m
            hmm_acc += hmmm.astype(np.float64) * inv_m
            ins_acc += insm.astype(np.float64) * inv_m
    assert h_acc is not None and j_acc is not None and hmm_acc is not None and ins_acc is not None
    return (
        h_acc.astype(np.float32),
        j_acc.astype(np.float32),
        hmm_acc.astype(np.float32),
        ins_acc.astype(np.float32),
    )


def numpy_infer_pvvep08_evo(
    model: MmapPvvep08Model,
    *,
    node_feat: np.ndarray,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    rev_edge_slot: np.ndarray,
    apc_mi_val: np.ndarray,
    gauss_dca_frob: np.ndarray,
    is_local_seq: np.ndarray,
    gauss_dca_edge_stats: np.ndarray | None = None,
    blosum_pca4_edge: np.ndarray | None = None,
    gdca_u: np.ndarray | None = None,
    gdca_v: np.ndarray | None = None,
    gdca_k_fwd: np.ndarray | None = None,
    gdca_k_rev: np.ndarray | None = None,
    gdca_j: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy zero-PyTorch `PVVEP08` `EvoTowerV6` inference -> `(h_i, J_ij, hop_w, hop_gamma_eff, indel_hmm, ins_aa)`."""
    from .export_pvvep import _infer_single_pvvep07_evo_member_numpy

    hdr = model.header
    if not hdr.has_evo:
        raise ValueError("PVVEP08 binary does not contain an EvoTowerV6 tower")
    n_m = len(model.evo_members)
    if n_m == 1:
        return _infer_single_pvvep07_evo_member_numpy(
            model.evo_members[0],
            hdr,  # type: ignore[arg-type]
            node_feat=node_feat,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            rev_edge_slot=rev_edge_slot,
            apc_mi_val=apc_mi_val,
            gauss_dca_frob=gauss_dca_frob,
            is_local_seq=is_local_seq,
            gauss_dca_edge_stats=gauss_dca_edge_stats,
            blosum_pca4_edge=blosum_pca4_edge,
            gdca_u=gdca_u,
            gdca_v=gdca_v,
            gdca_k_fwd=gdca_k_fwd,
            gdca_k_rev=gdca_k_rev,
            gdca_j=gdca_j,
        )
    h_acc = None
    j_acc = None
    hmm_acc = None
    ins_acc = None
    hop_w_list: list[np.ndarray] = []
    hop_g_list: list[np.ndarray] = []
    inv_m = 1.0 / float(n_m)
    for member in model.evo_members:
        hm, jm, hw, hg, hmmm, insm = _infer_single_pvvep07_evo_member_numpy(
            member,
            hdr,  # type: ignore[arg-type]
            node_feat=node_feat,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            rev_edge_slot=rev_edge_slot,
            apc_mi_val=apc_mi_val,
            gauss_dca_frob=gauss_dca_frob,
            is_local_seq=is_local_seq,
            gauss_dca_edge_stats=gauss_dca_edge_stats,
            blosum_pca4_edge=blosum_pca4_edge,
            gdca_u=gdca_u,
            gdca_v=gdca_v,
            gdca_k_fwd=gdca_k_fwd,
            gdca_k_rev=gdca_k_rev,
            gdca_j=gdca_j,
        )
        hop_w_list.append(hw)
        hop_g_list.append((hg.astype(np.float64) * inv_m).astype(np.float32))
        if h_acc is None:
            h_acc = hm.astype(np.float64) * inv_m
            j_acc = jm.astype(np.float64) * inv_m
            hmm_acc = hmmm.astype(np.float64) * inv_m
            ins_acc = insm.astype(np.float64) * inv_m
        else:
            assert j_acc is not None and hmm_acc is not None and ins_acc is not None
            h_acc += hm.astype(np.float64) * inv_m
            j_acc += jm.astype(np.float64) * inv_m
            hmm_acc += hmmm.astype(np.float64) * inv_m
            ins_acc += insm.astype(np.float64) * inv_m
    assert h_acc is not None and j_acc is not None and hmm_acc is not None and ins_acc is not None
    return (
        h_acc.astype(np.float32),
        j_acc.astype(np.float32),
        np.concatenate(hop_w_list, axis=-1).astype(np.float32),
        np.concatenate(hop_g_list, axis=0).astype(np.float32),
        hmm_acc.astype(np.float32),
        ins_acc.astype(np.float32),
    )


# ============================================================================
# 4. 2-Pass 0-Parameter Analytical Convex LoP Fusion (`D3-eq` & `D4-div-k1`)
# ============================================================================


def compute_shannon_info_gain_site_numpy(cond_row: np.ndarray, temp: float) -> float:
    """Exact fp64 Shannon information gain `I = max(0, ln(20) - H(softmax(cond / T)))`."""
    t_eff = float(temp) if (math.isfinite(float(temp)) and float(temp) > 0.0) else 1.0
    row = np.asarray(cond_row, dtype=np.float64)
    if not bool(np.all(np.isfinite(row))):
        return 0.0
    scaled = row / t_eff
    m = float(np.max(scaled))
    ex = np.exp(scaled - m)
    z = float(np.sum(ex))
    if not (math.isfinite(z) and z > 0.0):
        return 0.0
    p = ex / z
    ent = -float(np.sum(np.where(p > 0.0, p * np.log(np.maximum(p, 1.0e-300)), 0.0)))
    return max(0.0, _LN_20_F64 - ent)


def compute_d4_div_k1_laplace_factor_numpy(shell_log1p_neff: np.ndarray | list[float] | tuple[float, ...]) -> float:
    """Canonical Laplace `k = 1` molecular-clock coverage `N_eff_div / (N_eff_div + 1)` with `[0, 12]` clamping."""
    n_eff_div = 0.0
    for s, d_s in enumerate(PVVEP08_DIV_SHELL_WEIGHTS):
        raw = float(shell_log1p_neff[s]) if s < len(shell_log1p_neff) else 0.0
        clamped = min(max(raw, 0.0), 12.0) if math.isfinite(raw) else (12.0 if raw > 0.0 else 0.0)
        n_eff_div += d_s * math.expm1(clamped)
    if math.isfinite(n_eff_div) and n_eff_div > 0.0:
        return n_eff_div / (n_eff_div + 1.0)
    return 0.0


def compute_convex_lop_weights_site_numpy(c_3d: float, m_evo: float, info_3d: float, info_evo: float) -> tuple[float, float]:
    """Exact mirror of Rust `pvvep08_fusion::compute_convex_lop_weights_site`."""
    c = min(max(float(c_3d), 0.0), 1.0) if math.isfinite(float(c_3d)) else 0.0
    m = min(max(float(m_evo), 0.0), 1.0) if math.isfinite(float(m_evo)) else 0.0
    cap = max(c, m)
    if cap <= 0.0:
        return 0.0, 0.0
    i3 = max(float(info_3d), 0.0) if math.isfinite(float(info_3d)) else 0.0
    ie = max(float(info_evo), 0.0) if math.isfinite(float(info_evo)) else 0.0
    u3 = c * i3
    ue = m * ie
    denom = u3 + ue
    if denom > 0.0:
        return float(np.float32(cap * (u3 / denom))), float(np.float32(cap * (ue / denom)))
    cm_sum = c + m
    if cm_sum > 0.0:
        return float(np.float32(cap * (c / cm_sum))), float(np.float32(cap * (m / cm_sum)))
    return 0.0, 0.0


def numpy_pvvep08_fuse_towers(
    *,
    s3d_out: dict[str, Any] | None,
    evo_out: dict[str, Any] | None,
    wt_aa: np.ndarray,
    c_3d: np.ndarray,
    has_msa_col: np.ndarray | None,
    tier_neff: float,
    shell_log1p_neff: np.ndarray | list[float] | tuple[float, ...] | None = None,
    fusion_mode: int = int(Pvvep08FusionMode.EQUAL_CONVEX_LOP),
    s3d_potts_temp: float = PVVEP07_DEFAULT_POTTS_TEMP,
    evo_potts_temp: float = PVVEP07_DEFAULT_POTTS_TEMP,
    rms_eps: float = PVVEP07_DEFAULT_RMS_EPS,
    rms_min_scale: float = PVVEP07_DEFAULT_RMS_MIN_SCALE,
) -> dict[str, Any]:
    """Exact 2-pass 0-parameter analytical Convex LoP fusion matching Rust `pvvep08_fusion::fuse_pvvep08_towers`."""
    wt = np.asarray(wt_aa, dtype=np.int64)
    seq_len = int(len(wt))
    c3 = np.asarray(c_3d, dtype=np.float32) if s3d_out is not None else np.zeros((seq_len,), dtype=np.float32)

    m_evo = np.zeros((seq_len,), dtype=np.float32)
    if evo_out is not None and has_msa_col is not None and math.isfinite(float(tier_neff)) and float(tier_neff) > 0.0:
        hmc = np.asarray(has_msa_col, dtype=np.bool_)
        if int(fusion_mode) == int(Pvvep08FusionMode.EQUAL_CONVEX_LOP):
            prot_factor = np.float32(1.0)
        else:
            sh_arr = shell_log1p_neff if shell_log1p_neff is not None else (0.0,) * NUM_PHYLO_SHELLS_V4
            prot_factor = np.float32(compute_d4_div_k1_laplace_factor_numpy(sh_arr))
        m_evo = np.where(hmc, prot_factor, np.float32(0.0)).astype(np.float32)

    # Pass 1: unweighted conditional logits
    s3d_cond_raw = None
    if s3d_out is not None:
        s3d_cond_raw, _ = _numpy_tower_cond_and_single_de(
            s3d_out["h_i"], s3d_out["j_ij"], s3d_out["nbr_idx"], s3d_out["edge_mask"], wt
        )
    evo_cond_raw = None
    if evo_out is not None:
        evo_cond_raw, _ = _numpy_tower_cond_and_single_de(
            evo_out["h_i"], evo_out["j_ij"],
            evo_out["nbr_idx"], evo_out["edge_mask"], wt,
            hopfield_w=evo_out.get("hopfield_w"), hopfield_gamma_eff=evo_out.get("hopfield_gamma_eff"),
        )

    t3 = float(s3d_potts_temp) if (math.isfinite(float(s3d_potts_temp)) and float(s3d_potts_temp) > 0.0) else 1.0
    te = float(evo_potts_temp) if (math.isfinite(float(evo_potts_temp)) and float(evo_potts_temp) > 0.0) else 1.0

    alpha_3d = np.zeros((seq_len,), dtype=np.float32)
    beta_evo = np.zeros((seq_len,), dtype=np.float32)
    for i in range(seq_len):
        ci = float(c3[i])
        mi = float(m_evo[i])
        if int(fusion_mode) == int(Pvvep08FusionMode.EQUAL_CONVEX_LOP):
            i3 = 1.0 if ci > 0.0 else 0.0
            ie = 1.0 if mi > 0.0 else 0.0
        else:
            i3 = compute_shannon_info_gain_site_numpy(s3d_cond_raw[i], t3) if (ci > 0.0 and s3d_cond_raw is not None) else 0.0
            ie = compute_shannon_info_gain_site_numpy(evo_cond_raw[i], te) if (mi > 0.0 and evo_cond_raw is not None) else 0.0
        a_i, b_i = compute_convex_lop_weights_site_numpy(ci, mi, i3, ie)
        alpha_3d[i] = np.float32(a_i)
        beta_evo[i] = np.float32(b_i)

    # Pass 2: exact sqrt(w_i w_j) weighted conditional logits in fp64
    s3d_cond_w = None
    if s3d_out is not None:
        s3d_cond_w = compute_pvvep08_tower_cond_w_numpy(
            s3d_out["h_i"], s3d_out["j_ij"], s3d_out["nbr_idx"], s3d_out["edge_mask"], wt, alpha_3d
        )
    evo_cond_w = None
    if evo_out is not None:
        evo_cond_w = compute_pvvep08_tower_cond_w_numpy(
            evo_out["h_i"], evo_out["j_ij"], evo_out["nbr_idx"], evo_out["edge_mask"], wt, beta_evo,
            hopfield_w=evo_out.get("hopfield_w"), hopfield_gamma_eff=evo_out.get("hopfield_gamma_eff"),
        )

    cond_fused_nats = np.zeros((seq_len, NUM_AA_CHANNELS), dtype=np.float64)
    if s3d_cond_w is not None:
        cond_fused_nats += s3d_cond_w / t3
    if evo_cond_w is not None:
        cond_fused_nats += evo_cond_w / te

    fused_single_de_nats = np.zeros((seq_len, NUM_AA_CHANNELS), dtype=np.float64)
    for i in range(seq_len):
        wi = int(wt[i])
        if 0 <= wi < NUM_AA_CHANNELS:
            fused_single_de_nats[i] = cond_fused_nats[i] - cond_fused_nats[i, wi]

    # SSOT sigma_fused_nats() over row-centered cond_fused_nats weighted by max(c_3d, m_evo)
    cov_w = np.maximum(c3.astype(np.float64), m_evo.astype(np.float64))
    centered = cond_fused_nats - cond_fused_nats.mean(axis=-1, keepdims=True)
    row_var = np.mean(centered * centered, axis=-1)
    w_sum = float(np.sum(np.where(cov_w > 0.0, cov_w, 0.0)))
    if w_sum > 0.0:
        w_var = float(np.sum(np.where(cov_w > 0.0, cov_w * row_var, 0.0))) / w_sum
        sigma_fused_nats = max(math.sqrt(w_var + float(rms_eps)), float(rms_min_scale))
    else:
        sigma_fused_nats = max(float(rms_min_scale), 1.0e-3)

    return {
        "seq_len": seq_len,
        "fusion_mode": int(fusion_mode),
        "c_3d": c3,
        "m_evo": m_evo,
        "alpha_3d": alpha_3d,
        "beta_evo": beta_evo,
        "s3d_potts_temp": t3,
        "evo_potts_temp": te,
        "s3d_cond_raw": s3d_cond_raw,
        "evo_cond_raw": evo_cond_raw,
        "s3d_cond_w": s3d_cond_w,
        "evo_cond_w": evo_cond_w,
        "cond_fused_nats": cond_fused_nats,
        "fused_single_de_nats": fused_single_de_nats,
        "sigma_fused_nats": sigma_fused_nats,
    }


# ============================================================================
# 5. PVVEP08 Binary Exporter & PyTorch <-> NumPy Parity Verification
# ============================================================================


def _parse_pvvep08_fusion_mode(raw: int | str | Pvvep08FusionMode) -> int:
    if isinstance(raw, Pvvep08FusionMode):
        return int(raw)
    if isinstance(raw, int):
        if raw in (0, 1):
            return raw
        raise ValueError(f"Unsupported PVVEP08 fusion_mode int: {raw}")
    s = str(raw).strip().lower()
    if s in ("0", "d3_eq", "d3-eq", "equal", "equal_convex_lop"):
        return int(Pvvep08FusionMode.EQUAL_CONVEX_LOP)
    if s in ("1", "d4_div_k1", "d4-div-k1", "shannon", "shannon_div_k1_convex_lop"):
        return int(Pvvep08FusionMode.SHANNON_DIV_K1_CONVEX_LOP)
    raise ValueError(f"Unsupported PVVEP08 fusion_mode: {raw!r} (expected d3_eq | d4_div_k1)")


def _verify_pvvep08_parity(
    *,
    bin_path: Path,
    s3d_ref_cfg: dict[str, Any] | None,
    s3d_raw_sds: list[dict[str, np.ndarray]],
    evo_ref_cfg: dict[str, Any] | None,
    evo_raw_sds: list[dict[str, np.ndarray]],
    verify_struct3d_samples: list[Any] | None,
    verify_evo_samples: list[Any] | None,
    parity_tol: float,
    drop_hopfield: bool = False,
) -> dict[str, Any]:
    from .export_pvvep import _build_synthetic_pvvep02_struct3d_sample
    from .model_v2 import collate_struct3d_v2_batch

    report: dict[str, Any] = {}
    with MmapPvvep08Model(bin_path) as mmap_m:
        if s3d_ref_cfg is not None and s3d_raw_sds:
            s3d_cfg = Struct3dTowerV4Config.from_dict(s3d_ref_cfg)
            samples = verify_struct3d_samples or [_build_synthetic_pvvep02_struct3d_sample(s3d_ref_cfg)]
            pt_models: list[Struct3dTowerV4] = []
            for sd in s3d_raw_sds:
                m = Struct3dTowerV4(s3d_cfg)
                m.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in sd.items()}, strict=False)
                m.eval()
                pt_models.append(m)
            max_h = max_j = max_hmm = max_ins = 0.0
            for smp in samples:
                batch = collate_struct3d_v2_batch([smp])
                with torch.no_grad():
                    outs = [m(batch, return_aux=False) for m in pt_models]
                l_q = int(smp.query_len)
                h_pt = np.mean([o.h_i[0, :l_q].cpu().numpy() for o in outs], axis=0)
                j_pt = np.mean([o.J_ij[0, :l_q].cpu().numpy() for o in outs], axis=0)
                hmm_pt = np.mean([o.indel_hmm_logits[0, :l_q].cpu().numpy() for o in outs], axis=0)
                ins_pt = np.mean([o.ins_aa_logits[0, :l_q].cpu().numpy() for o in outs], axis=0)
                h_np, j_np, hmm_np, ins_np = numpy_infer_pvvep08_struct3d(
                    mmap_m,
                    base_node_feat=smp.base_node_feat,
                    coord_n_ca_c_o=smp.coord_n_ca_c_o,
                    coord_mask=smp.coord_mask,
                    torsion_pair_contig=smp.torsion_pair_contig,
                    query_len=l_q,
                    nbr_idx=smp.nbr_idx,
                    edge_mask=smp.edge_mask,
                    has_3d_edge=smp.has_3d_edge,
                    rev_edge_slot=smp.rev_edge_slot,
                    same_chain=smp.same_chain,
                )
                max_h = max(max_h, float(np.max(np.abs(h_pt - h_np))))
                max_j = max(max_j, float(np.max(np.abs(j_pt - j_np))))
                max_hmm = max(max_hmm, float(np.max(np.abs(hmm_pt - hmm_np))))
                max_ins = max(max_ins, float(np.max(np.abs(ins_pt - ins_np))))
            report["struct3d_v4"] = {
                "max_abs_h_diff": max_h,
                "max_abs_j_diff": max_j,
                "max_abs_indel_hmm_diff": max_hmm,
                "max_abs_ins_aa_diff": max_ins,
            }
            if max(max_h, max_j, max_hmm, max_ins) > parity_tol:
                raise AssertionError(f"PVVEP08 Struct3dTowerV4 parity exceeded {parity_tol}: {report['struct3d_v4']}")

        if evo_ref_cfg is not None and evo_raw_sds:
            evo_cfg = EvoTowerV6Config.from_dict(evo_ref_cfg)
            samples_e = verify_evo_samples or [build_synthetic_evo_v6_sample(evo_ref_cfg)]
            pt_evo: list[EvoTowerV6] = []
            for sd in evo_raw_sds:
                m_e = EvoTowerV6(evo_cfg)
                m_e.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in sd.items()}, strict=False)
                m_e.eval()
                pt_evo.append(m_e)
            max_h = max_j = max_hop = max_hop_g = max_hmm = max_ins = 0.0
            for smp in samples_e:
                batch = collate_evo_v6_batch([smp])
                with torch.no_grad():
                    outs = [m(batch, return_aux=False, materialize_dense_j=True) for m in pt_evo]
                l_e = int(smp.seq_len)
                h_pt = np.mean([o.h_i[0, :l_e].cpu().numpy() for o in outs], axis=0)
                j_pt = np.mean([o.J_ij[0, :l_e].cpu().numpy() for o in outs], axis=0)
                hmm_pt = np.mean([o.indel_hmm_logits[0, :l_e].cpu().numpy() for o in outs], axis=0)
                ins_pt = np.mean([o.ins_aa_logits[0, :l_e].cpu().numpy() for o in outs], axis=0)
                hop_w_pt = np.concatenate([o.hopfield_w[0, :l_e].cpu().numpy() for o in outs if o.hopfield_w is not None], axis=-1)
                h_np, j_np, hop_w_np, hop_g_np, hmm_np, ins_np = numpy_infer_pvvep08_evo(
                    mmap_m,
                    node_feat=smp.node_feat,
                    nbr_idx=smp.nbr_idx,
                    edge_mask=smp.edge_mask,
                    rev_edge_slot=smp.rev_edge_slot,
                    apc_mi_val=smp.apc_mi_val,
                    gauss_dca_frob=smp.gauss_dca_frob,
                    is_local_seq=smp.is_local_seq,
                    gauss_dca_edge_stats=smp.gauss_dca_edge_stats,
                    blosum_pca4_edge=smp.blosum_pca4_edge,
                    gdca_u=smp.gdca_u,
                    gdca_v=smp.gdca_v,
                    gdca_k_fwd=smp.gdca_k_fwd,
                    gdca_k_rev=smp.gdca_k_rev,
                    gdca_j=smp.gdca_j,
                )
                if drop_hopfield:
                    hop_g_expected = np.zeros_like(hop_g_np)
                else:
                    inv_e = 1.0 / float(len(outs))
                    hop_g_expected = np.concatenate(
                        [o.hopfield_gamma_eff.cpu().numpy() * inv_e for o in outs if o.hopfield_gamma_eff is not None],
                        axis=-1,
                    )
                max_h = max(max_h, float(np.max(np.abs(h_pt - h_np))))
                max_j = max(max_j, float(np.max(np.abs(j_pt - j_np))))
                max_hop = max(max_hop, float(np.max(np.abs(hop_w_pt - hop_w_np))))
                max_hop_g = max(max_hop_g, float(np.max(np.abs(hop_g_expected - hop_g_np))))
                max_hmm = max(max_hmm, float(np.max(np.abs(hmm_pt - hmm_np))))
                max_ins = max(max_ins, float(np.max(np.abs(ins_pt - ins_np))))
            report["evo_v6"] = {
                "max_abs_h_diff": max_h,
                "max_abs_j_diff": max_j,
                "max_abs_hopfield_w_diff": max_hop,
                "max_abs_hopfield_gamma_diff": max_hop_g,
                "max_abs_indel_hmm_diff": max_hmm,
                "max_abs_ins_aa_diff": max_ins,
            }
            if max(max_h, max_j, max_hop, max_hop_g, max_hmm, max_ins) > parity_tol:
                raise AssertionError(f"PVVEP08 EvoTowerV6 parity exceeded {parity_tol}: {report['evo_v6']}")
    return report


def export_pvvep08_binary(
    *,
    struct3d_checkpoints: list[str | Path] | None = None,
    evo_checkpoints: list[str | Path] | None = None,
    out_path: str | Path,
    fusion_mode: int | str | Pvvep08FusionMode = Pvvep08FusionMode.EQUAL_CONVEX_LOP,
    indel_reg_half_win: int = PVVEP07_DEFAULT_INDEL_REG_HALF_WIN,
    rms_eps: float = PVVEP07_DEFAULT_RMS_EPS,
    rms_min_scale: float = PVVEP07_DEFAULT_RMS_MIN_SCALE,
    fusion_indel_phys3d_alpha: float = PVVEP08_DEFAULT_FUSION_INDEL_PHYS3D_ALPHA,
    s3d_potts_temp: float = PVVEP07_DEFAULT_POTTS_TEMP,
    evo_potts_temp: float = PVVEP07_DEFAULT_POTTS_TEMP,
    drop_hopfield: bool = False,
    use_raw_weights: bool = False,
    verify_struct3d_samples: list[Any] | None = None,
    verify_evo_samples: list[Any] | None = None,
    auto_synthetic_verify: bool = True,
    out_meta_json: str | Path | None = None,
    parity_tol: float = 5.0e-5,
    max_file_bytes: int = PVVEP07_MAX_FILE_BYTES,
    model_license: str = "CC-BY-NC-4.0",
) -> dict[str, Any]:
    """Exports 64B-aligned zero-OOF `PVVEP08` (`Struct3dTowerV4` + `EvoTowerV6`, 0 aux heads)."""
    from .export_pvvep import (
        _pack_member_into_payload,
        _prepare_evo_v4_export_state_dict,
        _tensor_specs_for_pvvep02_struct3d,
        _tensor_specs_for_pvvep07_evo,
        compute_member_layout,
        load_checkpoint_weights_for_export,
    )

    s3d_paths = [Path(p) for p in (struct3d_checkpoints or ())]
    evo_paths = [Path(p) for p in (evo_checkpoints or ())]
    if not s3d_paths and not evo_paths:
        raise ValueError("export_pvvep08_binary requires at least one struct3d or evo checkpoint")
    if len(s3d_paths) > PVVEP07_MAX_MEMBERS or len(evo_paths) > PVVEP07_MAX_MEMBERS:
        raise ValueError(f"PVVEP08 supports at most {PVVEP07_MAX_MEMBERS} members per tower")
    if not (0.0 < float(s3d_potts_temp) <= PVVEP07_MAX_POTTS_TEMP):
        raise ValueError(f"Invalid s3d_potts_temp: {s3d_potts_temp}")
    if not (0.0 < float(evo_potts_temp) <= PVVEP07_MAX_POTTS_TEMP):
        raise ValueError(f"Invalid evo_potts_temp: {evo_potts_temp}")

    fusion_mode_u8 = _parse_pvvep08_fusion_mode(fusion_mode)
    flags = 0
    payload = bytearray()

    s3d_ref_cfg: dict[str, Any] | None = None
    s3d_raw_sds: list[dict[str, np.ndarray]] = []
    s3d_payload_offset = 0
    s3d_stride = 0
    if s3d_paths:
        flags |= PVVEP07_FLAG_HAS_STRUCT3D
        for idx, p in enumerate(s3d_paths):
            cfg, sd = load_checkpoint_weights_for_export(
                p, use_raw_weights=use_raw_weights, expected_arch=STRUCT3D_V4_MODEL_ARCH
            )
            if s3d_ref_cfg is None:
                s3d_ref_cfg = cfg
            else:
                for k in (
                    "hidden_dim", "msg_dim", "ffn_dim", "j_head_hidden", "global_ctx_bottleneck",
                    "num_layers", "k_neighbors", "partner_k_neighbors", "max_partner_nodes", "num_rbf", "max_rel_pos",
                ):
                    if int(cfg[k]) != int(s3d_ref_cfg[k]):
                        raise ValueError(f"Struct3dV4 member {idx} mismatch on {k}")
            s3d_raw_sds.append(sd)
        assert s3d_ref_cfg is not None
        s3d_edge_in = compute_pvvep07_struct3d_edge_in_dim(int(s3d_ref_cfg["num_rbf"]), int(s3d_ref_cfg["max_rel_pos"]))
        s3d_specs = _tensor_specs_for_pvvep02_struct3d(
            hidden_dim=int(s3d_ref_cfg["hidden_dim"]),
            msg_dim=int(s3d_ref_cfg["msg_dim"]),
            ffn_dim=int(s3d_ref_cfg["ffn_dim"]),
            j_head_hidden=int(s3d_ref_cfg["j_head_hidden"]),
            global_ctx_bottleneck=int(s3d_ref_cfg["global_ctx_bottleneck"]),
            num_layers=int(s3d_ref_cfg["num_layers"]),
            node_in_dim=PVVEP07_STRUCT3D_NODE_IN_DIM,
            edge_in_dim=s3d_edge_in,
            include_indel_hb_weights=True,
            include_phys_skip_weights=True,
        )
        _, s3d_stride = compute_member_layout(s3d_specs)
        s3d_payload_offset = PVVEP08_HEADER_BYTES + len(payload)
        for idx, sd in enumerate(s3d_raw_sds):
            sd_exp = dict(sd)
            if "indel_hb_weight_raw" in sd_exp:
                sd_exp["indel_hb_weights"] = _softplus_np_f32(np.asarray(sd_exp.pop("indel_hb_weight_raw")).reshape(2))
            elif "indel_hb_weights" in sd_exp:
                sd_exp["indel_hb_weights"] = np.asarray(sd_exp["indel_hb_weights"], dtype=np.float32).reshape(2)
            else:
                raise ValueError(f"s3d_v4[{idx}]: missing indel_hb_weight_raw / indel_hb_weights")
            if "phys_skip_weight_raw" in sd_exp:
                active5 = _softplus_np_f32(
                    np.asarray(sd_exp.pop("phys_skip_weight_raw")).reshape(PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN)
                )
                slab16 = np.zeros((PVVEP08_S3D_PHYS_SKIP_SLAB_FLOATS,), dtype=np.float32)
                slab16[:PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN] = active5
                sd_exp["s3d_phys_skip_weights"] = slab16
            elif "s3d_phys_skip_weights" in sd_exp:
                slab = np.asarray(sd_exp["s3d_phys_skip_weights"], dtype=np.float32).reshape(
                    PVVEP08_S3D_PHYS_SKIP_SLAB_FLOATS
                )
                if not bool(np.all(slab[PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN:] == 0.0)):
                    raise ValueError(f"s3d_v4[{idx}]: non-zero reserved tail in s3d_phys_skip_weights")
                sd_exp["s3d_phys_skip_weights"] = slab
            else:
                raise ValueError(f"s3d_v4[{idx}]: missing phys_skip_weight_raw / s3d_phys_skip_weights")
            _pack_member_into_payload(payload, sd_exp, s3d_specs, s3d_stride, f"s3d_v4[{idx}]")

    evo_ref_cfg: dict[str, Any] | None = None
    evo_raw_sds: list[dict[str, np.ndarray]] = []
    evo_payload_offset = 0
    evo_stride = 0
    use_gdca_skip = False
    use_blosum_pca4 = False
    if evo_paths:
        flags |= PVVEP07_FLAG_HAS_EVO
        for idx, p in enumerate(evo_paths):
            cfg, sd = load_checkpoint_weights_for_export(
                p, use_raw_weights=use_raw_weights, expected_arch=EVO_V6_MODEL_ARCH
            )
            if evo_ref_cfg is None:
                evo_ref_cfg = cfg
            else:
                for k in (
                    "hidden_dim", "msg_dim", "ffn_dim", "j_head_hidden", "global_ctx_bottleneck",
                    "num_layers", "k_neighbors", "max_rel_pos", "j_low_rank", "hopfield_rank",
                ):
                    if int(cfg[k]) != int(evo_ref_cfg[k]):
                        raise ValueError(f"EvoV6 member {idx} mismatch on {k}")
                for bk in ("use_gauss_dca_skip", "use_blosum_pca4_edge"):
                    if bool(cfg.get(bk, False)) != bool(evo_ref_cfg.get(bk, False)):
                        raise ValueError(f"EvoV6 member {idx} mismatch on {bk}")
            evo_raw_sds.append(sd)
        assert evo_ref_cfg is not None
        use_gdca_skip = bool(evo_ref_cfg.get("use_gauss_dca_skip", False))
        use_blosum_pca4 = bool(evo_ref_cfg.get("use_blosum_pca4_edge", False))
        if use_gdca_skip:
            flags |= PVVEP07_FLAG_EVO_USE_GAUSS_DCA_SKIP
        evo_edge_in = compute_pvvep08_evo_edge_in_dim(
            int(evo_ref_cfg["max_rel_pos"]), use_blosum_pca4=use_blosum_pca4
        )
        evo_specs = _tensor_specs_for_pvvep07_evo(
            hidden_dim=int(evo_ref_cfg["hidden_dim"]),
            msg_dim=int(evo_ref_cfg["msg_dim"]),
            ffn_dim=int(evo_ref_cfg["ffn_dim"]),
            j_head_hidden=int(evo_ref_cfg["j_head_hidden"]),
            global_ctx_bottleneck=int(evo_ref_cfg["global_ctx_bottleneck"]),
            num_layers=int(evo_ref_cfg["num_layers"]),
            node_in_dim=PVVEP08_EVO_NODE_IN_DIM,
            edge_in_dim=evo_edge_in,
            j_low_rank=int(evo_ref_cfg["j_low_rank"]),
            hopfield_rank=int(evo_ref_cfg["hopfield_rank"]),
            pssm_skip_hidden=int(evo_ref_cfg.get("pssm_skip_hidden", PVVEP07_DEFAULT_PSSM_SKIP_HIDDEN)),
            clade_skip_hidden=int(evo_ref_cfg.get("clade_skip_hidden", PVVEP07_DEFAULT_CLADE_SKIP_HIDDEN)),
            boltz_skip_hidden=int(evo_ref_cfg.get("boltz_skip_hidden", PVVEP07_DEFAULT_BOLTZ_SKIP_HIDDEN)),
            boltz_gate_out_dim=PVVEP08_EVO_BOLTZ_GATE_OUT_DIM,
            use_gauss_dca_skip=use_gdca_skip,
            gauss_dca_skip_hidden=int(evo_ref_cfg.get("gauss_dca_skip_hidden", PVVEP07_DEFAULT_GAUSS_DCA_SKIP_HIDDEN)),
        )
        _, evo_stride = compute_member_layout(evo_specs)
        evo_payload_offset = PVVEP08_HEADER_BYTES + len(payload)
        for idx, sd in enumerate(evo_raw_sds):
            sd_exp = _prepare_evo_v4_export_state_dict(
                sd, use_gauss_dca_skip=use_gdca_skip, drop_hopfield=bool(drop_hopfield)
            )
            _pack_member_into_payload(payload, sd_exp, evo_specs, evo_stride, f"evo_v6[{idx}]")

    payload_bytes = bytes(payload)
    total_size = PVVEP08_HEADER_BYTES + len(payload_bytes)
    if total_size > int(max_file_bytes):
        raise ValueError(f"PVVEP08 size {total_size} exceeds ceiling {max_file_bytes}")
    payload_crc = crc32c(payload_bytes)
    payload_sha = hashlib.sha256(payload_bytes).digest()

    hdr = Pvvep08Header(
        magic=PVVEP08_MAGIC,
        version=PVVEP08_VERSION,
        flags=flags,
        payload_offset=PVVEP08_HEADER_BYTES,
        payload_bytes=len(payload_bytes),
        s3d_payload_offset=s3d_payload_offset,
        s3d_member_stride_bytes=s3d_stride,
        evo_payload_offset=evo_payload_offset,
        evo_member_stride_bytes=evo_stride,
        payload_crc32c=payload_crc,
        header_crc32c=0,
        payload_sha256=payload_sha,
        num_members_3d=len(s3d_raw_sds),
        s3d_hidden_dim=int(s3d_ref_cfg["hidden_dim"]) if s3d_ref_cfg else 0,
        s3d_msg_dim=int(s3d_ref_cfg["msg_dim"]) if s3d_ref_cfg else 0,
        s3d_ffn_dim=int(s3d_ref_cfg["ffn_dim"]) if s3d_ref_cfg else 0,
        s3d_j_head_hidden=int(s3d_ref_cfg["j_head_hidden"]) if s3d_ref_cfg else 0,
        s3d_global_ctx_bottleneck=int(s3d_ref_cfg["global_ctx_bottleneck"]) if s3d_ref_cfg else 0,
        s3d_num_layers=int(s3d_ref_cfg["num_layers"]) if s3d_ref_cfg else 0,
        s3d_k_neighbors=int(s3d_ref_cfg["k_neighbors"]) if s3d_ref_cfg else 0,
        s3d_partner_k_neighbors=int(s3d_ref_cfg["partner_k_neighbors"]) if s3d_ref_cfg else 0,
        s3d_max_partner_nodes=int(s3d_ref_cfg["max_partner_nodes"]) if s3d_ref_cfg else 0,
        s3d_num_rbf=int(s3d_ref_cfg["num_rbf"]) if s3d_ref_cfg else 0,
        s3d_max_rel_pos=int(s3d_ref_cfg["max_rel_pos"]) if s3d_ref_cfg else 0,
        s3d_node_in_dim=PVVEP07_STRUCT3D_NODE_IN_DIM if s3d_ref_cfg else 0,
        s3d_edge_in_dim=(
            compute_pvvep07_struct3d_edge_in_dim(int(s3d_ref_cfg["num_rbf"]), int(s3d_ref_cfg["max_rel_pos"]))
            if s3d_ref_cfg
            else 0
        ),
        s3d_num_indel_hmm_channels=NUM_INDEL_HMM_CHANNELS if s3d_ref_cfg else 0,
        s3d_aux_exported=0,
        s3d_rbf_d_min=2.0 if s3d_ref_cfg else 0.0,
        s3d_rbf_d_max=22.0 if s3d_ref_cfg else 0.0,
        s3d_partner_cutoff_angstrom=float(s3d_ref_cfg.get("partner_cutoff_angstrom", 22.0)) if s3d_ref_cfg else 0.0,
        s3d_ln_eps=float(s3d_ref_cfg.get("ln_eps", PVVEP_DEFAULT_LN_EPS)) if s3d_ref_cfg else 0.0,
        num_members_evo=len(evo_raw_sds),
        evo_hidden_dim=int(evo_ref_cfg["hidden_dim"]) if evo_ref_cfg else 0,
        evo_msg_dim=int(evo_ref_cfg["msg_dim"]) if evo_ref_cfg else 0,
        evo_ffn_dim=int(evo_ref_cfg["ffn_dim"]) if evo_ref_cfg else 0,
        evo_j_head_hidden=int(evo_ref_cfg["j_head_hidden"]) if evo_ref_cfg else 0,
        evo_global_ctx_bottleneck=int(evo_ref_cfg["global_ctx_bottleneck"]) if evo_ref_cfg else 0,
        evo_num_layers=int(evo_ref_cfg["num_layers"]) if evo_ref_cfg else 0,
        evo_k_neighbors=int(evo_ref_cfg["k_neighbors"]) if evo_ref_cfg else 0,
        evo_node_in_dim=PVVEP08_EVO_NODE_IN_DIM if evo_ref_cfg else 0,
        evo_edge_in_dim=(
            compute_pvvep08_evo_edge_in_dim(int(evo_ref_cfg["max_rel_pos"]), use_blosum_pca4=use_blosum_pca4)
            if evo_ref_cfg
            else 0
        ),
        evo_max_rel_pos=int(evo_ref_cfg["max_rel_pos"]) if evo_ref_cfg else 0,
        evo_j_low_rank=int(evo_ref_cfg["j_low_rank"]) if evo_ref_cfg else 0,
        evo_hopfield_rank=int(evo_ref_cfg["hopfield_rank"]) if evo_ref_cfg else 0,
        evo_pssm_skip_hidden=int(evo_ref_cfg.get("pssm_skip_hidden", PVVEP07_DEFAULT_PSSM_SKIP_HIDDEN)) if evo_ref_cfg else 0,
        evo_clade_skip_hidden=int(evo_ref_cfg.get("clade_skip_hidden", PVVEP07_DEFAULT_CLADE_SKIP_HIDDEN)) if evo_ref_cfg else 0,
        evo_boltz_skip_hidden=int(evo_ref_cfg.get("boltz_skip_hidden", PVVEP07_DEFAULT_BOLTZ_SKIP_HIDDEN)) if evo_ref_cfg else 0,
        evo_gauss_dca_skip_hidden=(
            int(evo_ref_cfg.get("gauss_dca_skip_hidden", PVVEP07_DEFAULT_GAUSS_DCA_SKIP_HIDDEN))
            if (evo_ref_cfg and use_gdca_skip)
            else 0
        ),
        evo_aux_exported=0,
        evo_ln_eps=float(evo_ref_cfg.get("ln_eps", PVVEP_DEFAULT_LN_EPS)) if evo_ref_cfg else 0.0,
        evo_pssm_skip_eps=float(evo_ref_cfg.get("pssm_skip_eps", PVVEP07_DEFAULT_PSSM_SKIP_EPS)) if evo_ref_cfg else 0.0,
        evo_pssm_skip_max_scale=(
            float(evo_ref_cfg.get("pssm_skip_max_scale", PVVEP07_DEFAULT_PSSM_SKIP_MAX_SCALE)) if evo_ref_cfg else 0.0
        ),
        evo_clade_skip_max_scale=(
            float(evo_ref_cfg.get("clade_skip_max_scale", PVVEP07_DEFAULT_CLADE_SKIP_MAX_SCALE)) if evo_ref_cfg else 0.0
        ),
        evo_boltz_skip_max_scale=(
            float(evo_ref_cfg.get("boltz_skip_max_scale", PVVEP07_DEFAULT_BOLTZ_SKIP_MAX_SCALE)) if evo_ref_cfg else 0.0
        ),
        evo_gauss_dca_skip_max_scale=(
            float(evo_ref_cfg.get("gauss_dca_skip_max_scale", PVVEP07_DEFAULT_GAUSS_DCA_SKIP_MAX_SCALE))
            if (evo_ref_cfg and use_gdca_skip)
            else 0.0
        ),
        evo_ctmc_k=float(evo_ref_cfg.get("ctmc_k", PVVEP07_DEFAULT_CTMC_K)) if evo_ref_cfg else 0.0,
        evo_js_shrink_k=float(evo_ref_cfg.get("js_shrink_k", PVVEP07_DEFAULT_JS_SHRINK_K)) if evo_ref_cfg else 0.0,
        ensemble_combine_mode=PVVEP07_ENSEMBLE_MEAN_POTTS,
        weight_dtype=PVVEP07_WEIGHT_DTYPE_FP32_BLIS,
        indel_reg_half_win=int(indel_reg_half_win),
        fusion_mode=fusion_mode_u8,
        evo_use_blosum_pca4_edge=1 if use_blosum_pca4 else 0,
        rms_eps=float(rms_eps),
        rms_min_scale=float(rms_min_scale),
        fusion_indel_phys3d_alpha=float(fusion_indel_phys3d_alpha),
        s3d_potts_temp=float(s3d_potts_temp),
        evo_potts_temp=float(evo_potts_temp),
    )

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
    with tmp_p.open("wb") as f:
        f.write(hdr.pack())
        f.write(payload_bytes)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_p, out_p)

    parity: dict[str, Any] = {}
    if auto_synthetic_verify or verify_struct3d_samples or verify_evo_samples:
        parity = _verify_pvvep08_parity(
            bin_path=out_p,
            s3d_ref_cfg=s3d_ref_cfg,
            s3d_raw_sds=s3d_raw_sds,
            evo_ref_cfg=evo_ref_cfg,
            evo_raw_sds=evo_raw_sds,
            verify_struct3d_samples=verify_struct3d_samples,
            verify_evo_samples=verify_evo_samples,
            parity_tol=parity_tol,
            drop_hopfield=bool(drop_hopfield),
        )

    meta: dict[str, Any] = {
        "format": "PVVEP08",
        "version": PVVEP08_VERSION,
        "out_path": str(out_p),
        "file_bytes": total_size,
        "file_mib": round(total_size / (1024.0 * 1024.0), 4),
        "payload_sha256": payload_sha.hex(),
        "payload_crc32c": f"0x{payload_crc:08x}",
        "fusion_mode": Pvvep08FusionMode(fusion_mode_u8).name,
        "fusion_indel_phys3d_alpha": float(fusion_indel_phys3d_alpha),
        "evo_use_blosum_pca4_edge": use_blosum_pca4,
        "evo_drop_hopfield": bool(drop_hopfield),
        "num_members_3d": len(s3d_raw_sds),
        "num_members_evo": len(evo_raw_sds),
        "s3d_potts_temp": float(s3d_potts_temp),
        "evo_potts_temp": float(evo_potts_temp),
        "model_license": model_license,
        "parity": parity,
    }
    if out_meta_json is not None:
        mp = Path(out_meta_json)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


__all__ = [
    "EVO_V6_NODE_IN_DIM",
    "PVVEP08_DEFAULT_FUSION_INDEL_PHYS3D_ALPHA",
    "EvoTowerV6",
    "EvoTowerV6Config",
    "EvoV6SampleRecord",
    "MmapPvvep08Model",
    "Pvvep08Header",
    "Struct3dTowerV4",
    "Struct3dTowerV4Config",
    "build_evo_v6_sample_numpy",
    "build_synthetic_evo_v6_sample",
    "collate_evo_v6_batch",
    "collate_evo_v6_packed",
    "compute_convex_lop_weights_site_numpy",
    "compute_d4_div_k1_laplace_factor_numpy",
    "compute_evo_v6_edge_features_packed_torch",
    "compute_evo_v6_edge_features_torch",
    "compute_pvvep08_header_crc32c",
    "compute_shannon_info_gain_site_numpy",
    "export_pvvep08_binary",
    "numpy_infer_pvvep08_evo",
    "numpy_infer_pvvep08_struct3d",
    "numpy_pvvep08_fuse_towers",
]
