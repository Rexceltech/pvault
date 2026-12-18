# SPDX-License-Identifier: AGPL-3.0-or-later
"""Standalone `PVVEP08` `Struct3dTowerV4` (`80D` node, `483D` edge, WT-free physics skips, `0` aux heads)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..constants import (
    FRAME_EPS,
    HELIX_BASIS_KCAL_F32,
    MAX_PARTNER_RESIDUES,
    MJ_1BODY_R_MINUS_MU_F32,
    MJ_2BODY_J_DC_F32,
    NUM_AA_CHANNELS,
    NUM_INDEL_HMM_CHANNELS,
    PAIR_25_DST_ATOM,
    PAIR_25_SRC_ATOM,
    POS_PHI_GLY_BASIS_KCAL_F32,
    PVVEP08_DEFAULT_LN_EPS,
    PVVEP08_STRUCT3D_NODE_IN_DIM,
    S3D_OFF_CLOSURE_SS,
    S3D_V4_CB_CUTOFF_SQ,
    S3D_V4_PHYS_SKIP_INIT_TUPLE,
    S3D_V4_PHYS_SKIP_L2_ANCHOR,
    S3D_V4_SIN_15_DEG,
    SHEET_BASIS_KCAL_F32,
    STRUCT3D_V4_MODEL_ARCH,
    VEP_DEFAULT_K_NEIGHBORS,
    VEP_DEFAULT_MAX_REL_POS,
    VEP_DEFAULT_NUM_RBF,
    VEP_DEFAULT_PARTNER_CUTOFF_ANGSTROM,
    VEP_DEFAULT_PARTNER_K_NEIGHBORS,
    VEP_NUM_PAIR_ATOMS,
    VEP_RBF_D_MAX,
    VEP_RBF_D_MIN,
    VEP_TORSION_DIM,
    TowerKind,
    compute_struct3d_edge_in_dim,
)
from ..data.batching import Struct3dBatch
from .layers import (
    DualMaskEdgeGatedMpnnLayer,
    Fp32LayerNorm,
    MpnnLayerConfig,
    TowerOutput,
    build_flat_edge_idx_rect,
    symmetrize_and_gauge_potts,
)


def _inv_softplus(val: float) -> float:
    return math.log(math.expm1(float(val))) if float(val) < 20.0 else float(val)


def _dihedral_sin_cos_torch(p0: Tensor, p1: Tensor, p2: Tensor, p3: Tensor) -> tuple[Tensor, Tensor]:
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1_u = b1 / torch.sqrt((b1 * b1).sum(dim=-1, keepdim=True) + FRAME_EPS)
    v = b0 - (b0 * b1_u).sum(dim=-1, keepdim=True) * b1_u
    w = b2 - (b2 * b1_u).sum(dim=-1, keepdim=True) * b1_u
    x = (v * w).sum(dim=-1)
    y = (torch.linalg.cross(b1_u, v, dim=-1) * w).sum(dim=-1)
    norm = torch.sqrt(x * x + y * y + FRAME_EPS)
    return y / norm, x / norm


def compute_struct3d_geom_torch(
    coord_n_ca_c_o: Tensor,
    coord_mask: Tensor,
    torsion_pair_contig: Tensor,
    nbr_idx: Tensor,
    edge_mask: Tensor,
    has_3d_edge: Tensor,
    rev_edge_slot: Tensor,
    same_chain: Tensor,
    *,
    num_rbf: int = VEP_DEFAULT_NUM_RBF,
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
    pair_src_atoms: Tensor | None = None,
    pair_dst_atoms: Tensor | None = None,
    rbf_mu: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact fp32 seam-free 3D geometry returning `(torsions [B, N, 9], edge_in [B, L_q, K, 483], cb_xyz [B, N, 3])`."""
    device = coord_n_ca_c_o.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        bsz, n_max, _, _ = coord_n_ca_c_o.shape
        _, l_q_max, k_tot = nbr_idx.shape
        cm = coord_mask.to(torch.bool)
        zero_f = torch.zeros((), device=device, dtype=torch.float32)
        coords = torch.where(cm[:, :, None, None], coord_n_ca_c_o.to(torch.float32), zero_f)
        n_xyz, ca_xyz, c_xyz, o_xyz = coords[:, :, 0, :], coords[:, :, 1, :], coords[:, :, 2, :], coords[:, :, 3, :]
        cb_xyz = compute_virtual_cb_xyz_torch(coord_n_ca_c_o, coord_mask)
        atoms5 = torch.stack([n_xyz, ca_xyz, c_xyz, o_xyz, cb_xyz], dim=2)

        torsions = torch.zeros((bsz, n_max, VEP_TORSION_DIM), device=device, dtype=torch.float32)
        if n_max >= 2:
            pair_b = torsion_pair_contig.to(device=device, dtype=torch.bool) & cm[:, :-1] & cm[:, 1:]
            pair_f = pair_b.to(torch.float32)
            s_phi, c_phi = _dihedral_sin_cos_torch(c_xyz[:, :-1], n_xyz[:, 1:], ca_xyz[:, 1:], c_xyz[:, 1:])
            s_psi, c_psi = _dihedral_sin_cos_torch(n_xyz[:, :-1], ca_xyz[:, :-1], c_xyz[:, :-1], n_xyz[:, 1:])
            s_omg, c_omg = _dihedral_sin_cos_torch(ca_xyz[:, :-1], c_xyz[:, :-1], n_xyz[:, 1:], ca_xyz[:, 1:])
            torsions[:, 1:, 0], torsions[:, 1:, 1], torsions[:, 1:, 6] = torch.where(pair_b, s_phi, zero_f), torch.where(pair_b, c_phi, zero_f), pair_f
            torsions[:, :-1, 2], torsions[:, :-1, 3], torsions[:, :-1, 7] = torch.where(pair_b, s_psi, zero_f), torch.where(pair_b, c_psi, zero_f), pair_f
            torsions[:, 1:, 4], torsions[:, 1:, 5], torsions[:, 1:, 8] = torch.where(pair_b, s_omg, zero_f), torch.where(pair_b, c_omg, zero_f), pair_f

        u1 = c_xyz - ca_xyz
        e1 = u1 / torch.sqrt((u1 * u1).sum(dim=-1, keepdim=True) + FRAME_EPS)
        u2 = n_xyz - ca_xyz
        v2 = u2 - (u2 * e1).sum(dim=-1, keepdim=True) * e1
        e2 = v2 / torch.sqrt((v2 * v2).sum(dim=-1, keepdim=True) + FRAME_EPS)
        frames = torch.where(cm[:, :, None, None], torch.stack([e1, e2, torch.linalg.cross(e1, e2, dim=-1)], dim=-1), zero_f)

        safe_j = torch.where(edge_mask, nbr_idx.to(torch.long), torch.zeros_like(nbr_idx, dtype=torch.long)).clamp(0, max(n_max - 1, 0))
        b_idx = torch.arange(bsz, device=device, dtype=torch.long)[:, None, None]
        h3d_f, em_f = (has_3d_edge.to(torch.bool) & edge_mask).to(torch.float32), edge_mask.to(torch.float32)

        src_a = torch.tensor(PAIR_25_SRC_ATOM, device=device, dtype=torch.long) if pair_src_atoms is None else pair_src_atoms
        dst_a = torch.tensor(PAIR_25_DST_ATOM, device=device, dtype=torch.long) if pair_dst_atoms is None else pair_dst_atoms
        diff = atoms5[:, :l_q_max, src_a, :].unsqueeze(2) - atoms5[b_idx, safe_j][:, :, :, dst_a, :]
        dists = torch.sqrt((diff * diff).sum(dim=-1) + FRAME_EPS)
        d_mu = torch.linspace(VEP_RBF_D_MIN, VEP_RBF_D_MAX, num_rbf, device=device, dtype=torch.float32) if rbf_mu is None else rbf_mu
        d_sig = (VEP_RBF_D_MAX - VEP_RBF_D_MIN) / float(num_rbf)
        rbf = torch.exp(-(((dists.unsqueeze(-1) - d_mu) / d_sig) ** 2)).reshape(bsz, l_q_max, k_tot, VEP_NUM_PAIR_ATOMS * num_rbf) * h3d_f.unsqueeze(-1)

        frames_q, ca_q = frames[:, :l_q_max], ca_xyz[:, :l_q_max]
        d_ca = ca_xyz[b_idx, safe_j] - ca_q.unsqueeze(2)
        dir_ca = torch.einsum("blij,blki->blkj", frames_q, d_ca / torch.sqrt((d_ca * d_ca).sum(dim=-1, keepdim=True) + FRAME_EPS))
        d_cb = cb_xyz[b_idx, safe_j] - ca_q.unsqueeze(2)
        dir_cb = torch.einsum("blij,blki->blkj", frames_q, d_cb / torch.sqrt((d_cb * d_cb).sum(dim=-1, keepdim=True) + FRAME_EPS))
        rel_rot = torch.einsum("blai,blkaj->blkij", frames_q, frames[b_idx, safe_j]).reshape(bsz, l_q_max, k_tot, 9)
        se3_feat = torch.cat([dir_ca, dir_cb, rel_rot], dim=-1) * h3d_f.unsqueeze(-1)

        n_pos_bins = 2 * max_rel_pos + 1
        pos_i = torch.arange(l_q_max, device=device, dtype=torch.long)[None, :, None]
        rel_pos_same = (safe_j - pos_i).clamp(-max_rel_pos, max_rel_pos) + max_rel_pos
        same_chain_b = (same_chain.to(torch.float32) > 0.5) & edge_mask
        rel_onehot = F.one_hot(torch.where(same_chain_b, rel_pos_same, torch.full_like(rel_pos_same, 2 * max_rel_pos)), num_classes=n_pos_bins).to(torch.float32) * em_f.unsqueeze(-1)
        scalars = torch.stack([h3d_f, ((rev_edge_slot >= 0) & edge_mask & same_chain_b).to(torch.float32), same_chain_b.to(torch.float32)], dim=-1)
        return torsions, torch.cat([rbf, se3_feat, rel_onehot, scalars], dim=-1), cb_xyz


def compute_virtual_cb_xyz_torch(coord_n_ca_c_o: Tensor, coord_mask: Tensor) -> Tensor:
    """Canonical SSOT virtual Cβ coordinate tensor `[B, N, 3]` from masked backbone N/CA/C atoms."""
    cm = coord_mask.to(dtype=torch.bool)
    coords = torch.where(cm[:, :, None, None], coord_n_ca_c_o.to(torch.float32), torch.zeros((), device=cm.device, dtype=torch.float32))
    vb, vc = coords[:, :, 1, :] - coords[:, :, 0, :], coords[:, :, 2, :] - coords[:, :, 1, :]
    cb_out: Tensor = -0.582_734_3 * torch.linalg.cross(vb, vc, dim=-1) + 0.568_028_3 * vb - 0.540_674_7 * vc + coords[:, :, 1, :]
    return cb_out


def compute_struct3d_mj_contact_mask(
    batch: Mapping[str, Any], cb_xyz: Tensor, nbr_q: Tensor, q_em: Tensor, rev_q: Tensor, k_q: int
) -> tuple[Tensor, Tensor]:
    """Canonical SSOT Cβ–Cβ `<= 6.5 Å` (`|i-j| >= 2`) reciprocal contact mask `(a_ij, query_mask_q_f32)`."""
    device, bsz, l_q_max = nbr_q.device, int(nbr_q.shape[0]), int(nbr_q.shape[1])
    query_mask_q = batch["query_mask"][:, :l_q_max].to(device=device, dtype=torch.bool)
    cmask_q = batch["coord_mask"][:, :l_q_max].to(device=device, dtype=torch.bool) & query_mask_q
    cb_q = cb_xyz[:, :l_q_max].to(device=device, dtype=torch.float32)
    valid_3d_q = cmask_q & torch.isfinite(cb_q).all(dim=-1)
    has_3d_q = batch["has_3d_edge"][:, :, :k_q].to(device=device, dtype=torch.bool)
    rev_ok = q_em & (rev_q >= 0)
    safe_j = torch.where(rev_ok, nbr_q, torch.zeros_like(nbr_q)).clamp(0, max(l_q_max - 1, 0))
    safe_r = torch.where(rev_ok, rev_q, torch.zeros_like(rev_q)).clamp(0, max(k_q - 1, 0))
    b_idx = torch.arange(bsz, device=device, dtype=torch.long)[:, None, None]
    pos_i = torch.arange(l_q_max, device=device, dtype=torch.long)[None, :, None]
    cb_safe = torch.where(valid_3d_q.unsqueeze(-1), cb_q, torch.zeros_like(cb_q))
    cb_diff = cb_safe.unsqueeze(2) - cb_safe[b_idx, safe_j]
    a_ij = (
        rev_ok & has_3d_q & has_3d_q[b_idx, safe_j, safe_r] & valid_3d_q.unsqueeze(-1)
        & valid_3d_q[b_idx, safe_j] & ((safe_j - pos_i).abs() >= 2)
        & ((cb_diff * cb_diff).sum(dim=-1) <= S3D_V4_CB_CUTOFF_SQ)
    ).to(torch.float32)
    return a_ij, query_mask_q.unsqueeze(-1).to(torch.float32)


def quarantine_struct3d_query_edges(
    nbr_idx: Tensor, edge_mask: Tensor, rev_edge_slot: Tensor, same_chain: Tensor, query_lengths: Tensor, k_query: int
) -> tuple[Tensor, Tensor, Tensor]:
    nbr_q_raw = nbr_idx[:, :, :k_query].to(torch.long)
    em_q_raw = edge_mask[:, :, :k_query].to(torch.bool)
    rev_q_raw = rev_edge_slot[:, :, :k_query].to(torch.long)
    sc_q_raw = same_chain[:, :, :k_query].to(torch.float32)
    q_len_b = query_lengths.to(device=nbr_idx.device, dtype=torch.long)[:, None, None]
    q_em = em_q_raw & (nbr_q_raw >= 0) & (nbr_q_raw < q_len_b) & (sc_q_raw > 0.5)
    nbr_q = torch.where(q_em, nbr_q_raw, torch.zeros_like(nbr_q_raw))
    rev_q = torch.where(q_em & (rev_q_raw >= 0) & (rev_q_raw < k_query), rev_q_raw, torch.full_like(rev_q_raw, -1))
    return nbr_q, q_em, rev_q


@dataclass(frozen=True, slots=True)
class Struct3dV4Config:
    """BLIS-aligned configuration for standalone `PVVEP08` `Struct3dTowerV4`."""

    hidden_dim: int = 128
    msg_dim: int = 256
    ffn_dim: int = 512
    j_head_hidden: int = 256
    global_ctx_bottleneck: int = 16
    num_layers: int = 4
    k_neighbors: int = VEP_DEFAULT_K_NEIGHBORS
    partner_k_neighbors: int = VEP_DEFAULT_PARTNER_K_NEIGHBORS
    max_partner_nodes: int = MAX_PARTNER_RESIDUES
    partner_cutoff_angstrom: float = VEP_DEFAULT_PARTNER_CUTOFF_ANGSTROM
    num_rbf: int = VEP_DEFAULT_NUM_RBF
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS
    dropout: float = 0.1
    ln_eps: float = PVVEP08_DEFAULT_LN_EPS
    gpu_coord_noise_min: float = 0.02
    gpu_coord_noise_max: float = 0.30
    phys_skip_l2_anchor: float = S3D_V4_PHYS_SKIP_L2_ANCHOR
    freeze_mj_skip: bool = False

    @classmethod
    def for_hidden_dim(
        cls, hidden_dim: int = 128, *, num_layers: int = 4, k_neighbors: int = VEP_DEFAULT_K_NEIGHBORS,
        partner_k_neighbors: int = VEP_DEFAULT_PARTNER_K_NEIGHBORS, max_partner_nodes: int = MAX_PARTNER_RESIDUES,
        dropout: float = 0.1, gpu_coord_noise_min: float = 0.02, gpu_coord_noise_max: float = 0.30,
        phys_skip_l2_anchor: float = S3D_V4_PHYS_SKIP_L2_ANCHOR, freeze_mj_skip: bool = False,
    ) -> Struct3dV4Config:
        return cls(
            hidden_dim=hidden_dim, msg_dim=hidden_dim * 2, ffn_dim=hidden_dim * 4, j_head_hidden=hidden_dim * 2,
            num_layers=num_layers, k_neighbors=k_neighbors, partner_k_neighbors=partner_k_neighbors,
            max_partner_nodes=max_partner_nodes, dropout=dropout,
            gpu_coord_noise_min=gpu_coord_noise_min, gpu_coord_noise_max=gpu_coord_noise_max,
            phys_skip_l2_anchor=phys_skip_l2_anchor, freeze_mj_skip=bool(freeze_mj_skip),
        )

    @property
    def node_in_dim(self) -> int:
        return PVVEP08_STRUCT3D_NODE_IN_DIM

    @property
    def edge_in_dim(self) -> int:
        return compute_struct3d_edge_in_dim(self.num_rbf, self.max_rel_pos)

    @property
    def model_arch(self) -> str:
        return STRUCT3D_V4_MODEL_ARCH

    def as_mpnn_cfg(self) -> MpnnLayerConfig:
        return MpnnLayerConfig(self.hidden_dim, self.msg_dim, self.ffn_dim, self.global_ctx_bottleneck, self.dropout, self.ln_eps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_arch": STRUCT3D_V4_MODEL_ARCH, "tower_kind": TowerKind.STRUCT3D_V4.value,
            "hidden_dim": self.hidden_dim, "msg_dim": self.msg_dim, "ffn_dim": self.ffn_dim,
            "j_head_hidden": self.j_head_hidden, "global_ctx_bottleneck": self.global_ctx_bottleneck,
            "num_layers": self.num_layers, "k_neighbors": self.k_neighbors,
            "partner_k_neighbors": self.partner_k_neighbors, "max_partner_nodes": self.max_partner_nodes,
            "partner_cutoff_angstrom": float(self.partner_cutoff_angstrom), "num_rbf": self.num_rbf,
            "max_rel_pos": self.max_rel_pos, "dropout": float(self.dropout), "ln_eps": float(self.ln_eps),
            "use_gnm_dynamics": True, "gpu_coord_noise_min": float(self.gpu_coord_noise_min),
            "gpu_coord_noise_max": float(self.gpu_coord_noise_max),
            "phys_skip_l2_anchor": float(self.phys_skip_l2_anchor),
            "freeze_mj_skip": bool(self.freeze_mj_skip),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Struct3dV4Config:
        return cls(
            hidden_dim=int(data["hidden_dim"]), msg_dim=int(data["msg_dim"]), ffn_dim=int(data["ffn_dim"]),
            j_head_hidden=int(data["j_head_hidden"]), global_ctx_bottleneck=int(data["global_ctx_bottleneck"]),
            num_layers=int(data.get("num_layers", 4)), k_neighbors=int(data.get("k_neighbors", VEP_DEFAULT_K_NEIGHBORS)),
            partner_k_neighbors=int(data.get("partner_k_neighbors", VEP_DEFAULT_PARTNER_K_NEIGHBORS)),
            max_partner_nodes=int(data.get("max_partner_nodes", MAX_PARTNER_RESIDUES)),
            partner_cutoff_angstrom=float(data.get("partner_cutoff_angstrom", VEP_DEFAULT_PARTNER_CUTOFF_ANGSTROM)),
            num_rbf=int(data.get("num_rbf", VEP_DEFAULT_NUM_RBF)),
            max_rel_pos=int(data.get("max_rel_pos", VEP_DEFAULT_MAX_REL_POS)),
            dropout=float(data.get("dropout", 0.1)), ln_eps=float(data.get("ln_eps", PVVEP08_DEFAULT_LN_EPS)),
            gpu_coord_noise_min=float(data.get("gpu_coord_noise_min", 0.0)),
            gpu_coord_noise_max=float(data.get("gpu_coord_noise_max", 0.0)),
            phys_skip_l2_anchor=float(data.get("phys_skip_l2_anchor", S3D_V4_PHYS_SKIP_L2_ANCHOR)),
            freeze_mj_skip=bool(data.get("freeze_mj_skip", False)),
        )


class Struct3dTowerV4(nn.Module):
    """Standalone `PVVEP08` `Struct3dTowerV4` (80D node, 483D edge, 5 softplus physics skips, 2 H-bond indel scalars, 0 aux heads)."""

    _pair_src_atoms: Tensor
    _pair_dst_atoms: Tensor
    _rbf_mu: Tensor
    _phys_skip_init_vals: Tensor
    _mj_1body_r_minus_mu: Tensor
    _mj_2body_j_dc: Tensor
    _helix_basis_kcal: Tensor
    _sheet_basis_kcal: Tensor
    _pos_phi_gly_basis_kcal: Tensor

    def __init__(self, cfg: Struct3dV4Config | None = None) -> None:
        super().__init__()
        self.cfg = Struct3dV4Config() if cfg is None else cfg
        d, eps = self.cfg.hidden_dim, self.cfg.ln_eps
        mpnn_cfg = self.cfg.as_mpnn_cfg()
        self.node_proj = nn.Linear(self.cfg.node_in_dim, d)
        self.node_ln = Fp32LayerNorm(d, eps=eps)
        self.edge_proj = nn.Linear(self.cfg.edge_in_dim, d)
        self.edge_ln = Fp32LayerNorm(d, eps=eps)
        self.layers = nn.ModuleList([DualMaskEdgeGatedMpnnLayer(mpnn_cfg) for _ in range(self.cfg.num_layers)])
        self.out_node_ln = Fp32LayerNorm(d, eps=eps)
        self.out_edge_ln = Fp32LayerNorm(d, eps=eps)

        self.head_h = nn.Linear(d, NUM_AA_CHANNELS)
        self.head_j1 = nn.Linear(d, self.cfg.j_head_hidden)
        self.head_j2 = nn.Linear(self.cfg.j_head_hidden, NUM_AA_CHANNELS * NUM_AA_CHANNELS)
        self.head_indel_hmm = nn.Linear(d, NUM_INDEL_HMM_CHANNELS)
        self.indel_hb_weight_raw = nn.Parameter(torch.full((2,), _inv_softplus(0.5), dtype=torch.float32))
        self.head_ins_aa = nn.Linear(d, NUM_AA_CHANNELS)
        self.phys_skip_weight_raw = nn.Parameter(torch.tensor([_inv_softplus(v) for v in S3D_V4_PHYS_SKIP_INIT_TUPLE], dtype=torch.float32))

        self.register_buffer("_pair_src_atoms", torch.tensor(PAIR_25_SRC_ATOM, dtype=torch.long), persistent=False)
        self.register_buffer("_pair_dst_atoms", torch.tensor(PAIR_25_DST_ATOM, dtype=torch.long), persistent=False)
        self.register_buffer("_rbf_mu", torch.linspace(VEP_RBF_D_MIN, VEP_RBF_D_MAX, self.cfg.num_rbf, dtype=torch.float32), persistent=False)
        self.register_buffer("_phys_skip_init_vals", torch.tensor(S3D_V4_PHYS_SKIP_INIT_TUPLE, dtype=torch.float32), persistent=False)
        self.register_buffer("_mj_1body_r_minus_mu", torch.from_numpy(MJ_1BODY_R_MINUS_MU_F32.copy()), persistent=False)
        self.register_buffer("_mj_2body_j_dc", torch.from_numpy(MJ_2BODY_J_DC_F32.copy()), persistent=False)
        self.register_buffer("_helix_basis_kcal", torch.from_numpy(HELIX_BASIS_KCAL_F32.copy()), persistent=False)
        self.register_buffer("_sheet_basis_kcal", torch.from_numpy(SHEET_BASIS_KCAL_F32.copy()), persistent=False)
        self.register_buffer("_pos_phi_gly_basis_kcal", torch.from_numpy(POS_PHI_GLY_BASIS_KCAL_F32.copy()), persistent=False)

    def effective_phys_skip_weights(self) -> Tensor:
        raw = self.phys_skip_weight_raw.to(torch.float32)
        if self.cfg.freeze_mj_skip:
            raw = torch.cat([raw[:2].detach(), raw[2:]], dim=0)
        return F.softplus(raw)

    def compute_phys_skip_l2_anchor_loss(self) -> Tensor:
        lam = self.effective_phys_skip_weights()
        diff = lam - self._phys_skip_init_vals.to(device=lam.device, dtype=torch.float32)
        return float(self.cfg.phys_skip_l2_anchor) * (diff * diff).sum()

    def forward(self, batch: Struct3dBatch) -> TowerOutput:
        query_mask = batch["query_mask"].to(torch.bool)
        partner_mask = batch["partner_mask"].to(torch.bool)
        nbr_idx = batch["nbr_idx"]
        edge_mask = batch["edge_mask"].to(torch.bool)
        has_3d_edge = batch["has_3d_edge"].to(torch.bool)
        rev_edge_slot = batch["rev_edge_slot"]
        same_chain = batch["same_chain"]
        query_lengths = batch["query_lengths"]

        l_q_max, n_max, k_q = nbr_idx.shape[1], batch["base_node_feat"].shape[1], int(self.cfg.k_neighbors)
        query_mask_q = query_mask[:, :l_q_max]
        active_node_mask = query_mask | partner_mask

        coords_in = batch["coord_n_ca_c_o"]
        if self.training and float(self.cfg.gpu_coord_noise_max) > 0.0:
            lo = max(float(self.cfg.gpu_coord_noise_min), 1.0e-6)
            hi = max(float(self.cfg.gpu_coord_noise_max), lo)
            coords_f32 = coords_in.to(torch.float32)
            u = torch.rand((coords_f32.shape[0], 1, 1, 1), device=coords_f32.device, dtype=torch.float32)
            sigma = torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * u)
            cm_b = batch["coord_mask"].to(device=coords_f32.device, dtype=torch.bool).unsqueeze(-1).unsqueeze(-1)
            coords_in = torch.where(cm_b, coords_f32 + torch.randn_like(coords_f32) * sigma, torch.zeros_like(coords_f32))

        torsions, edge_in, cb_xyz = compute_struct3d_geom_torch(
            coords_in, batch["coord_mask"], batch["torsion_pair_contig"], nbr_idx, edge_mask, has_3d_edge,
            rev_edge_slot, same_chain, num_rbf=self.cfg.num_rbf, max_rel_pos=self.cfg.max_rel_pos,
            pair_src_atoms=self._pair_src_atoms, pair_dst_atoms=self._pair_dst_atoms, rbf_mu=self._rbf_mu,
        )
        node_in = torch.cat([batch["base_node_feat"].to(torch.float32), torsions], dim=-1) * active_node_mask.unsqueeze(-1).to(torch.float32)
        h_init = self.node_ln(self.node_proj(node_in)) * active_node_mask.unsqueeze(-1).to(torch.float32)
        h_partner_init = h_init * partner_mask.unsqueeze(-1).to(h_init.dtype)
        e = self.edge_ln(self.edge_proj(edge_in * edge_mask.unsqueeze(-1).to(torch.float32))) * edge_mask.unsqueeze(-1).to(torch.float32)

        h = h_init
        fei = build_flat_edge_idx_rect(nbr_idx, edge_mask, n_max)
        for layer in self.layers:
            assert isinstance(layer, DualMaskEdgeGatedMpnnLayer)
            h, e = layer.forward_dual_mask(h, e, h_partner_init, nbr_idx, query_mask, active_node_mask, edge_mask, flat_edge_idx=fei)

        h_out_q = self.out_node_ln(h[:, :l_q_max]) * query_mask_q.unsqueeze(-1).to(h.dtype)
        e_out = self.out_edge_ln(e) * edge_mask.unsqueeze(-1).to(e.dtype)
        nbr_q, q_em, rev_q = quarantine_struct3d_query_edges(nbr_idx, edge_mask, rev_edge_slot, same_chain, query_lengths, k_q)
        e_out_q = e_out[:, :, :k_q] * q_em.unsqueeze(-1).to(e_out.dtype)

        h_i, j_ij = symmetrize_and_gauge_potts(
            self.head_h(h_out_q), self.head_j2(F.gelu(self.head_j1(e_out_q))), nbr_q, rev_q, query_mask_q, q_em
        )

        with torch.amp.autocast(device_type=h_out_q.device.type, enabled=False):
            device = h_out_q.device
            cmask_q = batch["coord_mask"][:, :l_q_max].to(device=device, dtype=torch.bool) & query_mask_q
            base_q = batch["base_node_feat"][:, :l_q_max].to(device=device, dtype=torch.float32)
            tor_q = torsions[:, :l_q_max].to(device=device, dtype=torch.float32)
            a_ij, q_f = compute_struct3d_mj_contact_mask(batch, cb_xyz, nbr_q, q_em, rev_q, k_q)

            lam = self.effective_phys_skip_weights()
            h_phys = (
                (lam[0] * a_ij.sum(dim=-1)).unsqueeze(-1) * self._mj_1body_r_minus_mu
                + (lam[2] * ((base_q[..., 1] > 0.5) & cmask_q).to(torch.float32)).unsqueeze(-1) * self._helix_basis_kcal
                + (lam[3] * ((base_q[..., 2] > 0.5) & cmask_q).to(torch.float32)).unsqueeze(-1) * self._sheet_basis_kcal
                + (lam[4] * ((tor_q[..., 6] > 0.5) & (tor_q[..., 0] > S3D_V4_SIN_15_DEG) & cmask_q).to(torch.float32)).unsqueeze(-1) * self._pos_phi_gly_basis_kcal
            ) * q_f
            h_i = (h_i.to(torch.float32) + h_phys) * q_f
            j_ij = j_ij.to(torch.float32) + (lam[1] * a_ij).unsqueeze(-1).unsqueeze(-1) * self._mj_2body_j_dc

            h32 = h_out_q.to(torch.float32)
            w_hb = F.softplus(self.indel_hb_weight_raw.to(torch.float32))
            hb_cv = 0.5 * (base_q[..., S3D_OFF_CLOSURE_SS + 3] + base_q[..., S3D_OFF_CLOSURE_SS + 4]) * base_q[..., S3D_OFF_CLOSURE_SS + 2]
            z_hb = torch.zeros_like(hb_cv)
            indel_hmm_logits = (self.head_indel_hmm(h32) + torch.stack((-w_hb[0] * hb_cv, z_hb, -w_hb[1] * hb_cv, z_hb), dim=-1)) * q_f
            ins_aa_logits = self.head_ins_aa(h32) * q_f
        return TowerOutput(h_i=h_i, j_ij=j_ij, indel_hmm_logits=indel_hmm_logits, ins_aa_logits=ins_aa_logits)
