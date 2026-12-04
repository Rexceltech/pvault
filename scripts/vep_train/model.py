# SPDX-License-Identifier: AGPL-3.0-or-later
"""1-pass Encoder-Only Edge-Gated Factored Potts GNN (`PVVEP01`) with exact
reciprocal-edge zero-sum symmetric 20x20 couplings, native indel head,
analytic single/multi-mutant Delta-E scorer, and 5 training-only privileged aux heads.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .constants import (
    NUM_AA_CHANNELS,
    NUM_KINGDOM_RATE_CHANNELS,
    NUM_PVTOPO_STATES,
    PVVEP_DEFAULT_LN_EPS,
    UNKNOWN_OR_GAP_AA_U8,
    VEP_DEFAULT_K_NEIGHBORS,
    VEP_DEFAULT_MAX_REL_POS,
    VEP_DEFAULT_NUM_RBF,
    VEP_NODE_IN_DIM,
    VEP_NUM_FUNC_SITE_CHANNELS,
    VEP_NUM_INDEL_CHANNELS,
    VEP_RBF_D_MAX,
    VEP_RBF_D_MIN,
    compute_vep_edge_in_dim,
)
from .features import PAIR_25_DST_ATOM, PAIR_25_SRC_ATOM, compute_geom_features_torch

_NEG_POOL_FILL: float = -1.0e9


@dataclass(frozen=True)
class VepModelConfig:
    """Typed architecture config enforcing BLIS 16-lane parity (`INV-VEP-BLIS-PARITY-1`)."""

    hidden_dim: int = 128
    msg_dim: int = 256
    ffn_dim: int = 512
    j_head_hidden: int = 256
    global_ctx_bottleneck: int = 16
    num_layers: int = 4
    k_neighbors: int = VEP_DEFAULT_K_NEIGHBORS
    num_rbf: int = VEP_DEFAULT_NUM_RBF
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS
    dropout: float = 0.1
    ln_eps: float = PVVEP_DEFAULT_LN_EPS

    def __post_init__(self) -> None:
        for name, val in (
            ("hidden_dim", self.hidden_dim),
            ("msg_dim", self.msg_dim),
            ("ffn_dim", self.ffn_dim),
            ("j_head_hidden", self.j_head_hidden),
            ("global_ctx_bottleneck", self.global_ctx_bottleneck),
        ):
            if val < 16 or (val % 16) != 0:
                raise ValueError(f"{name} must be >= 16 and divisible by 16 for BLIS parity, got {val}")
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.k_neighbors < 4:
            raise ValueError(f"k_neighbors must be >= 4, got {self.k_neighbors}")
        if self.num_rbf < 4:
            raise ValueError(f"num_rbf must be >= 4, got {self.num_rbf}")
        if self.max_rel_pos < 4:
            raise ValueError(f"max_rel_pos must be >= 4, got {self.max_rel_pos}")
        if not math.isfinite(self.dropout) or self.dropout < 0.0 or self.dropout >= 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if not math.isfinite(self.ln_eps) or self.ln_eps <= 0.0:
            raise ValueError(f"ln_eps must be finite > 0, got {self.ln_eps}")

    @classmethod
    def for_hidden_dim(
        cls,
        hidden_dim: int = 128,
        *,
        num_layers: int = 4,
        k_neighbors: int = VEP_DEFAULT_K_NEIGHBORS,
        num_rbf: int = VEP_DEFAULT_NUM_RBF,
        max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
        dropout: float = 0.1,
    ) -> VepModelConfig:
        return cls(
            hidden_dim=hidden_dim,
            msg_dim=hidden_dim * 2,
            ffn_dim=hidden_dim * 4,
            j_head_hidden=hidden_dim * 2,
            global_ctx_bottleneck=16,
            num_layers=num_layers,
            k_neighbors=k_neighbors,
            num_rbf=num_rbf,
            max_rel_pos=max_rel_pos,
            dropout=dropout,
        )

    @property
    def node_in_dim(self) -> int:
        return VEP_NODE_IN_DIM

    @property
    def edge_in_dim(self) -> int:
        return compute_vep_edge_in_dim(self.num_rbf, self.max_rel_pos)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hidden_dim": self.hidden_dim,
            "msg_dim": self.msg_dim,
            "ffn_dim": self.ffn_dim,
            "j_head_hidden": self.j_head_hidden,
            "global_ctx_bottleneck": self.global_ctx_bottleneck,
            "num_layers": self.num_layers,
            "k_neighbors": self.k_neighbors,
            "num_rbf": self.num_rbf,
            "max_rel_pos": self.max_rel_pos,
            "dropout": self.dropout,
            "ln_eps": self.ln_eps,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VepModelConfig:
        return cls(
            hidden_dim=int(data["hidden_dim"]),
            msg_dim=int(data["msg_dim"]),
            ffn_dim=int(data["ffn_dim"]),
            j_head_hidden=int(data["j_head_hidden"]),
            global_ctx_bottleneck=int(data["global_ctx_bottleneck"]),
            num_layers=int(data["num_layers"]),
            k_neighbors=int(data["k_neighbors"]),
            num_rbf=int(data["num_rbf"]),
            max_rel_pos=int(data["max_rel_pos"]),
            dropout=float(data.get("dropout", 0.1)),
            ln_eps=float(data.get("ln_eps", PVVEP_DEFAULT_LN_EPS)),
        )


@dataclass(frozen=True)
class VepAuxOutputs:
    """5 training-only privileged auxiliary head predictions (0 runtime bytes / FLOPs)."""

    interface_logits: Tensor  # [B, L]
    func_site_logits: Tensor  # [B, L, 7]
    dynamics_pred: Tensor  # [B, L, 2] (rmsf, bfactor_z)
    pvtopo_logits: Tensor  # [B, L, 13]
    phylo_rate_pred: Tensor  # [B, L, 2]


@dataclass(frozen=True)
class VepPottsOutputs:
    """Complete Potts & indel outputs (all strictly fp32)."""

    h_i: Tensor  # [B, L, 20] zero-sum site fields
    J_ij: Tensor  # [B, L, K, 20, 20] zero-sum exact reciprocal-symmetric couplings
    indel_logits: Tensor  # [B, L, 2] (del_logit, ins_logit)
    aux: VepAuxOutputs | None = None


class Fp32LayerNorm(nn.LayerNorm):
    """Exact fp32 LayerNorm safe under `--amp bf16` (`INV-VEP-FP32-NUMERICS-1`)."""

    def forward(self, x: Tensor) -> Tensor:
        orig_dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            y = F.layer_norm(
                x.to(torch.float32),
                self.normalized_shape,
                self.weight.to(torch.float32) if self.weight is not None else None,
                self.bias.to(torch.float32) if self.bias is not None else None,
                self.eps,
            )
            return y.to(orig_dtype)


class MaskedGlobalContextGate(nn.Module):
    """Padding-isolated O(L) Global Mean + Global Max FiLM context gate matching PVTOPO01 v2."""

    def __init__(self, channels: int, bottleneck: int = 16, ln_eps: float = PVVEP_DEFAULT_LN_EPS) -> None:
        super().__init__()
        self.channels = channels
        self.bottleneck = bottleneck
        self.fc1 = nn.Linear(channels * 2, bottleneck)
        self.ln = Fp32LayerNorm(bottleneck, eps=ln_eps)
        self.fc2 = nn.Linear(bottleneck, channels * 2)
        # Identity initialization: gamma = 2 * sigmoid(0) = 1.0, beta = 0.0
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: Tensor, res_mask: Tensor) -> Tensor:
        orig_dtype = h.dtype
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            h32 = h.to(torch.float32)
            mask_f = res_mask.unsqueeze(-1).to(torch.float32)
            inv_mask = ~res_mask.unsqueeze(-1)

            valid_count = mask_f.sum(dim=1).clamp_min(1.0)
            g_mean = (h32 * mask_f).sum(dim=1) / valid_count
            g_max = h32.masked_fill(inv_mask, _NEG_POOL_FILL).max(dim=1).values
            # Guard empty-batch/all-masked edge case
            has_any = res_mask.any(dim=1, keepdim=True).to(torch.float32)
            g_max = g_max * has_any

            ctx = torch.cat([g_mean, g_max], dim=-1)
            gamma_raw, beta = self.fc2(F.gelu(self.ln(self.fc1(ctx)))).chunk(2, dim=-1)
            gate = 2.0 * torch.sigmoid(gamma_raw)
            out = (h32 * gate.unsqueeze(1) + beta.unsqueeze(1)) * mask_f
            return out.to(orig_dtype)


def _build_flat_edge_idx(nbr_idx: Tensor, edge_mask: Tensor) -> Tensor:
    """Precomputes flattened `[B, L, K]` node indices in `[0, B*L)` for `F.embedding` neighbor gather.

    Valid edges map to `b * L + nbr_idx[b, i, k]`; invalid/padded edges map to their own
    residue slot `b * L + i` rather than funneling onto index `0`. This eliminates global
    row-0 atomic contention in backward while staying strictly in-bounds even if `nbr_idx`
    holds arbitrary values on masked slots. Downstream `EdgeGatedMpnnLayer` multiplies every
    edge output by `edge_mask_f`, so invalid edges contribute exact `0.0` in forward & backward.
    """
    bsz, seq_len, _ = nbr_idx.shape
    device = nbr_idx.device
    batch_offsets = (torch.arange(bsz, device=device, dtype=torch.long) * seq_len)[:, None, None]
    self_idx = batch_offsets + torch.arange(seq_len, device=device, dtype=torch.long)[None, :, None]
    return torch.where(edge_mask, batch_offsets + nbr_idx.to(torch.long), self_idx)


def _gather_node_neighbors(node_feat: Tensor, flat_edge_idx: Tensor) -> Tensor:
    """Gathers `[B, L, C]` along precomputed flat `[B, L, K]` indices -> `[B, L, K, C]`.

    Lowering via `F.embedding` instead of `torch.gather(..., dim=1)` emits
    `aten.embedding_dense_backward`, which Inductor promotes to `fp32` hardware
    `atomic_add` on SM80 (A100) rather than falling back to slow `bf16`
    `aten::scatter_reduce_` CAS loops.
    """
    bsz, seq_len, c = node_feat.shape
    return F.embedding(flat_edge_idx, node_feat.reshape(bsz * seq_len, c))


class EdgeGatedMpnnLayer(nn.Module):
    """Algebraic factored BLIS-aligned Edge-Gated MPNN layer + MaskedGlobalContextGate + FFN."""

    def __init__(self, cfg: VepModelConfig) -> None:
        super().__init__()
        d = cfg.hidden_dim
        m = cfg.msg_dim
        ffn = cfg.ffn_dim
        eps = cfg.ln_eps

        # Algebraic factored node message: W1_self(h_i) + W1_nbr(h_j) + W1_edge(e_ij)
        self.norm_node = Fp32LayerNorm(d, eps=eps)
        self.norm_edge = Fp32LayerNorm(d, eps=eps)
        self.w1_self = nn.Linear(d, m, bias=True)
        self.w1_nbr = nn.Linear(d, m, bias=False)
        self.w1_edge = nn.Linear(d, m, bias=False)
        self.w2 = nn.Linear(m, m)
        self.w3 = nn.Linear(m, d)
        self.w_gate = nn.Linear(m, d)

        # Padding-isolated O(L) global context FiLM gate
        self.global_ctx = MaskedGlobalContextGate(d, bottleneck=cfg.global_ctx_bottleneck, ln_eps=eps)

        # Node FFN
        self.norm_ffn = Fp32LayerNorm(d, eps=eps)
        self.ffn1 = nn.Linear(d, ffn)
        self.ffn2 = nn.Linear(ffn, d)

        # Algebraic factored edge update: E1_self(h_i) + E1_nbr(h_j) + E1_edge(e_ij)
        self.norm_edge_node = Fp32LayerNorm(d, eps=eps)
        self.e1_self = nn.Linear(d, m, bias=True)
        self.e1_nbr = nn.Linear(d, m, bias=False)
        self.e1_edge = nn.Linear(d, m, bias=False)
        self.e2 = nn.Linear(m, d)

        self.drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        h: Tensor,  # [B, L, D]
        e: Tensor,  # [B, L, K, D]
        nbr_idx: Tensor,  # [B, L, K] long
        res_mask: Tensor,  # [B, L] bool
        edge_mask: Tensor,  # [B, L, K] bool
        flat_edge_idx: Tensor | None = None,  # optional precomputed [B, L, K] long in [0, B*L)
    ) -> tuple[Tensor, Tensor]:
        res_mask_f = res_mask.unsqueeze(-1).to(h.dtype)
        edge_mask_f = edge_mask.unsqueeze(-1).to(e.dtype)
        if flat_edge_idx is None:
            flat_edge_idx = _build_flat_edge_idx(nbr_idx, edge_mask)

        # 1. Factored edge-gated node message
        h_n = self.norm_node(h)
        e_n = self.norm_edge(e)
        m_self = self.w1_self(h_n).unsqueeze(2)
        m_nbr = _gather_node_neighbors(self.w1_nbr(h_n), flat_edge_idx)
        m_edge = self.w1_edge(e_n)
        m_mid = F.gelu(self.w2(F.gelu(m_self + m_nbr + m_edge)))
        m_val = self.w3(m_mid)
        m_gate = torch.sigmoid(self.w_gate(m_mid))

        deg = edge_mask_f.sum(dim=2).clamp_min(1.0)
        dh = ((m_gate * m_val) * edge_mask_f).sum(dim=2) / deg
        h = (h + self.drop(dh)) * res_mask_f

        # 2. Padding-isolated global context FiLM gate
        h = self.global_ctx(h, res_mask)

        # 3. Node FFN
        h_ffn = self.ffn2(self.drop(F.gelu(self.ffn1(self.norm_ffn(h)))))
        h = (h + self.drop(h_ffn)) * res_mask_f

        # 4. Factored edge update (using refreshed h)
        h_en = self.norm_edge_node(h)
        e_self = self.e1_self(h_en).unsqueeze(2)
        e_nbr = _gather_node_neighbors(self.e1_nbr(h_en), flat_edge_idx)
        de = self.e2(F.gelu(e_self + e_nbr + self.e1_edge(e_n)))
        e = (e + self.drop(de)) * edge_mask_f
        return h, e


def symmetrize_and_gauge_potts(
    h_raw: Tensor,  # [B, L, 20]
    j_raw: Tensor,  # [B, L, K, 400]
    nbr_idx: Tensor,  # [B, L, K] long
    rev_edge_slot: Tensor,  # [B, L, K] long (-1 if non-reciprocal)
    res_mask: Tensor,  # [B, L] bool
    edge_mask: Tensor,  # [B, L, K] bool
) -> tuple[Tensor, Tensor]:
    """Exact fp32 zero-sum site fields & reciprocal-edge symmetric zero-sum couplings (`INV-VEP-POTTS-GAUGE-1`)."""
    device = h_raw.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        h32 = h_raw.to(torch.float32)
        res_f = res_mask.unsqueeze(-1).to(torch.float32)
        h_i = (h32 - h32.mean(dim=-1, keepdim=True)) * res_f

        bsz, seq_len, k, _ = j_raw.shape
        j32 = j_raw.to(torch.float32).reshape(bsz, seq_len, k, NUM_AA_CHANNELS, NUM_AA_CHANNELS)

        recip_mask = (rev_edge_slot >= 0) & edge_mask
        safe_j = torch.where(recip_mask, nbr_idx.to(torch.long), torch.zeros_like(nbr_idx, dtype=torch.long))
        safe_rev = torch.where(recip_mask, rev_edge_slot.to(torch.long), torch.zeros_like(rev_edge_slot, dtype=torch.long))
        b_idx = torch.arange(bsz, device=device, dtype=torch.long)[:, None, None]

        # Exact reciprocal coupling lookup: j_rev[b, i, s, a, b'] = j_raw[b, nbr(i,s), rev(i,s), a, b']
        j_rev = j32[b_idx, safe_j, safe_rev]  # [B, L, K, 20, 20]
        j_sym = 0.5 * (j32 + j_rev.transpose(-1, -2))

        # Double-center (exact zero-sum along both AA axes; commutes with transpose!)
        j_sym = j_sym - j_sym.mean(dim=-1, keepdim=True)
        j_sym = j_sym - j_sym.mean(dim=-2, keepdim=True)

        recip_f = recip_mask.to(torch.float32)[..., None, None]
        j_ij = j_sym * recip_f
        return h_i, j_ij


class VepPottsGnn(nn.Module):
    """Complete 1-pass Encoder-Only Edge-Gated Factored Potts GNN (`PVVEP01`).

    Training-only privileged auxiliary heads live exclusively under `self.aux_*`
    and are never exported into `PVVEP01` binaries (`0` runtime bytes / FLOPs).
    """

    def __init__(self, cfg: VepModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_dim
        eps = cfg.ln_eps

        # Core inference modules (exported to PVVEP01)
        self.node_proj = nn.Linear(cfg.node_in_dim, d)
        self.modality_emb = nn.Embedding(3, d)
        self.node_ln = Fp32LayerNorm(d, eps=eps)

        self.edge_proj = nn.Linear(cfg.edge_in_dim, d)
        self.edge_ln = Fp32LayerNorm(d, eps=eps)

        self.layers = nn.ModuleList([EdgeGatedMpnnLayer(cfg) for _ in range(cfg.num_layers)])

        self.out_node_ln = Fp32LayerNorm(d, eps=eps)
        self.out_edge_ln = Fp32LayerNorm(d, eps=eps)

        self.head_h = nn.Linear(d, NUM_AA_CHANNELS)
        self.head_j1 = nn.Linear(d, cfg.j_head_hidden)
        self.head_j2 = nn.Linear(cfg.j_head_hidden, NUM_AA_CHANNELS * NUM_AA_CHANNELS)
        self.head_indel = nn.Linear(d, VEP_NUM_INDEL_CHANNELS)

        # Non-persistent device-resident geometry buffers (zero state_dict/export impact, avoids H2D copies & compile breaks)
        self.register_buffer("_pair_src_atoms", torch.tensor(PAIR_25_SRC_ATOM, dtype=torch.long), persistent=False)
        self.register_buffer("_pair_dst_atoms", torch.tensor(PAIR_25_DST_ATOM, dtype=torch.long), persistent=False)
        self.register_buffer(
            "_rbf_mu",
            torch.linspace(VEP_RBF_D_MIN, VEP_RBF_D_MAX, cfg.num_rbf, dtype=torch.float32),
            persistent=False,
        )

        # 5 training-only privileged auxiliary heads (STRICTLY dropped at export!)
        self.aux_interface = nn.Linear(d, 1)
        self.aux_func_sites = nn.Linear(d, VEP_NUM_FUNC_SITE_CHANNELS)
        self.aux_dynamics = nn.Linear(d, 2)
        self.aux_pvtopo = nn.Linear(d, NUM_PVTOPO_STATES)
        self.aux_phylo_rate = nn.Linear(d, NUM_KINGDOM_RATE_CHANNELS)

    def encode_backbone(
        self,
        base_node_feat: Tensor,  # [B, L, 117]
        coord_n_ca_c_o: Tensor,  # [B, L, 4, 3]
        coord_mask: Tensor,  # [B, L] bool
        regimes: Tensor,  # [B] long in {0, 1, 2}
        nbr_idx: Tensor,  # [B, L, K] long
        res_mask: Tensor,  # [B, L] bool
        edge_mask: Tensor,  # [B, L, K] bool
        has_3d_edge: Tensor,  # [B, L, K] bool
        rev_edge_slot: Tensor,  # [B, L, K] long
        apc_mi_val: Tensor,  # [B, L, K] float32
    ) -> tuple[Tensor, Tensor]:
        """Runs on-device fp32 geometry + encoder stack returning `(h_out [B, L, D], e_out [B, L, K, D])`."""
        torsions, edge_in = compute_geom_features_torch(
            coord_n_ca_c_o=coord_n_ca_c_o,
            coord_mask=coord_mask,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            has_3d_edge=has_3d_edge,
            rev_edge_slot=rev_edge_slot,
            apc_mi_val=apc_mi_val,
            num_rbf=self.cfg.num_rbf,
            max_rel_pos=self.cfg.max_rel_pos,
            pair_src_atoms=self._pair_src_atoms,
            pair_dst_atoms=self._pair_dst_atoms,
            rbf_mu=self._rbf_mu,
        )
        res_mask_f = res_mask.unsqueeze(-1).to(base_node_feat.dtype)
        edge_mask_f = edge_mask.unsqueeze(-1).to(edge_in.dtype)

        node_in = torch.cat([base_node_feat.to(torch.float32), torsions], dim=-1) * res_mask.unsqueeze(-1).to(torch.float32)
        edge_in = edge_in * edge_mask.unsqueeze(-1).to(torch.float32)

        mod_emb = self.modality_emb(regimes.to(torch.long)).unsqueeze(1)
        h = self.node_ln(self.node_proj(node_in) + mod_emb) * res_mask_f.to(mod_emb.dtype)
        e = self.edge_ln(self.edge_proj(edge_in)) * edge_mask_f.to(mod_emb.dtype)

        flat_edge_idx = _build_flat_edge_idx(nbr_idx, edge_mask)
        for layer in self.layers:
            h, e = layer(h, e, nbr_idx, res_mask, edge_mask, flat_edge_idx=flat_edge_idx)

        h_out = self.out_node_ln(h) * res_mask.unsqueeze(-1).to(h.dtype)
        e_out = self.out_edge_ln(e) * edge_mask.unsqueeze(-1).to(e.dtype)
        return h_out, e_out

    def forward(
        self,
        batch: dict[str, Any],
        *,
        return_aux: bool = False,
    ) -> VepPottsOutputs:
        """1-pass forward strictly isolated from `aa_u8`, `homolog_aa_u8`, and all targets."""
        res_mask = batch["res_mask"]
        nbr_idx = batch["nbr_idx"]
        edge_mask = batch["edge_mask"]
        rev_edge_slot = batch["rev_edge_slot"]

        h_out, e_out = self.encode_backbone(
            base_node_feat=batch["base_node_feat"],
            coord_n_ca_c_o=batch["coord_n_ca_c_o"],
            coord_mask=batch["coord_mask"],
            regimes=batch["regimes"],
            nbr_idx=nbr_idx,
            res_mask=res_mask,
            edge_mask=edge_mask,
            has_3d_edge=batch["has_3d_edge"],
            rev_edge_slot=rev_edge_slot,
            apc_mi_val=batch["apc_mi_val"],
        )

        # Core Potts & indel heads (exact fp32 gauge & symmetrization)
        h_raw = self.head_h(h_out)
        j_raw = self.head_j2(F.gelu(self.head_j1(e_out)))
        h_i, j_ij = symmetrize_and_gauge_potts(
            h_raw=h_raw,
            j_raw=j_raw,
            nbr_idx=nbr_idx,
            rev_edge_slot=rev_edge_slot,
            res_mask=res_mask,
            edge_mask=edge_mask,
        )
        with torch.amp.autocast(device_type=h_out.device.type, enabled=False):
            res_f = res_mask.unsqueeze(-1).to(torch.float32)
            indel_logits = self.head_indel(h_out.to(torch.float32)) * res_f

            aux_out: VepAuxOutputs | None = None
            if return_aux:
                h32 = h_out.to(torch.float32)
                aux_out = VepAuxOutputs(
                    interface_logits=(self.aux_interface(h32).squeeze(-1) * res_mask.to(torch.float32)),
                    func_site_logits=(self.aux_func_sites(h32) * res_f),
                    dynamics_pred=(self.aux_dynamics(h32) * res_f),
                    pvtopo_logits=(self.aux_pvtopo(h32) * res_f),
                    phylo_rate_pred=(self.aux_phylo_rate(h32) * res_f),
                )

        return VepPottsOutputs(
            h_i=h_i,
            J_ij=j_ij,
            indel_logits=indel_logits,
            aux=aux_out,
        )


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Counts total, inference-only (exported to PVVEP01), and training-only aux parameters."""
    unwrapped = getattr(model, "_orig_mod", model)
    total = 0
    aux = 0
    for name, p in unwrapped.named_parameters():
        n = int(p.numel())
        total += n
        if name.startswith("aux_"):
            aux += n
    return {
        "total_params": total,
        "inference_params": total - aux,
        "aux_params": aux,
    }


# ---------------------------------------------------------------------------
# Exact O(L * K) Analytic Potts Energy, Pseudolikelihood Logits & Delta-E
# ---------------------------------------------------------------------------


def potts_conditional_logits(
    h_i: Tensor,  # [B, L, 20] fp32
    J_ij: Tensor,  # [B, L, K, 20, 20] fp32 (reciprocal-masked & symmetric)
    nbr_idx: Tensor,  # [B, L, K] long
    edge_mask: Tensor,  # [B, L, K] bool
    seq_aa: Tensor,  # [B, L] long (0..19 canonical, >=20 gap/unk)
) -> Tensor:
    """Computes exact fp32 conditional Potts logits `ell_i(a | x_{-i}) = h_i(a) + sum_j J_ij(a, x_j)`."""
    device = h_i.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        bsz, seq_len, k = nbr_idx.shape
        safe_j = torch.where(edge_mask, nbr_idx.to(torch.long), torch.zeros_like(nbr_idx, dtype=torch.long))
        b_idx = torch.arange(bsz, device=device, dtype=torch.long)[:, None, None]
        nbr_aa = seq_aa[b_idx, safe_j]  # [B, L, K]
        valid_nbr_aa = edge_mask & (nbr_aa >= 0) & (nbr_aa < NUM_AA_CHANNELS)
        safe_aa = torch.where(valid_nbr_aa, nbr_aa.to(torch.long), torch.zeros_like(nbr_aa, dtype=torch.long))

        # Gather column x_j from J_ij[b, i, s, :, x_j] -> [B, L, K, 20]
        gather_idx = safe_aa.unsqueeze(-1).unsqueeze(-1).expand(bsz, seq_len, k, NUM_AA_CHANNELS, 1)
        j_col = torch.gather(J_ij.to(torch.float32), dim=-1, index=gather_idx).squeeze(-1)
        j_sum = (j_col * valid_nbr_aa.unsqueeze(-1).to(torch.float32)).sum(dim=2)
        return h_i.to(torch.float32) + j_sum


def potts_total_energy(
    h_i: Tensor,  # [B, L, 20]
    J_ij: Tensor,  # [B, L, K, 20, 20]
    nbr_idx: Tensor,  # [B, L, K]
    res_mask: Tensor,  # [B, L] bool
    edge_mask: Tensor,  # [B, L, K] bool
    seq_aa: Tensor,  # [B, L] long
) -> Tensor:
    """Computes exact undirected scalar Potts energy `E(x) = sum_i h_i(x_i) + 0.5 * sum_{i,j} J_ij(x_i, x_j)`."""
    device = h_i.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        bsz, seq_len, k = nbr_idx.shape
        valid_i = res_mask & (seq_aa >= 0) & (seq_aa < NUM_AA_CHANNELS)
        safe_i = torch.where(valid_i, seq_aa.to(torch.long), torch.zeros_like(seq_aa, dtype=torch.long))

        h_term = torch.gather(h_i.to(torch.float32), dim=-1, index=safe_i.unsqueeze(-1)).squeeze(-1)
        h_sum = (h_term * valid_i.to(torch.float32)).sum(dim=1)

        safe_j = torch.where(edge_mask, nbr_idx.to(torch.long), torch.zeros_like(nbr_idx, dtype=torch.long))
        b_idx = torch.arange(bsz, device=device, dtype=torch.long)[:, None, None]
        nbr_aa = seq_aa[b_idx, safe_j]
        valid_pair = valid_i.unsqueeze(-1) & edge_mask & (nbr_aa >= 0) & (nbr_aa < NUM_AA_CHANNELS)
        safe_aa_j = torch.where(valid_pair, nbr_aa.to(torch.long), torch.zeros_like(nbr_aa, dtype=torch.long))
        safe_aa_i = safe_i.unsqueeze(-1).expand(bsz, seq_len, k)

        # J_ij[b, i, s, x_i, x_j]
        i_idx = torch.arange(seq_len, device=device, dtype=torch.long)[None, :, None]
        k_idx = torch.arange(k, device=device, dtype=torch.long)[None, None, :]
        j_vals = J_ij.to(torch.float32)[b_idx, i_idx, k_idx, safe_aa_i, safe_aa_j]
        j_sum = 0.5 * (j_vals * valid_pair.to(torch.float32)).sum(dim=(1, 2))
        return h_sum + j_sum


def score_single_mutant_delta_e(
    h_i: Tensor,  # [B, L, 20]
    J_ij: Tensor,  # [B, L, K, 20, 20]
    nbr_idx: Tensor,  # [B, L, K]
    edge_mask: Tensor,  # [B, L, K] bool
    wt_aa: Tensor,  # [B, L] long
) -> Tensor:
    """Computes exact analytic `[B, L, 20]` single-mutant Delta-E = E(x_{i->a}) - E(x_wt) in O(L*K)."""
    with torch.amp.autocast(device_type=h_i.device.type, enabled=False):
        cond = potts_conditional_logits(h_i, J_ij, nbr_idx, edge_mask, wt_aa)
        valid_wt = (wt_aa >= 0) & (wt_aa < NUM_AA_CHANNELS)
        safe_wt = torch.where(valid_wt, wt_aa.to(torch.long), torch.zeros_like(wt_aa, dtype=torch.long))
        wt_logit = torch.gather(cond, dim=-1, index=safe_wt.unsqueeze(-1))
        return (cond - wt_logit) * valid_wt.unsqueeze(-1).to(torch.float32)


def score_multi_mutant_delta_e(
    h_i: Tensor,  # [L, 20]
    J_ij: Tensor,  # [L, K, 20, 20]
    nbr_idx: Tensor,  # [L, K]
    edge_mask: Tensor,  # [L, K] bool
    wt_aa: Tensor,  # [L] long
    mutations: list[tuple[int, int]],  # [(pos0, mut_aa), ...]
) -> float:
    """Computes exact analytic multi-mutant Delta-E = E(x_mut) - E(x_wt) including pairwise epistasis."""
    if not mutations:
        return 0.0
    mut_map: dict[int, int] = {}
    for pos, aa in mutations:
        if aa < 0 or aa >= NUM_AA_CHANNELS:
            raise ValueError(f"Mutation AA must be in 0..19, got {aa}")
        mut_map[int(pos)] = int(aa)

    single_de = score_single_mutant_delta_e(
        h_i.unsqueeze(0),
        J_ij.unsqueeze(0),
        nbr_idx.unsqueeze(0),
        edge_mask.unsqueeze(0),
        wt_aa.unsqueeze(0),
    )[0]  # [L, 20]

    total = 0.0
    for pos, m_aa in mut_map.items():
        total += float(single_de[pos, m_aa].item())

    # Exact epistatic coupling correction: 0.5 * sum_{i in M, j in M} (J(m_i,m_j) - J(m_i,w_j) - J(w_i,m_j) + J(w_i,w_j))
    epistasis = 0.0
    j32 = J_ij.to(torch.float32)
    nbr_np = nbr_idx.detach().cpu().tolist()
    em_np = edge_mask.detach().cpu().tolist()
    wt_np = wt_aa.detach().cpu().tolist()
    for pos_i, m_i in mut_map.items():
        w_i = int(wt_np[pos_i])
        if w_i < 0 or w_i >= NUM_AA_CHANNELS:
            continue
        for slot, (pos_j, valid) in enumerate(zip(nbr_np[pos_i], em_np[pos_i])):
            if not valid or pos_j not in mut_map:
                continue
            w_j = int(wt_np[pos_j])
            if w_j < 0 or w_j >= NUM_AA_CHANNELS:
                continue
            m_j = mut_map[pos_j]
            epistasis += float(
                (
                    j32[pos_i, slot, m_i, m_j]
                    - j32[pos_i, slot, m_i, w_j]
                    - j32[pos_i, slot, w_i, m_j]
                    + j32[pos_i, slot, w_i, w_j]
                ).item()
            )
    return total + 0.5 * epistasis
