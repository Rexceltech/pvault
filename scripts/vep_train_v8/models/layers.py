# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared BLIS-aligned MPNN layers, fp32 LayerNorm, global context gates, and Potts gauge helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..constants import NUM_AA_CHANNELS, PVVEP08_DEFAULT_LN_EPS

_NEG_POOL_FILL: Final[float] = -1.0e9


@dataclass(frozen=True, slots=True)
class MpnnLayerConfig:
    hidden_dim: int
    msg_dim: int
    ffn_dim: int
    global_ctx_bottleneck: int = 16
    dropout: float = 0.1
    ln_eps: float = PVVEP08_DEFAULT_LN_EPS


@dataclass(frozen=True, slots=True)
class TowerOutput:
    """Strictly unsupervised Potts + Durbin indel HMM + `ins_aa` outputs (`0` aux heads)."""

    h_i: Tensor
    j_ij: Tensor | None
    indel_hmm_logits: Tensor
    ins_aa_logits: Tensor
    h_gnn: Tensor | None = None
    h_skip: Tensor | None = None
    j_ij_unshrunk: Tensor | None = None
    j_u_dc: Tensor | None = None
    j_c_p: Tensor | None = None
    j_c_p_unshrunk: Tensor | None = None
    hopfield_w: Tensor | None = None
    hopfield_gamma_eff: Tensor | None = None
    hopfield_gamma_raw: Tensor | None = None
    gdca_pair_scale_eff: Tensor | None = None
    is_packed: bool = False


class Fp32LayerNorm(nn.LayerNorm):
    """Exact fp32 LayerNorm safe under `--amp bf16`."""

    def forward(self, x: Tensor) -> Tensor:
        orig_dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            y = F.layer_norm(
                x.to(torch.float32), self.normalized_shape,
                self.weight.to(torch.float32) if self.elementwise_affine else None,
                self.bias.to(torch.float32) if self.elementwise_affine else None,
                self.eps,
            )
            return y.to(orig_dtype)


class MaskedGlobalContextGate(nn.Module):
    """Padding-isolated O(L) Global Mean + Global Max FiLM context gate."""

    def __init__(self, channels: int, bottleneck: int = 16, ln_eps: float = PVVEP08_DEFAULT_LN_EPS) -> None:
        super().__init__()
        self.channels = channels
        self.bottleneck = bottleneck
        self.fc1 = nn.Linear(channels * 2, bottleneck)
        self.ln = Fp32LayerNorm(bottleneck, eps=ln_eps)
        self.fc2 = nn.Linear(bottleneck, channels * 2)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: Tensor, res_mask: Tensor) -> Tensor:
        orig_dtype = h.dtype
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            h32 = h.to(torch.float32)
            mask_f = res_mask.unsqueeze(-1).to(torch.float32)
            g_mean = (h32 * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
            g_max = h32.masked_fill(~res_mask.unsqueeze(-1), _NEG_POOL_FILL).max(dim=1).values
            g_max = g_max * res_mask.any(dim=1, keepdim=True).to(torch.float32)
            gamma_raw, beta = self.fc2(F.gelu(self.ln(self.fc1(torch.cat([g_mean, g_max], dim=-1))))).chunk(2, dim=-1)
            out: Tensor = (h32 * (2.0 * torch.sigmoid(gamma_raw)).unsqueeze(1) + beta.unsqueeze(1)) * mask_f
            return out.to(orig_dtype)


def build_flat_edge_idx(nbr_idx: Tensor, edge_mask: Tensor) -> Tensor:
    bsz, seq_len, _ = nbr_idx.shape
    device = nbr_idx.device
    batch_offsets = (torch.arange(bsz, device=device, dtype=torch.long) * seq_len)[:, None, None]
    self_idx = batch_offsets + torch.arange(seq_len, device=device, dtype=torch.long)[None, :, None]
    return torch.where(edge_mask, batch_offsets + nbr_idx.to(torch.long), self_idx)


def build_flat_edge_idx_rect(nbr_idx: Tensor, edge_mask: Tensor, n_max: int) -> Tensor:
    bsz, l_q, _ = nbr_idx.shape
    device = nbr_idx.device
    batch_offsets = (torch.arange(bsz, device=device, dtype=torch.long) * n_max)[:, None, None]
    self_idx = batch_offsets + torch.arange(l_q, device=device, dtype=torch.long)[None, :, None]
    return torch.where(edge_mask, batch_offsets + nbr_idx.to(torch.long).clamp(0, max(n_max - 1, 0)), self_idx)


def gather_node_neighbors(node_feat: Tensor, flat_edge_idx: Tensor) -> Tensor:
    bsz, seq_len, c = node_feat.shape
    return F.embedding(flat_edge_idx, node_feat.reshape(bsz * seq_len, c))


class EdgeGatedMpnnLayer(nn.Module):
    """Algebraic factored BLIS-aligned Edge-Gated MPNN layer + MaskedGlobalContextGate + FFN."""

    def __init__(self, cfg: MpnnLayerConfig) -> None:
        super().__init__()
        d, m, ffn, eps = cfg.hidden_dim, cfg.msg_dim, cfg.ffn_dim, cfg.ln_eps
        self.norm_node = Fp32LayerNorm(d, eps=eps)
        self.norm_edge = Fp32LayerNorm(d, eps=eps)
        self.w1_self = nn.Linear(d, m, bias=True)
        self.w1_nbr = nn.Linear(d, m, bias=False)
        self.w1_edge = nn.Linear(d, m, bias=False)
        self.w2 = nn.Linear(m, m)
        self.w3 = nn.Linear(m, d)
        self.w_gate = nn.Linear(m, d)
        self.global_ctx = MaskedGlobalContextGate(d, bottleneck=cfg.global_ctx_bottleneck, ln_eps=eps)
        self.norm_ffn = Fp32LayerNorm(d, eps=eps)
        self.ffn1 = nn.Linear(d, ffn)
        self.ffn2 = nn.Linear(ffn, d)
        self.norm_edge_node = Fp32LayerNorm(d, eps=eps)
        self.e1_self = nn.Linear(d, m, bias=True)
        self.e1_nbr = nn.Linear(d, m, bias=False)
        self.e1_edge = nn.Linear(d, m, bias=False)
        self.e2 = nn.Linear(m, d)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(
        self, h: Tensor, e: Tensor, nbr_idx: Tensor, res_mask: Tensor, edge_mask: Tensor, flat_edge_idx: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        res_f, edge_f = res_mask.unsqueeze(-1).to(h.dtype), edge_mask.unsqueeze(-1).to(e.dtype)
        fei = build_flat_edge_idx(nbr_idx, edge_mask) if flat_edge_idx is None else flat_edge_idx
        h_n, e_n = self.norm_node(h), self.norm_edge(e)
        m_mid = F.gelu(self.w2(F.gelu(self.w1_self(h_n).unsqueeze(2) + gather_node_neighbors(self.w1_nbr(h_n), fei) + self.w1_edge(e_n))))
        dh = ((torch.sigmoid(self.w_gate(m_mid)) * self.w3(m_mid)) * edge_f).sum(dim=2) / edge_f.sum(dim=2).clamp_min(1.0)
        h = self.global_ctx((h + self.drop(dh)) * res_f, res_mask)
        h = (h + self.drop(self.ffn2(self.drop(F.gelu(self.ffn1(self.norm_ffn(h))))))) * res_f
        h_en = self.norm_edge_node(h)
        de = self.e2(F.gelu(self.e1_self(h_en).unsqueeze(2) + gather_node_neighbors(self.e1_nbr(h_en), fei) + self.e1_edge(e_n)))
        return h, (e + self.drop(de)) * edge_f


class DualMaskEdgeGatedMpnnLayer(EdgeGatedMpnnLayer):
    """Exact BLIS `EdgeGatedMpnnLayer` with dual-mask static partner node retention."""

    def forward_dual_mask(
        self, h: Tensor, e: Tensor, h_partner_init: Tensor, nbr_idx: Tensor,
        query_mask: Tensor, active_node_mask: Tensor, edge_mask: Tensor, flat_edge_idx: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        n_max, l_q_max = h.shape[1], e.shape[1]
        q_mask_q = query_mask[:, :l_q_max]
        q_f, act_f, e_f = q_mask_q.unsqueeze(-1).to(h.dtype), active_node_mask.unsqueeze(-1).to(h.dtype), edge_mask.unsqueeze(-1).to(e.dtype)
        fei = build_flat_edge_idx_rect(nbr_idx, edge_mask, n_max) if flat_edge_idx is None else flat_edge_idx
        h_n, e_n = self.norm_node(h), self.norm_edge(e)
        m_mid = F.gelu(self.w2(F.gelu(self.w1_self(h_n[:, :l_q_max]).unsqueeze(2) + gather_node_neighbors(self.w1_nbr(h_n), fei) + self.w1_edge(e_n))))
        dh = ((torch.sigmoid(self.w_gate(m_mid)) * self.w3(m_mid)) * e_f).sum(dim=2) / e_f.sum(dim=2).clamp_min(1.0)
        h_q = self.global_ctx((h[:, :l_q_max] + self.drop(dh)) * q_f, q_mask_q)
        h_q = (h_q + self.drop(self.ffn2(self.drop(F.gelu(self.ffn1(self.norm_ffn(h_q))))))) * q_f
        h_q_pad = F.pad(h_q, (0, 0, 0, n_max - l_q_max)) if n_max > l_q_max else h_q
        h = torch.where(query_mask.unsqueeze(-1), h_q_pad, h_partner_init) * act_f
        h_en = self.norm_edge_node(h)
        de = self.e2(F.gelu(self.e1_self(h_en[:, :l_q_max]).unsqueeze(2) + gather_node_neighbors(self.e1_nbr(h_en), fei) + self.e1_edge(e_n)))
        return h, (e + self.drop(de)) * e_f


def segmented_global_context_gate(
    gc: MaskedGlobalContextGate, h: Tensor, res_mask: Tensor, batch_id: Tensor, num_proteins: int
) -> Tensor:
    orig_dtype = h.dtype
    with torch.amp.autocast(device_type=h.device.type, enabled=False):
        h32, d = h.to(torch.float32), h.shape[-1]
        mask_f, bid = res_mask.unsqueeze(-1).to(torch.float32), batch_id.to(torch.long)
        sum_buf = torch.zeros((num_proteins + 1, d), device=h.device, dtype=torch.float32).index_add(0, bid, h32 * mask_f)
        cnt_buf = torch.zeros((num_proteins + 1, 1), device=h.device, dtype=torch.float32).index_add(0, bid, mask_f)
        g_mean = sum_buf[:num_proteins] / cnt_buf[:num_proteins].clamp_min(1.0)
        h_for_max = torch.where(res_mask.unsqueeze(-1), h32, torch.full_like(h32, _NEG_POOL_FILL))
        max_buf = torch.full((num_proteins + 1, d), _NEG_POOL_FILL, device=h.device, dtype=torch.float32)
        max_buf.scatter_reduce_(0, bid.unsqueeze(-1).expand(-1, d), h_for_max, reduce="amax", include_self=True)
        g_max = max_buf[:num_proteins] * (cnt_buf[:num_proteins] > 0.5).to(torch.float32)
        gamma_raw, beta = gc.fc2(F.gelu(gc.ln(gc.fc1(torch.cat([g_mean, g_max], dim=-1))))).chunk(2, dim=-1)
        z_row = torch.zeros((1, d), device=h.device, dtype=torch.float32)
        gate_ext = torch.cat([2.0 * torch.sigmoid(gamma_raw), z_row], dim=0)
        beta_ext = torch.cat([beta, z_row], dim=0)
        return ((h32 * F.embedding(bid, gate_ext) + F.embedding(bid, beta_ext)) * mask_f).to(orig_dtype)


def mpnn_layer_forward_packed(
    layer: EdgeGatedMpnnLayer, h: Tensor, e: Tensor, flat_edge_idx: Tensor,
    res_mask: Tensor, edge_mask: Tensor, batch_id: Tensor, num_proteins: int,
) -> tuple[Tensor, Tensor]:
    res_f, edge_f = res_mask.unsqueeze(-1).to(h.dtype), edge_mask.unsqueeze(-1).to(e.dtype)
    h_n, e_n = layer.norm_node(h), layer.norm_edge(e)
    m_mid = F.gelu(layer.w2(F.gelu(layer.w1_self(h_n).unsqueeze(1) + F.embedding(flat_edge_idx, layer.w1_nbr(h_n)) + layer.w1_edge(e_n))))
    dh = ((torch.sigmoid(layer.w_gate(m_mid)) * layer.w3(m_mid)) * edge_f).sum(dim=1) / edge_f.sum(dim=1).clamp_min(1.0)
    h = segmented_global_context_gate(layer.global_ctx, (h + layer.drop(dh)) * res_f, res_mask, batch_id, num_proteins)
    h = (h + layer.drop(layer.ffn2(layer.drop(F.gelu(layer.ffn1(layer.norm_ffn(h))))))) * res_f
    h_e = layer.norm_edge_node(h)
    de = layer.e2(F.gelu(layer.e1_self(h_e).unsqueeze(1) + F.embedding(flat_edge_idx, layer.e1_nbr(h_e)) + layer.e1_edge(e_n)))
    return h, (e + layer.drop(de)) * edge_f


class TriuSymSkewIndex(nn.Module):
    """Constant index buffers mapping compact upper-triangular `(n*(n+1)/2, n*(n-1)/2)` <-> `[n, n]`."""

    sym_expand_flat: Tensor
    skew_expand_flat: Tensor
    skew_sign_flat: Tensor
    skew_r: Tensor

    def __init__(self, n: int) -> None:
        super().__init__()
        self.n = int(n)
        sym_r, sym_c = torch.triu_indices(self.n, self.n, offset=0)
        skew_r, skew_c = torch.triu_indices(self.n, self.n, offset=1)
        self.register_buffer("sym_r", sym_r, persistent=False)
        self.register_buffer("sym_c", sym_c, persistent=False)
        self.register_buffer("skew_r", skew_r, persistent=False)
        self.register_buffer("skew_c", skew_c, persistent=False)
        sym_lut = torch.empty((self.n, self.n), dtype=torch.long)
        for idx in range(int(sym_r.numel())):
            r, c = int(sym_r[idx]), int(sym_c[idx])
            sym_lut[r, c] = sym_lut[c, r] = idx
        skew_lut = torch.zeros((self.n, self.n), dtype=torch.long)
        skew_sgn = torch.zeros((self.n, self.n), dtype=torch.float32)
        for idx in range(int(skew_r.numel())):
            r, c = int(skew_r[idx]), int(skew_c[idx])
            skew_lut[r, c] = skew_lut[c, r] = idx
            skew_sgn[r, c], skew_sgn[c, r] = 1.0, -1.0
        self.register_buffer("sym_expand_flat", sym_lut.reshape(-1), persistent=False)
        self.register_buffer("skew_expand_flat", skew_lut.reshape(-1), persistent=False)
        self.register_buffer("skew_sign_flat", skew_sgn.reshape(-1), persistent=False)

    def reconstruct(self, y_sym: Tensor, y_skew: Tensor | None = None) -> Tensor:
        full = y_sym.index_select(-1, self.sym_expand_flat)
        if y_skew is not None and int(self.skew_r.numel()) > 0:
            full = full + y_skew.index_select(-1, self.skew_expand_flat) * self.skew_sign_flat.to(y_skew.dtype)
        return full.reshape(*y_sym.shape[:-1], self.n, self.n)


def symmetrize_and_gauge_potts(
    h_raw: Tensor, j_raw: Tensor, nbr_idx: Tensor, rev_edge_slot: Tensor, res_mask: Tensor, edge_mask: Tensor
) -> tuple[Tensor, Tensor]:
    """Exact fp32 zero-sum site fields & reciprocal-edge symmetric zero-sum couplings."""
    device = h_raw.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        h32 = h_raw.to(torch.float32)
        h_i = (h32 - h32.mean(dim=-1, keepdim=True)) * res_mask.unsqueeze(-1).to(torch.float32)
        bsz, seq_len, k, _ = j_raw.shape
        j32 = j_raw.to(torch.float32).reshape(bsz, seq_len, k, NUM_AA_CHANNELS, NUM_AA_CHANNELS)
        recip = (rev_edge_slot >= 0) & edge_mask
        safe_j = torch.where(recip, nbr_idx.to(torch.long), torch.zeros_like(nbr_idx, dtype=torch.long))
        safe_r = torch.where(recip, rev_edge_slot.to(torch.long), torch.zeros_like(rev_edge_slot, dtype=torch.long))
        b_idx = torch.arange(bsz, device=device, dtype=torch.long)[:, None, None]
        j_sym = 0.5 * (j32 + j32[b_idx, safe_j, safe_r].transpose(-1, -2))
        j_sym = j_sym - j_sym.mean(dim=-1, keepdim=True)
        j_sym = j_sym - j_sym.mean(dim=-2, keepdim=True)
        return h_i, j_sym * recip.to(torch.float32)[..., None, None]


def scatter_canonical_j_to_dense_masked(
    j_p: Tensor, pair_e_fwd: Tensor, pair_e_rev: Tensor, pair_mask: Tensor, bsz: int, seq_len: int, k: int
) -> Tensor:
    j_m = j_p.to(torch.float32) * pair_mask.to(torch.float32)[:, None, None]
    j_flat = j_m.new_zeros((bsz * seq_len * k, NUM_AA_CHANNELS, NUM_AA_CHANNELS))
    j_flat = j_flat.index_add(0, pair_e_fwd, j_m)
    j_flat = j_flat.index_add(0, pair_e_rev, j_m.transpose(-1, -2))
    return j_flat.reshape(bsz, seq_len, k, NUM_AA_CHANNELS, NUM_AA_CHANNELS)


def potts_conditional_logits_multi(
    h_i: Tensor, j_ij: Tensor, nbr_idx: Tensor, edge_mask: Tensor, all_seqs: Tensor
) -> Tensor:
    """Fused `(1 + H)` conditional Potts logits `[B, S, L, 20]` from dense `J_ij`."""
    device = h_i.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        bsz, seq_len, k = nbr_idx.shape
        num_slots = all_seqs.shape[1]
        em = edge_mask.to(torch.bool)
        b_off = (torch.arange(bsz, device=device, dtype=torch.long) * seq_len)[:, None, None]
        safe_j = torch.where(em, b_off + nbr_idx.to(torch.long), b_off)
        nbr_aa = all_seqs.transpose(1, 2).reshape(bsz * seq_len, num_slots)[safe_j]
        valid = em.unsqueeze(-1) & (nbr_aa >= 0) & (nbr_aa < NUM_AA_CHANNELS)
        safe_aa = torch.where(valid, nbr_aa.to(torch.long), torch.zeros_like(nbr_aa, dtype=torch.long))
        g_idx = safe_aa.unsqueeze(3).expand(bsz, seq_len, k, NUM_AA_CHANNELS, num_slots)
        j_sel = torch.gather(j_ij.to(torch.float32), dim=4, index=g_idx) * valid.unsqueeze(3).to(torch.float32)
        return h_i.to(torch.float32).unsqueeze(1) + j_sel.sum(dim=2).permute(0, 3, 1, 2)


def count_parameters(model: nn.Module) -> dict[str, int | float]:
    unwrapped = getattr(model, "_orig_mod", model)
    total = sum(int(p.numel()) for p in unwrapped.parameters())
    return {"total_params": total, "inference_params": total, "aux_params": 0, "inference_mib_fp32": round(float(total * 4) / float(1024 * 1024), 4)}
