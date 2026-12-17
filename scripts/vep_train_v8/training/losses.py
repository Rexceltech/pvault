# SPDX-License-Identifier: AGPL-3.0-or-later
"""Strictly unsupervised `PVVEP08` Potts + Durbin indel HMM + `ins_aa` losses (`0` aux heads)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor

from ..constants import NUM_AA_CHANNELS, ResidueAuxBits, StrEnum, TowerKind
from ..data.batching import EvoV6Batch, Struct3dBatch
from ..models.layers import TowerOutput, potts_conditional_logits_multi
from ..models.struct3d import quarantine_struct3d_query_edges

INDEL_HMM_MD_IDX: Final[int] = 0
INDEL_HMM_DD_IDX: Final[int] = 1
INDEL_HMM_MI_IDX: Final[int] = 2
INDEL_HMM_II_IDX: Final[int] = 3
LOSS_TERM_KEYS: Final[tuple[str, ...]] = (
    "total", "potts_wt", "homolog_nll", "deep_msa_kl", "indel_hmm", "ins_aa", "gauge_l2", "unmasked_wt_kl",
)


class MsaSupervisionPolicy(StrEnum):
    NO_UNMASKED_FULL_COPY = "no_unmasked_full_copy"
    ALL_VALID_TOKENS = "all_valid_tokens"


@dataclass(frozen=True, slots=True)
class LossWeights:
    """Strictly unsupervised loss weights for `Struct3dTowerV4` and `EvoTowerV6`."""

    w_potts_wt: float = 1.0
    wt_label_smoothing: float = 0.08
    w_homolog_nll: float = 1.0
    w_deep_msa_kl: float = 1.0
    w_indel_hmm: float = 0.50
    w_ins_aa: float = 0.25
    w_gauge_l2: float = 1.0e-4
    w_h_l2: float | None = None
    w_j_l2: float | None = None
    w_j_coev_l2: float | None = None
    w_hop_l2: float | None = None
    w_homolog_hop_off_frac: float = 0.0
    w_h_gnn_l2: float = 0.0
    w_unmasked_wt_kl: float = 0.0
    tjet_loss_alpha: float = 1.0
    msa_supervision_policy: MsaSupervisionPolicy = MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY

    def __post_init__(self) -> None:
        for name, val in (
            ("w_potts_wt", self.w_potts_wt), ("wt_label_smoothing", self.wt_label_smoothing),
            ("w_homolog_nll", self.w_homolog_nll), ("w_deep_msa_kl", self.w_deep_msa_kl),
            ("w_indel_hmm", self.w_indel_hmm), ("w_ins_aa", self.w_ins_aa),
            ("w_gauge_l2", self.w_gauge_l2), ("w_h_gnn_l2", self.w_h_gnn_l2),
            ("w_unmasked_wt_kl", self.w_unmasked_wt_kl), ("tjet_loss_alpha", self.tjet_loss_alpha),
        ):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"Loss weight {name} must be finite >= 0.0, got {val!r}")
        for name, opt in (
            ("w_h_l2", self.w_h_l2), ("w_j_l2", self.w_j_l2),
            ("w_j_coev_l2", self.w_j_coev_l2), ("w_hop_l2", self.w_hop_l2),
        ):
            if opt is not None and (not math.isfinite(opt) or opt < 0.0):
                raise ValueError(f"Loss weight {name} must be finite >= 0.0, got {opt!r}")
        if not math.isfinite(self.w_homolog_hop_off_frac) or not (0.0 <= self.w_homolog_hop_off_frac <= 1.0):
            raise ValueError(f"w_homolog_hop_off_frac must be in [0.0, 1.0], got {self.w_homolog_hop_off_frac!r}")
        if self.wt_label_smoothing >= 1.0:
            raise ValueError(f"wt_label_smoothing must be in [0, 1), got {self.wt_label_smoothing!r}")

    @property
    def effective_w_h_l2(self) -> float:
        return float(self.w_gauge_l2 if self.w_h_l2 is None else self.w_h_l2)

    @property
    def effective_w_j_l2(self) -> float:
        return float(self.w_gauge_l2 if self.w_j_l2 is None else self.w_j_l2)

    @property
    def effective_w_j_coev_l2(self) -> float:
        return float(self.effective_w_j_l2 if self.w_j_coev_l2 is None else self.w_j_coev_l2)

    @property
    def effective_w_hop_l2(self) -> float:
        return float(self.effective_w_j_l2 if self.w_hop_l2 is None else self.w_hop_l2)

    @classmethod
    def for_tower(cls, tower_kind: TowerKind) -> LossWeights:
        if tower_kind is TowerKind.STRUCT3D_V4:
            return cls(
                w_potts_wt=1.0, wt_label_smoothing=0.08, w_homolog_nll=1.0, w_deep_msa_kl=1.0,
                w_indel_hmm=0.25, w_ins_aa=0.15, w_gauge_l2=1.0e-4, w_h_l2=1.0e-3, w_j_l2=2.0e-2,
                tjet_loss_alpha=1.0, msa_supervision_policy=MsaSupervisionPolicy.ALL_VALID_TOKENS,
            )
        return cls(
            w_potts_wt=0.0, wt_label_smoothing=0.0, w_homolog_nll=1.0, w_deep_msa_kl=0.50,
            w_indel_hmm=0.50, w_ins_aa=0.25, w_gauge_l2=1.0e-4, w_h_l2=None, w_j_l2=None,
            tjet_loss_alpha=1.0, msa_supervision_policy=MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY,
        )


@dataclass(frozen=True, slots=True)
class LossBreakdown:
    """Detached-friendly fp32 loss tensor breakdown (`0` auxiliary heads)."""

    total: Tensor
    potts_wt: Tensor
    homolog_nll: Tensor
    deep_msa_kl: Tensor
    indel_hmm: Tensor
    ins_aa: Tensor
    gauge_l2: Tensor
    unmasked_wt_kl: Tensor

    def as_detached_tensor(self) -> Tensor:
        return torch.stack((
            self.total, self.potts_wt, self.homolog_nll, self.deep_msa_kl,
            self.indel_hmm, self.ins_aa, self.gauge_l2, self.unmasked_wt_kl,
        )).detach()

    def as_float_dict(self) -> dict[str, float]:
        return dict(zip(LOSS_TERM_KEYS, (float(v) for v in self.as_detached_tensor().cpu().tolist()), strict=True))


def indel_transition_simplex_torch(raw_logits: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Exact fp32 3-way M-simplex log-probs + independent D->D / I->I logits."""
    raw = raw_logits.to(torch.float32)
    z0 = torch.zeros_like(raw[..., :1])
    lmp = F.log_softmax(torch.cat([z0, raw[..., 0:1], raw[..., 2:3]], dim=-1), dim=-1)
    return lmp[..., 0], lmp[..., 1], lmp[..., 2], raw[..., 1], raw[..., 3]


def project_m_simplex_targets_torch(p_md_raw: Tensor, p_mi_raw: Tensor, *, mm_floor: float = 1.0e-4) -> tuple[Tensor, Tensor, Tensor]:
    p_md, p_mi = p_md_raw.to(torch.float32).clamp(0.0, 1.0), p_mi_raw.to(torch.float32).clamp(0.0, 1.0)
    s, cap = p_md + p_mi, 1.0 - float(mm_floor)
    scale = torch.where(s > cap, cap / s.clamp_min(1.0e-12), torch.ones_like(s))
    p_md_c, p_mi_c = p_md * scale, p_mi * scale
    return (1.0 - p_md_c - p_mi_c).clamp_min(float(mm_floor)), p_md_c, p_mi_c


def compute_indel_hmm_simplex_loss_stats_torch(
    indel_hmm_logits: Tensor, indel_target: Tensor, indel_valid_mask: Tensor, base_scope: Tensor, *, mm_floor: float = 1.0e-4,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact 3-way M-simplex CE + D->D / I->I BCE returning `(mean_loss, sum_loss, count)`."""
    l_mm, l_md, l_mi, z_dd, z_ii = indel_transition_simplex_torch(indel_hmm_logits)
    p_mm, p_md, p_mi = project_m_simplex_targets_torch(indel_target[..., 0], indel_target[..., 2], mm_floor=mm_floor)
    v_md = base_scope & ((indel_valid_mask & 1) != 0)
    v_mi = base_scope & ((indel_valid_mask & 4) != 0)
    v_dd = base_scope & ((indel_valid_mask & 2) != 0)
    v_ii = base_scope & ((indel_valid_mask & 8) != 0)
    v_both, v_mdo, v_mio = v_md & v_mi, v_md & (~v_mi), v_mi & (~v_md)

    ce_both = -(p_mm * l_mm + p_md * l_md + p_mi * l_mi)
    q_md, q_mi = indel_target[..., 0].to(torch.float32).clamp(0.0, 1.0), indel_target[..., 2].to(torch.float32).clamp(0.0, 1.0)
    ce_mdo = -(q_md * l_md + (1.0 - q_md) * torch.logaddexp(l_mm, l_mi))
    ce_mio = -(q_mi * l_mi + (1.0 - q_mi) * torch.logaddexp(l_mm, l_md))
    bce_dd = F.binary_cross_entropy_with_logits(z_dd, indel_target[..., 1].to(torch.float32).clamp(0.0, 1.0), reduction="none")
    bce_ii = F.binary_cross_entropy_with_logits(z_ii, indel_target[..., 3].to(torch.float32).clamp(0.0, 1.0), reduction="none")

    terms = ((ce_both, v_both), (ce_mdo, v_mdo), (ce_mio, v_mio), (bce_dd, v_dd), (bce_ii, v_ii))
    num = sum((t * m.to(torch.float32)).sum() for t, m in terms)
    den = sum(m.to(torch.float32).sum() for _, m in terms)
    assert isinstance(num, Tensor) and isinstance(den, Tensor)
    return torch.where(den > 0.0, num / den.clamp_min(1.0), torch.zeros_like(num)), num, den


def compute_indel_hmm_simplex_loss_torch(
    indel_hmm_logits: Tensor, indel_target: Tensor, indel_valid_mask: Tensor, base_scope: Tensor, *, mm_floor: float = 1.0e-4,
) -> Tensor:
    """Exact 3-way M-simplex CE + D->D / I->I BCE over canonical bitmask `{1:MD, 2:DD, 4:MI, 8:II}`."""
    return compute_indel_hmm_simplex_loss_stats_torch(
        indel_hmm_logits, indel_target, indel_valid_mask, base_scope, mm_floor=mm_floor
    )[0]


def potts_wt_and_homolog_nll_from_cond_multi(
    cond_logits: Tensor, res_mask: Tensor, aa_u8: Tensor, homolog_aa: Tensor, homolog_valid: Tensor,
    has_msa: Tensor, site_weight: Tensor, *, w_potts_wt: float = 1.0, wt_label_smoothing: float = 0.0, w_homolog_nll: float = 1.0,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Exact fp32 WT + multi-homolog Potts pseudo-NLL."""
    lp_all = F.log_softmax(cond_logits.to(torch.float32), dim=-1)
    wt_lp = lp_all[:, 0]
    wt_v = res_mask & (aa_u8 >= 0) & (aa_u8 < NUM_AA_CHANNELS)
    wt_nll = -wt_lp.gather(-1, torch.where(wt_v, aa_u8, torch.zeros_like(aa_u8)).unsqueeze(-1)).squeeze(-1)
    wt_vf = wt_v.to(torch.float32)
    wt_cnt = wt_vf.sum().clamp_min(1.0)
    potts_wt = (wt_nll * wt_vf).sum() / wt_cnt
    if w_potts_wt > 0.0:
        tok = (1.0 - wt_label_smoothing) * wt_nll + wt_label_smoothing * (-wt_lp.mean(dim=-1)) if wt_label_smoothing > 0.0 else wt_nll
        weighted_wt = float(w_potts_wt) * ((tok * wt_vf).sum() / wt_cnt)
    else:
        weighted_wt = cond_logits.sum() * 0.0

    if w_homolog_nll > 0.0 and homolog_aa.shape[1] > 0:
        row_ok = homolog_valid & has_msa.unsqueeze(1)
        inv_slots = (1.0 / row_ok.to(torch.float32).sum(dim=1).clamp_min(1.0)).view(-1, 1, 1)
        hv = res_mask.unsqueeze(1) & row_ok.unsqueeze(2) & (homolog_aa >= 0) & (homolog_aa < NUM_AA_CHANNELS)
        h_nll = -lp_all[:, 1:].gather(-1, torch.where(hv, homolog_aa, torch.zeros_like(homolog_aa)).unsqueeze(-1)).squeeze(-1)
        hf = hv.to(torch.float32) * inv_slots * site_weight.unsqueeze(1)
        potts_hom = (h_nll * hf).sum() / hf.sum().clamp_min(1.0)
    else:
        potts_hom = cond_logits.sum() * 0.0
    return wt_lp, potts_wt, weighted_wt, potts_hom


def hopfield_conditional_logits_padded(hopfield_w: Tensor, hopfield_gamma_eff: Tensor, seq_stack: Tensor, valid_mask: Tensor) -> Tensor:
    """Exact zero-diagonal Global Hopfield conditional logits `[B, M, L, 20]` (padded)."""
    w_f = hopfield_w.to(torch.float32)
    b, m, l_max = seq_stack.shape
    r = w_f.shape[-1]
    valid = (seq_stack >= 0) & (seq_stack < NUM_AA_CHANNELS) & valid_mask
    safe = torch.where(valid, seq_stack.to(torch.long), torch.zeros_like(seq_stack, dtype=torch.long))
    w_x = w_f.unsqueeze(1).expand(b, m, l_max, NUM_AA_CHANNELS, r).gather(
        3, safe[:, :, :, None, None].expand(b, m, l_max, 1, r)
    ).squeeze(3) * valid.unsqueeze(-1).to(torch.float32)
    s_minus = (w_x.sum(dim=2, keepdim=True) - w_x) * hopfield_gamma_eff.to(torch.float32)[:, None, None, :]
    return torch.einsum("blar,bmlr->bmla", w_f, s_minus)


def hopfield_conditional_logits_packed(
    hopfield_w: Tensor, hopfield_gamma_eff: Tensor, seq_stack: Tensor, valid_mask: Tensor, batch_id: Tensor, num_proteins: int,
) -> Tensor:
    """Exact zero-diagonal Global Hopfield conditional logits `[M, N_pad, 20]` (packed)."""
    w_f = hopfield_w.to(torch.float32)
    m, n_pad = seq_stack.shape
    r = w_f.shape[-1]
    valid = (seq_stack >= 0) & (seq_stack < NUM_AA_CHANNELS) & valid_mask
    safe = torch.where(valid, seq_stack.to(torch.long), torch.zeros_like(seq_stack, dtype=torch.long))
    w_x = w_f.unsqueeze(0).expand(m, n_pad, NUM_AA_CHANNELS, r).gather(
        2, safe[:, :, None, None].expand(m, n_pad, 1, r)
    ).squeeze(2) * valid.unsqueeze(-1).to(torch.float32)
    bid = batch_id.to(torch.long)
    s_prot = torch.zeros((m, num_proteins + 1, r), device=w_f.device, dtype=torch.float32)
    s_prot.index_add_(1, bid, w_x)
    g_ext = torch.cat([hopfield_gamma_eff.to(torch.float32), torch.zeros((1, r), device=w_f.device, dtype=torch.float32)], dim=0)
    s_minus = (s_prot[:, bid, :] - w_x) * F.embedding(bid, g_ext).unsqueeze(0)
    return torch.einsum("nar,mnr->mna", w_f, s_minus)


def _lowrank_gdca_flat_cond_logits(
    h_flat: Tensor, j_u_dc: Tensor, j_c_p: Tensor, pair_u: Tensor, pair_v: Tensor, pair_mask: Tensor,
    seq_flat: Tensor, valid_flat: Tensor, *, gdca_u: Tensor | None, gdca_v: Tensor | None, gdca_j: Tensor | None,
    gdca_pair_scale_eff: Tensor | None,
) -> Tensor:
    """Shared fp32 flat `[M, N, 20]` conditional logits kernel for both packed and padded EvoV6 batches."""
    device, (m, n_tot), r = h_flat.device, seq_flat.shape, j_u_dc.shape[-1]
    safe = seq_flat.clamp(0, NUM_AA_CHANNELS - 1).to(torch.long)
    v_f, u_f, c_f, pm_f = valid_flat.to(torch.float32), j_u_dc.to(torch.float32), j_c_p.to(torch.float32), pair_mask.to(torch.float32)
    z_site = u_f[safe] * v_f.unsqueeze(-1)
    pu, pv = pair_u.to(torch.long), pair_v.to(torch.long)
    acc_r = torch.zeros((m, n_tot, r), device=device, dtype=torch.float32)
    acc_r.scatter_add_(1, pu[None, :, None].expand(m, pu.shape[0], r), torch.einsum("prq,mpq->mpr", c_f, z_site[:, pv, :]) * pm_f[None, :, None])
    acc_r.scatter_add_(1, pv[None, :, None].expand(m, pv.shape[0], r), torch.einsum("prq,mpr->mpq", c_f, z_site[:, pu, :]) * pm_f[None, :, None])
    cond = h_flat.to(torch.float32).unsqueeze(0) + torch.einsum("ar,mnr->mna", u_f, acc_r)
    if gdca_u is not None and gdca_v is not None and gdca_j is not None and gdca_pair_scale_eff is not None and gdca_u.numel() > 0:
        gu, gv = gdca_u.to(torch.long), gdca_v.to(torch.long)
        s_g, g_j = gdca_pair_scale_eff.to(torch.float32).view(1, -1, 1), gdca_j.to(torch.float32)
        aa_u, aa_v = safe[:, gu], safe[:, gv]
        msg_u = g_j.unsqueeze(0).expand(m, -1, NUM_AA_CHANNELS, NUM_AA_CHANNELS).gather(3, aa_v[:, :, None, None].expand(m, -1, NUM_AA_CHANNELS, 1)).squeeze(3) * (v_f[:, gv].unsqueeze(-1) * s_g)
        msg_v = g_j.unsqueeze(0).expand(m, -1, NUM_AA_CHANNELS, NUM_AA_CHANNELS).gather(2, aa_u[:, :, None, None].expand(m, -1, 1, NUM_AA_CHANNELS)).squeeze(2) * (v_f[:, gu].unsqueeze(-1) * s_g)
        cond.scatter_add_(1, gu[None, :, None].expand(m, gu.shape[0], NUM_AA_CHANNELS), msg_u)
        cond.scatter_add_(1, gv[None, :, None].expand(m, gv.shape[0], NUM_AA_CHANNELS), msg_v)
    return cond


def packed_lowrank_and_gdca_cond_logits(
    h_i: Tensor, j_u_dc: Tensor, j_c_p: Tensor, pair_u: Tensor, pair_v: Tensor, pair_mask: Tensor,
    seq_stack: Tensor, valid_mask: Tensor, *, gdca_u: Tensor | None = None, gdca_v: Tensor | None = None,
    gdca_j: Tensor | None = None, gdca_pair_scale_eff: Tensor | None = None,
    hopfield_w: Tensor | None = None, hopfield_gamma_eff: Tensor | None = None,
    batch_id: Tensor | None = None, num_proteins: int = 0,
) -> Tensor:
    cond = _lowrank_gdca_flat_cond_logits(
        h_i, j_u_dc, j_c_p, pair_u, pair_v, pair_mask, seq_stack, valid_mask,
        gdca_u=gdca_u, gdca_v=gdca_v, gdca_j=gdca_j, gdca_pair_scale_eff=gdca_pair_scale_eff,
    )
    if hopfield_w is not None and hopfield_gamma_eff is not None and batch_id is not None and num_proteins > 0:
        cond = cond + hopfield_conditional_logits_packed(hopfield_w, hopfield_gamma_eff, seq_stack, valid_mask, batch_id, num_proteins)
    return cond


def padded_lowrank_and_gdca_cond_logits(
    h_i: Tensor, j_u_dc: Tensor, j_c_p: Tensor, pair_b: Tensor, pair_u: Tensor, pair_v: Tensor, pair_mask: Tensor,
    seq_stack: Tensor, valid_mask: Tensor, *, gdca_b: Tensor | None = None, gdca_u: Tensor | None = None,
    gdca_v: Tensor | None = None, gdca_j: Tensor | None = None, gdca_pair_scale_eff: Tensor | None = None,
    hopfield_w: Tensor | None = None, hopfield_gamma_eff: Tensor | None = None,
) -> Tensor:
    del pair_b, gdca_b
    b, m, l_max = seq_stack.shape
    cond_flat = _lowrank_gdca_flat_cond_logits(
        h_i.reshape(b * l_max, NUM_AA_CHANNELS), j_u_dc, j_c_p, pair_u, pair_v, pair_mask,
        seq_stack.permute(1, 0, 2).reshape(m, b * l_max), valid_mask.permute(1, 0, 2).reshape(m, b * l_max),
        gdca_u=gdca_u, gdca_v=gdca_v, gdca_j=gdca_j, gdca_pair_scale_eff=gdca_pair_scale_eff,
    )
    cond = cond_flat.view(m, b, l_max, NUM_AA_CHANNELS).permute(1, 0, 2, 3)
    if hopfield_w is not None and hopfield_gamma_eff is not None:
        cond = cond + hopfield_conditional_logits_padded(hopfield_w, hopfield_gamma_eff, seq_stack, valid_mask)
    return cond


def _masked_kl(q_target: Tensor, log_p: Tensor, mask: Tensor, weight: Tensor | None = None) -> Tensor:
    q = torch.where(mask.unsqueeze(-1), q_target, torch.zeros_like(q_target))
    kl_site = torch.where(q > 0.0, q * (torch.log(q.clamp_min(1.0e-8)) - log_p), torch.zeros_like(log_p)).sum(dim=-1)
    w = mask.to(torch.float32) * weight if weight is not None else mask.to(torch.float32)
    den = w.sum()
    return torch.where(den > 0.0, (kl_site * w).sum() / den.clamp_min(1.0), torch.zeros((), device=log_p.device, dtype=torch.float32))


def compute_struct3d_losses(
    outputs: TowerOutput, batch: Struct3dBatch, weights: LossWeights, *, active_homolog_slots: tuple[int, ...] | None = None,
) -> LossBreakdown:
    """Exact fp32 unsupervised losses for `Struct3dTowerV4` (`0` auxiliary heads)."""
    device = outputs.h_i.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        if outputs.j_ij is None:
            raise ValueError("Struct3dTowerV4 outputs must contain dense j_ij")
        h_i, j_ij = outputs.h_i.to(torch.float32), outputs.j_ij.to(torch.float32)
        indel_logits, ins_logits = outputs.indel_hmm_logits.to(torch.float32), outputs.ins_aa_logits.to(torch.float32)
        zero = torch.zeros((), device=device, dtype=torch.float32)

        res_mask = batch["res_mask"].to(device=device, dtype=torch.bool)
        nbr_idx, edge_mask, rev_slot = quarantine_struct3d_query_edges(
            batch["nbr_idx"].to(device), batch["edge_mask"].to(device), batch["rev_edge_slot"].to(device),
            batch["same_chain"].to(device), batch["query_lengths"].to(device), int(j_ij.shape[2]),
        )
        aa_u8 = batch["aa_u8"].to(device=device, dtype=torch.long)
        hom_aa = batch["homolog_aa_u8"].to(device=device, dtype=torch.long)
        hom_vp = batch["homolog_valid"].to(device=device, dtype=torch.bool)
        has_msa = batch["has_msa"].to(device=device, dtype=torch.bool)
        site_w = 1.0 + float(weights.tjet_loss_alpha) * batch["deep_t_jet"].to(device=device, dtype=torch.float32).clamp(0.0, 1.0)

        h_slots = active_homolog_slots if active_homolog_slots is not None else tuple(s for s in range(int(hom_vp.shape[1])) if bool(hom_vp[:, s].any().item()))
        if h_slots and weights.w_homolog_nll > 0.0:
            s_idx = torch.tensor(h_slots, device=device, dtype=torch.long)
            hom_aa_sel, hom_vp_sel = hom_aa.index_select(1, s_idx), hom_vp.index_select(1, s_idx)
            seq_stack = torch.cat([aa_u8.unsqueeze(1), hom_aa_sel], dim=1)
        else:
            hom_aa_sel, hom_vp_sel, seq_stack = hom_aa[:, :0, :], hom_vp[:, :0], aa_u8.unsqueeze(1)

        cond_all = potts_conditional_logits_multi(h_i, j_ij, nbr_idx, edge_mask, seq_stack)
        wt_lp, loss_wt, weighted_wt, loss_hom = potts_wt_and_homolog_nll_from_cond_multi(
            cond_all, res_mask, aa_u8, hom_aa_sel, hom_vp_sel, has_msa, site_w,
            w_potts_wt=weights.w_potts_wt, wt_label_smoothing=weights.wt_label_smoothing, w_homolog_nll=weights.w_homolog_nll,
        )
        deep_t = batch["deep_aa_target"].to(device=device, dtype=torch.float32)
        deep_v = batch["deep_msa_valid"].to(device=device, dtype=torch.bool) & res_mask & has_msa.unsqueeze(1) & torch.all(torch.isfinite(deep_t), dim=-1)
        loss_deep = _masked_kl(deep_t.clamp(0.0, 1.0), wt_lp, deep_v, site_w)

        has_msa_col = (batch["aux_site_flags"].to(device=device, dtype=torch.long) & int(ResidueAuxBits.HAS_MSA_COL)) != 0
        indel_ok = res_mask & has_msa.unsqueeze(1) & has_msa_col
        loss_indel = compute_indel_hmm_simplex_loss_torch(indel_logits, batch["indel_hmm_trans"].to(device), batch["indel_hmm_valid"].to(device, dtype=torch.long), indel_ok)
        ins_u8 = batch["indel_ins_aa_u8"].to(device=device, dtype=torch.long)
        loss_ins = _masked_kl(ins_u8.to(torch.float32) * (1.0 / 255.0), F.log_softmax(ins_logits, dim=-1), indel_ok & (ins_u8.sum(dim=-1) == 255))

        rm_f = res_mask.to(torch.float32)
        h_l2 = (h_i * h_i * rm_f.unsqueeze(-1)).sum() / (rm_f.sum().clamp_min(1.0) * float(NUM_AA_CHANNELS))
        recip_m = (edge_mask & (rev_slot >= 0)).to(torch.float32)
        j_reg = outputs.j_ij_unshrunk.to(torch.float32) if outputs.j_ij_unshrunk is not None else j_ij
        j_l2 = (j_reg * j_reg).sum() / (recip_m.sum() * float(NUM_AA_CHANNELS * NUM_AA_CHANNELS)).clamp_min(1.0)
        total = weighted_wt + weights.w_homolog_nll * loss_hom + weights.w_deep_msa_kl * loss_deep + weights.w_indel_hmm * loss_indel + weights.w_ins_aa * loss_ins + weights.effective_w_h_l2 * h_l2 + weights.effective_w_j_l2 * j_l2
        return LossBreakdown(total, loss_wt, loss_hom, loss_deep, loss_indel, loss_ins, h_l2 + j_l2, zero)


def _homolog_nll_from_cond(cond_hom: Tensor, hom_aa: Tensor, hw: Tensor, h_den: Tensor, zero: Tensor) -> Tensor:
    true_lp = F.log_softmax(cond_hom, dim=-1).gather(-1, hom_aa.clamp(0, NUM_AA_CHANNELS - 1).unsqueeze(-1)).squeeze(-1)
    return torch.where(h_den > 0.0, ((-true_lp) * hw).sum() / h_den.clamp_min(1.0), zero)


def compute_evo_v6_losses(outputs: TowerOutput, batch: EvoV6Batch, weights: LossWeights, *, decoupled_masking: bool = True) -> LossBreakdown:
    """Exact fp32 unsupervised losses for `EvoTowerV6` (packed or padded; `w_potts_wt == 0.0`)."""
    if weights.w_potts_wt != 0.0:
        raise ValueError(f"EvoTowerV6 requires w_potts_wt == 0.0 (anti-copy), got {weights.w_potts_wt}")
    if weights.msa_supervision_policy is not MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY:
        raise ValueError(f"EvoTowerV6 requires NO_UNMASKED_FULL_COPY, got {weights.msa_supervision_policy}")
    if outputs.j_u_dc is None or outputs.j_c_p is None:
        raise ValueError("EvoTowerV6 outputs must contain low-rank j_u_dc and j_c_p")

    device = outputs.h_i.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        h_i, j_u_dc, j_c_p = outputs.h_i.to(torch.float32), outputs.j_u_dc.to(torch.float32), outputs.j_c_p.to(torch.float32)
        indel_logits, ins_logits = outputs.indel_hmm_logits.to(torch.float32), outputs.ins_aa_logits.to(torch.float32)
        zero = torch.zeros((), device=device, dtype=torch.float32)

        res_mask = batch["res_mask"].to(device=device, dtype=torch.bool)
        aa_u8 = batch["aa_u8"].to(device=device, dtype=torch.long)
        hom_aa = batch["homolog_aa_u8"].to(device=device, dtype=torch.long)
        hom_vp = batch["homolog_valid"].to(device=device, dtype=torch.bool)
        site_w = 1.0 + float(weights.tjet_loss_alpha) * batch["deep_t_jet"].to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
        is_mv = batch["is_masked_view"].to(device=device, dtype=torch.bool)
        msa_cm = batch["msa_col_masked"].to(device=device, dtype=torch.bool)
        is_sr = batch["is_superres_tier"].to(device=device, dtype=torch.bool)
        pair_u, pair_v, pair_mask = batch["pair_u"].to(device, dtype=torch.long), batch["pair_v"].to(device, dtype=torch.long), batch["pair_mask"].to(device, dtype=torch.bool)
        gdca_u, gdca_v, gdca_j = batch["gdca_u"].to(device, dtype=torch.long), batch["gdca_v"].to(device, dtype=torch.long), batch["gdca_j"].to(device, dtype=torch.float32)
        has_hop = outputs.hopfield_w is not None and outputs.hopfield_gamma_eff is not None

        if batch["is_packed"]:
            bid = batch["batch_id"].to(device=device, dtype=torch.long)
            n_prot = int(batch["num_proteins"])
            sbid = bid.clamp(0, max(n_prot - 1, 0))
            is_mv_n, is_sr_n = is_mv[sbid], is_sr[sbid]
            hom_view = res_mask & (~is_mv_n) if decoupled_masking else res_mask
            kl_view = res_mask & is_mv_n if decoupled_masking else res_mask
            ctx_val = res_mask.unsqueeze(0) & (hom_aa < NUM_AA_CHANNELS)
            hom_val = hom_view.unsqueeze(0) & hom_vp[sbid].transpose(0, 1) & (hom_aa < NUM_AA_CHANNELS)
            cond_off = packed_lowrank_and_gdca_cond_logits(
                h_i, j_u_dc, j_c_p, pair_u, pair_v, pair_mask, hom_aa, ctx_val,
                gdca_u=gdca_u, gdca_v=gdca_v, gdca_j=gdca_j, gdca_pair_scale_eff=outputs.gdca_pair_scale_eff,
                hopfield_w=None, hopfield_gamma_eff=None, batch_id=bid, num_proteins=n_prot,
            )
            hop_logits = (
                hopfield_conditional_logits_packed(outputs.hopfield_w, outputs.hopfield_gamma_eff, hom_aa, ctx_val, bid, n_prot)
                if (has_hop and outputs.hopfield_w is not None and outputs.hopfield_gamma_eff is not None and n_prot > 0)
                else None
            )
            hw = hom_val.to(torch.float32) * site_w.unsqueeze(0)
        else:
            is_mv_n, is_sr_n = is_mv.unsqueeze(1), is_sr.unsqueeze(1)
            hom_view = res_mask & (~is_mv_n) if decoupled_masking else res_mask
            kl_view = res_mask & is_mv_n if decoupled_masking else res_mask
            ctx_val = res_mask.unsqueeze(1) & (hom_aa < NUM_AA_CHANNELS)
            hom_val = hom_view.unsqueeze(1) & hom_vp.unsqueeze(2) & (hom_aa < NUM_AA_CHANNELS)
            cond_off = padded_lowrank_and_gdca_cond_logits(
                h_i, j_u_dc, j_c_p, batch["pair_b"].to(device, dtype=torch.long), pair_u, pair_v, pair_mask, hom_aa, ctx_val,
                gdca_b=batch["gdca_b"].to(device, dtype=torch.long), gdca_u=gdca_u, gdca_v=gdca_v, gdca_j=gdca_j,
                gdca_pair_scale_eff=outputs.gdca_pair_scale_eff, hopfield_w=None, hopfield_gamma_eff=None,
            )
            hop_logits = (
                hopfield_conditional_logits_padded(outputs.hopfield_w, outputs.hopfield_gamma_eff, hom_aa, ctx_val)
                if (has_hop and outputs.hopfield_w is not None and outputs.hopfield_gamma_eff is not None)
                else None
            )
            hw = hom_val.to(torch.float32) * site_w.unsqueeze(1)

        h_den = hw.sum()
        hop_off_frac = float(weights.w_homolog_hop_off_frac)
        if hop_logits is None or hop_off_frac >= 1.0:
            loss_hom = _homolog_nll_from_cond(cond_off, hom_aa, hw, h_den, zero)
        elif hop_off_frac <= 0.0:
            loss_hom = _homolog_nll_from_cond(cond_off + hop_logits, hom_aa, hw, h_den, zero)
        else:
            loss_hom_on = _homolog_nll_from_cond(cond_off + hop_logits, hom_aa, hw, h_den, zero)
            loss_hom_off = _homolog_nll_from_cond(cond_off, hom_aa, hw, h_den, zero)
            loss_hom = (1.0 - hop_off_frac) * loss_hom_on + hop_off_frac * loss_hom_off

        lp_h = F.log_softmax(h_i, dim=-1)
        kl_mask = kl_view & batch["deep_msa_valid"].to(device, dtype=torch.bool) & (msa_cm | is_sr_n)
        loss_deep = _masked_kl(batch["deep_aa_target"].to(device, dtype=torch.float32).clamp(0.0, 1.0), lp_h, kl_mask, site_w)
        loss_indel = compute_indel_hmm_simplex_loss_torch(indel_logits, batch["indel_hmm_trans"].to(device), batch["indel_hmm_valid"].to(device, dtype=torch.long), res_mask)

        ins_u8 = batch["indel_ins_aa_u8"].to(device=device, dtype=torch.float32)
        ins_sum = ins_u8.sum(dim=-1)
        loss_ins = _masked_kl(ins_u8 / ins_sum.clamp_min(1.0).unsqueeze(-1), F.log_softmax(ins_logits, dim=-1), res_mask & (ins_sum > 127.0))

        rm_f = res_mask.to(torch.float32)
        rm_den = rm_f.sum().clamp_min(1.0)
        h_l2 = ((h_i * h_i).mean(dim=-1) * rm_f).sum() / rm_den
        h_gnn_l2 = ((outputs.h_gnn.to(torch.float32) ** 2).mean(dim=-1) * rm_f).sum() / rm_den if outputs.h_gnn is not None else zero
        c_reg = outputs.j_c_p_unshrunk.to(torch.float32) if outputs.j_c_p_unshrunk is not None else j_c_p
        gram = j_u_dc.T @ j_u_dc
        j_frob_sq = torch.einsum("ab,pbc,cd,pda->p", gram, c_reg, gram, c_reg.transpose(-1, -2)) / float(NUM_AA_CHANNELS * NUM_AA_CHANNELS)
        pm_f = pair_mask.to(torch.float32)
        pm_den = pm_f.sum().clamp_min(1.0)
        j_l2 = (j_frob_sq * pm_f).sum() / pm_den
        if weights.w_j_coev_l2 is None or j_frob_sq.numel() == 0:
            j_l2_weighted = weights.effective_w_j_l2 * j_l2
        else:
            is_loc_pair = batch["is_local_seq"].to(device=device).reshape(-1).index_select(0, batch["pair_e_fwd"].to(device=device, dtype=torch.long)) > 0.5
            w_pair = torch.where(
                is_loc_pair,
                j_frob_sq.new_full(j_frob_sq.shape, weights.effective_w_j_l2),
                j_frob_sq.new_full(j_frob_sq.shape, weights.effective_w_j_coev_l2),
            )
            j_l2_weighted = (w_pair * j_frob_sq * pm_f).sum() / pm_den

        if outputs.hopfield_w is not None:
            w_hop_f = outputs.hopfield_w.to(torch.float32)
            w_site_r = (w_hop_f * w_hop_f).mean(dim=-2) * rm_f.unsqueeze(-1)
            w_sq_r = (w_site_r.sum(dim=0) if w_site_r.ndim == 2 else w_site_r.sum(dim=(0, 1))) / rm_den
            if outputs.hopfield_gamma_raw is not None:
                # Exact scale-invariant variational nuclear norm: invariant under W -> a*W, gamma -> a^-2*gamma.
                hop_l2 = (F.softplus(outputs.hopfield_gamma_raw.to(torch.float32)) * w_sq_r).mean()
            else:
                hop_l2 = w_sq_r.mean()
        else:
            hop_l2 = zero

        loss_uwt = (
            _masked_kl(F.softmax(outputs.h_skip.to(torch.float32).detach(), dim=-1), lp_h, hom_view & (aa_u8 < NUM_AA_CHANNELS) & (~msa_cm))
            if (weights.w_unmasked_wt_kl > 0.0 and outputs.h_skip is not None)
            else zero
        )
        total = (
            weights.w_homolog_nll * loss_hom + weights.w_deep_msa_kl * loss_deep + weights.w_indel_hmm * loss_indel
            + weights.w_ins_aa * loss_ins + weights.effective_w_h_l2 * h_l2 + j_l2_weighted
            + weights.effective_w_hop_l2 * hop_l2
            + weights.w_h_gnn_l2 * h_gnn_l2 + weights.w_unmasked_wt_kl * loss_uwt
        )
        return LossBreakdown(total, zero, loss_hom, loss_deep, loss_indel, loss_ins, h_l2 + j_l2 + hop_l2, loss_uwt)
