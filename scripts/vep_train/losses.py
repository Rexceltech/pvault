# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exact fp32 multi-homolog Potts pseudolikelihood, clade-balanced deep-MSA KL,
indel tolerance loss, J_ij L2 regularization, and strictly masked 5-head privileged aux losses.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
from torch import Tensor
import torch.nn.functional as F

from .constants import (
    AuxPresenceFlags,
    NUM_AA_CHANNELS,
    NUM_PVTOPO_STATES,
    ResidueAuxBits,
)
from .model import VepPottsOutputs, potts_conditional_logits

_KL_EPS: float = 1.0e-7


@dataclass(frozen=True)
class VepLossWeights:
    """Individually toggleable loss multipliers for primary Potts/indel and all 5 privileged aux heads."""

    w_potts_wt: float = 1.0
    w_potts_homolog: float = 0.5
    w_deep_kl: float = 0.5
    w_indel: float = 0.25
    w_j_l2: float = 1.0e-2
    # 5 ablatable training-only privileged auxiliary heads (set any to 0.0 for clean ablation)
    w_aux_interface: float = 0.10
    w_aux_func_sites: float = 0.15
    w_aux_dynamics: float = 0.10
    w_aux_pvtopo: float = 0.10
    w_aux_phylo_rate: float = 0.05
    # Positive class weights for sparse binary site heads
    interface_pos_weight: float = 4.0
    func_site_pos_weight: float = 8.0

    def __post_init__(self) -> None:
        for k, v in asdict(self).items():
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"Loss weight {k} must be finite >= 0.0, got {v!r}")
        if self.interface_pos_weight <= 0.0 or self.func_site_pos_weight <= 0.0:
            raise ValueError("pos_weight values must be > 0.0")

    def any_aux_enabled(self) -> bool:
        return (
            self.w_aux_interface > 0.0
            or self.w_aux_func_sites > 0.0
            or self.w_aux_dynamics > 0.0
            or self.w_aux_pvtopo > 0.0
            or self.w_aux_phylo_rate > 0.0
        )

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class VepLossBreakdown:
    """Total differentiable loss + per-term scalar telemetry."""

    total: Tensor
    potts_wt_nll: Tensor
    potts_homolog_nll: Tensor
    deep_kl: Tensor
    indel_bce: Tensor
    j_l2: Tensor
    aux_interface: Tensor
    aux_func_sites: Tensor
    aux_dynamics: Tensor
    aux_pvtopo: Tensor
    aux_phylo_rate: Tensor

    def as_float_dict(self) -> dict[str, float]:
        return {
            "total": float(self.total.detach().item()),
            "potts_wt_nll": float(self.potts_wt_nll.detach().item()),
            "potts_homolog_nll": float(self.potts_homolog_nll.detach().item()),
            "deep_kl": float(self.deep_kl.detach().item()),
            "indel_bce": float(self.indel_bce.detach().item()),
            "j_l2": float(self.j_l2.detach().item()),
            "aux_interface": float(self.aux_interface.detach().item()),
            "aux_func_sites": float(self.aux_func_sites.detach().item()),
            "aux_dynamics": float(self.aux_dynamics.detach().item()),
            "aux_pvtopo": float(self.aux_pvtopo.detach().item()),
            "aux_phylo_rate": float(self.aux_phylo_rate.detach().item()),
        }


def _zero_like_grad(ref: Tensor) -> Tensor:
    return ref.sum() * 0.0


def _masked_potts_nll(
    cond_logits: Tensor,  # [B, L, 20] fp32
    seq_aa: Tensor,  # [B, L] long
    res_mask: Tensor,  # [B, L] bool
) -> tuple[Tensor, Tensor]:
    """Returns `(nll_sum, valid_count)` in strict fp32."""
    valid = res_mask & (seq_aa >= 0) & (seq_aa < NUM_AA_CHANNELS)
    if not bool(valid.any().item()):
        return _zero_like_grad(cond_logits), cond_logits.new_tensor(0.0)
    safe_target = torch.where(valid, seq_aa.to(torch.long), torch.zeros_like(seq_aa, dtype=torch.long))
    log_probs = F.log_softmax(cond_logits.to(torch.float32), dim=-1)
    nll = -torch.gather(log_probs, dim=-1, index=safe_target.unsqueeze(-1)).squeeze(-1)
    valid_f = valid.to(torch.float32)
    return (nll * valid_f).sum(), valid_f.sum()


def compute_vep_losses(
    outputs: VepPottsOutputs,
    batch: dict[str, Any],
    weights: VepLossWeights,
) -> VepLossBreakdown:
    """Computes exact fp32 multi-homolog Potts pseudolikelihood + deep-MSA KL + indel + 5 masked aux losses."""
    device = outputs.h_i.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        h_i = outputs.h_i.to(torch.float32)
        j_ij = outputs.J_ij.to(torch.float32)
        indel_logits = outputs.indel_logits.to(torch.float32)

        res_mask = batch["res_mask"].to(device=device, dtype=torch.bool)
        nbr_idx = batch["nbr_idx"].to(device=device, dtype=torch.long)
        edge_mask = batch["edge_mask"].to(device=device, dtype=torch.bool)
        rev_edge_slot = batch["rev_edge_slot"].to(device=device, dtype=torch.long)
        aa_u8 = batch["aa_u8"].to(device=device, dtype=torch.long)
        aux_flags = batch["aux_flags"].to(device=device, dtype=torch.long)
        aux_site_flags = batch["aux_site_flags"].to(device=device, dtype=torch.long)
        aux_cont = batch["aux_cont"].to(device=device, dtype=torch.float32)

        # 1. WT Potts Pseudolikelihood (`log P(x_i | x_{-i})`)
        wt_cond = potts_conditional_logits(h_i, j_ij, nbr_idx, edge_mask, aa_u8)
        wt_nll_sum, wt_cnt = _masked_potts_nll(wt_cond, aa_u8, res_mask)
        potts_wt_nll = wt_nll_sum / wt_cnt.clamp_min(1.0)

        # 2. Multi-Homolog Potts Pseudolikelihood (sequential over <= 8 homolog rows to keep peak VRAM O(B*L*K*20))
        homolog_aa = batch["homolog_aa_u8"].to(device=device, dtype=torch.long)  # [B, H, L]
        homolog_valid = batch["homolog_valid"].to(device=device, dtype=torch.bool)  # [B, H]
        hom_loss_sum = _zero_like_grad(h_i)
        hom_cnt_sum = h_i.new_tensor(0.0)
        if weights.w_potts_homolog > 0.0 and bool(homolog_valid.any().item()):
            max_h = int(homolog_aa.shape[1])
            for h_slot in range(max_h):
                row_valid = homolog_valid[:, h_slot]
                if not bool(row_valid.any().item()):
                    continue
                h_seq = homolog_aa[:, h_slot, :]
                h_mask = res_mask & row_valid.unsqueeze(1)
                h_cond = potts_conditional_logits(h_i, j_ij, nbr_idx, edge_mask, h_seq)
                nll_s, cnt_s = _masked_potts_nll(h_cond, h_seq, h_mask)
                hom_loss_sum = hom_loss_sum + nll_s
                hom_cnt_sum = hom_cnt_sum + cnt_s
        potts_homolog_nll = (
            hom_loss_sum / hom_cnt_sum.clamp_min(1.0)
            if float(hom_cnt_sum.item()) > 0.0
            else _zero_like_grad(h_i)
        )

        # 3. Clade-Balanced Deep-MSA KL Divergence (`KL(q_phylo || P_potts(. | x_{-i}))`)
        deep_aa = batch["deep_aa_target"].to(device=device, dtype=torch.float32)  # [B, L, 20]
        deep_valid = batch["deep_msa_valid"].to(device=device, dtype=torch.bool) & res_mask
        if weights.w_deep_kl > 0.0 and bool(deep_valid.any().item()):
            log_p = F.log_softmax(wt_cond, dim=-1)
            q_clamped = deep_aa.clamp_min(_KL_EPS)
            # KL(q || p) = sum_a q_a * (log q_a - log p_a), ignoring q == 0 terms cleanly
            kl_per_site = torch.where(deep_aa > 0.0, deep_aa * (torch.log(q_clamped) - log_p), torch.zeros_like(log_p)).sum(dim=-1)
            dv_f = deep_valid.to(torch.float32)
            deep_kl = (kl_per_site * dv_f).sum() / dv_f.sum().clamp_min(1.0)
        else:
            deep_kl = _zero_like_grad(wt_cond)

        # 4. Clade-Balanced Indel Tolerance BCE (deep_del_prob, deep_ins_prob)
        indel_valid = (
            res_mask
            & ((aux_flags & int(AuxPresenceFlags.HAS_MSA)) != 0).unsqueeze(1)
            & ((aux_site_flags & int(ResidueAuxBits.HAS_MSA_COL)) != 0)
        )
        if weights.w_indel > 0.0 and bool(indel_valid.any().item()):
            indel_target = aux_cont[:, :, 2:4].clamp(0.0, 1.0)
            bce = F.binary_cross_entropy_with_logits(indel_logits, indel_target, reduction="none")  # [B, L, 2]
            iv_f = indel_valid.unsqueeze(-1).to(torch.float32)
            indel_bce = (bce * iv_f).sum() / (iv_f.sum() * 2.0).clamp_min(1.0)
        else:
            indel_bce = _zero_like_grad(indel_logits)

        # 5. Mild Pairwise Coupling J_ij L2 Penalty (strictly over reciprocal edges)
        recip_mask = (rev_edge_slot >= 0) & edge_mask
        recip_cnt = recip_mask.to(torch.float32).sum()
        if weights.w_j_l2 > 0.0 and float(recip_cnt.item()) > 0.0:
            j_l2 = (j_ij * j_ij).sum() / (recip_cnt * float(NUM_AA_CHANNELS * NUM_AA_CHANNELS)).clamp_min(1.0)
        else:
            j_l2 = _zero_like_grad(j_ij)

        # 6. Five Strictly Masked Training-Only Privileged Auxiliary Heads (`INV-VEP-AUX-MASK-1`)
        aux_interface = _zero_like_grad(h_i)
        aux_func_sites = _zero_like_grad(h_i)
        aux_dynamics = _zero_like_grad(h_i)
        aux_pvtopo = _zero_like_grad(h_i)
        aux_phylo_rate = _zero_like_grad(h_i)

        if outputs.aux is not None:
            aux = outputs.aux
            coord_mask = batch["coord_mask"].to(device=device, dtype=torch.bool)
            # Aux 1: BioAssembly 1 oligomer interface (positive-weighted BCE)
            if weights.w_aux_interface > 0.0:
                m_iface = (
                    res_mask
                    & ((aux_flags & int(AuxPresenceFlags.BIOASSEMBLY_INTERFACE)) != 0).unsqueeze(1)
                )
                if bool(m_iface.any().item()):
                    y_iface = ((aux_site_flags & int(ResidueAuxBits.BIOASSEMBLY_INTERFACE)) != 0).to(torch.float32)
                    pw = aux.interface_logits.new_tensor(weights.interface_pos_weight)
                    loss_map = F.binary_cross_entropy_with_logits(
                        aux.interface_logits.to(torch.float32), y_iface, pos_weight=pw, reduction="none"
                    )
                    mf = m_iface.to(torch.float32)
                    aux_interface = (loss_map * mf).sum() / mf.sum().clamp_min(1.0)
                else:
                    aux_interface = _zero_like_grad(aux.interface_logits)

            # Aux 2: BioLiP2 (ch 0..1) + Swiss-Prot ACT_SITE/BINDING/DISULFID/PTM/NUCLEIC_BIND (ch 2..6)
            if weights.w_aux_func_sites > 0.0:
                m_biolip = res_mask & ((aux_flags & int(AuxPresenceFlags.BIOLIP2_LIGAND_METAL)) != 0).unsqueeze(1)
                m_sprot = res_mask & ((aux_flags & int(AuxPresenceFlags.SPROT_ACTIVE_SITE)) != 0).unsqueeze(1)
                func_mask = torch.stack(
                    [m_biolip, m_biolip, m_sprot, m_sprot, m_sprot, m_sprot, m_sprot],
                    dim=-1,
                )  # [B, L, 7]
                if bool(func_mask.any().item()):
                    bits = (
                        int(ResidueAuxBits.BIOLIP2_LIGAND),
                        int(ResidueAuxBits.BIOLIP2_METAL),
                        int(ResidueAuxBits.SPROT_ACT_SITE),
                        int(ResidueAuxBits.SPROT_BINDING),
                        int(ResidueAuxBits.SPROT_DISULFID),
                        int(ResidueAuxBits.SPROT_PTM),
                        int(ResidueAuxBits.SPROT_NUCLEIC_BIND),
                    )
                    y_func = torch.stack(
                        [((aux_site_flags & b) != 0).to(torch.float32) for b in bits],
                        dim=-1,
                    )
                    pw = aux.func_site_logits.new_tensor(weights.func_site_pos_weight)
                    loss_map = F.binary_cross_entropy_with_logits(
                        aux.func_site_logits.to(torch.float32), y_func, pos_weight=pw, reduction="none"
                    )
                    mf = func_mask.to(torch.float32)
                    aux_func_sites = (loss_map * mf).sum() / mf.sum().clamp_min(1.0)
                else:
                    aux_func_sites = _zero_like_grad(aux.func_site_logits)

            # Aux 3: Conformer RMSF (ch 0) + Experimental z-scored B-factor (ch 1)
            if weights.w_aux_dynamics > 0.0:
                m_rmsf = (
                    res_mask
                    & ((aux_flags & int(AuxPresenceFlags.CONFORMER_RMSF)) != 0).unsqueeze(1)
                    & ((aux_site_flags & int(ResidueAuxBits.RMSF_VALID)) != 0)
                    & torch.isfinite(aux_cont[:, :, 0])
                )
                m_bfac = (
                    res_mask
                    & ((aux_flags & int(AuxPresenceFlags.NORM_BFACTOR)) != 0).unsqueeze(1)
                    & ((aux_site_flags & int(ResidueAuxBits.BFACTOR_VALID)) != 0)
                    & torch.isfinite(aux_cont[:, :, 1])
                )
                dyn_mask = torch.stack([m_rmsf, m_bfac], dim=-1)
                if bool(dyn_mask.any().item()):
                    y_dyn = aux_cont[:, :, 0:2].clamp(-10.0, 20.0)
                    loss_map = F.smooth_l1_loss(
                        aux.dynamics_pred.to(torch.float32), y_dyn, beta=0.5, reduction="none"
                    )
                    mf = dyn_mask.to(torch.float32)
                    aux_dynamics = (loss_map * mf).sum() / mf.sum().clamp_min(1.0)
                else:
                    aux_dynamics = _zero_like_grad(aux.dynamics_pred)

            # Aux 4: PVTOPO01 v2 13-state marginal posterior KL (strictly training-only target!)
            if weights.w_aux_pvtopo > 0.0:
                pv_target = batch["pvtopo_target"].to(device=device, dtype=torch.float32)
                m_pv = (
                    res_mask
                    & ((aux_flags & int(AuxPresenceFlags.PVTOPO_V2)) != 0).unsqueeze(1)
                    & (pv_target.sum(dim=-1) > 0.5)
                )
                if bool(m_pv.any().item()):
                    log_p = F.log_softmax(aux.pvtopo_logits.to(torch.float32), dim=-1)
                    q_c = pv_target.clamp_min(_KL_EPS)
                    kl = torch.where(pv_target > 0.0, pv_target * (torch.log(q_c) - log_p), torch.zeros_like(log_p)).sum(dim=-1)
                    mf = m_pv.to(torch.float32)
                    aux_pvtopo = (kl * mf).sum() / mf.sum().clamp_min(1.0)
                else:
                    aux_pvtopo = _zero_like_grad(aux.pvtopo_logits)

            # Aux 5: tax.pvtax cross-kingdom conservation & phylogenetic evolutionary rate
            if weights.w_aux_phylo_rate > 0.0:
                krate = batch["phylo_kingdom_rate"].to(device=device, dtype=torch.float32)
                m_kr = (
                    res_mask
                    & ((aux_flags & int(AuxPresenceFlags.PHYLO_KINGDOM_RATE)) != 0).unsqueeze(1)
                    & ((aux_site_flags & int(ResidueAuxBits.HAS_MSA_COL)) != 0)
                    & torch.all(torch.isfinite(krate), dim=-1)
                )
                if bool(m_kr.any().item()):
                    loss_map = F.smooth_l1_loss(
                        aux.phylo_rate_pred.to(torch.float32), krate.clamp(-10.0, 10.0), beta=0.5, reduction="none"
                    )
                    mf = m_kr.unsqueeze(-1).to(torch.float32)
                    aux_phylo_rate = (loss_map * mf).sum() / (mf.sum() * 2.0).clamp_min(1.0)
                else:
                    aux_phylo_rate = _zero_like_grad(aux.phylo_rate_pred)

        total = (
            weights.w_potts_wt * potts_wt_nll
            + weights.w_potts_homolog * potts_homolog_nll
            + weights.w_deep_kl * deep_kl
            + weights.w_indel * indel_bce
            + weights.w_j_l2 * j_l2
            + weights.w_aux_interface * aux_interface
            + weights.w_aux_func_sites * aux_func_sites
            + weights.w_aux_dynamics * aux_dynamics
            + weights.w_aux_pvtopo * aux_pvtopo
            + weights.w_aux_phylo_rate * aux_phylo_rate
        )
        return VepLossBreakdown(
            total=total,
            potts_wt_nll=potts_wt_nll,
            potts_homolog_nll=potts_homolog_nll,
            deep_kl=deep_kl,
            indel_bce=indel_bce,
            j_l2=j_l2,
            aux_interface=aux_interface,
            aux_func_sites=aux_func_sites,
            aux_dynamics=aux_dynamics,
            aux_pvtopo=aux_pvtopo,
            aux_phylo_rate=aux_phylo_rate,
        )
