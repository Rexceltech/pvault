# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exact fp32 multi-homolog Potts pseudolikelihood, clade-balanced deep-MSA KL,
indel tolerance loss, J_ij L2 regularization, and strictly masked 5-head privileged aux losses.

All reductions are strictly branchless on-device tensor ops (zero `.item()` CUDA pipeline stalls)
and sanitize masked targets via `torch.where(mask, target, 0.0)` before loss evaluation so
mixed valid/NaN batches never suffer IEEE-754 `NaN * 0.0 == NaN` gradient corruption.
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
    ModalityRegime,
    MsaSupervisionPolicy,
    NUM_AA_CHANNELS,
    ResidueAuxBits,
)
from .model import VepPottsOutputs, potts_conditional_logits

_KL_EPS: float = 1.0e-7

LOSS_TERM_KEYS: tuple[str, ...] = (
    "total",
    "potts_wt_nll",
    "potts_homolog_nll",
    "deep_kl",
    "indel_bce",
    "h_l2",
    "j_l2",
    "aux_interface",
    "aux_func_sites",
    "aux_dynamics",
    "aux_pvtopo",
    "aux_phylo_rate",
)


@dataclass(frozen=True)
class VepLossWeights:
    """Individually toggleable loss multipliers for primary Potts/indel and all 5 privileged aux heads."""

    w_potts_wt: float = 1.0
    # Optional regime-aware WT NLL multiplier for MSA-bearing samples (`DUAL_3D_MSA` / `MSA_ONLY`);
    # `None` defaults to `w_potts_wt` for bit-for-bit backward compatibility.
    w_potts_wt_with_msa: float | None = None
    # Label smoothing applied strictly to `STRUCT_3D_ONLY` WT cross-entropy (never to `homolog_nll`).
    wt_label_smoothing: float = 0.0
    w_potts_homolog: float = 0.5
    w_deep_kl: float = 0.5
    w_indel: float = 0.25
    w_h_l2: float = 0.0
    w_j_l2: float = 1.0e-2
    # Deep-phylogeny target-only conservation weighting (`1 + alpha * deep_t_jet`) applied strictly
    # to `potts_homolog_nll` and `deep_msa_kl` (0.0 = uniform 1.0).
    tjet_loss_alpha: float = 0.0
    # Explicit supervision policy gating deep-MSA KL and indel BCE tokens.
    msa_supervision_policy: MsaSupervisionPolicy = MsaSupervisionPolicy.ALL_VALID_TOKENS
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
        if not isinstance(self.msa_supervision_policy, MsaSupervisionPolicy):
            raise ValueError(
                f"msa_supervision_policy must be a MsaSupervisionPolicy enum, got {self.msa_supervision_policy!r}"
            )
        for k, v in asdict(self).items():
            if k == "msa_supervision_policy":
                continue
            if k == "w_potts_wt_with_msa" and v is None:
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0.0:
                raise ValueError(f"Loss weight {k} must be finite >= 0.0, got {v!r}")
        if self.wt_label_smoothing >= 1.0:
            raise ValueError(f"wt_label_smoothing must be in [0.0, 1.0), got {self.wt_label_smoothing!r}")
        if self.interface_pos_weight <= 0.0 or self.func_site_pos_weight <= 0.0:
            raise ValueError("pos_weight values must be > 0.0")

    def effective_w_potts_wt_with_msa(self) -> float:
        return self.w_potts_wt if self.w_potts_wt_with_msa is None else float(self.w_potts_wt_with_msa)

    def any_aux_enabled(self) -> bool:
        return (
            self.w_aux_interface > 0.0
            or self.w_aux_func_sites > 0.0
            or self.w_aux_dynamics > 0.0
            or self.w_aux_pvtopo > 0.0
            or self.w_aux_phylo_rate > 0.0
        )

    def to_dict(self) -> dict[str, float | str | None]:
        out: dict[str, float | str | None] = asdict(self)
        out["msa_supervision_policy"] = self.msa_supervision_policy.value
        return out


@dataclass(frozen=True)
class VepLossBreakdown:
    """Total differentiable loss + per-term scalar telemetry."""

    total: Tensor
    potts_wt_nll: Tensor
    potts_homolog_nll: Tensor
    deep_kl: Tensor
    indel_bce: Tensor
    h_l2: Tensor
    j_l2: Tensor
    aux_interface: Tensor
    aux_func_sites: Tensor
    aux_dynamics: Tensor
    aux_pvtopo: Tensor
    aux_phylo_rate: Tensor

    def as_detached_tensor(self) -> Tensor:
        """Stacks all 12 detached fp32 loss scalars on-device in `LOSS_TERM_KEYS` order (zero host sync)."""
        return torch.stack(
            [
                self.total.detach(),
                self.potts_wt_nll.detach(),
                self.potts_homolog_nll.detach(),
                self.deep_kl.detach(),
                self.indel_bce.detach(),
                self.h_l2.detach(),
                self.j_l2.detach(),
                self.aux_interface.detach(),
                self.aux_func_sites.detach(),
                self.aux_dynamics.detach(),
                self.aux_pvtopo.detach(),
                self.aux_phylo_rate.detach(),
            ]
        ).to(torch.float32)

    def as_float_dict(self) -> dict[str, float]:
        vals = self.as_detached_tensor().cpu().tolist()
        return {k: float(v) for k, v in zip(LOSS_TERM_KEYS, vals)}


def _zero_like_grad(ref: Tensor) -> Tensor:
    return ref.sum() * 0.0


def _masked_potts_nll_from_log_probs(
    log_probs: Tensor,  # [B, L, 20] fp32
    seq_aa: Tensor,  # [B, L] long
    res_mask: Tensor,  # [B, L] bool
    site_weight: Tensor | None = None,  # [B, L] fp32 or None
) -> tuple[Tensor, Tensor]:
    """Branchless exact fp32 `(nll_sum, weight_sum)` from precomputed log-probabilities."""
    valid = res_mask & (seq_aa >= 0) & (seq_aa < NUM_AA_CHANNELS)
    safe_target = torch.where(valid, seq_aa.to(torch.long), torch.zeros_like(seq_aa, dtype=torch.long))
    nll = -torch.gather(log_probs, dim=-1, index=safe_target.unsqueeze(-1)).squeeze(-1)
    valid_f = valid.to(torch.float32)
    if site_weight is not None:
        valid_f = valid_f * site_weight
    return (nll * valid_f).sum(), valid_f.sum()


def _masked_potts_nll(
    cond_logits: Tensor,  # [B, L, 20] fp32
    seq_aa: Tensor,  # [B, L] long
    res_mask: Tensor,  # [B, L] bool
    site_weight: Tensor | None = None,  # [B, L] fp32 or None
) -> tuple[Tensor, Tensor]:
    """Branchless exact fp32 `(nll_sum, weight_sum)` with zero host-device sync."""
    log_probs = F.log_softmax(cond_logits.to(torch.float32), dim=-1)
    return _masked_potts_nll_from_log_probs(log_probs, seq_aa, res_mask, site_weight=site_weight)


def compute_vep_losses(
    outputs: VepPottsOutputs,
    batch: dict[str, Any],
    weights: VepLossWeights,
    *,
    active_homolog_slots: tuple[int, ...] | None = None,
) -> VepLossBreakdown:
    """Computes exact fp32 multi-homolog Potts pseudolikelihood + deep-MSA KL + indel + 5 masked aux losses.

    Intentionally kept eager (not `torch.compile`'d) because `active_homolog_slots` varies in length
    `0..8` per batch and would cause TorchDynamo tuple-guard recompilations; all internal ops are
    vectorized fp32 tensor reductions with zero blocking `.item()` calls.
    """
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

        # Fail-closed supervision mask for `INV-V12-NO-COPY-SHORTCUT-1` (zero host syncs).
        regimes_dev: Tensor | None = None
        if weights.msa_supervision_policy is MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY:
            if batch.get("msa_col_masked") is None or batch.get("is_superres_tier") is None:
                raise ValueError(
                    "MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY requires 'msa_col_masked' and "
                    "'is_superres_tier' tensors in batch"
                )
            if batch.get("regimes") is None:
                raise ValueError(
                    "MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY requires 'regimes' tensor in batch"
                )
            regimes_dev = batch["regimes"].to(device=device, dtype=torch.long)
            msa_col_masked = batch["msa_col_masked"].to(device=device, dtype=torch.bool)
            is_superres_tier = batch["is_superres_tier"].to(device=device, dtype=torch.bool)
            msa_supervision_mask: Tensor | None = (
                (regimes_dev == int(ModalityRegime.STRUCT_3D_ONLY)).unsqueeze(1)
                | is_superres_tier.unsqueeze(1)
                | msa_col_masked
            )
        else:
            msa_supervision_mask = None

        # Target-only deep-phylogeny conservation weighting (`w_site = 1 + alpha * deep_t_jet`)
        # applied strictly to `potts_homolog_nll` and `deep_msa_kl` (uniform 1.0 when disabled or absent).
        if weights.tjet_loss_alpha > 0.0 and batch.get("deep_t_jet") is not None:
            raw_tjet = batch["deep_t_jet"].to(device=device, dtype=torch.float32)
            safe_tjet = torch.where(
                torch.isfinite(raw_tjet),
                raw_tjet,
                torch.zeros_like(raw_tjet),
            ).clamp(0.0, 1.0)
            site_weight: Tensor | None = 1.0 + float(weights.tjet_loss_alpha) * safe_tjet
        else:
            site_weight = None

        # 1. WT Potts Pseudolikelihood (`log P(x_i | x_{-i})`) — compute log_softmax once and reuse in Deep-MSA KL.
        # Keep `potts_wt_nll` logged as the unweighted raw mean NLL; optionally apply regime-aware
        # `w_potts_wt_with_msa` and `STRUCT_3D_ONLY`-only `wt_label_smoothing` with zero host syncs.
        wt_cond = potts_conditional_logits(h_i, j_ij, nbr_idx, edge_mask, aa_u8)
        wt_log_p = F.log_softmax(wt_cond, dim=-1)
        wt_valid = res_mask & (aa_u8 >= 0) & (aa_u8 < NUM_AA_CHANNELS)
        safe_wt = torch.where(wt_valid, aa_u8, torch.zeros_like(aa_u8))
        wt_nll_tok = -torch.gather(wt_log_p, dim=-1, index=safe_wt.unsqueeze(-1)).squeeze(-1)
        wt_valid_f = wt_valid.to(torch.float32)
        wt_cnt_clamped = wt_valid_f.sum().clamp_min(1.0)
        potts_wt_nll = (wt_nll_tok * wt_valid_f).sum() / wt_cnt_clamped

        w_wt_msa = weights.effective_w_potts_wt_with_msa()
        need_regimes_wt = (w_wt_msa != weights.w_potts_wt) or (weights.wt_label_smoothing > 0.0)
        if need_regimes_wt and regimes_dev is None:
            regimes_dev = batch["regimes"].to(device=device, dtype=torch.long)

        if weights.wt_label_smoothing > 0.0:
            assert regimes_dev is not None
            is_3d_only = (regimes_dev == int(ModalityRegime.STRUCT_3D_ONLY)).unsqueeze(1)
            uniform_nll_tok = -wt_log_p.mean(dim=-1)
            eps_ls = float(weights.wt_label_smoothing)
            wt_loss_tok_3d = (1.0 - eps_ls) * wt_nll_tok + eps_ls * uniform_nll_tok
            wt_loss_tok = torch.where(is_3d_only, wt_loss_tok_3d, wt_nll_tok)
        else:
            wt_loss_tok = wt_nll_tok

        if w_wt_msa == weights.w_potts_wt:
            if weights.wt_label_smoothing == 0.0:
                weighted_potts_wt = weights.w_potts_wt * potts_wt_nll
            else:
                weighted_potts_wt = weights.w_potts_wt * ((wt_loss_tok * wt_valid_f).sum() / wt_cnt_clamped)
        else:
            assert regimes_dev is not None
            has_msa_regime = regimes_dev != int(ModalityRegime.STRUCT_3D_ONLY)
            sample_wt_w = torch.where(
                has_msa_regime,
                h_i.new_tensor(w_wt_msa),
                h_i.new_tensor(weights.w_potts_wt),
            )
            weighted_potts_wt = (wt_loss_tok * wt_valid_f * sample_wt_w.unsqueeze(1)).sum() / wt_cnt_clamped

        # 2. Multi-Homolog Potts Pseudolikelihood (sequential over <= 8 slots; zero GPU syncs)
        homolog_aa = batch["homolog_aa_u8"].to(device=device, dtype=torch.long)  # [B, H, L]
        homolog_valid = batch["homolog_valid"].to(device=device, dtype=torch.bool)  # [B, H]
        hom_loss_sum = _zero_like_grad(h_i)
        hom_cnt_sum = h_i.new_tensor(0.0)
        if weights.w_potts_homolog > 0.0:
            slots = (
                active_homolog_slots
                if active_homolog_slots is not None
                else tuple(range(int(homolog_aa.shape[1])))
            )
            for h_slot in slots:
                row_valid = homolog_valid[:, h_slot]
                h_seq = homolog_aa[:, h_slot, :]
                h_mask = res_mask & row_valid.unsqueeze(1)
                h_cond = potts_conditional_logits(h_i, j_ij, nbr_idx, edge_mask, h_seq)
                nll_s, cnt_s = _masked_potts_nll(h_cond, h_seq, h_mask, site_weight=site_weight)
                hom_loss_sum = hom_loss_sum + nll_s
                hom_cnt_sum = hom_cnt_sum + cnt_s
        potts_homolog_nll = hom_loss_sum / hom_cnt_sum.clamp_min(1.0)

        # 3. Clade-Balanced Deep-MSA KL Divergence (`KL(q_phylo || P_potts(. | x_{-i}))`)
        deep_aa_raw = batch["deep_aa_target"].to(device=device, dtype=torch.float32)  # [B, L, 20]
        deep_finite = torch.all(torch.isfinite(deep_aa_raw), dim=-1)
        deep_valid = batch["deep_msa_valid"].to(device=device, dtype=torch.bool) & res_mask & deep_finite
        if msa_supervision_mask is not None:
            deep_valid = deep_valid & msa_supervision_mask
        if weights.w_deep_kl > 0.0:
            safe_q = torch.where(deep_valid.unsqueeze(-1), deep_aa_raw.clamp(0.0, 1.0), torch.zeros_like(deep_aa_raw))
            q_clamped = safe_q.clamp_min(_KL_EPS)
            kl_per_site = torch.where(
                safe_q > 0.0,
                safe_q * (torch.log(q_clamped) - wt_log_p),
                torch.zeros_like(wt_log_p),
            ).sum(dim=-1)
            dv_f = deep_valid.to(torch.float32)
            if site_weight is not None:
                dv_f = dv_f * site_weight
            deep_kl = (kl_per_site * dv_f).sum() / dv_f.sum().clamp_min(1.0)
        else:
            deep_kl = _zero_like_grad(wt_cond)

        # 4. Clade-Balanced Indel Tolerance BCE (deep_del_prob, deep_ins_prob; NaN-safe & unweighted!)
        indel_raw = aux_cont[:, :, 2:4]
        indel_valid = (
            res_mask
            & ((aux_flags & int(AuxPresenceFlags.HAS_MSA)) != 0).unsqueeze(1)
            & ((aux_site_flags & int(ResidueAuxBits.HAS_MSA_COL)) != 0)
            & torch.all(torch.isfinite(indel_raw), dim=-1)
        )
        if msa_supervision_mask is not None:
            indel_valid = indel_valid & msa_supervision_mask
        if weights.w_indel > 0.0:
            iv_m = indel_valid.unsqueeze(-1)
            safe_indel_tgt = torch.where(iv_m, indel_raw, torch.zeros_like(indel_raw)).clamp(0.0, 1.0)
            bce = F.binary_cross_entropy_with_logits(indel_logits, safe_indel_tgt, reduction="none")
            iv_f = iv_m.to(torch.float32)
            indel_bce = (bce * iv_f).sum() / (iv_f.sum() * 2.0).clamp_min(1.0)
        else:
            indel_bce = _zero_like_grad(indel_logits)

        # 5. Asymmetric Potts Gauge L2 Penalties (`h_i` over valid residues; `J_ij` over reciprocal edges)
        if weights.w_h_l2 > 0.0:
            res_f = res_mask.to(torch.float32)
            h_l2 = ((h_i * h_i) * res_f.unsqueeze(-1)).sum() / (
                res_f.sum() * float(NUM_AA_CHANNELS)
            ).clamp_min(1.0)
        else:
            h_l2 = _zero_like_grad(h_i)

        recip_mask = (rev_edge_slot >= 0) & edge_mask
        if weights.w_j_l2 > 0.0:
            recip_cnt = recip_mask.to(torch.float32).sum()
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

            # Aux 1: BioAssembly 1 oligomer interface (positive-weighted BCE)
            if weights.w_aux_interface > 0.0:
                m_iface = res_mask & ((aux_flags & int(AuxPresenceFlags.BIOASSEMBLY_INTERFACE)) != 0).unsqueeze(1)
                y_iface = ((aux_site_flags & int(ResidueAuxBits.BIOASSEMBLY_INTERFACE)) != 0).to(torch.float32)
                pw = aux.interface_logits.new_tensor(weights.interface_pos_weight)
                loss_map = F.binary_cross_entropy_with_logits(
                    aux.interface_logits.to(torch.float32), y_iface, pos_weight=pw, reduction="none"
                )
                mf = m_iface.to(torch.float32)
                aux_interface = (loss_map * mf).sum() / mf.sum().clamp_min(1.0)

            # Aux 2: BioLiP2 (ch 0..1) + Swiss-Prot ACT_SITE/BINDING/DISULFID/PTM/NUCLEIC_BIND (ch 2..6)
            if weights.w_aux_func_sites > 0.0:
                m_biolip = res_mask & ((aux_flags & int(AuxPresenceFlags.BIOLIP2_LIGAND_METAL)) != 0).unsqueeze(1)
                m_sprot = res_mask & ((aux_flags & int(AuxPresenceFlags.SPROT_ACTIVE_SITE)) != 0).unsqueeze(1)
                func_mask = torch.stack(
                    [m_biolip, m_biolip, m_sprot, m_sprot, m_sprot, m_sprot, m_sprot],
                    dim=-1,
                )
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

            # Aux 3: Conformer RMSF (ch 0) + Experimental z-scored B-factor (ch 1) — NaN-safe!
            if weights.w_aux_dynamics > 0.0:
                dyn_raw = aux_cont[:, :, 0:2]
                m_rmsf = (
                    res_mask
                    & ((aux_flags & int(AuxPresenceFlags.CONFORMER_RMSF)) != 0).unsqueeze(1)
                    & ((aux_site_flags & int(ResidueAuxBits.RMSF_VALID)) != 0)
                    & torch.isfinite(dyn_raw[:, :, 0])
                )
                m_bfac = (
                    res_mask
                    & ((aux_flags & int(AuxPresenceFlags.NORM_BFACTOR)) != 0).unsqueeze(1)
                    & ((aux_site_flags & int(ResidueAuxBits.BFACTOR_VALID)) != 0)
                    & torch.isfinite(dyn_raw[:, :, 1])
                )
                dyn_mask = torch.stack([m_rmsf, m_bfac], dim=-1)
                safe_dyn = torch.where(dyn_mask, dyn_raw, torch.zeros_like(dyn_raw)).clamp(-10.0, 20.0)
                loss_map = F.smooth_l1_loss(
                    aux.dynamics_pred.to(torch.float32), safe_dyn, beta=0.5, reduction="none"
                )
                mf = dyn_mask.to(torch.float32)
                aux_dynamics = (loss_map * mf).sum() / mf.sum().clamp_min(1.0)

            # Aux 4: PVTOPO01 v2 13-state marginal posterior KL (strictly training-only target!)
            if weights.w_aux_pvtopo > 0.0:
                pv_raw = batch["pvtopo_target"].to(device=device, dtype=torch.float32)
                pv_finite = torch.all(torch.isfinite(pv_raw), dim=-1)
                safe_pv_pre = torch.where(pv_finite.unsqueeze(-1), pv_raw, torch.zeros_like(pv_raw))
                m_pv = (
                    res_mask
                    & ((aux_flags & int(AuxPresenceFlags.PVTOPO_V2)) != 0).unsqueeze(1)
                    & pv_finite
                    & (safe_pv_pre.sum(dim=-1) > 0.5)
                )
                safe_pv = torch.where(m_pv.unsqueeze(-1), safe_pv_pre.clamp(0.0, 1.0), torch.zeros_like(pv_raw))
                log_p = F.log_softmax(aux.pvtopo_logits.to(torch.float32), dim=-1)
                q_c = safe_pv.clamp_min(_KL_EPS)
                kl = torch.where(
                    safe_pv > 0.0,
                    safe_pv * (torch.log(q_c) - log_p),
                    torch.zeros_like(log_p),
                ).sum(dim=-1)
                mf = m_pv.to(torch.float32)
                aux_pvtopo = (kl * mf).sum() / mf.sum().clamp_min(1.0)

            # Aux 5: tax.pvtax cross-kingdom conservation & phylogenetic evolutionary rate — NaN-safe!
            if weights.w_aux_phylo_rate > 0.0:
                krate_raw = batch["phylo_kingdom_rate"].to(device=device, dtype=torch.float32)
                m_kr = (
                    res_mask
                    & ((aux_flags & int(AuxPresenceFlags.PHYLO_KINGDOM_RATE)) != 0).unsqueeze(1)
                    & ((aux_site_flags & int(ResidueAuxBits.HAS_MSA_COL)) != 0)
                    & torch.all(torch.isfinite(krate_raw), dim=-1)
                )
                kr_mask = m_kr.unsqueeze(-1)
                safe_kr = torch.where(kr_mask, krate_raw, torch.zeros_like(krate_raw)).clamp(-10.0, 10.0)
                loss_map = F.smooth_l1_loss(
                    aux.phylo_rate_pred.to(torch.float32), safe_kr, beta=0.5, reduction="none"
                )
                mf = kr_mask.to(torch.float32)
                aux_phylo_rate = (loss_map * mf).sum() / (mf.sum() * 2.0).clamp_min(1.0)

        total = (
            weighted_potts_wt
            + weights.w_potts_homolog * potts_homolog_nll
            + weights.w_deep_kl * deep_kl
            + weights.w_indel * indel_bce
            + weights.w_h_l2 * h_l2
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
            h_l2=h_l2,
            j_l2=j_l2,
            aux_interface=aux_interface,
            aux_func_sites=aux_func_sites,
            aux_dynamics=aux_dynamics,
            aux_pvtopo=aux_pvtopo,
            aux_phylo_rate=aux_phylo_rate,
        )
