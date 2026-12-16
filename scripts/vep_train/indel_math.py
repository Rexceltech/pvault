"""Single Source of Truth (SSOT) for `PVVEP07` 3-Way Simplex `UnifiedMdi` Indel Math
(PyTorch training/validation losses & fp64 PyTorch/NumPy scorers matching Rust `indel_scoring.rs`,
`INV-V70-SIMPLEX-MDI-1`, `INV-V70-UNIT-HOMOGENEITY-1`, `INV-V70-INDEL-SSOT-1`,
`INV-W25-INS-EMIT-BOUND-1`, `INV-W25-UMDI-NAT-HOMOGENEITY-2`, `INV-W25-UMDI-BOLTZMANN-BETA1-3`).

All outgoing Match-state transitions form an exact 3-way softmax simplex with fixed reference
logit `z_MM = 0`:
    log_z_m  = logsumexp(0, z_MD, z_MI)
    log_p_mm = -log_z_m
    log_p_md = z_MD - log_z_m
    log_p_mi = z_MI - log_z_m
    p_MM + p_MD + p_MI == 1.0 identically, and log(p_MI / p_MM) = z_MI < 0 whenever p_MI < p_MM.

All `UnifiedMdi` span terms—HMM transitions, temperature-calibrated Potts WT margins & internal
`J_ij` / Hopfield corrections (`/ T_t`), bounded uniform-reference 20-AA insertion emission log-odds
(`log_probs[a] + ln(20) <= +ln 20`), and compensating register-shift substitution costs
(`w_i * (cond_t[i, alt] - cond_t[i, wt]) / T_t`)—are accumulated in homogeneous calibrated physical
`T = 1.0` nats, marginalized via exact Durbin (1998) Profile-HMM Forward `log_sum_exp`
(`ln sum_k exp(E_k)`) at exact thermodynamic inverse temperature `beta = 1.0 nat^-1` (zero `/ K`
division), and divided once by `sigma_cal_ref_nats` after marginalization to emit cross-gene
unit-RMS z-units. Insertions omit `- c_junc` and abstain on terminal boundaries.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from torch import Tensor

from .constants import (
    NUM_AA_CHANNELS,
    PVVEP07_DEFAULT_INDEL_REG_BETA,
    PVVEP07_DEFAULT_INDEL_REG_HALF_WIN,
    PVVEP07_DEFAULT_RMS_MIN_SCALE,
    PVVEP07_UNIFIED_MDI_TARGET_DEEP_EPS,
    PVVEP07_UNIFIED_MDI_TARGET_HMM_EPS,
)

# Symmetric logit clamp matching Rust `indel_scoring.rs::INDEL_LOGIT_CLAMP_ABS`.
INDEL_LOGIT_CLAMP_ABS: float = 20.0
_SIMPLEX_CE_MM_FLOOR: float = 1.0e-6
# Exact thermodynamic inverse temperature for `UnifiedMdi` Boltzmann register-shift marginalization
# in calibrated physical nats (`INV-W25-UMDI-BOLTZMANN-BETA1-3`).
PVVEP07_UNIFIED_MDI_PHYSICAL_BETA_NATS: float = 1.0
_LOG_NUM_AA_CHANNELS: float = math.log(float(NUM_AA_CHANNELS))
# Exhaustive local `delins` placement sweep cutoff (`INV-W27-UNIFIED-DELINS-FORWARD-2`).
_LOCAL_DELINS_MAX_MIN_LEN: int = 32


def _sanitize_potts_temp(raw: float | None) -> float:
    if raw is None:
        return 1.0
    v = float(raw)
    return v if (math.isfinite(v) and v > 0.0) else 1.0


def _zero_grad_scalar(t: Tensor) -> Tensor:
    import torch

    return (t.sum() * 0.0).to(torch.float32)


def _log_sigmoid_f64(x: float) -> float:
    if x >= 0.0:
        return -math.log1p(math.exp(-x))
    return x - math.log1p(math.exp(x))


def _sanitize_logit_f64(raw: float) -> float:
    if not math.isfinite(raw):
        return 0.0
    if raw > INDEL_LOGIT_CLAMP_ABS:
        return INDEL_LOGIT_CLAMP_ABS
    if raw < -INDEL_LOGIT_CLAMP_ABS:
        return -INDEL_LOGIT_CLAMP_ABS
    return raw


def indel_transition_simplex_numpy(
    raw_logits: np.ndarray | list[float] | tuple[float, float, float, float],
) -> tuple[float, float, float, float, float, float, float]:
    """Exact fp64 mirror of Rust `IndelTransitionSimplex::from_raw_logits`.

    Returns `(log_p_mm, log_p_md, log_p_mi, log_p_dd, log_p_dm, log_p_ii, log_p_im)`.
    """
    z_md = _sanitize_logit_f64(float(raw_logits[0]))
    z_dd = _sanitize_logit_f64(float(raw_logits[1]))
    z_mi = _sanitize_logit_f64(float(raw_logits[2]))
    z_ii = _sanitize_logit_f64(float(raw_logits[3]))

    m_max = max(0.0, z_md, z_mi)
    log_z_m = m_max + math.log(math.exp(-m_max) + math.exp(z_md - m_max) + math.exp(z_mi - m_max))

    return (
        -log_z_m,
        z_md - log_z_m,
        z_mi - log_z_m,
        _log_sigmoid_f64(z_dd),
        _log_sigmoid_f64(-z_dd),
        _log_sigmoid_f64(z_ii),
        _log_sigmoid_f64(-z_ii),
    )


def indel_transition_simplex_torch(indel_hmm_logits: Tensor) -> dict[str, Tensor]:
    """Exact differentiable 3-way Match simplex + affine D/I log-probabilities from `[..., 4]` logits."""
    import torch
    import torch.nn.functional as F

    z_clean = torch.where(
        torch.isfinite(indel_hmm_logits),
        indel_hmm_logits,
        torch.zeros_like(indel_hmm_logits),
    ).clamp(-INDEL_LOGIT_CLAMP_ABS, INDEL_LOGIT_CLAMP_ABS)
    z_md = z_clean[..., 0]
    z_dd = z_clean[..., 1]
    z_mi = z_clean[..., 2]
    z_ii = z_clean[..., 3]
    z_zero = torch.zeros_like(z_md)

    m_logits = torch.stack((z_zero, z_md, z_mi), dim=-1)
    log_z_m = torch.logsumexp(m_logits, dim=-1)

    return {
        "z_md": z_md,
        "z_dd": z_dd,
        "z_mi": z_mi,
        "z_ii": z_ii,
        "log_z_m": log_z_m,
        "log_p_mm": -log_z_m,
        "log_p_md": z_md - log_z_m,
        "log_p_mi": z_mi - log_z_m,
        "log_p_dd": F.logsigmoid(z_dd),
        "log_p_dm": F.logsigmoid(-z_dd),
        "log_p_ii": F.logsigmoid(z_ii),
        "log_p_im": F.logsigmoid(-z_ii),
    }


def project_m_simplex_targets_torch(
    p_md_raw: Tensor,
    p_mi_raw: Tensor,
    *,
    mm_floor: float = _SIMPLEX_CE_MM_FLOOR,
    open_floor: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Projects raw empirical `(p_MD, p_MI)` onto the valid 3-simplex `(q_MM, q_MD, q_MI)`.

    Preserves exact `(p_MD, p_MI)` whenever `p_MD + p_MI <= 1 - mm_floor`, and rescales
    `(p_MD, p_MI)` proportionally on rare hyper-gapped `PVVSHD04` columns where raw independent
    counts sum above `1 - mm_floor`, guaranteeing `q_MM >= mm_floor` and `q_MM + q_MD + q_MI == 1`.
    """
    import torch

    hi_single = 1.0 - float(mm_floor) - float(open_floor)
    p_md = torch.where(torch.isfinite(p_md_raw), p_md_raw, torch.zeros_like(p_md_raw)).clamp(
        float(open_floor), hi_single
    )
    p_mi = torch.where(torch.isfinite(p_mi_raw), p_mi_raw, torch.zeros_like(p_mi_raw)).clamp(
        float(open_floor), hi_single
    )
    max_open = 1.0 - float(mm_floor)
    s_open = p_md + p_mi
    scale = torch.where(s_open > max_open, max_open / s_open.clamp_min(1.0e-12), torch.ones_like(s_open))
    q_md = p_md * scale
    q_mi = p_mi * scale
    q_mm = (1.0 - q_md - q_mi).clamp_min(float(mm_floor))
    return q_mm, q_md, q_mi


def compute_indel_hmm_simplex_loss_torch(
    *,
    indel_hmm_logits: Tensor,  # [..., 4] fp32
    indel_hmm_raw: Tensor,  # [..., 4] fp32 ([p_MD, p_DD, p_MI, p_II])
    indel_hmm_valid: Tensor,  # [...] long bitmask (bits 0..3)
    indel_base_ok: Tensor,  # [...] bool
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact 3-way simplex M-state cross-entropy + D->D / I->I BCE loss (`INV-V70-SIMPLEX-MDI-1`).

    Handles all 3 M-state validity cases via exact marginal likelihood:
    - `bit_md & bit_mi`: 3-way categorical cross-entropy `-(q_MM log p_MM + q_MD log p_MD + q_MI log p_MI)`
    - `bit_md & ~bit_mi`: exact marginal CE `-q_MD log p_MD - (1 - q_MD) log(p_MM + p_MI)`
    - `bit_mi & ~bit_md`: exact marginal CE `-q_MI log p_MI - (1 - q_MI) log(p_MM + p_MD)`
    - `bit_dd` / `bit_ii`: exact Bernoulli `binary_cross_entropy_with_logits`.

    Returns `(mean_loss, loss_sum, valid_count_sum)`.
    """
    import torch
    import torch.nn.functional as F

    logits32 = indel_hmm_logits.to(torch.float32)
    raw32 = indel_hmm_raw.to(torch.float32)
    valid_bits = indel_hmm_valid.to(torch.long)
    base_ok = indel_base_ok.to(torch.bool)

    bit_md = (valid_bits & 1) != 0
    bit_dd = (valid_bits & 2) != 0
    bit_mi = (valid_bits & 4) != 0
    bit_ii = (valid_bits & 8) != 0

    fin_md = torch.isfinite(raw32[..., 0])
    fin_dd = torch.isfinite(raw32[..., 1])
    fin_mi = torch.isfinite(raw32[..., 2])
    fin_ii = torch.isfinite(raw32[..., 3])

    ok_md = base_ok & bit_md & fin_md
    ok_mi = base_ok & bit_mi & fin_mi
    ok_both_m = ok_md & ok_mi
    ok_only_md = ok_md & (~ok_mi)
    ok_only_mi = ok_mi & (~ok_md)
    ok_dd = base_ok & bit_dd & fin_dd
    ok_ii = base_ok & bit_ii & fin_ii

    sx = indel_transition_simplex_torch(logits32)
    z_zero = torch.zeros_like(sx["z_md"])

    q_mm, q_md, q_mi = project_m_simplex_targets_torch(raw32[..., 0], raw32[..., 2])
    ce_both = -(q_mm * sx["log_p_mm"] + q_md * sx["log_p_md"] + q_mi * sx["log_p_mi"])

    p_md_marg = torch.where(ok_only_md, raw32[..., 0], z_zero).clamp(0.0, 1.0)
    log_not_md = torch.logsumexp(torch.stack((z_zero, sx["z_mi"]), dim=-1), dim=-1) - sx["log_z_m"]
    ce_only_md = -(p_md_marg * sx["log_p_md"] + (1.0 - p_md_marg) * log_not_md)

    p_mi_marg = torch.where(ok_only_mi, raw32[..., 2], z_zero).clamp(0.0, 1.0)
    log_not_mi = torch.logsumexp(torch.stack((z_zero, sx["z_md"]), dim=-1), dim=-1) - sx["log_z_m"]
    ce_only_mi = -(p_mi_marg * sx["log_p_mi"] + (1.0 - p_mi_marg) * log_not_mi)

    safe_dd = torch.where(ok_dd, raw32[..., 1], z_zero).clamp(0.0, 1.0)
    bce_dd = F.binary_cross_entropy_with_logits(sx["z_dd"], safe_dd, reduction="none")

    safe_ii = torch.where(ok_ii, raw32[..., 3], z_zero).clamp(0.0, 1.0)
    bce_ii = F.binary_cross_entropy_with_logits(sx["z_ii"], safe_ii, reduction="none")

    zeros_f = torch.zeros_like(ce_both)
    loss_sum = (
        torch.where(ok_both_m, ce_both, zeros_f).sum()
        + torch.where(ok_only_md, ce_only_md, zeros_f).sum()
        + torch.where(ok_only_mi, ce_only_mi, zeros_f).sum()
        + torch.where(ok_dd, bce_dd, zeros_f).sum()
        + torch.where(ok_ii, bce_ii, zeros_f).sum()
    )
    count_sum = (
        ok_both_m.to(torch.float32).sum()
        + ok_only_md.to(torch.float32).sum()
        + ok_only_mi.to(torch.float32).sum()
        + ok_dd.to(torch.float32).sum()
        + ok_ii.to(torch.float32).sum()
    )
    mean_loss = loss_sum / count_sum.clamp_min(1.0)
    return mean_loss, loss_sum, count_sum


def compute_unified_mdi_1site_indel_loss_torch(
    *,
    indel_hmm_logits: Tensor,  # [..., 4] fp32 ([z_MD, z_DD, z_MI, z_II])
    wt_cond: Tensor,  # [..., 20] fp32 (exact WT conditional logits in nats)
    wt_aa: Tensor,  # [...] long
    indel_hmm_raw: Tensor,  # [..., 4] fp32 (empirical [p_MD, p_DD, p_MI, p_II])
    indel_hmm_valid: Tensor,  # [...] long bitmask (bits 0..3)
    deep_aa_raw: Tensor,  # [..., 20] fp32 (empirical deep AA dist)
    indel_base_ok: Tensor,  # [...] bool (includes anti_copy_mask on Evo towers)
    deep_v: Tensor,  # [...] bool (includes anti_copy_mask on Evo towers)
    target_hmm_eps: float = PVVEP07_UNIFIED_MDI_TARGET_HMM_EPS,
    target_deep_eps: float = PVVEP07_UNIFIED_MDI_TARGET_DEEP_EPS,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Differentiable 1-site `UnifiedMdi` deletion + insertion SmoothL1 loss strictly in nats
    (`INV-V70-SIMPLEX-MDI-1`, `INV-V70-UNIT-HOMOGENEITY-1`).

    - Deletion mask requires `bit_md & bit_mi & fin_md & fin_mi & deep_v & wt_valid` so both
      `p_MD` and `p_MI` are observed before projecting `(q_MM, q_MD, q_MI)` onto the 3-simplex.
    - Insertion mask requires `bit_md & bit_mi & bit_ii & fin_md & fin_mi & fin_ii` (zero
      `- c_junc`, so `deep_v`, `wt_valid`, and `right_idx` are unnecessary).
    - Both predicted and target log-odds are strictly in nats (zero `1/sigma_t` mismatch).

    Returns `(combined_loss, del_loss_sum, del_cnt, ins_loss_sum, ins_cnt)`.
    """
    import torch
    import torch.nn.functional as F

    logits32 = indel_hmm_logits.to(torch.float32)
    cond32 = wt_cond.to(torch.float32)
    raw32 = indel_hmm_raw.to(torch.float32)
    valid_bits = indel_hmm_valid.to(torch.long)
    base_ok = indel_base_ok.to(torch.bool)
    deep_ok = deep_v.to(torch.bool)

    wt_valid = (wt_aa >= 0) & (wt_aa < NUM_AA_CHANNELS)
    bit_md = (valid_bits & 1) != 0
    bit_mi = (valid_bits & 4) != 0
    bit_ii = (valid_bits & 8) != 0
    fin_md = torch.isfinite(raw32[..., 0])
    fin_mi = torch.isfinite(raw32[..., 2])
    fin_ii = torch.isfinite(raw32[..., 3])

    both_m_obs = base_ok & bit_md & bit_mi & fin_md & fin_mi
    del_mask = both_m_obs & deep_ok & wt_valid
    # CRITICAL (`INV-V70-UNBIASED-INS-MASK-1`): NEVER gate `ins_mask` on `bit_ii`!
    # In `PVVSHD04`, `bit_ii` (`p_II`) is populated only on the ~18% of residues where an
    # insertion was observed in the MSA (permissive loops), and absent on the 82% conserved
    # core sites where `p_MI == 0`. Gating `z_MI` supervision on `bit_ii` induces severe
    # loop selection bias (shifting `z_MI` +4 nats too permissive). Supervise `M->I` open
    # log-odds across 100% of `both_m_obs` sites, and include `log(1 - p_II)` only where
    # `bit_ii & fin_ii` is observed.
    ins_mask = both_m_obs
    has_ii = both_m_obs & bit_ii & fin_ii

    sx = indel_transition_simplex_torch(logits32)
    t_eps = float(target_hmm_eps)
    q_mm_tgt, q_md_tgt, q_mi_tgt = project_m_simplex_targets_torch(
        raw32[..., 0],
        raw32[..., 2],
        mm_floor=t_eps,
        open_floor=t_eps,
    )

    # Branchless deletion 1-site SmoothL1 (zero host-GPU sync / zero torch.compile graph breaks)
    safe_wt = torch.where(wt_valid, wt_aa, torch.zeros_like(wt_aa))
    wt_cond_wt = torch.gather(cond32, dim=-1, index=safe_wt.unsqueeze(-1)).squeeze(-1)
    c_site_pred_nats = wt_cond_wt - cond32.mean(dim=-1)

    deep_aa_safe = torch.where(
        (wt_valid & deep_ok).unsqueeze(-1),
        deep_aa_raw.to(torch.float32),
        torch.full_like(deep_aa_raw, 1.0 / float(NUM_AA_CHANNELS), dtype=torch.float32),
    ).clamp(float(target_deep_eps), 1.0)
    log_deep_all = torch.log(deep_aa_safe)
    log_deep_wt = torch.gather(log_deep_all, dim=-1, index=safe_wt.unsqueeze(-1)).squeeze(-1)
    c_site_tgt_nats = log_deep_wt - log_deep_all.mean(dim=-1)

    pred_del_lo = (sx["log_p_md"] - sx["log_p_mm"]) - c_site_pred_nats
    tgt_del_lo = (torch.log(q_md_tgt) - torch.log(q_mm_tgt)) - c_site_tgt_nats
    del_lmap = F.smooth_l1_loss(pred_del_lo, tgt_del_lo.detach(), beta=1.0, reduction="none")
    df = del_mask.to(torch.float32)
    del_loss_sum = (del_lmap * df).sum()
    del_cnt = df.sum()
    del_loss = del_loss_sum / del_cnt.clamp_min(1.0)

    # Branchless unbiased insertion 1-site SmoothL1 (100% of `both_m_obs` sites; zero `- c_junc`)
    zero_f = torch.zeros_like(sx["log_p_mi"])
    half = torch.full_like(raw32[..., 3], 0.5)
    p_ii_tgt = torch.where(has_ii, raw32[..., 3], half).clamp(t_eps, 1.0 - t_eps)
    pred_im_term = torch.where(has_ii, sx["log_p_im"], zero_f)
    tgt_im_term = torch.where(has_ii, torch.log(1.0 - p_ii_tgt), zero_f)
    pred_ins_lo = sx["log_p_mi"] + pred_im_term - sx["log_p_mm"]
    tgt_ins_lo = torch.log(q_mi_tgt) + tgt_im_term - torch.log(q_mm_tgt)
    ins_lmap = F.smooth_l1_loss(pred_ins_lo, tgt_ins_lo.detach(), beta=1.0, reduction="none")
    inf = ins_mask.to(torch.float32)
    ins_loss_sum = (ins_lmap * inf).sum()
    ins_cnt = inf.sum()
    ins_loss = ins_loss_sum / ins_cnt.clamp_min(1.0)

    has_del_f = (del_cnt > 0.0).to(torch.float32)
    has_ins_f = (ins_cnt > 0.0).to(torch.float32)
    combined = (del_loss * has_del_f + ins_loss * has_ins_f) / (has_del_f + has_ins_f).clamp_min(1.0)
    return combined, del_loss_sum, del_cnt, ins_loss_sum, ins_cnt


# ============================================================================
# Shared NumPy fp64 UnifiedMdi Scorers (Parity SSOT with Rust `indel_scoring.rs`)
# ============================================================================


def _log_softmax_20_f64_numpy(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = float(np.max(x))
    if not math.isfinite(m):
        return np.full((NUM_AA_CHANNELS,), -math.log(float(NUM_AA_CHANNELS)), dtype=np.float64)
    lse = m + math.log(float(np.sum(np.exp(x - m))))
    return x - lse


def _zero_sum_wt_margin_nats_numpy(cond_row: np.ndarray, aa_idx: int) -> float:
    if aa_idx < 0 or aa_idx >= NUM_AA_CHANNELS:
        return 0.0
    row = np.asarray(cond_row, dtype=np.float64)
    if not bool(np.all(np.isfinite(row))):
        return 0.0
    return float(row[aa_idx] - np.mean(row))


def durbin_forward_log_sum_exp_numpy(cand_scores: list[float] | np.ndarray) -> float:
    """Exact stabilized Durbin (1998) Profile-HMM Forward `log_sum_exp` at physical `beta = 1.0 nat^-1`:
    `ln(sum_{k=1..K} exp(s_k)) = m_max + ln(sum_{k=1..K} exp(s_k - m_max))` (zero `/ K` division).

    Edge-case guarantees matching Rust `RegisterShiftWindow::marginalize_f64`:
    - Empty input returns `0.0`.
    - Singleton input returns `arr[0]` with exact 0-ULP identity.
    - Any `NaN` propagates `NaN`; all `-Inf` returns `-Inf`; any `+Inf` (no `NaN`) returns `+Inf`.
    """
    arr = np.asarray(cand_scores, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if arr.size == 1:
        return float(arr.reshape(-1)[0])
    if bool(np.any(np.isnan(arr))):
        return float("nan")
    m_max = float(np.max(arr))
    if not math.isfinite(m_max):
        return m_max
    return float(m_max + math.log(float(np.sum(np.exp(arr - m_max)))))


def fused_sigma_cal_ref_nats_numpy(
    fused: dict[str, Any],
    rms_min_scale: float = PVVEP07_DEFAULT_RMS_MIN_SCALE,
    *,
    s3d_potts_temp: float | None = None,
    evo_potts_temp: float | None = None,
) -> float:
    """Exact NumPy mirror of Rust `Pvvep07FusedOutput::sigma_cal_ref_nats()`."""
    floor = max(float(rms_min_scale), 1.0e-3)
    t3 = _sanitize_potts_temp(
        fused.get("s3d_potts_temp") if s3d_potts_temp is None else s3d_potts_temp
    )
    te = _sanitize_potts_temp(
        fused.get("evo_potts_temp") if evo_potts_temp is None else evo_potts_temp
    )
    alpha_3d = np.asarray(fused["alpha_3d"], dtype=np.float64)
    beta_evo = np.asarray(fused["beta_evo"], dtype=np.float64)
    s3 = fused.get("sigma_3d")
    se = fused.get("sigma_evo")
    s3_ok = s3 is not None and math.isfinite(float(s3))
    se_ok = se is not None and math.isfinite(float(se))
    s3_cal = (max(float(s3), float(rms_min_scale)) / t3) if s3_ok else 0.0
    se_cal = (max(float(se), float(rms_min_scale)) / te) if se_ok else 0.0
    a_pos = np.maximum(alpha_3d, 0.0) if s3_ok else np.zeros_like(alpha_3d)
    b_pos = np.maximum(beta_evo, 0.0) if se_ok else np.zeros_like(beta_evo)
    num = float(np.sum(a_pos * s3_cal + b_pos * se_cal))
    den = float(np.sum(a_pos + b_pos))
    if den > 0.0:
        return max(num / den, floor)
    if se_ok:
        return max(float(se) / te, floor)
    if s3_ok:
        return max(float(s3) / t3, floor)
    return 1.0


def fused_sigma_ref_nats_numpy(
    fused: dict[str, Any],
    rms_min_scale: float = PVVEP07_DEFAULT_RMS_MIN_SCALE,
) -> float:
    """Alias for `fused_sigma_cal_ref_nats_numpy` preserving legacy import sites."""
    return fused_sigma_cal_ref_nats_numpy(fused, rms_min_scale=rms_min_scale)


def score_tower_deletion_span_unified_mdi_nats_numpy(
    cond_logits: np.ndarray,
    j_ij: np.ndarray,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    indel_hmm_logits: np.ndarray,
    site_weights: np.ndarray,
    wt_aa: np.ndarray,
    del_s: int,
    del_e: int,
    *,
    potts_temp: float = 1.0,
    hopfield_w: np.ndarray | None = None,
    hopfield_gamma_eff: np.ndarray | None = None,
) -> float:
    """Exact single-tower `UnifiedMdi` deletion span score in calibrated physical `T = 1.0` nats (fp64)."""
    seq_len = int(cond_logits.shape[0])
    ds = max(min(int(del_s), seq_len), 0)
    de = max(min(int(del_e), seq_len), ds)
    if seq_len == 0 or ds >= de:
        return 0.0

    inv_temp = 1.0 / _sanitize_potts_temp(potts_temp)
    wt = np.asarray(wt_aa, dtype=np.int64)
    em = np.asarray(edge_mask, dtype=np.bool_)
    nbr = np.asarray(nbr_idx, dtype=np.int64)
    sw = np.asarray(site_weights, dtype=np.float64)

    delta_trans_nats = 0.0
    emit_wt_sum_nats = 0.0
    internal_j_sum_nats = 0.0

    for i in range(ds, de):
        w_i = float(sw[i])
        if w_i != 0.0:
            log_p_mm, log_p_md, _log_p_mi, log_p_dd, _log_p_dm, _log_p_ii, _log_p_im = (
                indel_transition_simplex_numpy(indel_hmm_logits[i])
            )
            if i == ds:
                delta_trans_nats += w_i * (log_p_md - log_p_mm)
            else:
                delta_trans_nats += w_i * (log_p_dd - log_p_mm)

        wi = int(wt[i])
        if wi < 0 or wi >= NUM_AA_CHANNELS:
            continue
        if w_i != 0.0:
            emit_wt_sum_nats += w_i * _zero_sum_wt_margin_nats_numpy(cond_logits[i], wi)
        for s in range(nbr.shape[1]):
            if not em[i, s]:
                continue
            j = int(nbr[i, s])
            if ds <= j < de and j != i:
                wj = int(wt[j])
                if 0 <= wj < NUM_AA_CHANNELS:
                    w_ij = 0.5 * (w_i + float(sw[j]))
                    if w_ij != 0.0:
                        internal_j_sum_nats += w_ij * float(j_ij[i, s, wi, wj])

    if de < seq_len:
        w_e = float(sw[de])
        if w_e != 0.0:
            log_p_mm_e, _md, _mi, _dd, log_p_dm_e, _ii, _im = indel_transition_simplex_numpy(
                indel_hmm_logits[de]
            )
            delta_trans_nats += w_e * (log_p_dm_e - log_p_mm_e)

    hop_internal_nats = 0.0
    if hopfield_w is not None and hopfield_gamma_eff is not None and (de - ds) >= 2:
        w64 = np.asarray(hopfield_w, dtype=np.float64)
        g64 = np.asarray(hopfield_gamma_eff, dtype=np.float64)
        wt_d = wt[ds:de]
        valid_d = (wt_d >= 0) & (wt_d < NUM_AA_CHANNELS)
        safe_d = np.where(valid_d, wt_d, 0)
        d_slice = w64[np.arange(ds, de), safe_d, :] * valid_d[:, None].astype(np.float64)
        sw_d = sw[ds:de, None]
        d_m = d_slice.sum(axis=0)
        wd_m = (sw_d * d_slice).sum(axis=0)
        qw_m = (sw_d * d_slice * d_slice).sum(axis=0)
        hop_internal_nats = -0.5 * float(np.sum(g64 * (wd_m * d_m - qw_m)))

    delta_emit_raw = -emit_wt_sum_nats + 0.5 * internal_j_sum_nats - hop_internal_nats
    return float(delta_trans_nats + delta_emit_raw * inv_temp)


def score_tower_deletion_span_unified_mdi_numpy(
    cond_logits: np.ndarray,
    j_ij: np.ndarray,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    indel_hmm_logits: np.ndarray,
    site_weights: np.ndarray,
    wt_aa: np.ndarray,
    sigma: float,
    del_s: int,
    del_e: int,
    *,
    sigma_ref: float | None = None,
    potts_temp: float = 1.0,
    hopfield_w: np.ndarray | None = None,
    hopfield_gamma_eff: np.ndarray | None = None,
    rms_min_scale: float = PVVEP07_DEFAULT_RMS_MIN_SCALE,
) -> float:
    """Exact single-tower `UnifiedMdi` deletion span score in unit-RMS z-units (fp64).

    Computes calibrated physical `T = 1.0` nats and divides uniformly by `sigma_cal_ref`
    (defaulting to `max(sigma, rms_min_scale) / potts_temp`, floored at `rms_min_scale`).
    """
    nats = score_tower_deletion_span_unified_mdi_nats_numpy(
        cond_logits,
        j_ij,
        nbr_idx,
        edge_mask,
        indel_hmm_logits,
        site_weights,
        wt_aa,
        del_s,
        del_e,
        potts_temp=potts_temp,
        hopfield_w=hopfield_w,
        hopfield_gamma_eff=hopfield_gamma_eff,
    )
    if sigma_ref is None:
        sig_cal = max(float(sigma), float(rms_min_scale)) / _sanitize_potts_temp(potts_temp)
    else:
        sig_cal = float(sigma_ref)
    denom = max(sig_cal, float(rms_min_scale))
    return float(nats / denom)


def score_tower_insertion_span_unified_mdi_nats_numpy(
    indel_hmm_logits: np.ndarray,
    ins_aa_logits: np.ndarray,
    site_weights: np.ndarray,
    prefix: int,
    ins_aa: np.ndarray,
    *,
    span_end: int | None = None,
) -> float:
    """Exact single-tower `UnifiedMdi` insertion span score in calibrated physical `T = 1.0` nats (fp64).

    Abstains (`0.0`) on N-terminal (`prefix == 0`) and C-terminal (`end >= seq_len`) spans,
    weights surviving flanks `(prefix - 1, end)`, omits `- c_junc`, and uses bounded uniform
    20-AA emission log-odds `log_probs[a] + ln(20) <= +ln(20)`.
    """
    seq_len = int(indel_hmm_logits.shape[0])
    ins = np.asarray(ins_aa, dtype=np.int64)
    ins_len = int(len(ins))
    ds = int(prefix)
    de = ds if span_end is None else int(span_end)
    if seq_len == 0 or ins_len == 0 or ds <= 0 or de >= seq_len:
        return 0.0
    left = ds - 1
    right = de
    sw = np.asarray(site_weights, dtype=np.float64)
    w_junc = 0.5 * (float(sw[left]) + float(sw[right]))
    if w_junc == 0.0:
        return 0.0

    log_p_mm, _md, log_p_mi, _dd, _dm, log_p_ii, log_p_im = indel_transition_simplex_numpy(
        indel_hmm_logits[left]
    )
    trans_ll_nats = (log_p_mi - log_p_mm) + float(ins_len - 1) * log_p_ii + log_p_im

    log_probs = _log_softmax_20_f64_numpy(ins_aa_logits[left])
    emit_ll_nats = 0.0
    for a_raw in ins:
        a = int(a_raw)
        if 0 <= a < NUM_AA_CHANNELS:
            emit_ll_nats += float(log_probs[a]) + _LOG_NUM_AA_CHANNELS

    return float(w_junc * (trans_ll_nats + emit_ll_nats))


def score_tower_insertion_span_unified_mdi_numpy(
    indel_hmm_logits: np.ndarray,
    ins_aa_logits: np.ndarray,
    site_weights: np.ndarray,
    sigma: float,
    prefix: int,
    ins_aa: np.ndarray,
    *,
    span_end: int | None = None,
    sigma_ref: float | None = None,
    potts_temp: float = 1.0,
    rms_min_scale: float = PVVEP07_DEFAULT_RMS_MIN_SCALE,
) -> float:
    """Exact single-tower `UnifiedMdi` insertion span score in unit-RMS z-units (fp64)."""
    nats = score_tower_insertion_span_unified_mdi_nats_numpy(
        indel_hmm_logits,
        ins_aa_logits,
        site_weights,
        prefix,
        ins_aa,
        span_end=span_end,
    )
    if nats == 0.0:
        return 0.0
    if sigma_ref is None:
        sig_cal = max(float(sigma), float(rms_min_scale)) / _sanitize_potts_temp(potts_temp)
    else:
        sig_cal = float(sigma_ref)
    denom = max(sig_cal, float(rms_min_scale))
    return float(nats / denom)


def _numpy_tower_cond_and_single_de(
    h_i: np.ndarray,
    j_ij: np.ndarray,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    wt: np.ndarray,
    *,
    hopfield_w: np.ndarray | None = None,
    hopfield_gamma_eff: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    seq_len = int(h_i.shape[0])
    cond = np.asarray(h_i, dtype=np.float64).copy()
    em = np.asarray(edge_mask, dtype=np.bool_)
    nbr = np.asarray(nbr_idx, dtype=np.int64)
    j64 = np.asarray(j_ij, dtype=np.float64)
    for i in range(seq_len):
        for s in range(nbr.shape[1]):
            if not em[i, s]:
                continue
            j = int(nbr[i, s])
            if 0 <= j < seq_len:
                wj = int(wt[j])
                if 0 <= wj < NUM_AA_CHANNELS:
                    cond[i] += j64[i, s, :, wj]
    if hopfield_w is not None and hopfield_gamma_eff is not None:
        w64 = np.asarray(hopfield_w, dtype=np.float64)
        g64 = np.asarray(hopfield_gamma_eff, dtype=np.float64)
        valid = (wt >= 0) & (wt < NUM_AA_CHANNELS)
        safe_wt = np.where(valid, wt, 0)
        w_wt = w64[np.arange(seq_len), safe_wt, :] * valid[:, None].astype(np.float64)
        s_tot = w_wt.sum(axis=0)  # [R]
        for i in range(seq_len):
            s_excl = s_tot - w_wt[i]
            cond[i] += w64[i] @ (g64 * s_excl)
    cond32 = cond.astype(np.float32)
    valid_wt = (wt >= 0) & (wt < NUM_AA_CHANNELS)
    safe_wt = np.where(valid_wt, wt, 0)
    wt_val = cond32[np.arange(seq_len), safe_wt][:, None]
    de_mat = np.where(valid_wt[:, None], cond32 - wt_val, np.float32(0.0)).astype(np.float32)
    return cond32, de_mat


def _numpy_tower_multi_epistasis(
    j_ij: np.ndarray,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    wt: np.ndarray,
    muts: list[tuple[int, int]],
    site_weights: np.ndarray,
    inv_sigma: float,
    *,
    hopfield_w: np.ndarray | None = None,
    hopfield_gamma_eff: np.ndarray | None = None,
    pillar_nn_scale: np.ndarray | None = None,
) -> float:
    if len(muts) < 2:
        return 0.0
    mut_map = {p: a for p, a in muts}
    nbr = np.asarray(nbr_idx, dtype=np.int64)
    em = np.asarray(edge_mask, dtype=np.bool_)
    j64 = np.asarray(j_ij, dtype=np.float64)
    sw = np.asarray(site_weights, dtype=np.float64)
    pnn = (
        np.ones_like(sw)
        if pillar_nn_scale is None
        else np.asarray(pillar_nn_scale, dtype=np.float64)
    )
    epi = 0.0
    for p, alt_p in muts:
        wt_p = int(wt[p])
        c_p = float(sw[p]) * float(pnn[p])
        for s in range(nbr.shape[1]):
            if not em[p, s]:
                continue
            q = int(nbr[p, s])
            if q > p and q in mut_map:
                alt_q = mut_map[q]
                wt_q = int(wt[q])
                c_q = float(sw[q]) * float(pnn[q])
                w_pq = 0.5 * (c_p + c_q)
                if w_pq == 0.0:
                    continue
                delta_j = (
                    j64[p, s, alt_p, alt_q]
                    - j64[p, s, alt_p, wt_q]
                    - j64[p, s, wt_p, alt_q]
                    + j64[p, s, wt_p, wt_q]
                )
                epi += w_pq * float(delta_j) * inv_sigma
    if hopfield_w is not None and hopfield_gamma_eff is not None:
        w64 = np.asarray(hopfield_w, dtype=np.float64)
        g64 = np.asarray(hopfield_gamma_eff, dtype=np.float64)
        for idx_a in range(len(muts)):
            p, alt_p = muts[idx_a]
            wt_p = int(wt[p])
            dv_p = w64[p, alt_p] - w64[p, wt_p]
            c_p = float(sw[p]) * float(pnn[p])
            for idx_b in range(idx_a + 1, len(muts)):
                q, alt_q = muts[idx_b]
                wt_q = int(wt[q])
                dv_q = w64[q, alt_q] - w64[q, wt_q]
                c_q = float(sw[q]) * float(pnn[q])
                w_pq = 0.5 * (c_p + c_q)
                if w_pq == 0.0:
                    continue
                epi += w_pq * float(np.sum(g64 * dv_p * dv_q)) * inv_sigma
    return float(epi)


def _extract_pure_del_shift_subs(
    wt: np.ndarray,
    ds0: int,
    de0: int,
    delta: int,
) -> list[tuple[int, int]]:
    subs: list[tuple[int, int]] = []
    if delta > 0:
        for t in range(delta):
            pos = ds0 + t
            alt = int(wt[de0 + t])
            w = int(wt[pos])
            if 0 <= alt < NUM_AA_CHANNELS and 0 <= w < NUM_AA_CHANNELS and w != alt:
                subs.append((pos, alt))
    elif delta < 0:
        k_sh = -delta
        for t in range(k_sh):
            pos = de0 - k_sh + t
            alt = int(wt[ds0 - k_sh + t])
            w = int(wt[pos])
            if 0 <= alt < NUM_AA_CHANNELS and 0 <= w < NUM_AA_CHANNELS and w != alt:
                subs.append((pos, alt))
    return subs


def _extract_pure_ins_shift_subs(
    wt: np.ndarray,
    mut_aa: np.ndarray,
    ds0: int,
    ins_len: int,
    delta: int,
) -> list[tuple[int, int]]:
    subs: list[tuple[int, int]] = []
    if delta > 0:
        for t in range(delta):
            pos = ds0 + t
            alt = int(mut_aa[ds0 + t])
            w = int(wt[pos])
            if 0 <= alt < NUM_AA_CHANNELS and 0 <= w < NUM_AA_CHANNELS and w != alt:
                subs.append((pos, alt))
    elif delta < 0:
        k_sh = -delta
        for t in range(k_sh):
            pos = ds0 - k_sh + t
            alt = int(mut_aa[ds0 - k_sh + ins_len + t])
            w = int(wt[pos])
            if 0 <= alt < NUM_AA_CHANNELS and 0 <= w < NUM_AA_CHANNELS and w != alt:
                subs.append((pos, alt))
    return subs


def _extract_net_del_subs(
    wt: np.ndarray,
    mut_aa: np.ndarray,
    ds0: int,
    de0: int,
    p: int,
    net_del: int,
) -> list[tuple[int, int]]:
    subs: list[tuple[int, int]] = []
    lo = min(p, ds0)
    for pos in range(lo, p):
        alt = int(mut_aa[pos])
        w = int(wt[pos])
        if 0 <= alt < NUM_AA_CHANNELS and 0 <= w < NUM_AA_CHANNELS and w != alt:
            subs.append((pos, alt))
    del_end = p + net_del
    hi = max(del_end, de0)
    for pos in range(del_end, hi):
        alt = int(mut_aa[pos - net_del])
        w = int(wt[pos])
        if 0 <= alt < NUM_AA_CHANNELS and 0 <= w < NUM_AA_CHANNELS and w != alt:
            subs.append((pos, alt))
    return subs


def _extract_net_ins_subs(
    wt: np.ndarray,
    mut_aa: np.ndarray,
    ds0: int,
    de0: int,
    p: int,
    net_ins: int,
) -> list[tuple[int, int]]:
    subs: list[tuple[int, int]] = []
    lo = min(p, ds0)
    for pos in range(lo, p):
        alt = int(mut_aa[pos])
        w = int(wt[pos])
        if 0 <= alt < NUM_AA_CHANNELS and 0 <= w < NUM_AA_CHANNELS and w != alt:
            subs.append((pos, alt))
    hi = max(p, de0)
    for pos in range(p, hi):
        alt = int(mut_aa[pos + net_ins])
        w = int(wt[pos])
        if 0 <= alt < NUM_AA_CHANNELS and 0 <= w < NUM_AA_CHANNELS and w != alt:
            subs.append((pos, alt))
    return subs


def _plan_net_del_delins(
    wt: np.ndarray,
    mut_aa: np.ndarray,
    ds0: int,
    de0: int,
    ins_len: int,
    net_del: int,
    hw: int,
    site_has_ev: Any,
) -> tuple[bool, int, int]:
    """Exact O(del_len) prefix-suffix min-mismatch planner anchored on gap evidence
    (`INV-W27-UNIFIED-DELINS-FORWARD-2`). Returns `(is_modeled_sweep, p_lo_or_best, p_hi_or_best)`."""
    seq_len = int(len(wt))
    p_min_lo = ds0
    p_min_hi = de0 - net_del
    cur_pref = 0
    cur_suff = sum(1 for i in range(p_min_lo + net_del, de0) if int(mut_aa[i - net_del]) != int(wt[i]))
    gap_ev_count = sum(1 for i in range(p_min_lo, min(p_min_lo + net_del + 1, seq_len)) if site_has_ev(i))

    best_cost = seq_len + 1
    p_best = p_min_lo
    p_best_ev: int | None = None

    for p in range(p_min_lo, p_min_hi + 1):
        cost = cur_pref + cur_suff
        has_ev = gap_ev_count > 0
        if cost < best_cost:
            best_cost = cost
            p_best = p
            p_best_ev = p if has_ev else None
        elif cost == best_cost and p_best_ev is None and has_ev:
            p_best_ev = p
        if p < p_min_hi:
            if int(mut_aa[p]) != int(wt[p]):
                cur_pref += 1
            if int(mut_aa[p]) != int(wt[p + net_del]):
                cur_suff -= 1
            if site_has_ev(p):
                gap_ev_count -= 1
            enter = p + net_del + 1
            if enter < seq_len and site_has_ev(enter):
                gap_ev_count += 1

    if p_best_ev is None:
        return (False, p_best, p_best)
    if hw == 0:
        return (True, p_best_ev, p_best_ev)
    if ins_len <= _LOCAL_DELINS_MAX_MIN_LEN:
        return (True, max(ds0 - hw, 0), min(p_min_hi + hw, seq_len - net_del))
    return (True, max(p_best_ev - hw, 0), min(p_best_ev + hw, seq_len - net_del))


def _plan_net_ins_delins(
    wt: np.ndarray,
    mut_aa: np.ndarray,
    ds0: int,
    de0: int,
    del_len: int,
    net_ins: int,
    hw: int,
    span_has_ev: Any,
) -> tuple[bool, int, int]:
    """Exact O(del_len) internal net-insertion min-mismatch planner anchored on gap evidence
    (`INV-W27-SEMI-GLOBAL-TERMINAL-INS-1`, `INV-W27-UNIFIED-DELINS-FORWARD-2`)."""
    seq_len = int(len(wt))
    p_min_lo = max(ds0, 1)
    p_min_hi = min(de0, seq_len - 1)
    cur_pref = sum(1 for i in range(ds0, p_min_lo) if int(mut_aa[i]) != int(wt[i]))
    cur_suff = sum(1 for i in range(p_min_lo, de0) if int(mut_aa[i + net_ins]) != int(wt[i]))

    best_cost = seq_len + 1
    p_best = p_min_lo
    p_best_ev: int | None = None

    for p in range(p_min_lo, p_min_hi + 1):
        cost = cur_pref + cur_suff
        has_ev = bool(span_has_ev(p - 1, p + 1))
        if cost < best_cost:
            best_cost = cost
            p_best = p
            p_best_ev = p if has_ev else None
        elif cost == best_cost and p_best_ev is None and has_ev:
            p_best_ev = p
        if p < p_min_hi:
            if int(mut_aa[p]) != int(wt[p]):
                cur_pref += 1
            if int(mut_aa[p + net_ins]) != int(wt[p]):
                cur_suff -= 1

    if p_best_ev is None:
        return (False, p_best, p_best)
    if hw == 0:
        return (True, p_best_ev, p_best_ev)
    if del_len <= _LOCAL_DELINS_MAX_MIN_LEN:
        return (True, max(ds0 - hw, 1), min(de0 + hw, seq_len - 1))
    return (True, max(p_best_ev - hw, 1), min(p_best_ev + hw, seq_len - 1))


def _eval_tower_subs_and_mm_raw_nats_numpy(
    cond_logits: np.ndarray | None,
    j_ij: np.ndarray,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    site_weights: np.ndarray,
    wt_aa: np.ndarray,
    subs: list[tuple[int, int]],
    *,
    hopfield_w: np.ndarray | None = None,
    hopfield_gamma_eff: np.ndarray | None = None,
) -> float:
    """Exact single-site + `M x M` pairwise `J_ij` & Hopfield epistasis in raw Potts nats."""
    if cond_logits is None or not subs:
        return 0.0
    seq_len = int(cond_logits.shape[0])
    sw = np.asarray(site_weights, dtype=np.float64)
    total = 0.0
    active_subs: list[tuple[int, int]] = []
    for pos, alt_aa in subs:
        if pos < 0 or pos >= seq_len:
            continue
        wt_i = int(wt_aa[pos])
        if alt_aa < 0 or alt_aa >= NUM_AA_CHANNELS or wt_i < 0 or wt_i >= NUM_AA_CHANNELS or wt_i == alt_aa:
            continue
        w_p = float(sw[pos])
        if w_p == 0.0:
            continue
        active_subs.append((pos, alt_aa))
        diff = float(cond_logits[pos, alt_aa]) - float(cond_logits[pos, wt_i])
        if math.isfinite(diff):
            total += w_p * diff

    if len(active_subs) >= 2:
        mut_map = dict(active_subs)
        nbr = np.asarray(nbr_idx, dtype=np.int64)
        em = np.asarray(edge_mask, dtype=np.bool_)
        j64 = np.asarray(j_ij, dtype=np.float64)
        j_epi = 0.0
        for p, alt_p in active_subs:
            wt_p = int(wt_aa[p])
            w_p = float(sw[p])
            for s in range(nbr.shape[1]):
                if not em[p, s]:
                    continue
                q = int(nbr[p, s])
                if q == p or q not in mut_map:
                    continue
                alt_q = mut_map[q]
                wt_q = int(wt_aa[q])
                w_pq = 0.5 * (w_p + float(sw[q]))
                d_ep = (
                    j64[p, s, alt_p, alt_q]
                    - j64[p, s, alt_p, wt_q]
                    - j64[p, s, wt_p, alt_q]
                    + j64[p, s, wt_p, wt_q]
                )
                j_epi += w_pq * float(d_ep)
        total += 0.5 * j_epi

        if hopfield_w is not None and hopfield_gamma_eff is not None:
            w64 = np.asarray(hopfield_w, dtype=np.float64)
            g64 = np.asarray(hopfield_gamma_eff, dtype=np.float64)
            dw_sum = np.zeros_like(g64, dtype=np.float64)
            w_dw_sum = np.zeros_like(g64, dtype=np.float64)
            w_dw_sq_sum = np.zeros_like(g64, dtype=np.float64)
            for p, alt_p in active_subs:
                wt_p = int(wt_aa[p])
                w_p = float(sw[p])
                dw = w64[p, alt_p, :] - w64[p, wt_p, :]
                dw_sum += dw
                w_dw_sum += w_p * dw
                w_dw_sq_sum += w_p * dw * dw
            total += 0.5 * float(np.sum(g64 * (w_dw_sum * dw_sum - w_dw_sq_sum)))
    return float(total)


def _eval_tower_md_coupling_raw_nats_numpy(
    j_ij: np.ndarray,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    site_weights: np.ndarray,
    wt_aa: np.ndarray,
    ds: int,
    de: int,
    subs: list[tuple[int, int]],
    *,
    hopfield_w: np.ndarray | None = None,
    hopfield_gamma_eff: np.ndarray | None = None,
) -> float:
    """Exact `M x D` deletion-vs-substitution coupling delta in raw Potts nats (to be subtracted)."""
    seq_len = int(len(wt_aa))
    ds_c = max(min(int(ds), seq_len), 0)
    de_c = max(min(int(de), seq_len), ds_c)
    if ds_c >= de_c or not subs:
        return 0.0
    sw = np.asarray(site_weights, dtype=np.float64)
    nbr = np.asarray(nbr_idx, dtype=np.int64)
    em = np.asarray(edge_mask, dtype=np.bool_)
    j64 = np.asarray(j_ij, dtype=np.float64)
    md_j = 0.0
    active_subs: list[tuple[int, int]] = []
    for pos_q, alt_q in subs:
        w_q = float(sw[pos_q])
        if w_q == 0.0:
            continue
        active_subs.append((pos_q, alt_q))
        wt_q = int(wt_aa[pos_q])
        for s in range(nbr.shape[1]):
            if not em[pos_q, s]:
                continue
            j = int(nbr[pos_q, s])
            if ds_c <= j < de_c:
                wt_j = int(wt_aa[j])
                if 0 <= wt_j < NUM_AA_CHANNELS:
                    md_j += w_q * float(j64[pos_q, s, alt_q, wt_j] - j64[pos_q, s, wt_q, wt_j])
    if not active_subs:
        return 0.0
    md_hop = 0.0
    if hopfield_w is not None and hopfield_gamma_eff is not None:
        w64 = np.asarray(hopfield_w, dtype=np.float64)
        g64 = np.asarray(hopfield_gamma_eff, dtype=np.float64)
        w_dm = np.zeros_like(g64, dtype=np.float64)
        for pos_q, alt_q in active_subs:
            wt_q = int(wt_aa[pos_q])
            w_dm += float(sw[pos_q]) * (w64[pos_q, alt_q, :] - w64[pos_q, wt_q, :])
        wt_d = wt_aa[ds_c:de_c]
        valid_d = (wt_d >= 0) & (wt_d < NUM_AA_CHANNELS)
        safe_d = np.where(valid_d, wt_d, 0)
        d_sum = (w64[np.arange(ds_c, de_c), safe_d, :] * valid_d[:, None].astype(np.float64)).sum(axis=0)
        md_hop = float(np.sum(g64 * w_dm * d_sum))
    return float(md_j + md_hop)


def _dispatch_unified_mdi_indel_nats_numpy(
    *,
    wt: np.ndarray,
    ds0: int,
    de0: int,
    ins: np.ndarray,
    hw: int,
    has_span_ev: Any,
    has_site_ev: Any,
    eval_del_and_subs_nats: Any,
    eval_ins_and_subs_nats: Any,
) -> float:
    """Shared NumPy SSOT dispatcher for pure del, pure ins, net-del `delins`, and net-ins `delins`."""
    seq_len = int(len(wt))
    del_len = de0 - ds0
    ins_len = int(len(ins))

    if del_len == 0:
        if not has_span_ev(ds0 - 1, ds0 + 1):
            return 0.0
        if hw == 0:
            return float(eval_ins_and_subs_nats(ds0, ins, []))
        mut_aa = np.concatenate([wt[:ds0], ins, wt[ds0:]], axis=0)
        cand_nats: list[float] = []
        for delta in range(-hw, hw + 1):
            p = ds0 + delta
            if p < 0 or p > seq_len:
                continue
            if p == 0:
                has_ev = has_span_ev(0, ds0)
            elif p == seq_len:
                has_ev = has_span_ev(ds0, seq_len)
            else:
                has_ev = has_span_ev(p - 1, p + 1)
            if not has_ev:
                continue
            subs = _extract_pure_ins_shift_subs(wt, mut_aa, ds0, ins_len, delta)
            cand_nats.append(float(eval_ins_and_subs_nats(p, mut_aa[p : p + ins_len], subs)))
        return durbin_forward_log_sum_exp_numpy(cand_nats)

    if ins_len == 0:
        if not has_span_ev(ds0, min(de0 + 1, seq_len)):
            return 0.0
        if hw == 0:
            return float(eval_del_and_subs_nats(ds0, de0, []))
        cand_nats = []
        for delta in range(-hw, hw + 1):
            ds = ds0 + delta
            de = de0 + delta
            if ds < 0 or de > seq_len:
                continue
            if not has_span_ev(ds, min(de + 1, seq_len)):
                continue
            subs = _extract_pure_del_shift_subs(wt, ds0, de0, delta)
            cand_nats.append(float(eval_del_and_subs_nats(ds, de, subs)))
        return durbin_forward_log_sum_exp_numpy(cand_nats)

    mut_aa = np.concatenate([wt[:ds0], ins, wt[de0:]], axis=0)
    if del_len > ins_len:
        if not has_span_ev(ds0, min(de0 + 1, seq_len)):
            return 0.0
        net_del = del_len - ins_len
        is_sweep, p_lo, p_hi = _plan_net_del_delins(wt, mut_aa, ds0, de0, ins_len, net_del, hw, has_site_ev)
        if not is_sweep:
            subs = _extract_net_del_subs(wt, mut_aa, ds0, de0, p_lo, net_del)
            if not any(has_site_ev(pos) for pos, _ in subs):
                return 0.0
            return float(eval_del_and_subs_nats(p_lo, p_lo + net_del, subs))
        cand_nats = []
        for p in range(p_lo, p_hi + 1):
            del_end = p + net_del
            if not has_span_ev(p, min(del_end + 1, seq_len)):
                continue
            subs = _extract_net_del_subs(wt, mut_aa, ds0, de0, p, net_del)
            cand_nats.append(float(eval_del_and_subs_nats(p, del_end, subs)))
        return durbin_forward_log_sum_exp_numpy(cand_nats)

    if seq_len < 2:
        return 0.0
    if not has_span_ev(max(ds0 - 1, 0), min(de0 + 1, seq_len)):
        return 0.0
    net_ins = ins_len - del_len
    is_sweep, p_lo, p_hi = _plan_net_ins_delins(wt, mut_aa, ds0, de0, del_len, net_ins, hw, has_span_ev)
    if not is_sweep:
        subs = _extract_net_ins_subs(wt, mut_aa, ds0, de0, p_lo, net_ins)
        if not any(has_site_ev(pos) for pos, _ in subs):
            return 0.0
        return float(eval_ins_and_subs_nats(p_lo, mut_aa[p_lo : p_lo + net_ins], subs))
    cand_nats = []
    for p in range(p_lo, p_hi + 1):
        if not has_span_ev(p - 1, p + 1):
            continue
        subs = _extract_net_ins_subs(wt, mut_aa, ds0, de0, p, net_ins)
        cand_nats.append(float(eval_ins_and_subs_nats(p, mut_aa[p : p + net_ins], subs)))
    return durbin_forward_log_sum_exp_numpy(cand_nats)


def score_indel_edit_unified_mdi_numpy(
    *,
    wt_aa: np.ndarray,
    del_start: int,
    del_end: int,
    ins_aa: np.ndarray,
    h_i: np.ndarray,
    j_ij: np.ndarray,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    indel_hmm_logits: np.ndarray,
    ins_aa_logits: np.ndarray,
    sigma: float,
    site_weights: np.ndarray | None = None,
    hopfield_w: np.ndarray | None = None,
    hopfield_gamma_eff: np.ndarray | None = None,
    register_sub_de: np.ndarray | None = None,
    cond_logits: np.ndarray | None = None,
    potts_temp: float = 1.0,
    indel_reg_beta: float = PVVEP07_DEFAULT_INDEL_REG_BETA,
    indel_reg_half_win: int = 0,
    rms_min_scale: float = PVVEP07_DEFAULT_RMS_MIN_SCALE,
) -> float:
    """Exact single-tower `UnifiedMdi` edit scorer in unit-RMS z-units (NumPy fp64).

    Marginalizes in calibrated physical `T = 1.0` nats at exact thermodynamic `beta = 1.0 nat^-1`
    using calibrated tower shift substitutions (`w_i * (cond[i, alt] - cond[i, wt]) / T_t`) before
    dividing once by `sigma_cal_ref` (`INV-W25-UMDI-NAT-HOMOGENEITY-2`, `INV-W25-UMDI-BOLTZMANN-BETA1-3`).
    `indel_reg_beta` is accepted for API compatibility and ignored by `UnifiedMdi`.
    """
    _ = indel_reg_beta
    wt = np.asarray(wt_aa, dtype=np.int64)
    ins = np.asarray(ins_aa, dtype=np.int64)
    seq_len = int(len(wt))
    ds0 = max(min(int(del_start), seq_len), 0)
    de0 = max(min(int(del_end), seq_len), ds0)
    del_len = de0 - ds0
    ins_len = int(len(ins))

    if seq_len == 0 or (del_len == 0 and (ins_len == 0 or ds0 == 0 or ds0 >= seq_len)):
        return 0.0
    if del_len == ins_len and np.array_equal(wt[ds0:de0], ins):
        return 0.0

    sw = np.ones(seq_len, dtype=np.float64) if site_weights is None else np.asarray(site_weights, dtype=np.float64)
    inv_sigma = 1.0 / max(float(sigma), float(rms_min_scale))
    t_eff = _sanitize_potts_temp(potts_temp)
    sigma_cal_ref_eff = max(max(float(sigma), float(rms_min_scale)) / t_eff, float(rms_min_scale))

    if cond_logits is None:
        cond, de_mat = _numpy_tower_cond_and_single_de(
            h_i, j_ij, nbr_idx, edge_mask, wt, hopfield_w=hopfield_w, hopfield_gamma_eff=hopfield_gamma_eff
        )
    else:
        cond = np.asarray(cond_logits, dtype=np.float32)
        valid_wt = (wt >= 0) & (wt < NUM_AA_CHANNELS)
        safe_wt = np.where(valid_wt, wt, 0)
        wt_val = cond[np.arange(seq_len), safe_wt][:, None]
        de_mat = np.where(valid_wt[:, None], cond - wt_val, np.float32(0.0)).astype(np.float32)

    if del_len == ins_len:
        muts = [
            (ds0 + t, int(ins[t]))
            for t in range(del_len)
            if 0 <= int(ins[t]) < NUM_AA_CHANNELS and 0 <= int(wt[ds0 + t]) < NUM_AA_CHANNELS and int(ins[t]) != int(wt[ds0 + t])
        ]
        if not muts:
            return 0.0
        total = 0.0
        if register_sub_de is not None:
            for p, alt in muts:
                total += float(register_sub_de[p, alt])
        else:
            for p, alt in muts:
                total += float(sw[p]) * float(de_mat[p, alt]) * inv_sigma
        total += _numpy_tower_multi_epistasis(
            j_ij, nbr_idx, edge_mask, wt, muts, sw, inv_sigma,
            hopfield_w=hopfield_w, hopfield_gamma_eff=hopfield_gamma_eff,
        )
        return float(total)

    hw = max(int(indel_reg_half_win), 0)
    inv_t = 1.0 / t_eff

    def _eval_del_and_subs(ds: int, de: int, subs: list[tuple[int, int]]) -> float:
        sc = score_tower_deletion_span_unified_mdi_nats_numpy(
            cond, j_ij, nbr_idx, edge_mask, indel_hmm_logits, sw, wt, ds, de,
            potts_temp=t_eff, hopfield_w=hopfield_w, hopfield_gamma_eff=hopfield_gamma_eff,
        )
        if subs:
            subs_raw = _eval_tower_subs_and_mm_raw_nats_numpy(
                cond, j_ij, nbr_idx, edge_mask, sw, wt, subs,
                hopfield_w=hopfield_w, hopfield_gamma_eff=hopfield_gamma_eff,
            )
            md_raw = _eval_tower_md_coupling_raw_nats_numpy(
                j_ij, nbr_idx, edge_mask, sw, wt, ds, de, subs,
                hopfield_w=hopfield_w, hopfield_gamma_eff=hopfield_gamma_eff,
            )
            sc += (subs_raw - md_raw) * inv_t
        return sc

    def _eval_ins_and_subs(pref: int, ins_slice: np.ndarray, subs: list[tuple[int, int]]) -> float:
        sc = score_tower_insertion_span_unified_mdi_nats_numpy(
            indel_hmm_logits, ins_aa_logits, sw, pref, ins_slice,
        )
        if subs:
            sc += (
                _eval_tower_subs_and_mm_raw_nats_numpy(
                    cond, j_ij, nbr_idx, edge_mask, sw, wt, subs,
                    hopfield_w=hopfield_w, hopfield_gamma_eff=hopfield_gamma_eff,
                )
                * inv_t
            )
        return sc

    free_energy_nats = _dispatch_unified_mdi_indel_nats_numpy(
        wt=wt,
        ds0=ds0,
        de0=de0,
        ins=ins,
        hw=hw,
        has_span_ev=lambda lo, hi: (lo < hi) and bool(np.any(sw[lo:hi] != 0.0)),
        has_site_ev=lambda i: float(sw[i]) != 0.0,
        eval_del_and_subs_nats=_eval_del_and_subs,
        eval_ins_and_subs_nats=_eval_ins_and_subs,
    )
    return float(free_energy_nats / sigma_cal_ref_eff)


def score_fused_indel_edit_unified_mdi_numpy(
    *,
    wt_aa: np.ndarray,
    del_start: int,
    del_end: int,
    ins_aa: np.ndarray,
    fused: dict[str, Any],
    s3d_out: dict[str, Any] | None,
    evo_out: dict[str, Any] | None,
    s3d_potts_temp: float | None = None,
    evo_potts_temp: float | None = None,
    indel_reg_beta: float = PVVEP07_DEFAULT_INDEL_REG_BETA,
    indel_reg_half_win: int = PVVEP07_DEFAULT_INDEL_REG_HALF_WIN,
    rms_min_scale: float = PVVEP07_DEFAULT_RMS_MIN_SCALE,
) -> float:
    """Exact dual-tower fused `UnifiedMdi` indel scorer in unit-RMS z-units matching Rust
    `score_pvvep07_indel_edit_span_unified_mdi` to `< 1e-6`.
    """
    _ = indel_reg_beta
    wt = np.asarray(wt_aa, dtype=np.int64)
    ins = np.asarray(ins_aa, dtype=np.int64)
    seq_len = int(len(wt))
    ds0 = max(min(int(del_start), seq_len), 0)
    de0 = max(min(int(del_end), seq_len), ds0)
    del_len = de0 - ds0
    ins_len = int(len(ins))
    if seq_len == 0 or (del_len == 0 and (ins_len == 0 or ds0 == 0 or ds0 >= seq_len)):
        return 0.0
    if del_len == ins_len and np.array_equal(wt[ds0:de0], ins):
        return 0.0

    fused_de = np.asarray(fused["fused_single_de"], dtype=np.float64)
    alpha_3d = np.asarray(fused["alpha_3d"], dtype=np.float64)
    beta_evo = np.asarray(fused["beta_evo"], dtype=np.float64)
    p3d_nn = fused.get("pillar_3d_nn_scale")
    pevo_nn = fused.get("pillar_evo_nn_scale")

    if del_len == ins_len:
        muts = [
            (ds0 + t, int(ins[t]))
            for t in range(del_len)
            if 0 <= int(ins[t]) < NUM_AA_CHANNELS and 0 <= int(wt[ds0 + t]) < NUM_AA_CHANNELS and int(ins[t]) != int(wt[ds0 + t])
        ]
        if not muts:
            return 0.0
        total = sum(float(fused_de[p, alt]) for p, alt in muts)
        if s3d_out is not None and fused.get("sigma_3d") is not None:
            inv_s3 = 1.0 / max(float(fused["sigma_3d"]), float(rms_min_scale))
            total += _numpy_tower_multi_epistasis(
                s3d_out["j_ij"], s3d_out["nbr_idx"], s3d_out["edge_mask"], wt, muts, alpha_3d, inv_s3,
                pillar_nn_scale=p3d_nn,
            )
        if evo_out is not None and fused.get("sigma_evo") is not None:
            inv_se = 1.0 / max(float(fused["sigma_evo"]), float(rms_min_scale))
            total += _numpy_tower_multi_epistasis(
                evo_out["j_ij"], evo_out["nbr_idx"], evo_out["edge_mask"], wt, muts, beta_evo, inv_se,
                hopfield_w=evo_out.get("hopfield_w"), hopfield_gamma_eff=evo_out.get("hopfield_gamma_eff"),
                pillar_nn_scale=pevo_nn,
            )
        return float(total)

    hw = max(int(indel_reg_half_win), 0)
    need_cond = (del_len > 0) or (hw > 0 and ins_len > 0)
    s3d_cond = None
    evo_cond = None
    if need_cond:
        if s3d_out is not None and fused.get("sigma_3d") is not None:
            s3d_cond = fused.get("s3d_cond_logits")
            if s3d_cond is None:
                s3d_cond = s3d_out.get("cond_logits")
            if s3d_cond is None:
                s3d_cond, _ = _numpy_tower_cond_and_single_de(
                    s3d_out["h_i"], s3d_out["j_ij"], s3d_out["nbr_idx"], s3d_out["edge_mask"], wt
                )
        if evo_out is not None and fused.get("sigma_evo") is not None:
            evo_cond = fused.get("evo_cond_logits")
            if evo_cond is None:
                evo_cond = evo_out.get("cond_logits")
            if evo_cond is None:
                evo_cond, _ = _numpy_tower_cond_and_single_de(
                    evo_out["h_i"], evo_out["j_ij"], evo_out["nbr_idx"], evo_out["edge_mask"], wt,
                    hopfield_w=evo_out.get("hopfield_w"), hopfield_gamma_eff=evo_out.get("hopfield_gamma_eff"),
                )

    t3 = _sanitize_potts_temp(
        s3d_potts_temp
        if s3d_potts_temp is not None
        else (s3d_out.get("potts_temp") if s3d_out is not None and "potts_temp" in s3d_out else fused.get("s3d_potts_temp"))
    )
    te = _sanitize_potts_temp(
        evo_potts_temp
        if evo_potts_temp is not None
        else (evo_out.get("potts_temp") if evo_out is not None and "potts_temp" in evo_out else fused.get("evo_potts_temp"))
    )
    sigma_cal_ref_eff = max(
        fused_sigma_cal_ref_nats_numpy(
            fused, rms_min_scale=rms_min_scale, s3d_potts_temp=t3, evo_potts_temp=te
        ),
        float(rms_min_scale),
    )

    has_s3d = s3d_out is not None and fused.get("sigma_3d") is not None
    has_evo = evo_out is not None and fused.get("sigma_evo") is not None

    def _eval_del_and_subs_fused(ds: int, de: int, subs: list[tuple[int, int]]) -> float:
        sc = 0.0
        if has_s3d and s3d_cond is not None and s3d_out is not None:
            sc += score_tower_deletion_span_unified_mdi_nats_numpy(
                s3d_cond, s3d_out["j_ij"], s3d_out["nbr_idx"], s3d_out["edge_mask"],
                s3d_out["indel_hmm_logits"], alpha_3d, wt, ds, de, potts_temp=t3,
            )
            if subs:
                subs_raw = _eval_tower_subs_and_mm_raw_nats_numpy(
                    s3d_cond, s3d_out["j_ij"], s3d_out["nbr_idx"], s3d_out["edge_mask"],
                    alpha_3d, wt, subs,
                )
                md_raw = _eval_tower_md_coupling_raw_nats_numpy(
                    s3d_out["j_ij"], s3d_out["nbr_idx"], s3d_out["edge_mask"],
                    alpha_3d, wt, ds, de, subs,
                )
                sc += (subs_raw - md_raw) / t3
        if has_evo and evo_cond is not None and evo_out is not None:
            hop_w_e = evo_out.get("hopfield_w")
            hop_g_e = evo_out.get("hopfield_gamma_eff")
            sc += score_tower_deletion_span_unified_mdi_nats_numpy(
                evo_cond, evo_out["j_ij"], evo_out["nbr_idx"], evo_out["edge_mask"],
                evo_out["indel_hmm_logits"], beta_evo, wt, ds, de, potts_temp=te,
                hopfield_w=hop_w_e, hopfield_gamma_eff=hop_g_e,
            )
            if subs:
                subs_raw = _eval_tower_subs_and_mm_raw_nats_numpy(
                    evo_cond, evo_out["j_ij"], evo_out["nbr_idx"], evo_out["edge_mask"],
                    beta_evo, wt, subs, hopfield_w=hop_w_e, hopfield_gamma_eff=hop_g_e,
                )
                md_raw = _eval_tower_md_coupling_raw_nats_numpy(
                    evo_out["j_ij"], evo_out["nbr_idx"], evo_out["edge_mask"],
                    beta_evo, wt, ds, de, subs, hopfield_w=hop_w_e, hopfield_gamma_eff=hop_g_e,
                )
                sc += (subs_raw - md_raw) / te
        return sc

    def _eval_ins_and_subs_fused(pref: int, ins_slice: np.ndarray, subs: list[tuple[int, int]]) -> float:
        sc = 0.0
        if has_s3d and s3d_out is not None:
            sc += score_tower_insertion_span_unified_mdi_nats_numpy(
                s3d_out["indel_hmm_logits"], s3d_out["ins_aa_logits"], alpha_3d,
                pref, ins_slice,
            )
            if subs and s3d_cond is not None:
                sc += (
                    _eval_tower_subs_and_mm_raw_nats_numpy(
                        s3d_cond, s3d_out["j_ij"], s3d_out["nbr_idx"], s3d_out["edge_mask"],
                        alpha_3d, wt, subs,
                    )
                    / t3
                )
        if has_evo and evo_out is not None:
            sc += score_tower_insertion_span_unified_mdi_nats_numpy(
                evo_out["indel_hmm_logits"], evo_out["ins_aa_logits"], beta_evo,
                pref, ins_slice,
            )
            if subs and evo_cond is not None:
                sc += (
                    _eval_tower_subs_and_mm_raw_nats_numpy(
                        evo_cond, evo_out["j_ij"], evo_out["nbr_idx"], evo_out["edge_mask"],
                        beta_evo, wt, subs,
                        hopfield_w=evo_out.get("hopfield_w"),
                        hopfield_gamma_eff=evo_out.get("hopfield_gamma_eff"),
                    )
                    / te
                )
        return sc

    def _has_span_ev(ev_lo: int, ev_hi: int) -> bool:
        if ev_lo >= ev_hi:
            return False
        return (has_s3d and bool(np.any(alpha_3d[ev_lo:ev_hi] != 0.0))) or (
            has_evo and bool(np.any(beta_evo[ev_lo:ev_hi] != 0.0))
        )

    def _has_site_ev(i: int) -> bool:
        return (has_s3d and float(alpha_3d[i]) != 0.0) or (has_evo and float(beta_evo[i]) != 0.0)

    free_energy_nats = _dispatch_unified_mdi_indel_nats_numpy(
        wt=wt,
        ds0=ds0,
        de0=de0,
        ins=ins,
        hw=hw,
        has_span_ev=_has_span_ev,
        has_site_ev=_has_site_ev,
        eval_del_and_subs_nats=_eval_del_and_subs_fused,
        eval_ins_and_subs_nats=_eval_ins_and_subs_fused,
    )
    return float(free_energy_nats / sigma_cal_ref_eff)


# ============================================================================
# Shared PyTorch fp64 UnifiedMdi Scorers (Exact Parity with NumPy & Rust)
# ============================================================================


def score_unified_mdi_deletion_torch(
    cond_logits: Tensor,  # [L, 20]
    j_ij: Tensor,  # [L, K, 20, 20]
    nbr_idx: Tensor,  # [L, K]
    edge_mask: Tensor,  # [L, K] bool
    indel_hmm_logits: Tensor,  # [L, 4]
    wt_aa: Tensor,  # [L] long
    sigma: float | Tensor,
    del_s: int,
    del_e: int,
    *,
    site_weights: Tensor | None = None,
    hopfield_w: Tensor | None = None,
    hopfield_gamma_eff: Tensor | None = None,
    potts_temp: float = 1.0,
    sigma_ref: float | Tensor | None = None,
    rms_min_scale: float = PVVEP07_DEFAULT_RMS_MIN_SCALE,
) -> Tensor:
    """Exact single-tower `UnifiedMdi` deletion score in PyTorch fp64 (unit-RMS z-units)."""
    import torch

    device = cond_logits.device
    seq_len = int(cond_logits.shape[0])
    ds = max(min(int(del_s), seq_len), 0)
    de = max(min(int(del_e), seq_len), ds)
    zero = torch.zeros((), device=device, dtype=torch.float64)
    if seq_len == 0 or ds >= de:
        return zero

    sw = (
        torch.ones((seq_len,), device=device, dtype=torch.float64)
        if site_weights is None
        else site_weights.to(device=device, dtype=torch.float64)
    )
    t_eff = _sanitize_potts_temp(potts_temp)
    if sigma_ref is None:
        sig_t = (
            sigma.to(device=device, dtype=torch.float64)
            if isinstance(sigma, torch.Tensor)
            else torch.tensor(float(sigma), device=device, dtype=torch.float64)
        )
        denom = (sig_t.clamp_min(float(rms_min_scale)) / t_eff).clamp_min(float(rms_min_scale))
    else:
        sref_t = (
            sigma_ref.to(device=device, dtype=torch.float64)
            if isinstance(sigma_ref, torch.Tensor)
            else torch.tensor(float(sigma_ref), device=device, dtype=torch.float64)
        )
        denom = sref_t.clamp_min(float(rms_min_scale))

    wt = wt_aa.to(device=device, dtype=torch.long)
    em = edge_mask.to(device=device, dtype=torch.bool)
    nbr = nbr_idx.to(device=device, dtype=torch.long)
    cond64 = cond_logits.to(torch.float64)
    j64 = j_ij.to(torch.float64)
    hmm64 = indel_hmm_logits.to(torch.float64)

    sx_span = indel_transition_simplex_torch(hmm64[ds:de])
    span_sw = sw[ds:de]
    trans_terms = sx_span["log_p_dd"] - sx_span["log_p_mm"]
    trans_terms = torch.cat(
        [(sx_span["log_p_md"][:1] - sx_span["log_p_mm"][:1]), trans_terms[1:]],
        dim=0,
    )
    delta_trans_nats = torch.where(span_sw != 0.0, span_sw * trans_terms, torch.zeros_like(trans_terms)).sum()

    if de < seq_len:
        w_e = sw[de]
        sx_e = indel_transition_simplex_torch(hmm64[de])
        delta_trans_nats = delta_trans_nats + torch.where(
            w_e != 0.0, w_e * (sx_e["log_p_dm"] - sx_e["log_p_mm"]), zero
        )

    wt_span = wt[ds:de]
    valid_span = (wt_span >= 0) & (wt_span < NUM_AA_CHANNELS)
    safe_wt_span = torch.where(valid_span, wt_span, torch.zeros_like(wt_span))
    cond_span = cond64[ds:de]
    cond_wt_span = torch.gather(cond_span, dim=-1, index=safe_wt_span.unsqueeze(-1)).squeeze(-1)
    margin_span_nats = cond_wt_span - cond_span.mean(dim=-1)
    emit_mask = valid_span & (span_sw != 0.0) & torch.all(torch.isfinite(cond_span), dim=-1)
    delta_emit_raw = -torch.where(emit_mask, span_sw * margin_span_nats, torch.zeros_like(margin_span_nats)).sum()

    nbr_span = nbr[ds:de]
    em_span = em[ds:de]
    pos_i = torch.arange(ds, de, device=device, dtype=torch.long).unsqueeze(1)
    in_span = em_span & (nbr_span >= ds) & (nbr_span < de) & (nbr_span != pos_i)
    safe_j = torch.where(in_span, nbr_span, torch.zeros_like(nbr_span))
    wt_j = wt[safe_j]
    pair_ok = in_span & valid_span.unsqueeze(1) & (wt_j >= 0) & (wt_j < NUM_AA_CHANNELS)
    if bool(pair_ok.any()):
        safe_wj = torch.where(pair_ok, wt_j, torch.zeros_like(wt_j))
        j_span = j64[ds:de]
        span_len_i = de - ds
        k_width = int(j_span.shape[1])
        idx_i = torch.arange(span_len_i, device=device, dtype=torch.long)[:, None].expand(span_len_i, k_width)
        idx_k = torch.arange(k_width, device=device, dtype=torch.long)[None, :].expand(span_len_i, k_width)
        idx_wi = safe_wt_span[:, None].expand(span_len_i, k_width)
        j_vals = j_span[idx_i, idx_k, idx_wi, safe_wj]
        w_ij = 0.5 * (span_sw[:, None] + sw[safe_j])
        internal_j_sum_nats = torch.where(pair_ok & (w_ij != 0.0), w_ij * j_vals, torch.zeros_like(j_vals)).sum()
    else:
        internal_j_sum_nats = zero

    hop_internal_nats = zero
    if hopfield_w is not None and hopfield_gamma_eff is not None and (de - ds) >= 2:
        w64 = hopfield_w.to(device=device, dtype=torch.float64)
        g64 = hopfield_gamma_eff.to(device=device, dtype=torch.float64)
        idx_span = torch.arange(ds, de, device=device, dtype=torch.long)
        d_slice = w64[idx_span, safe_wt_span, :] * valid_span.unsqueeze(-1).to(torch.float64)
        sw_d = span_sw.unsqueeze(-1)
        d_m = d_slice.sum(dim=0)
        wd_m = (sw_d * d_slice).sum(dim=0)
        qw_m = (sw_d * d_slice * d_slice).sum(dim=0)
        hop_internal_nats = -0.5 * (g64 * (wd_m * d_m - qw_m)).sum()

    delta_emit_raw = delta_emit_raw + 0.5 * internal_j_sum_nats - hop_internal_nats
    return (delta_trans_nats + delta_emit_raw / t_eff) / denom


def score_unified_mdi_insertion_torch(
    indel_hmm_logits: Tensor,  # [L, 4]
    ins_aa_logits: Tensor,  # [L, 20]
    sigma: float | Tensor,
    prefix: int,
    ins_aa: Tensor | list[int] | np.ndarray,  # [M]
    *,
    span_end: int | None = None,
    site_weights: Tensor | None = None,
    potts_temp: float = 1.0,
    sigma_ref: float | Tensor | None = None,
    rms_min_scale: float = PVVEP07_DEFAULT_RMS_MIN_SCALE,
) -> Tensor:
    """Exact single-tower `UnifiedMdi` insertion score in PyTorch fp64 (unit-RMS z-units, bounded uniform
    20-AA emission log-odds `<= +ln(20)`, terminal abstention, zero `- c_junc`)."""
    import torch
    import torch.nn.functional as F

    device = indel_hmm_logits.device
    seq_len = int(indel_hmm_logits.shape[0])
    ins_t = (
        ins_aa.to(device=device, dtype=torch.long)
        if isinstance(ins_aa, torch.Tensor)
        else torch.as_tensor(ins_aa, device=device, dtype=torch.long)
    )
    ins_len = int(ins_t.numel())
    ds = int(prefix)
    de = ds if span_end is None else int(span_end)
    zero = torch.zeros((), device=device, dtype=torch.float64)
    if seq_len == 0 or ins_len == 0 or ds <= 0 or de >= seq_len:
        return zero

    left = ds - 1
    right = de
    sw = (
        torch.ones((seq_len,), device=device, dtype=torch.float64)
        if site_weights is None
        else site_weights.to(device=device, dtype=torch.float64)
    )
    w_junc = 0.5 * (sw[left] + sw[right])
    if float(w_junc.detach().item()) == 0.0:
        return zero

    sx = indel_transition_simplex_torch(indel_hmm_logits[left].to(torch.float64))
    trans_ll_nats = (sx["log_p_mi"] - sx["log_p_mm"]) + float(ins_len - 1) * sx["log_p_ii"] + sx["log_p_im"]

    ins_lp = F.log_softmax(ins_aa_logits[left].to(torch.float64), dim=-1)
    ins_valid = (ins_t >= 0) & (ins_t < NUM_AA_CHANNELS)
    safe_ins = torch.where(ins_valid, ins_t, torch.zeros_like(ins_t))
    emit_ll_nats = torch.where(
        ins_valid,
        ins_lp[safe_ins] + _LOG_NUM_AA_CHANNELS,
        torch.zeros_like(safe_ins, dtype=torch.float64),
    ).sum()

    t_eff = _sanitize_potts_temp(potts_temp)
    if sigma_ref is None:
        sig_t = (
            sigma.to(device=device, dtype=torch.float64)
            if isinstance(sigma, torch.Tensor)
            else torch.tensor(float(sigma), device=device, dtype=torch.float64)
        )
        denom = (sig_t.clamp_min(float(rms_min_scale)) / t_eff).clamp_min(float(rms_min_scale))
    else:
        sref_t = (
            sigma_ref.to(device=device, dtype=torch.float64)
            if isinstance(sigma_ref, torch.Tensor)
            else torch.tensor(float(sigma_ref), device=device, dtype=torch.float64)
        )
        denom = sref_t.clamp_min(float(rms_min_scale))
    return w_junc * (trans_ll_nats + emit_ll_nats) / denom


# ============================================================================
# PVVEP08 Exact 6-Site `sqrt(w_i w_j)` Weighted Hamiltonian (NumPy fp64 SSOT)
# ============================================================================


def _sanitize_sqrt_site_weights_f64(site_weights: np.ndarray, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    sw_raw = np.asarray(site_weights, dtype=np.float64)
    w = np.where(np.isfinite(sw_raw) & (sw_raw > 0.0), sw_raw, 0.0)
    if len(w) != seq_len:
        out = np.zeros((seq_len,), dtype=np.float64)
        n = min(len(w), seq_len)
        out[:n] = w[:n]
        w = out
    return w, np.sqrt(w)


def compute_pvvep08_tower_cond_w_numpy(
    h_i: np.ndarray,  # [L, 20]
    j_ij: np.ndarray,  # [L, K, 20, 20] (already symmetric & zeroed on non-reciprocal)
    nbr_idx: np.ndarray,  # [L, K]
    edge_mask: np.ndarray,  # [L, K] bool
    wt_aa: np.ndarray,  # [L] int
    site_weights: np.ndarray,  # [L] float
    *,
    hopfield_w: np.ndarray | None = None,  # [L, 20, R]
    hopfield_gamma_eff: np.ndarray | None = None,  # [R]
) -> np.ndarray:
    """Site 1 of exact `sqrt(w_i w_j)` Hamiltonian: Pass-2 weighted conditional logits `cond_w [L, 20]` fp64.

    Matches Rust `pvvep08_fusion::compute_pvvep08_tower_cond_w_f64` to `< 1e-12`:
        `cond_w[i, a] = w_i h_i[a] + sum_j sqrt(w_i w_j) J_ij[a, wt_j]`
        `              + sqrt(w_i) sum_m gamma_m W_{i,a,m} (sum_{k != i} sqrt(w_k) W_{k,wt_k,m})`.
    """
    h64 = np.asarray(h_i, dtype=np.float64)
    seq_len = int(h64.shape[0])
    cond = np.zeros((seq_len, NUM_AA_CHANNELS), dtype=np.float64)
    if seq_len == 0:
        return cond

    w, sw = _sanitize_sqrt_site_weights_f64(site_weights, seq_len)
    wt = np.asarray(wt_aa, dtype=np.int64)
    em = np.asarray(edge_mask, dtype=np.bool_)
    nbr = np.asarray(nbr_idx, dtype=np.int64)
    j64 = np.asarray(j_ij, dtype=np.float64)
    k_width = int(nbr.shape[1]) if nbr.ndim == 2 else 0

    for i in range(seq_len):
        wi = float(w[i])
        swi = float(sw[i])
        if wi == 0.0:
            continue
        cond[i] = wi * h64[i]
        for s in range(k_width):
            if not em[i, s]:
                continue
            j = int(nbr[i, s])
            if j < 0 or j >= seq_len:
                continue
            swj = float(sw[j])
            if swj == 0.0:
                continue
            wj = int(wt[j])
            if 0 <= wj < NUM_AA_CHANNELS:
                cond[i] += (swi * swj) * j64[i, s, :, wj]

    if hopfield_w is not None and hopfield_gamma_eff is not None:
        w64 = np.asarray(hopfield_w, dtype=np.float64)
        g64 = np.asarray(hopfield_gamma_eff, dtype=np.float64)
        valid = (wt >= 0) & (wt < NUM_AA_CHANNELS) & (sw > 0.0)
        safe_wt = np.where(valid, wt, 0)
        w_wt = w64[np.arange(seq_len), safe_wt, :] * np.where(valid, sw, 0.0)[:, None]
        s_tot = w_wt.sum(axis=0)  # [R]
        for i in range(seq_len):
            swi = float(sw[i])
            if swi == 0.0:
                continue
            s_excl = s_tot - w_wt[i]
            cond[i] += swi * (w64[i] @ (g64 * s_excl))

    return cond


def eval_pvvep08_sqrtw_mm_epistasis_raw_nats_numpy(
    j_ij: np.ndarray,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    site_weights: np.ndarray,
    wt_aa: np.ndarray,
    muts: list[tuple[int, int]],
    *,
    hopfield_w: np.ndarray | None = None,
    hopfield_gamma_eff: np.ndarray | None = None,
) -> float:
    """Sites 2 & 5 of exact `sqrt(w_i w_j)` Hamiltonian: multi-mutant epistasis in raw nats (fp64).

    Matches Rust `pvvep08_fusion::eval_sqrtw_mm_epistasis_raw_nats_f64` to `< 1e-12`:
        - Pairwise `J`: `sum_{p < q in M} sqrt(w_p w_q) * (J_pq[alt_p, alt_q] - J_pq[alt_p, wt_q] - J_pq[wt_p, alt_q] + J_pq[wt_p, wt_q])`
        - Global Hopfield: `+0.5 * sum_m gamma_m * ((sum_{p in M} sqrt(w_p) dW_{p,m})^2 - sum_{p in M} w_p dW_{p,m}^2)`.
    """
    if len(muts) < 2:
        return 0.0
    seq_len = int(j_ij.shape[0])
    w, sw = _sanitize_sqrt_site_weights_f64(site_weights, seq_len)
    wt = np.asarray(wt_aa, dtype=np.int64)
    em = np.asarray(edge_mask, dtype=np.bool_)
    nbr = np.asarray(nbr_idx, dtype=np.int64)
    j64 = np.asarray(j_ij, dtype=np.float64)
    mut_map = {p: a for p, a in muts}

    epi = 0.0
    for p, alt_p in muts:
        swp = float(sw[p])
        if swp == 0.0:
            continue
        wt_p = int(wt[p])
        for s in range(nbr.shape[1]):
            if not em[p, s]:
                continue
            q = int(nbr[p, s])
            if q > p and q in mut_map:
                swq = float(sw[q])
                if swq == 0.0:
                    continue
                alt_q = mut_map[q]
                wt_q = int(wt[q])
                delta_j = (
                    j64[p, s, alt_p, alt_q]
                    - j64[p, s, alt_p, wt_q]
                    - j64[p, s, wt_p, alt_q]
                    + j64[p, s, wt_p, wt_q]
                )
                epi += (swp * swq) * float(delta_j)

    if hopfield_w is not None and hopfield_gamma_eff is not None:
        w64 = np.asarray(hopfield_w, dtype=np.float64)
        g64 = np.asarray(hopfield_gamma_eff, dtype=np.float64)
        r = int(g64.shape[0])
        sw_dw_sum = np.zeros((r,), dtype=np.float64)
        w_dw_sq_sum = np.zeros((r,), dtype=np.float64)
        for p, alt_p in muts:
            wp = float(w[p])
            swp = float(sw[p])
            if wp == 0.0:
                continue
            wt_p = int(wt[p])
            dw = w64[p, alt_p] - w64[p, wt_p]
            sw_dw_sum += swp * dw
            w_dw_sq_sum += wp * (dw * dw)
        epi += 0.5 * float(np.sum(g64 * (sw_dw_sum * sw_dw_sum - w_dw_sq_sum)))

    return float(epi)


def score_tower_deletion_span_pvvep08_sqrtw_nats_numpy(
    cond_w: np.ndarray,  # [L, 20] fp64 (already site-weighted via Pass-2!)
    j_ij: np.ndarray,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    indel_hmm_logits: np.ndarray,
    site_weights: np.ndarray,
    wt_aa: np.ndarray,
    del_s: int,
    del_e: int,
    *,
    potts_temp: float = 1.0,
    hopfield_w: np.ndarray | None = None,
    hopfield_gamma_eff: np.ndarray | None = None,
) -> float:
    """Site 3 of exact `sqrt(w_i w_j)` Hamiltonian: deletion span in calibrated `T = 1.0` nats (fp64).

    Matches Rust `indel_scoring::score_tower_deletion_span_v8_sqrtw_nats_f64` to `< 1e-12`:
    - No double outer `w_i *` on `cond_w` (already weighted by `w_i` / `sqrt(w_i w_j)`).
    - Keeps `w_i *` on `indel_hmm` transitions.
    - `internal_j`: `+0.5 * sum_{i,j in D, i!=j} sqrt(w_i w_j) J_ij[wt_i, wt_j]`.
    - Net Hopfield internal contribution strictly `+0.5 * sum_m gamma_m * (sw_d_m^2 - w_sq_m)`.
    """
    seq_len = int(cond_w.shape[0])
    ds = max(min(int(del_s), seq_len), 0)
    de = max(min(int(del_e), seq_len), ds)
    if seq_len == 0 or ds >= de:
        return 0.0

    inv_temp = 1.0 / _sanitize_potts_temp(potts_temp)
    wt = np.asarray(wt_aa, dtype=np.int64)
    em = np.asarray(edge_mask, dtype=np.bool_)
    nbr = np.asarray(nbr_idx, dtype=np.int64)
    w, sw = _sanitize_sqrt_site_weights_f64(site_weights, seq_len)

    delta_trans_nats = 0.0
    emit_wt_sum_nats = 0.0
    internal_j_sum_nats = 0.0

    for i in range(ds, de):
        w_i = float(w[i])
        sw_i = float(sw[i])
        if w_i != 0.0:
            log_p_mm, log_p_md, _log_p_mi, log_p_dd, _log_p_dm, _log_p_ii, _log_p_im = (
                indel_transition_simplex_numpy(indel_hmm_logits[i])
            )
            delta_trans_nats += w_i * ((log_p_md - log_p_mm) if i == ds else (log_p_dd - log_p_mm))

        wi = int(wt[i])
        if wi < 0 or wi >= NUM_AA_CHANNELS or w_i == 0.0:
            continue
        emit_wt_sum_nats += _zero_sum_wt_margin_nats_numpy(cond_w[i], wi)
        for s in range(nbr.shape[1]):
            if not em[i, s]:
                continue
            j = int(nbr[i, s])
            if ds <= j < de and j != i:
                sw_j = float(sw[j])
                if sw_j == 0.0:
                    continue
                wj = int(wt[j])
                if 0 <= wj < NUM_AA_CHANNELS:
                    internal_j_sum_nats += (sw_i * sw_j) * float(j_ij[i, s, wi, wj])

    if de < seq_len:
        w_e = float(w[de])
        if w_e != 0.0:
            log_p_mm_e, _md, _mi, _dd, log_p_dm_e, _ii, _im = indel_transition_simplex_numpy(
                indel_hmm_logits[de]
            )
            delta_trans_nats += w_e * (log_p_dm_e - log_p_mm_e)

    hop_internal_nats = 0.0
    if hopfield_w is not None and hopfield_gamma_eff is not None and (de - ds) >= 2:
        w64 = np.asarray(hopfield_w, dtype=np.float64)
        g64 = np.asarray(hopfield_gamma_eff, dtype=np.float64)
        wt_d = wt[ds:de]
        valid_d = (wt_d >= 0) & (wt_d < NUM_AA_CHANNELS) & (w[ds:de] > 0.0)
        safe_d = np.where(valid_d, wt_d, 0)
        d_slice = w64[np.arange(ds, de), safe_d, :] * valid_d[:, None].astype(np.float64)
        sw_d_m = (sw[ds:de, None] * d_slice).sum(axis=0)
        w_sq_m = (w[ds:de, None] * d_slice * d_slice).sum(axis=0)
        hop_internal_nats = 0.5 * float(np.sum(g64 * (sw_d_m * sw_d_m - w_sq_m)))

    delta_emit_raw = -emit_wt_sum_nats + 0.5 * internal_j_sum_nats + hop_internal_nats
    return float(delta_trans_nats + delta_emit_raw * inv_temp)


def eval_pvvep08_sqrtw_subs_and_mm_raw_nats_numpy(
    cond_w: np.ndarray,
    j_ij: np.ndarray,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    site_weights: np.ndarray,
    wt_aa: np.ndarray,
    subs: list[tuple[int, int]],
    *,
    hopfield_w: np.ndarray | None = None,
    hopfield_gamma_eff: np.ndarray | None = None,
) -> float:
    """Sites 4 & 5 of exact `sqrt(w_i w_j)` Hamiltonian: `subs` 1-body (no double `w_p *`) + epistasis."""
    if not subs:
        return 0.0
    wt = np.asarray(wt_aa, dtype=np.int64)
    total = 0.0
    for p, alt in subs:
        wp = int(wt[p])
        if 0 <= wp < NUM_AA_CHANNELS and 0 <= alt < NUM_AA_CHANNELS and wp != alt:
            total += float(cond_w[p, alt] - cond_w[p, wp])
    total += eval_pvvep08_sqrtw_mm_epistasis_raw_nats_numpy(
        j_ij, nbr_idx, edge_mask, site_weights, wt_aa, subs,
        hopfield_w=hopfield_w, hopfield_gamma_eff=hopfield_gamma_eff,
    )
    return float(total)


def eval_pvvep08_sqrtw_md_coupling_raw_nats_numpy(
    j_ij: np.ndarray,
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    site_weights: np.ndarray,
    wt_aa: np.ndarray,
    del_s: int,
    del_e: int,
    subs: list[tuple[int, int]],
    *,
    hopfield_w: np.ndarray | None = None,
    hopfield_gamma_eff: np.ndarray | None = None,
) -> float:
    """Site 6 of exact `sqrt(w_i w_j)` Hamiltonian: `M x D` coupling in raw nats (fp64).

    Matches Rust `indel_scoring::eval_md_coupling_v8_sqrtw_raw_nats` to `< 1e-12`:
        - Pairwise `J`: `sum_{q in M, j in D} sqrt(w_q w_j) * (J_qj[alt_q, wt_j] - J_qj[wt_q, wt_j])`
        - Global Hopfield: `sum_m gamma_m * (sum_{q in M} sqrt(w_q) dW_{q,m}) * (sum_{j in D} sqrt(w_j) W_{j,wt_j,m})`.
    """
    if del_s >= del_e or not subs:
        return 0.0
    seq_len = int(j_ij.shape[0])
    w, sw = _sanitize_sqrt_site_weights_f64(site_weights, seq_len)
    wt = np.asarray(wt_aa, dtype=np.int64)
    em = np.asarray(edge_mask, dtype=np.bool_)
    nbr = np.asarray(nbr_idx, dtype=np.int64)
    j64 = np.asarray(j_ij, dtype=np.float64)

    md = 0.0
    for q, alt_q in subs:
        swq = float(sw[q])
        if swq == 0.0:
            continue
        wt_q = int(wt[q])
        if wt_q < 0 or wt_q >= NUM_AA_CHANNELS or alt_q < 0 or alt_q >= NUM_AA_CHANNELS or alt_q == wt_q:
            continue
        for s in range(nbr.shape[1]):
            if not em[q, s]:
                continue
            j = int(nbr[q, s])
            if del_s <= j < del_e:
                swj = float(sw[j])
                if swj == 0.0:
                    continue
                wt_j = int(wt[j])
                if 0 <= wt_j < NUM_AA_CHANNELS:
                    md += (swq * swj) * float(j64[q, s, alt_q, wt_j] - j64[q, s, wt_q, wt_j])

    if hopfield_w is not None and hopfield_gamma_eff is not None:
        w64 = np.asarray(hopfield_w, dtype=np.float64)
        g64 = np.asarray(hopfield_gamma_eff, dtype=np.float64)
        r = int(g64.shape[0])
        sw_m_sum = np.zeros((r,), dtype=np.float64)
        for q, alt_q in subs:
            swq = float(sw[q])
            if swq == 0.0:
                continue
            wt_q = int(wt[q])
            if 0 <= wt_q < NUM_AA_CHANNELS and 0 <= alt_q < NUM_AA_CHANNELS and alt_q != wt_q:
                sw_m_sum += swq * (w64[q, alt_q] - w64[q, wt_q])
        wt_d = wt[del_s:del_e]
        valid_d = (wt_d >= 0) & (wt_d < NUM_AA_CHANNELS) & (w[del_s:del_e] > 0.0)
        safe_d = np.where(valid_d, wt_d, 0)
        d_slice = w64[np.arange(del_s, del_e), safe_d, :] * np.where(valid_d, sw[del_s:del_e], 0.0)[:, None]
        sw_d_sum = d_slice.sum(axis=0)
        md += float(np.sum(g64 * sw_m_sum * sw_d_sum))

    return float(md)


def score_pvvep08_fused_indel_edit_unified_mdi_nats_numpy(
    *,
    wt_aa: np.ndarray,
    del_start: int,
    del_end: int,
    ins_aa: np.ndarray,
    fused: dict[str, Any],
    s3d_out: dict[str, Any] | None,
    evo_out: dict[str, Any] | None,
    indel_reg_half_win: int = PVVEP07_DEFAULT_INDEL_REG_HALF_WIN,
) -> float:
    """Exact dual-tower fused `PVVEP08` `UnifiedMdi` edit scorer in homogeneous calibrated `T = 1.0` nats.

    Matches Rust `indel_scoring::score_pvvep08_indel_edit_span_unified_mdi_nats` to `< 1e-12` across
    all edit classes (including equal-length replacements, deletions, insertions, and `delins`),
    with zero `Option<sigma_t>` gate and exact 6-site `sqrt(w_i w_j)` Hamiltonian consistency.
    """
    wt = np.asarray(wt_aa, dtype=np.int64)
    ins = np.asarray(ins_aa, dtype=np.int64)
    seq_len = int(len(wt))
    ds0 = max(min(int(del_start), seq_len), 0)
    de0 = max(min(int(del_end), seq_len), ds0)
    del_len = de0 - ds0
    ins_len = int(len(ins))
    if seq_len == 0 or (del_len == 0 and (ins_len == 0 or ds0 == 0 or ds0 >= seq_len)):
        return 0.0
    if del_len == ins_len and np.array_equal(wt[ds0:de0], ins):
        return 0.0

    alpha_3d = np.asarray(fused["alpha_3d"], dtype=np.float64)
    beta_evo = np.asarray(fused["beta_evo"], dtype=np.float64)
    t3 = _sanitize_potts_temp(fused.get("s3d_potts_temp"))
    te = _sanitize_potts_temp(fused.get("evo_potts_temp"))

    s3d_cond_w = fused.get("s3d_cond_w")
    if s3d_out is not None and s3d_cond_w is None:
        s3d_cond_w = compute_pvvep08_tower_cond_w_numpy(
            s3d_out["h_i"], s3d_out["j_ij"], s3d_out["nbr_idx"], s3d_out["edge_mask"], wt, alpha_3d
        )
    evo_cond_w = fused.get("evo_cond_w")
    if evo_out is not None and evo_cond_w is None:
        evo_cond_w = compute_pvvep08_tower_cond_w_numpy(
            evo_out["h_i"], evo_out["j_ij"], evo_out["nbr_idx"], evo_out["edge_mask"], wt, beta_evo,
            hopfield_w=evo_out.get("hopfield_w"), hopfield_gamma_eff=evo_out.get("hopfield_gamma_eff"),
        )

    if del_len == ins_len:
        muts = [
            (ds0 + t, int(ins[t]))
            for t in range(del_len)
            if 0 <= int(ins[t]) < NUM_AA_CHANNELS
            and 0 <= int(wt[ds0 + t]) < NUM_AA_CHANNELS
            and int(ins[t]) != int(wt[ds0 + t])
        ]
        if not muts:
            return 0.0
        total = 0.0
        if s3d_out is not None and s3d_cond_w is not None:
            total += eval_pvvep08_sqrtw_subs_and_mm_raw_nats_numpy(
                s3d_cond_w, s3d_out["j_ij"], s3d_out["nbr_idx"], s3d_out["edge_mask"],
                alpha_3d, wt, muts,
            ) / t3
        if evo_out is not None and evo_cond_w is not None:
            total += eval_pvvep08_sqrtw_subs_and_mm_raw_nats_numpy(
                evo_cond_w, evo_out["j_ij"], evo_out["nbr_idx"], evo_out["edge_mask"],
                beta_evo, wt, muts,
                hopfield_w=evo_out.get("hopfield_w"), hopfield_gamma_eff=evo_out.get("hopfield_gamma_eff"),
            ) / te
        return float(total)

    hw = max(int(indel_reg_half_win), 0)
    has_s3d = s3d_out is not None
    has_evo = evo_out is not None

    def _eval_del_and_subs(ds: int, de: int, subs: list[tuple[int, int]]) -> float:
        sc = 0.0
        if has_s3d and s3d_out is not None and s3d_cond_w is not None:
            sc += score_tower_deletion_span_pvvep08_sqrtw_nats_numpy(
                s3d_cond_w, s3d_out["j_ij"], s3d_out["nbr_idx"], s3d_out["edge_mask"],
                s3d_out["indel_hmm_logits"], alpha_3d, wt, ds, de, potts_temp=t3,
            )
            if subs:
                subs_raw = eval_pvvep08_sqrtw_subs_and_mm_raw_nats_numpy(
                    s3d_cond_w, s3d_out["j_ij"], s3d_out["nbr_idx"], s3d_out["edge_mask"],
                    alpha_3d, wt, subs,
                )
                md_raw = eval_pvvep08_sqrtw_md_coupling_raw_nats_numpy(
                    s3d_out["j_ij"], s3d_out["nbr_idx"], s3d_out["edge_mask"],
                    alpha_3d, wt, ds, de, subs,
                )
                sc += (subs_raw - md_raw) / t3
        if has_evo and evo_out is not None and evo_cond_w is not None:
            hop_w = evo_out.get("hopfield_w")
            hop_g = evo_out.get("hopfield_gamma_eff")
            sc += score_tower_deletion_span_pvvep08_sqrtw_nats_numpy(
                evo_cond_w, evo_out["j_ij"], evo_out["nbr_idx"], evo_out["edge_mask"],
                evo_out["indel_hmm_logits"], beta_evo, wt, ds, de, potts_temp=te,
                hopfield_w=hop_w, hopfield_gamma_eff=hop_g,
            )
            if subs:
                subs_raw = eval_pvvep08_sqrtw_subs_and_mm_raw_nats_numpy(
                    evo_cond_w, evo_out["j_ij"], evo_out["nbr_idx"], evo_out["edge_mask"],
                    beta_evo, wt, subs, hopfield_w=hop_w, hopfield_gamma_eff=hop_g,
                )
                md_raw = eval_pvvep08_sqrtw_md_coupling_raw_nats_numpy(
                    evo_out["j_ij"], evo_out["nbr_idx"], evo_out["edge_mask"],
                    beta_evo, wt, ds, de, subs, hopfield_w=hop_w, hopfield_gamma_eff=hop_g,
                )
                sc += (subs_raw - md_raw) / te
        return sc

    def _eval_ins_and_subs(pref: int, ins_slice: np.ndarray, subs: list[tuple[int, int]]) -> float:
        sc = 0.0
        if has_s3d and s3d_out is not None:
            sc += score_tower_insertion_span_unified_mdi_nats_numpy(
                s3d_out["indel_hmm_logits"], s3d_out["ins_aa_logits"], alpha_3d, pref, ins_slice,
            )
            if subs and s3d_cond_w is not None:
                sc += eval_pvvep08_sqrtw_subs_and_mm_raw_nats_numpy(
                    s3d_cond_w, s3d_out["j_ij"], s3d_out["nbr_idx"], s3d_out["edge_mask"],
                    alpha_3d, wt, subs,
                ) / t3
        if has_evo and evo_out is not None:
            sc += score_tower_insertion_span_unified_mdi_nats_numpy(
                evo_out["indel_hmm_logits"], evo_out["ins_aa_logits"], beta_evo, pref, ins_slice,
            )
            if subs and evo_cond_w is not None:
                sc += eval_pvvep08_sqrtw_subs_and_mm_raw_nats_numpy(
                    evo_cond_w, evo_out["j_ij"], evo_out["nbr_idx"], evo_out["edge_mask"],
                    beta_evo, wt, subs,
                    hopfield_w=evo_out.get("hopfield_w"), hopfield_gamma_eff=evo_out.get("hopfield_gamma_eff"),
                ) / te
        return sc

    def _has_span_ev(ev_lo: int, ev_hi: int) -> bool:
        if ev_lo >= ev_hi:
            return False
        return (has_s3d and bool(np.any(alpha_3d[ev_lo:ev_hi] != 0.0))) or (
            has_evo and bool(np.any(beta_evo[ev_lo:ev_hi] != 0.0))
        )

    def _has_site_ev(i: int) -> bool:
        return (has_s3d and float(alpha_3d[i]) != 0.0) or (has_evo and float(beta_evo[i]) != 0.0)

    return float(
        _dispatch_unified_mdi_indel_nats_numpy(
            wt=wt,
            ds0=ds0,
            de0=de0,
            ins=ins,
            hw=hw,
            has_span_ev=_has_span_ev,
            has_site_ev=_has_site_ev,
            eval_del_and_subs_nats=_eval_del_and_subs,
            eval_ins_and_subs_nats=_eval_ins_and_subs,
        )
    )
