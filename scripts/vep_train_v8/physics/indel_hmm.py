# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-`torch` `PVVEP08` `UnifiedMdi` indel HMM + `ins_aa` + `C0`/`C1`/`C2-fix-ins-bbvol-anmclos` 3D physics.

Strictly ZERO `torch` imports (`INV-V8-ZERO-TORCH-1`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Final

import numpy as np
import numpy.typing as npt

from ..constants import (
    AA_TO_IDX,
    NUM_AA_CHANNELS,
    PVVEP08_DEFAULT_INDEL_REG_HALF_WIN,
    IndelPhysicsMode,
)
from .fusion import (
    EvoInferOutput,
    FusedTowerOutput,
    Struct3dInferOutput,
    compute_tower_cond_w_numpy,
    eval_sqrtw_md_coupling_raw_nats_numpy,
    eval_sqrtw_subs_and_mm_raw_nats_numpy,
    sanitize_potts_temp,
    sanitize_sqrt_site_weights_f64,
)
from .indel_3d import (
    Indel3dSiteTrack as Indel3dSiteTrack,
    build_indel_3d_site_track_numpy as build_indel_3d_site_track_numpy,
    compute_afdb_packing_c3d_numpy as compute_afdb_packing_c3d_numpy,
    compute_nonlocal_ca10_counts_numpy as compute_nonlocal_ca10_counts_numpy,
    score_pure_3d_indel_phys_nats_numpy as score_pure_3d_indel_phys_nats_numpy,
)

INDEL_LOGIT_CLAMP_ABS: Final[float] = 20.0
_LOG_NUM_AA: Final[float] = math.log(float(NUM_AA_CHANNELS))
_LOCAL_DELINS_MAX_MIN_LEN: Final[int] = 32


def diff_wt_to_edit_span(wt_aa: npt.NDArray[np.int64], mut_seq: str) -> tuple[int, int, npt.NDArray[np.int64]]:
    """Trims common prefix & suffix between WT `aa_u8` and `mut_seq` to `(del_start, del_end, ins_aa)`."""
    wt_u8 = np.asarray(wt_aa, dtype=np.int64)
    mut_u8 = np.array([AA_TO_IDX.get(ch, NUM_AA_CHANNELS) for ch in mut_seq], dtype=np.int64)
    l_wt, l_mut = int(wt_u8.size), int(mut_u8.size)
    pref = 0
    lim = min(l_wt, l_mut)
    while pref < lim and int(wt_u8[pref]) == int(mut_u8[pref]):
        pref += 1
    wt_end, mut_end = l_wt, l_mut
    while wt_end > pref and mut_end > pref and int(wt_u8[wt_end - 1]) == int(mut_u8[mut_end - 1]):
        wt_end -= 1
        mut_end -= 1
    return pref, wt_end, mut_u8[pref:mut_end]


def _log_sigmoid_f64(x: float) -> float:
    return -math.log1p(math.exp(-x)) if x >= 0.0 else x - math.log1p(math.exp(x))


def _sanitize_logit_f64(raw: float) -> float:
    if not math.isfinite(raw):
        return 0.0
    return max(-INDEL_LOGIT_CLAMP_ABS, min(INDEL_LOGIT_CLAMP_ABS, raw))


def indel_transition_simplex_numpy(
    raw_logits: npt.NDArray[np.float32] | Sequence[float],
) -> tuple[float, float, float, float, float, float, float]:
    """Exact fp64 mirror of Rust `IndelTransitionSimplex::from_raw_logits`."""
    z_md, z_dd, z_mi, z_ii = (_sanitize_logit_f64(float(raw_logits[i])) for i in range(4))
    m_max = max(0.0, z_md, z_mi)
    log_z_m = m_max + math.log(math.exp(-m_max) + math.exp(z_md - m_max) + math.exp(z_mi - m_max))
    return (-log_z_m, z_md - log_z_m, z_mi - log_z_m, _log_sigmoid_f64(z_dd), _log_sigmoid_f64(-z_dd), _log_sigmoid_f64(z_ii), _log_sigmoid_f64(-z_ii))


def _log_softmax_20_f64(logits: npt.NDArray[np.float32] | npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    x = np.asarray(logits, dtype=np.float64)
    m = float(np.max(x))
    if not math.isfinite(m):
        return np.full((NUM_AA_CHANNELS,), -_LOG_NUM_AA, dtype=np.float64)
    return x - (m + math.log(float(np.sum(np.exp(x - m)))))


def durbin_del_emit_log_odds_nats_numpy(
    cond_row: npt.NDArray[np.float64], aa_idx: int, *, potts_temp: float = 1.0
) -> float:
    """Exact Durbin (1998) uniform-background deletion log-odds `LSE((c - c[wt]) / T) - ln 20` (`INV-V83-DURBIN-DEL-EMIT-1`)."""
    if aa_idx < 0 or aa_idx >= NUM_AA_CHANNELS:
        return 0.0
    row = np.asarray(cond_row, dtype=np.float64)
    if not bool(np.all(np.isfinite(row))):
        return 0.0
    t = sanitize_potts_temp(potts_temp)
    diffs = (row - float(row[aa_idx])) / t
    if not bool(np.all(np.isfinite(diffs))):
        return 0.0
    m_max = float(np.max(diffs))
    return float((m_max + math.log(float(np.sum(np.exp(diffs - m_max))))) - _LOG_NUM_AA)


def durbin_forward_log_sum_exp_numpy(cand_scores: Sequence[float] | npt.NDArray[np.float64]) -> float:
    """Exact stabilized Durbin (1998) Profile-HMM Forward `log_sum_exp` at physical `beta = 1.0 nat^-1`."""
    arr = np.asarray(cand_scores, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if arr.size == 1:
        return float(arr.reshape(-1)[0])
    if bool(np.any(np.isnan(arr))):
        return float("nan")
    m_max = float(np.max(arr))
    return m_max if not math.isfinite(m_max) else float(m_max + math.log(float(np.sum(np.exp(arr - m_max)))))


def score_tower_deletion_span_sqrtw_nats_numpy(
    cond_w: npt.NDArray[np.float64],
    j_ij: npt.NDArray[np.float32],
    nbr_idx: npt.NDArray[np.int32],
    edge_mask: npt.NDArray[np.bool_],
    indel_hmm_logits: npt.NDArray[np.float32],
    site_weights: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    wt_aa: npt.NDArray[np.int64],
    del_s: int,
    del_e: int,
    *,
    potts_temp: float = 1.0,
    hopfield_w: npt.NDArray[np.float32] | None = None,
    hopfield_gamma_eff: npt.NDArray[np.float32] | None = None,
    include_emission: bool = True,
) -> float:
    """Site 3 of exact `sqrt(w_i w_j)` Hamiltonian: deletion span in calibrated `T = 1.0` nats (fp64)."""
    seq_len = int(cond_w.shape[0])
    ds = max(min(int(del_s), seq_len), 0)
    de = max(min(int(del_e), seq_len), ds)
    if seq_len == 0 or ds >= de:
        return 0.0

    t_potts = sanitize_potts_temp(potts_temp)
    inv_temp = 1.0 / t_potts
    wt = np.asarray(wt_aa, dtype=np.int64)
    em = np.asarray(edge_mask, dtype=np.bool_)
    nbr = np.asarray(nbr_idx, dtype=np.int64)
    w, sw = sanitize_sqrt_site_weights_f64(site_weights, seq_len)

    delta_trans_nats = emit_del_sum_nats = internal_j_sum_nats = 0.0
    for i in range(ds, de):
        w_i, sw_i = float(w[i]), float(sw[i])
        if w_i != 0.0:
            log_p_mm, log_p_md, _mi, log_p_dd, _dm, _ii, _im = indel_transition_simplex_numpy(indel_hmm_logits[i])
            delta_trans_nats += w_i * ((log_p_md - log_p_mm) if i == ds else (log_p_dd - log_p_mm))
        wi = int(wt[i])
        if wi < 0 or wi >= NUM_AA_CHANNELS or w_i == 0.0:
            continue
        if include_emission:
            emit_del_sum_nats += durbin_del_emit_log_odds_nats_numpy(cond_w[i], wi, potts_temp=t_potts)
        for s in range(nbr.shape[1]):
            if not em[i, s]:
                continue
            j = int(nbr[i, s])
            if ds <= j < de and j != i:
                sw_j = float(sw[j])
                wj = int(wt[j])
                if sw_j != 0.0 and 0 <= wj < NUM_AA_CHANNELS:
                    internal_j_sum_nats += (sw_i * sw_j) * float(j_ij[i, s, wi, wj])

    if de < seq_len and float(w[de]) != 0.0:
        log_p_mm_e, _md, _mi, _dd, log_p_dm_e, _ii, _im = indel_transition_simplex_numpy(indel_hmm_logits[de])
        delta_trans_nats += float(w[de]) * (log_p_dm_e - log_p_mm_e)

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

    return float(delta_trans_nats + emit_del_sum_nats + (0.5 * internal_j_sum_nats + hop_internal_nats) * inv_temp)


def _eval_fused_subs_nats(
    wt: npt.NDArray[np.int64], subs: Sequence[tuple[int, int]],
    s3d_out: Struct3dInferOutput | None, s3d_cond_w: npt.NDArray[np.float64] | None,
    alpha_3d: npt.NDArray[np.float64], t3: float,
    evo_out: EvoInferOutput | None, evo_cond_w: npt.NDArray[np.float64] | None,
    beta_evo: npt.NDArray[np.float64], te: float,
) -> float:
    if not subs:
        return 0.0
    sc = 0.0
    if s3d_out is not None and s3d_cond_w is not None:
        sc += eval_sqrtw_subs_and_mm_raw_nats_numpy(s3d_cond_w, s3d_out.j_ij, s3d_out.nbr_idx, s3d_out.edge_mask, alpha_3d, wt, subs) / t3
    if evo_out is not None and evo_cond_w is not None:
        sc += eval_sqrtw_subs_and_mm_raw_nats_numpy(
            evo_cond_w, evo_out.j_ij, evo_out.nbr_idx, evo_out.edge_mask, beta_evo, wt, subs,
            hopfield_w=evo_out.hopfield_w, hopfield_gamma_eff=evo_out.hopfield_gamma_eff,
        ) / te
    return sc


def score_fused_deletion_span_unified_mdi_nats_numpy(
    *, wt: npt.NDArray[np.int64], ds: int, de: int, subs: Sequence[tuple[int, int]],
    fused: FusedTowerOutput, s3d_out: Struct3dInferOutput | None, s3d_cond_w: npt.NDArray[np.float64] | None,
    evo_out: EvoInferOutput | None, evo_cond_w: npt.NDArray[np.float64] | None,
    indel_3d_track: Indel3dSiteTrack | None, phys3d_mode: IndelPhysicsMode, eff_phys_alpha: float,
) -> float:
    """SSOT fused dual-tower deletion + shift-sub candidate evaluator (`INV-V83-DURBIN-DEL-EMIT-1`)."""
    seq_len = int(wt.size)
    ds_c = max(min(int(ds), seq_len), 0)
    de_c = max(min(int(de), seq_len), ds_c)
    alpha_3d, beta_evo = np.asarray(fused.alpha_3d, dtype=np.float64), np.asarray(fused.beta_evo, dtype=np.float64)
    t3, te = sanitize_potts_temp(fused.s3d_potts_temp), sanitize_potts_temp(fused.evo_potts_temp)
    sc = _eval_fused_subs_nats(wt, subs, s3d_out, s3d_cond_w, alpha_3d, t3, evo_out, evo_cond_w, beta_evo, te)
    if s3d_out is not None and s3d_cond_w is not None:
        sc += score_tower_deletion_span_sqrtw_nats_numpy(
            s3d_cond_w, s3d_out.j_ij, s3d_out.nbr_idx, s3d_out.edge_mask,
            s3d_out.indel_hmm_logits, alpha_3d, wt, ds_c, de_c, potts_temp=t3, include_emission=False,
        )
        if subs:
            sc -= eval_sqrtw_md_coupling_raw_nats_numpy(s3d_out.j_ij, s3d_out.nbr_idx, s3d_out.edge_mask, alpha_3d, wt, ds_c, de_c, subs) / t3
    if evo_out is not None and evo_cond_w is not None:
        sc += score_tower_deletion_span_sqrtw_nats_numpy(
            evo_cond_w, evo_out.j_ij, evo_out.nbr_idx, evo_out.edge_mask,
            evo_out.indel_hmm_logits, beta_evo, wt, ds_c, de_c, potts_temp=te,
            hopfield_w=evo_out.hopfield_w, hopfield_gamma_eff=evo_out.hopfield_gamma_eff, include_emission=False,
        )
        if subs:
            sc -= eval_sqrtw_md_coupling_raw_nats_numpy(
                evo_out.j_ij, evo_out.nbr_idx, evo_out.edge_mask, beta_evo, wt, ds_c, de_c, subs,
                hopfield_w=evo_out.hopfield_w, hopfield_gamma_eff=evo_out.hopfield_gamma_eff,
            ) / te
    for i in range(ds_c, de_c):
        wi = int(wt[i])
        if wi < 0 or wi >= NUM_AA_CHANNELS:
            continue
        has_active, cond_fused = False, np.zeros((NUM_AA_CHANNELS,), dtype=np.float64)
        if s3d_out is not None and s3d_cond_w is not None and math.isfinite(float(alpha_3d[i])) and float(alpha_3d[i]) > 0.0:
            has_active, cond_fused = True, cond_fused + s3d_cond_w[i] / t3
        if evo_out is not None and evo_cond_w is not None and math.isfinite(float(beta_evo[i])) and float(beta_evo[i]) > 0.0:
            has_active, cond_fused = True, cond_fused + evo_cond_w[i] / te
        if has_active:
            sc += durbin_del_emit_log_odds_nats_numpy(cond_fused, wi)
    if eff_phys_alpha > 0.0 and indel_3d_track is not None:
        sc += eff_phys_alpha * score_pure_3d_indel_phys_nats_numpy(
            wt_aa=wt, del_start=ds_c, del_end=de_c, ins_aa=np.empty((0,), dtype=np.int64),
            track=indel_3d_track, coverage_gate=np.asarray(fused.c_3d, dtype=np.float64), mode=phys3d_mode,
        )
    return float(sc)


def score_tower_insertion_span_unified_mdi_nats_numpy(
    indel_hmm_logits: npt.NDArray[np.float32],
    ins_aa_logits: npt.NDArray[np.float32],
    site_weights: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    prefix: int,
    ins_aa: npt.NDArray[np.int64],
    *,
    span_end: int | None = None,
) -> float:
    """Exact single-tower `UnifiedMdi` insertion span score in calibrated `T = 1.0` nats (fp64)."""
    seq_len = int(indel_hmm_logits.shape[0])
    ins = np.asarray(ins_aa, dtype=np.int64)
    ins_len = len(ins)
    ds = int(prefix)
    de = ds if span_end is None else int(span_end)
    if seq_len == 0 or ins_len == 0 or ds <= 0 or de >= seq_len:
        return 0.0
    left, right = ds - 1, de
    sw = np.asarray(site_weights, dtype=np.float64)
    w_junc = 0.5 * (float(sw[left]) + float(sw[right]))
    if w_junc == 0.0:
        return 0.0
    log_p_mm, _md, log_p_mi, _dd, _dm, log_p_ii, log_p_im = indel_transition_simplex_numpy(indel_hmm_logits[left])
    trans_ll_nats = (log_p_mi - log_p_mm) + float(ins_len - 1) * log_p_ii + log_p_im
    log_probs = _log_softmax_20_f64(ins_aa_logits[left])
    emit_ll_nats = sum(float(log_probs[int(a)]) + _LOG_NUM_AA for a in ins if 0 <= int(a) < NUM_AA_CHANNELS)
    return float(w_junc * (trans_ll_nats + emit_ll_nats))


def _extract_pure_del_shift_subs(wt: npt.NDArray[np.int64], ds0: int, de0: int, delta: int) -> list[tuple[int, int]]:
    subs: list[tuple[int, int]] = []
    if delta > 0:
        for t in range(delta):
            pos, alt, w = ds0 + t, int(wt[de0 + t]), int(wt[ds0 + t])
            if 0 <= alt < NUM_AA_CHANNELS and 0 <= w < NUM_AA_CHANNELS and w != alt:
                subs.append((pos, alt))
    elif delta < 0:
        k_sh = -delta
        for t in range(k_sh):
            pos, alt, w = de0 - k_sh + t, int(wt[ds0 - k_sh + t]), int(wt[de0 - k_sh + t])
            if 0 <= alt < NUM_AA_CHANNELS and 0 <= w < NUM_AA_CHANNELS and w != alt:
                subs.append((pos, alt))
    return subs


def _extract_pure_ins_shift_subs(
    wt: npt.NDArray[np.int64], mut_aa: npt.NDArray[np.int64], ds0: int, ins_len: int, delta: int
) -> list[tuple[int, int]]:
    subs: list[tuple[int, int]] = []
    if delta > 0:
        for t in range(delta):
            pos, alt, w = ds0 + t, int(mut_aa[ds0 + t]), int(wt[ds0 + t])
            if 0 <= alt < NUM_AA_CHANNELS and 0 <= w < NUM_AA_CHANNELS and w != alt:
                subs.append((pos, alt))
    elif delta < 0:
        k_sh = -delta
        for t in range(k_sh):
            pos, alt, w = ds0 - k_sh + t, int(mut_aa[ds0 - k_sh + ins_len + t]), int(wt[ds0 - k_sh + t])
            if 0 <= alt < NUM_AA_CHANNELS and 0 <= w < NUM_AA_CHANNELS and w != alt:
                subs.append((pos, alt))
    return subs


def _extract_net_del_subs(
    wt: npt.NDArray[np.int64], mut_aa: npt.NDArray[np.int64], ds0: int, de0: int, p: int, net_del: int
) -> list[tuple[int, int]]:
    subs: list[tuple[int, int]] = []
    for pos in range(min(p, ds0), p):
        alt, w = int(mut_aa[pos]), int(wt[pos])
        if 0 <= alt < NUM_AA_CHANNELS and 0 <= w < NUM_AA_CHANNELS and w != alt:
            subs.append((pos, alt))
    del_end = p + net_del
    for pos in range(del_end, max(del_end, de0)):
        alt, w = int(mut_aa[pos - net_del]), int(wt[pos])
        if 0 <= alt < NUM_AA_CHANNELS and 0 <= w < NUM_AA_CHANNELS and w != alt:
            subs.append((pos, alt))
    return subs


def _extract_net_ins_subs(
    wt: npt.NDArray[np.int64], mut_aa: npt.NDArray[np.int64], ds0: int, de0: int, p: int, net_ins: int
) -> list[tuple[int, int]]:
    subs: list[tuple[int, int]] = []
    for pos in range(min(p, ds0), p):
        alt, w = int(mut_aa[pos]), int(wt[pos])
        if 0 <= alt < NUM_AA_CHANNELS and 0 <= w < NUM_AA_CHANNELS and w != alt:
            subs.append((pos, alt))
    for pos in range(p, max(p, de0)):
        alt, w = int(mut_aa[pos + net_ins]), int(wt[pos])
        if 0 <= alt < NUM_AA_CHANNELS and 0 <= w < NUM_AA_CHANNELS and w != alt:
            subs.append((pos, alt))
    return subs


def _plan_net_del_delins(
    wt: npt.NDArray[np.int64],
    mut_aa: npt.NDArray[np.int64],
    ds0: int,
    de0: int,
    ins_len: int,
    net_del: int,
    hw: int,
    site_has_ev: Callable[[int], bool],
) -> tuple[bool, int, int]:
    seq_len = len(wt)
    p_min_lo, p_min_hi = ds0, de0 - net_del
    cur_pref = 0
    cur_suff = sum(1 for i in range(p_min_lo + net_del, de0) if int(mut_aa[i - net_del]) != int(wt[i]))
    gap_ev_count = sum(1 for i in range(p_min_lo, min(p_min_lo + net_del + 1, seq_len)) if site_has_ev(i))
    best_cost, p_best = seq_len + 1, p_min_lo
    p_best_ev: int | None = None
    for p in range(p_min_lo, p_min_hi + 1):
        cost = cur_pref + cur_suff
        has_ev = gap_ev_count > 0
        if cost < best_cost:
            best_cost, p_best, p_best_ev = cost, p, (p if has_ev else None)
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
    wt: npt.NDArray[np.int64],
    mut_aa: npt.NDArray[np.int64],
    ds0: int,
    de0: int,
    del_len: int,
    net_ins: int,
    hw: int,
    span_has_ev: Callable[[int, int], bool],
) -> tuple[bool, int, int]:
    seq_len = len(wt)
    p_min_lo, p_min_hi = max(ds0, 1), min(de0, seq_len - 1)
    cur_pref = sum(1 for i in range(ds0, p_min_lo) if int(mut_aa[i]) != int(wt[i]))
    cur_suff = sum(1 for i in range(p_min_lo, de0) if int(mut_aa[i + net_ins]) != int(wt[i]))
    best_cost, p_best = seq_len + 1, p_min_lo
    p_best_ev: int | None = None
    for p in range(p_min_lo, p_min_hi + 1):
        cost = cur_pref + cur_suff
        has_ev = span_has_ev(p - 1, p + 1)
        if cost < best_cost:
            best_cost, p_best, p_best_ev = cost, p, (p if has_ev else None)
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


def dispatch_unified_mdi_indel_nats_numpy(
    *,
    wt: npt.NDArray[np.int64],
    ds0: int,
    de0: int,
    ins: npt.NDArray[np.int64],
    hw: int,
    has_span_ev: Callable[[int, int], bool],
    has_site_ev: Callable[[int], bool],
    eval_del_and_subs_nats: Callable[[int, int, list[tuple[int, int]]], float],
    eval_ins_and_subs_nats: Callable[[int, npt.NDArray[np.int64], list[tuple[int, int]]], float],
) -> float:
    """SSOT dispatcher for pure del, pure ins, net-del `delins`, and net-ins `delins`."""
    seq_len = len(wt)
    del_len, ins_len = de0 - ds0, len(ins)
    if del_len == 0:
        if not has_span_ev(ds0 - 1, ds0 + 1):
            return 0.0
        if hw == 0:
            return eval_ins_and_subs_nats(ds0, ins, [])
        mut_aa = np.concatenate([wt[:ds0], ins, wt[ds0:]], axis=0)
        cands: list[float] = []
        for delta in range(-hw, hw + 1):
            p = ds0 + delta
            if p < 0 or p > seq_len:
                continue
            has_ev = has_span_ev(0, ds0) if p == 0 else (has_span_ev(ds0, seq_len) if p == seq_len else has_span_ev(p - 1, p + 1))
            if has_ev:
                cands.append(eval_ins_and_subs_nats(p, mut_aa[p : p + ins_len], _extract_pure_ins_shift_subs(wt, mut_aa, ds0, ins_len, delta)))
        return durbin_forward_log_sum_exp_numpy(cands)

    if ins_len == 0:
        if not has_span_ev(ds0, min(de0 + 1, seq_len)):
            return 0.0
        if hw == 0:
            return eval_del_and_subs_nats(ds0, de0, [])
        cands = []
        for delta in range(-hw, hw + 1):
            ds, de = ds0 + delta, de0 + delta
            if ds >= 0 and de <= seq_len and has_span_ev(ds, min(de + 1, seq_len)):
                cands.append(eval_del_and_subs_nats(ds, de, _extract_pure_del_shift_subs(wt, ds0, de0, delta)))
        return durbin_forward_log_sum_exp_numpy(cands)

    mut_aa = np.concatenate([wt[:ds0], ins, wt[de0:]], axis=0)
    if del_len > ins_len:
        if not has_span_ev(ds0, min(de0 + 1, seq_len)):
            return 0.0
        net_del = del_len - ins_len
        is_sweep, p_lo, p_hi = _plan_net_del_delins(wt, mut_aa, ds0, de0, ins_len, net_del, hw, has_site_ev)
        if not is_sweep:
            subs = _extract_net_del_subs(wt, mut_aa, ds0, de0, p_lo, net_del)
            return eval_del_and_subs_nats(p_lo, p_lo + net_del, subs) if any(has_site_ev(pos) for pos, _ in subs) else 0.0
        cands = [
            eval_del_and_subs_nats(p, p + net_del, _extract_net_del_subs(wt, mut_aa, ds0, de0, p, net_del))
            for p in range(p_lo, p_hi + 1)
            if has_span_ev(p, min(p + net_del + 1, seq_len))
        ]
        return durbin_forward_log_sum_exp_numpy(cands)

    if seq_len < 2 or not has_span_ev(max(ds0 - 1, 0), min(de0 + 1, seq_len)):
        return 0.0
    net_ins = ins_len - del_len
    is_sweep, p_lo, p_hi = _plan_net_ins_delins(wt, mut_aa, ds0, de0, del_len, net_ins, hw, has_span_ev)
    if not is_sweep:
        subs = _extract_net_ins_subs(wt, mut_aa, ds0, de0, p_lo, net_ins)
        return eval_ins_and_subs_nats(p_lo, mut_aa[p_lo : p_lo + net_ins], subs) if any(has_site_ev(pos) for pos, _ in subs) else 0.0
    cands = [
        eval_ins_and_subs_nats(p, mut_aa[p : p + net_ins], _extract_net_ins_subs(wt, mut_aa, ds0, de0, p, net_ins))
        for p in range(p_lo, p_hi + 1)
        if has_span_ev(p - 1, p + 1)
    ]
    return durbin_forward_log_sum_exp_numpy(cands)


def score_fused_indel_edit_unified_mdi_nats_numpy(
    *,
    wt_aa: npt.NDArray[np.int64],
    del_start: int,
    del_end: int,
    ins_aa: npt.NDArray[np.int64],
    fused: FusedTowerOutput,
    s3d_out: Struct3dInferOutput | None,
    evo_out: EvoInferOutput | None,
    indel_3d_track: Indel3dSiteTrack | None = None,
    phys3d_mode: IndelPhysicsMode = IndelPhysicsMode.C0_NONE,
    phys3d_alpha: float = 0.0,
    indel_reg_half_win: int = PVVEP08_DEFAULT_INDEL_REG_HALF_WIN,
) -> float:
    """Exact dual-tower fused `PVVEP08` `UnifiedMdi` edit scorer with optional Boltzmann-internal 3D physics."""
    wt = np.asarray(wt_aa, dtype=np.int64)
    ins = np.asarray(ins_aa, dtype=np.int64)
    seq_len = len(wt)
    ds0 = max(min(int(del_start), seq_len), 0)
    de0 = max(min(int(del_end), seq_len), ds0)
    del_len, ins_len = de0 - ds0, len(ins)
    if seq_len == 0 or (del_len == 0 and (ins_len == 0 or ds0 == 0 or ds0 >= seq_len)):
        return 0.0
    if del_len == ins_len and np.array_equal(wt[ds0:de0], ins):
        return 0.0

    alpha_3d = np.asarray(fused.alpha_3d, dtype=np.float64)
    beta_evo = np.asarray(fused.beta_evo, dtype=np.float64)
    c_3d_gate = np.asarray(fused.c_3d, dtype=np.float64)
    t3 = sanitize_potts_temp(fused.s3d_potts_temp)
    te = sanitize_potts_temp(fused.evo_potts_temp)
    s3d_cond_w = fused.s3d_cond_w
    if s3d_out is not None and s3d_cond_w is None:
        s3d_cond_w = compute_tower_cond_w_numpy(s3d_out.h_i, s3d_out.j_ij, s3d_out.nbr_idx, s3d_out.edge_mask, wt, alpha_3d)
    evo_cond_w = fused.evo_cond_w
    if evo_out is not None and evo_cond_w is None:
        evo_cond_w = compute_tower_cond_w_numpy(
            evo_out.h_i, evo_out.j_ij, evo_out.nbr_idx, evo_out.edge_mask, wt, beta_evo,
            hopfield_w=evo_out.hopfield_w, hopfield_gamma_eff=evo_out.hopfield_gamma_eff,
        )

    if del_len == ins_len:
        muts = [
            (ds0 + t, int(ins[t]))
            for t in range(del_len)
            if 0 <= int(ins[t]) < NUM_AA_CHANNELS and 0 <= int(wt[ds0 + t]) < NUM_AA_CHANNELS and int(ins[t]) != int(wt[ds0 + t])
        ]
        return float(_eval_fused_subs_nats(wt, muts, s3d_out, s3d_cond_w, alpha_3d, t3, evo_out, evo_cond_w, beta_evo, te))

    hw = max(int(indel_reg_half_win), 0)
    eff_phys_alpha = float(phys3d_alpha) if (phys3d_mode is not IndelPhysicsMode.C0_NONE and indel_3d_track is not None) else 0.0

    def _eval_del(ds: int, de: int, subs: list[tuple[int, int]]) -> float:
        return score_fused_deletion_span_unified_mdi_nats_numpy(
            wt=wt, ds=ds, de=de, subs=subs, fused=fused,
            s3d_out=s3d_out, s3d_cond_w=s3d_cond_w, evo_out=evo_out, evo_cond_w=evo_cond_w,
            indel_3d_track=indel_3d_track, phys3d_mode=phys3d_mode, eff_phys_alpha=eff_phys_alpha,
        )

    def _eval_ins(pref: int, ins_slice: npt.NDArray[np.int64], subs: list[tuple[int, int]]) -> float:
        sc = _eval_fused_subs_nats(wt, subs, s3d_out, s3d_cond_w, alpha_3d, t3, evo_out, evo_cond_w, beta_evo, te)
        if s3d_out is not None:
            sc += score_tower_insertion_span_unified_mdi_nats_numpy(s3d_out.indel_hmm_logits, s3d_out.ins_aa_logits, alpha_3d, pref, ins_slice)
        if evo_out is not None:
            sc += score_tower_insertion_span_unified_mdi_nats_numpy(evo_out.indel_hmm_logits, evo_out.ins_aa_logits, beta_evo, pref, ins_slice)
        if eff_phys_alpha > 0.0:
            sc += eff_phys_alpha * score_pure_3d_indel_phys_nats_numpy(
                wt_aa=wt, del_start=pref, del_end=pref, ins_aa=ins_slice,
                track=indel_3d_track, coverage_gate=c_3d_gate, mode=phys3d_mode,
            )
        return sc

    def _has_span_ev(ev_lo: int, ev_hi: int) -> bool:
        if ev_lo >= ev_hi:
            return False
        return (s3d_out is not None and bool(np.any(alpha_3d[ev_lo:ev_hi] != 0.0))) or (
            evo_out is not None and bool(np.any(beta_evo[ev_lo:ev_hi] != 0.0))
        )

    def _has_site_ev(i: int) -> bool:
        return (s3d_out is not None and float(alpha_3d[i]) != 0.0) or (
            evo_out is not None and float(beta_evo[i]) != 0.0
        )

    return dispatch_unified_mdi_indel_nats_numpy(
        wt=wt, ds0=ds0, de0=de0, ins=ins, hw=hw,
        has_span_ev=_has_span_ev, has_site_ev=_has_site_ev,
        eval_del_and_subs_nats=_eval_del, eval_ins_and_subs_nats=_eval_ins,
    )
