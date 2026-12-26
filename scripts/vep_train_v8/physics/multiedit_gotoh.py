# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-`torch` banded global affine-gap Gotoh multi-edit decomposer & exact Potts `UnifiedMdi` scorer (`INV-V83-MULTIEDIT-GOTOH-1`).

Strictly ZERO `torch` imports (`INV-V8-ZERO-TORCH-1`).
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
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
    eval_sqrtw_cross_dd_raw_nats_numpy,
    eval_sqrtw_md_coupling_raw_nats_numpy,
    eval_sqrtw_subs_and_mm_raw_nats_numpy,
    sanitize_potts_temp,
)
from .indel_3d import (
    Indel3dSiteTrack,
    score_pure_3d_indel_phys_nats_numpy,
)
from .indel_hmm import (
    _extract_pure_del_shift_subs,
    _extract_pure_ins_shift_subs,
    durbin_forward_log_sum_exp_numpy,
    score_fused_indel_edit_unified_mdi_nats_numpy,
    score_tower_deletion_span_sqrtw_nats_numpy,
    score_tower_insertion_span_unified_mdi_nats_numpy,
)

_GOTOH_C_SUB: Final[int] = 2
_GOTOH_C_OPEN: Final[int] = 2
_GOTOH_C_EXT: Final[int] = 1
_GOTOH_INF: Final[int] = 1 << 29
_GOTOH_INIT_RADIUS: Final[int] = 32
_MAX_GOTOH_TRACE_BYTES: Final[int] = 16 * 1024 * 1024
_TB_M_MASK: Final[int] = 0b0011
_TB_M_FROM_M: Final[int] = 0
_TB_M_FROM_D: Final[int] = 1
_TB_M_FROM_I: Final[int] = 2
_TB_D_EXT: Final[int] = 0b0100
_TB_I_EXT: Final[int] = 0b1000


@dataclass(frozen=True, slots=True)
class GotohEditDecomposition:
    """Canonical atomic edit decomposition matching Rust `SequenceEditDecomposition`."""

    kind: str  # "identity" | "pure_single" | "subs_only" | "single_with_subs" | "multi" | "fallback"
    trim_ds0: int
    trim_de0: int
    trim_ins_aa: npt.NDArray[np.int64]
    subs: tuple[tuple[int, int], ...]
    dels: tuple[tuple[int, int], ...]
    inss: tuple[tuple[int, npt.NDArray[np.int64]], ...]


def _run_banded_gotoh_pass_numpy(
    wt_win: npt.NDArray[np.int64],
    mut_win: npt.NDArray[np.int64],
    radius: int,
) -> tuple[int, int, bytearray, int, int, bool]:
    m, n = int(wt_win.size), int(mut_win.size)
    diff_nm = n - m
    d_lo = min(0, diff_nm) - radius
    d_hi = max(0, diff_nm) + radius
    raw_w = d_hi - d_lo + 1
    if raw_w >= n + 1:
        unbanded = True
        d_lo = 0
        stride = n + 1
    else:
        unbanded = False
        stride = raw_w

    tb = bytearray((m + 1) * stride)
    pm = [_GOTOH_INF] * stride
    pd = [_GOTOH_INF] * stride
    pi = [_GOTOH_INF] * stride
    if unbanded:
        pm[0] = 0
        for j in range(1, n + 1):
            pi[j] = _GOTOH_C_OPEN + j * _GOTOH_C_EXT
            if j > 1:
                tb[j] |= _TB_I_EXT
    else:
        j_hi0 = min(n, d_hi)
        for j in range(0, j_hi0 + 1):
            col = j - d_lo
            if j == 0:
                pm[col] = 0
            else:
                pi[col] = _GOTOH_C_OPEN + j * _GOTOH_C_EXT
                if j > 1:
                    tb[col] |= _TB_I_EXT

    wt_list = [int(x) for x in wt_win]
    mut_list = [int(x) for x in mut_win]

    for i in range(1, m + 1):
        wt_i = wt_list[i - 1]
        cm = [_GOTOH_INF] * stride
        cd = [_GOTOH_INF] * stride
        ci = [_GOTOH_INF] * stride
        if unbanded:
            j_lo, j_hi = 0, n
            base = 0
        else:
            base = i + d_lo
            j_lo = max(0, base)
            j_hi = min(n, i + d_hi)
        row_off = i * stride
        for j in range(j_lo, j_hi + 1):
            col = j if unbanded else (j - base)
            tb_cell = 0
            if j == 0:
                cd[col] = _GOTOH_C_OPEN + i * _GOTOH_C_EXT
                if i > 1:
                    tb_cell |= _TB_D_EXT
                tb[row_off + col] = tb_cell
                continue

            dcol = (col - 1) if unbanded else col
            if dcol >= 0:
                best_prev = pm[dcol]
                from_bits = _TB_M_FROM_M
                if pd[dcol] < best_prev:
                    best_prev = pd[dcol]
                    from_bits = _TB_M_FROM_D
                if pi[dcol] < best_prev:
                    best_prev = pi[dcol]
                    from_bits = _TB_M_FROM_I
                if best_prev < _GOTOH_INF:
                    cm[col] = best_prev + (0 if wt_i == mut_list[j - 1] else _GOTOH_C_SUB)
                    tb_cell |= from_bits

            vcol = col if unbanded else (col + 1)
            if vcol < stride:
                ext_c = pd[vcol] + _GOTOH_C_EXT if pd[vcol] < _GOTOH_INF else _GOTOH_INF
                open_c = pm[vcol] + _GOTOH_C_OPEN + _GOTOH_C_EXT if pm[vcol] < _GOTOH_INF else _GOTOH_INF
                if open_c < ext_c:
                    cd[col] = open_c
                elif ext_c < _GOTOH_INF:
                    cd[col] = ext_c
                    tb_cell |= _TB_D_EXT

            if col > 0:
                hcol = col - 1
                ext_c = ci[hcol] + _GOTOH_C_EXT if ci[hcol] < _GOTOH_INF else _GOTOH_INF
                open_c = cm[hcol] + _GOTOH_C_OPEN + _GOTOH_C_EXT if cm[hcol] < _GOTOH_INF else _GOTOH_INF
                if open_c < ext_c:
                    ci[col] = open_c
                elif ext_c < _GOTOH_INF:
                    ci[col] = ext_c
                    tb_cell |= _TB_I_EXT

            tb[row_off + col] = tb_cell
        pm, pd, pi = cm, cd, ci

    end_col = n if unbanded else (n - (m + d_lo))
    best_cost = pm[end_col]
    end_state = 0
    if pd[end_col] < best_cost:
        best_cost = pd[end_col]
        end_state = 1
    if pi[end_col] < best_cost:
        best_cost = pi[end_col]
        end_state = 2
    return best_cost, end_state, tb, d_lo, stride, unbanded


def decompose_sequence_edits_gotoh_numpy(
    wt_aa: npt.NDArray[np.int64],
    mut_seq: str,
) -> GotohEditDecomposition:
    """Exact mirror of Rust `decompose_sequence_edits` (`INV-V83-MULTIEDIT-GOTOH-1`)."""
    wt_u8 = np.asarray(wt_aa, dtype=np.int64)
    mut_u8 = np.array([AA_TO_IDX.get(ch.upper(), NUM_AA_CHANNELS) for ch in mut_seq], dtype=np.int64)
    l_wt, l_mut = int(wt_u8.size), int(mut_u8.size)
    pref = 0
    lim = min(l_wt, l_mut)
    while pref < lim and int(wt_u8[pref]) == int(mut_u8[pref]):
        pref += 1
    max_suff = min(l_wt - pref, l_mut - pref)
    suff = 0
    while suff < max_suff and int(wt_u8[l_wt - 1 - suff]) == int(mut_u8[l_mut - 1 - suff]):
        suff += 1
    ds0 = pref
    de0 = max(l_wt - suff, ds0)
    ins_start = pref
    ins_end = max(l_mut - suff, ins_start)
    m, n = de0 - ds0, ins_end - ins_start
    trim_ins = mut_u8[ins_start:ins_end]

    if m == 0 and n == 0:
        return GotohEditDecomposition("identity", ds0, de0, trim_ins, (), (), ())
    if m == 0 or n == 0:
        return GotohEditDecomposition("pure_single", ds0, de0, trim_ins, (), (), ())

    if m == n:
        k_mm = int(np.count_nonzero(wt_u8[ds0:de0] != trim_ins))
        if k_mm <= 3:
            subs = tuple(
                (ds0 + t, int(trim_ins[t]))
                for t in range(m)
                if 0 <= int(wt_u8[ds0 + t]) < NUM_AA_CHANNELS
                and 0 <= int(trim_ins[t]) < NUM_AA_CHANNELS
                and int(wt_u8[ds0 + t]) != int(trim_ins[t])
            )
            return GotohEditDecomposition("subs_only", ds0, de0, trim_ins, subs, (), ())

    delta_len = abs(m - n)
    min_stride = min(delta_len + 1, n + 1)
    if (m + 1) * min_stride > _MAX_GOTOH_TRACE_BYTES:
        return GotohEditDecomposition("fallback", ds0, de0, trim_ins, (), (), ())

    max_stride = _MAX_GOTOH_TRACE_BYTES // (m + 1)
    max_radius = max(0, (max_stride - (delta_len + 1)) // 2)
    wt_win = wt_u8[ds0:de0]
    radius = min(_GOTOH_INIT_RADIUS, max_radius)
    while True:
        best_cost, end_state, tb, d_lo, stride, unbanded = _run_banded_gotoh_pass_numpy(wt_win, trim_ins, radius)
        cert_bound = 2 * _GOTOH_C_OPEN + (delta_len + 2 * (radius + 1)) * _GOTOH_C_EXT
        if unbanded or best_cost < cert_bound or radius >= max_radius:
            break
        radius = min(radius * 2, max_radius)

    rev_ops: list[int] = []
    i, j, st = m, n, end_state
    while i > 0 or j > 0:
        col = j if unbanded else (j - (i + d_lo))
        cell = tb[i * stride + col]
        rev_ops.append(st)
        if st == 0:
            mb = cell & _TB_M_MASK
            st = 1 if mb == _TB_M_FROM_D else (2 if mb == _TB_M_FROM_I else 0)
            i -= 1
            j -= 1
        elif st == 1:
            st = 1 if (cell & _TB_D_EXT) != 0 else 0
            i -= 1
        else:
            st = 2 if (cell & _TB_I_EXT) != 0 else 0
            j -= 1

    subs_l: list[tuple[int, int]] = []
    dels_l: list[tuple[int, int]] = []
    inss_l: list[tuple[int, npt.NDArray[np.int64]]] = []
    cur_i = cur_j = 0
    open_del: int | None = None
    open_ins: tuple[int, int] | None = None
    for op in reversed(rev_ops):
        if op == 0:
            if open_del is not None:
                dels_l.append((ds0 + open_del, ds0 + cur_i))
                open_del = None
            if open_ins is not None:
                inss_l.append((ds0 + open_ins[0], trim_ins[open_ins[1] : cur_j].copy()))
                open_ins = None
            wt_pos = ds0 + cur_i
            w_aa = int(wt_u8[wt_pos])
            a_aa = int(trim_ins[cur_j])
            if 0 <= w_aa < NUM_AA_CHANNELS and 0 <= a_aa < NUM_AA_CHANNELS and w_aa != a_aa:
                subs_l.append((wt_pos, a_aa))
            cur_i += 1
            cur_j += 1
        elif op == 1:
            if open_ins is not None:
                inss_l.append((ds0 + open_ins[0], trim_ins[open_ins[1] : cur_j].copy()))
                open_ins = None
            if open_del is None:
                open_del = cur_i
            cur_i += 1
        else:
            if open_del is not None:
                dels_l.append((ds0 + open_del, ds0 + cur_i))
                open_del = None
            if open_ins is None:
                open_ins = (cur_i, cur_j)
            cur_j += 1
    if open_del is not None:
        dels_l.append((ds0 + open_del, ds0 + cur_i))
    if open_ins is not None:
        inss_l.append((ds0 + open_ins[0], trim_ins[open_ins[1] : cur_j].copy()))

    subs_t, dels_t, inss_t = tuple(subs_l), tuple(dels_l), tuple(inss_l)
    if not dels_t and not inss_t:
        kind = "subs_only"
    elif (len(dels_t) == 1 and not inss_t) or (not dels_t and len(inss_t) == 1):
        kind = "single_with_subs"
    else:
        kind = "multi"
    return GotohEditDecomposition(kind, ds0, de0, trim_ins, subs_t, dels_t, inss_t)


def _compute_indel_shift_bounds_numpy(
    seq_len: int,
    subs: Sequence[tuple[int, int]],
    dels: Sequence[tuple[int, int]],
    inss: Sequence[tuple[int, npt.NDArray[np.int64]]],
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    events: list[tuple[int, int, bool, int]] = []
    di = ii = 0
    while di < len(dels) and ii < len(inss):
        if dels[di][0] <= inss[ii][0]:
            events.append((dels[di][0], dels[di][1], True, di))
            di += 1
        else:
            events.append((inss[ii][0], inss[ii][0], False, ii))
            ii += 1
    while di < len(dels):
        events.append((dels[di][0], dels[di][1], True, di))
        di += 1
    while ii < len(inss):
        events.append((inss[ii][0], inss[ii][0], False, ii))
        ii += 1

    sub_pos = [p for p, _ in subs]
    del_bounds: list[tuple[int, int]] = [(0, seq_len)] * len(dels)
    ins_bounds: list[tuple[int, int]] = [(0, seq_len)] * len(inss)
    for r, (start, end, is_del, idx) in enumerate(events):
        lo, hi = 0, seq_len
        if r > 0:
            prev_end = events[r - 1][1]
            lo = max(lo, prev_end + (start - prev_end) // 2 + 1) if prev_end < start else max(lo, start)
        if r + 1 < len(events):
            next_start = events[r + 1][0]
            hi = min(hi, end + (next_start - end) // 2) if end < next_start else min(hi, end)
        l_idx = bisect_left(sub_pos, start)
        if l_idx > 0:
            lo = max(lo, sub_pos[l_idx - 1] + 1)
        r_idx = bisect_left(sub_pos, end)
        if r_idx < len(sub_pos):
            hi = min(hi, sub_pos[r_idx])
        bnd = (min(lo, start), max(hi, end))
        if is_del:
            del_bounds[idx] = bnd
        else:
            ins_bounds[idx] = bnd
    return del_bounds, ins_bounds


def score_fused_sequence_edit_unified_mdi_nats_numpy(
    *,
    wt_aa: npt.NDArray[np.int64],
    mut_seq: str,
    fused: FusedTowerOutput,
    s3d_out: Struct3dInferOutput | None,
    evo_out: EvoInferOutput | None,
    indel_3d_track: Indel3dSiteTrack | None = None,
    phys3d_mode: IndelPhysicsMode = IndelPhysicsMode.C0_NONE,
    phys3d_alpha: float = 0.0,
    indel_reg_half_win: int = PVVEP08_DEFAULT_INDEL_REG_HALF_WIN,
) -> float:
    """Canonical multi-edit banded Gotoh + exact Potts `M×M - M×D + D×D` `UnifiedMdi` scorer (fp64)."""
    wt = np.asarray(wt_aa, dtype=np.int64)
    seq_len = int(wt.size)
    if seq_len == 0:
        return 0.0
    decomp = decompose_sequence_edits_gotoh_numpy(wt, mut_seq)
    if decomp.kind == "identity":
        return 0.0
    if decomp.kind in ("pure_single", "fallback"):
        return score_fused_indel_edit_unified_mdi_nats_numpy(
            wt_aa=wt, del_start=decomp.trim_ds0, del_end=decomp.trim_de0, ins_aa=decomp.trim_ins_aa,
            fused=fused, s3d_out=s3d_out, evo_out=evo_out, indel_3d_track=indel_3d_track,
            phys3d_mode=phys3d_mode, phys3d_alpha=phys3d_alpha, indel_reg_half_win=indel_reg_half_win,
        )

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

    def _eval_subs(subs: Sequence[tuple[int, int]]) -> float:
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

    if decomp.kind == "subs_only":
        return float(_eval_subs(decomp.subs))

    if decomp.kind == "single_with_subs":
        is_term_ins = (not decomp.dels) and len(decomp.inss) == 1 and (decomp.inss[0][0] == 0 or decomp.inss[0][0] >= seq_len)
        if not is_term_ins:
            return score_fused_indel_edit_unified_mdi_nats_numpy(
                wt_aa=wt, del_start=decomp.trim_ds0, del_end=decomp.trim_de0, ins_aa=decomp.trim_ins_aa,
                fused=fused, s3d_out=s3d_out, evo_out=evo_out, indel_3d_track=indel_3d_track,
                phys3d_mode=phys3d_mode, phys3d_alpha=phys3d_alpha, indel_reg_half_win=indel_reg_half_win,
            )

    hw = max(int(indel_reg_half_win), 0)
    eff_phys_alpha = float(phys3d_alpha) if (phys3d_mode is not IndelPhysicsMode.C0_NONE and indel_3d_track is not None) else 0.0

    def _has_span_ev(ev_lo: int, ev_hi: int) -> bool:
        if ev_lo >= ev_hi:
            return False
        if (s3d_out is not None and bool(np.any(alpha_3d[ev_lo:ev_hi] != 0.0))) or (
            evo_out is not None and bool(np.any(beta_evo[ev_lo:ev_hi] != 0.0))
        ):
            return True
        return eff_phys_alpha > 0.0 and bool(np.any(c_3d_gate[ev_lo:ev_hi] != 0.0))

    def _eval_del_cand(ds: int, de: int, shift_subs: list[tuple[int, int]]) -> float:
        sc = 0.0
        if s3d_out is not None and s3d_cond_w is not None:
            sc += score_tower_deletion_span_sqrtw_nats_numpy(
                s3d_cond_w, s3d_out.j_ij, s3d_out.nbr_idx, s3d_out.edge_mask,
                s3d_out.indel_hmm_logits, alpha_3d, wt, ds, de, potts_temp=t3,
            )
            if shift_subs:
                sc += (
                    eval_sqrtw_subs_and_mm_raw_nats_numpy(s3d_cond_w, s3d_out.j_ij, s3d_out.nbr_idx, s3d_out.edge_mask, alpha_3d, wt, shift_subs)
                    - eval_sqrtw_md_coupling_raw_nats_numpy(s3d_out.j_ij, s3d_out.nbr_idx, s3d_out.edge_mask, alpha_3d, wt, ds, de, shift_subs)
                ) / t3
        if evo_out is not None and evo_cond_w is not None:
            sc += score_tower_deletion_span_sqrtw_nats_numpy(
                evo_cond_w, evo_out.j_ij, evo_out.nbr_idx, evo_out.edge_mask,
                evo_out.indel_hmm_logits, beta_evo, wt, ds, de, potts_temp=te,
                hopfield_w=evo_out.hopfield_w, hopfield_gamma_eff=evo_out.hopfield_gamma_eff,
            )
            if shift_subs:
                sc += (
                    eval_sqrtw_subs_and_mm_raw_nats_numpy(
                        evo_cond_w, evo_out.j_ij, evo_out.nbr_idx, evo_out.edge_mask, beta_evo, wt, shift_subs,
                        hopfield_w=evo_out.hopfield_w, hopfield_gamma_eff=evo_out.hopfield_gamma_eff,
                    )
                    - eval_sqrtw_md_coupling_raw_nats_numpy(
                        evo_out.j_ij, evo_out.nbr_idx, evo_out.edge_mask, beta_evo, wt, ds, de, shift_subs,
                        hopfield_w=evo_out.hopfield_w, hopfield_gamma_eff=evo_out.hopfield_gamma_eff,
                    )
                ) / te
        if eff_phys_alpha > 0.0 and indel_3d_track is not None:
            sc += eff_phys_alpha * score_pure_3d_indel_phys_nats_numpy(
                wt_aa=wt, del_start=ds, del_end=de, ins_aa=np.empty((0,), dtype=np.int64),
                track=indel_3d_track, coverage_gate=c_3d_gate, mode=phys3d_mode,
            )
        return sc

    def _eval_ins_cand(pref: int, ins_slice: npt.NDArray[np.int64], shift_subs: list[tuple[int, int]]) -> float:
        sc = 0.0
        if s3d_out is not None:
            sc += score_tower_insertion_span_unified_mdi_nats_numpy(s3d_out.indel_hmm_logits, s3d_out.ins_aa_logits, alpha_3d, pref, ins_slice)
        if evo_out is not None:
            sc += score_tower_insertion_span_unified_mdi_nats_numpy(evo_out.indel_hmm_logits, evo_out.ins_aa_logits, beta_evo, pref, ins_slice)
        if eff_phys_alpha > 0.0 and indel_3d_track is not None:
            sc += eff_phys_alpha * score_pure_3d_indel_phys_nats_numpy(
                wt_aa=wt, del_start=pref, del_end=pref, ins_aa=ins_slice,
                track=indel_3d_track, coverage_gate=c_3d_gate, mode=phys3d_mode,
            )
        if shift_subs:
            sc += _eval_subs(shift_subs)
        return sc

    del_bounds, ins_bounds = _compute_indel_shift_bounds_numpy(seq_len, decomp.subs, decomp.dels, decomp.inss)
    total = _eval_subs(decomp.subs)

    for (ds0, de0), (lo, hi) in zip(decomp.dels, del_bounds, strict=True):
        if not _has_span_ev(ds0, min(de0 + 1, seq_len)):
            continue
        if hw == 0:
            total += _eval_del_cand(ds0, de0, [])
        else:
            cands: list[float] = []
            for delta in range(-hw, hw + 1):
                ds, de = ds0 + delta, de0 + delta
                if ds >= lo and de <= hi and de <= seq_len and _has_span_ev(ds, min(de + 1, seq_len)):
                    cands.append(_eval_del_cand(ds, de, _extract_pure_del_shift_subs(wt, ds0, de0, delta)))
            total += durbin_forward_log_sum_exp_numpy(cands)

    if decomp.subs and decomp.dels:
        for ds0, de0 in decomp.dels:
            if s3d_out is not None:
                total -= eval_sqrtw_md_coupling_raw_nats_numpy(
                    s3d_out.j_ij, s3d_out.nbr_idx, s3d_out.edge_mask, alpha_3d, wt, ds0, de0, decomp.subs
                ) / t3
            if evo_out is not None:
                total -= eval_sqrtw_md_coupling_raw_nats_numpy(
                    evo_out.j_ij, evo_out.nbr_idx, evo_out.edge_mask, beta_evo, wt, ds0, de0, decomp.subs,
                    hopfield_w=evo_out.hopfield_w, hopfield_gamma_eff=evo_out.hopfield_gamma_eff,
                ) / te

    if len(decomp.dels) >= 2:
        if s3d_out is not None:
            total += eval_sqrtw_cross_dd_raw_nats_numpy(
                s3d_out.j_ij, s3d_out.nbr_idx, s3d_out.edge_mask, alpha_3d, wt, decomp.dels
            ) / t3
        if evo_out is not None:
            total += eval_sqrtw_cross_dd_raw_nats_numpy(
                evo_out.j_ij, evo_out.nbr_idx, evo_out.edge_mask, beta_evo, wt, decomp.dels,
                hopfield_w=evo_out.hopfield_w, hopfield_gamma_eff=evo_out.hopfield_gamma_eff,
            ) / te

    for (p0, ins_arr), (lo, hi) in zip(decomp.inss, ins_bounds, strict=True):
        ins_len = int(ins_arr.size)
        if ins_len == 0 or p0 <= 0 or p0 >= seq_len or not _has_span_ev(p0 - 1, p0 + 1):
            continue
        if hw == 0:
            total += _eval_ins_cand(p0, ins_arr, [])
        else:
            mut_local = np.concatenate([wt[:p0], ins_arr, wt[p0:]], axis=0)
            cands = []
            for delta in range(-hw, hw + 1):
                p = p0 + delta
                if p < lo or p > hi or p < 0 or p > seq_len:
                    continue
                has_ev = _has_span_ev(0, p0) if p == 0 else (_has_span_ev(p0, seq_len) if p == seq_len else _has_span_ev(p - 1, p + 1))
                if has_ev:
                    cands.append(_eval_ins_cand(p, mut_local[p : p + ins_len], _extract_pure_ins_shift_subs(wt, mut_local, p0, ins_len, delta)))
            total += durbin_forward_log_sum_exp_numpy(cands)

    return float(total)
