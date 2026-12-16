# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pure-NumPy zero-`torch` `EvoTowerV6` graph, GaussDCA 4D stats, & BLOSUM62 PCA-4 edge builders."""

from __future__ import annotations

import math
from typing import Final

import numpy as np
import numpy.typing as npt

from ..constants import (
    BLOSUM62_PCA4_U_F64,
    NUM_AA_CHANNELS,
    PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM,
    PVVEP08_EVO_BLOSUM_PCA4_RANK,
    PVVEP08_EVO_DEFAULT_K_NEIGHBORS,
    VEP_DEFAULT_MAX_REL_POS,
    dequantize_gauss_dca_j_pair,
)
from .shards import ApcMiCsrView

_GAUSS_DCA_EDGE_STATS_DIM: Final[int] = 4


def build_evo_v6_graph_numpy(
    *,
    seq_len: int,
    apc_csr: ApcMiCsrView | None,
    gdca_csr: ApcMiCsrView | None,
    gdca_active: bool,
    crop_start: int = 0,
    k_neighbors: int = PVVEP08_EVO_DEFAULT_K_NEIGHBORS,
    local_k: int = 12,
) -> tuple[
    npt.NDArray[np.int32],
    npt.NDArray[np.bool_],
    npt.NDArray[np.int16],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
]:
    """Constructs `EvoTowerV6` graph (`local_k` local + GaussDCA-preferred w/ APC-MI fallback) + 3D node summary."""
    nbr_idx = np.zeros((seq_len, k_neighbors), dtype=np.int32)
    edge_mask = np.zeros((seq_len, k_neighbors), dtype=np.bool_)
    rev_edge_slot = np.full((seq_len, k_neighbors), -1, dtype=np.int16)
    apc_mi_val = np.zeros((seq_len, k_neighbors), dtype=np.float32)
    gdca_frob = np.zeros((seq_len, k_neighbors), dtype=np.float32)
    is_local_seq = np.zeros((seq_len, k_neighbors), dtype=np.float32)
    gdca_summary = np.zeros((seq_len, 3), dtype=np.float32)
    if seq_len == 0:
        return nbr_idx, edge_mask, rev_edge_slot, apc_mi_val, gdca_frob, is_local_seq, gdca_summary

    local_radius = max(int(local_k) // 2, 1)
    crop_end = crop_start + seq_len

    def _prep_csr(csr: ApcMiCsrView | None) -> tuple[list[int], list[int], list[float]] | None:
        if csr is None or crop_end >= len(csr.row_offsets):
            return None
        row_off = csr.row_offsets[crop_start : crop_end + 1].astype(np.int64) - int(csr.base_offset)
        p0, p1 = int(row_off[0]), int(row_off[-1])
        if p1 <= p0:
            return None
        d_all = csr.edge_dst[p0:p1].astype(np.int32) - crop_start
        v_all = csr.edge_val_f16[p0:p1].astype(np.float32)
        bad = (d_all < 0) | (d_all >= seq_len) | (~np.isfinite(v_all)) | (v_all <= 0.0)
        if bool(np.any(bad)):
            v_all = np.where(bad, np.float32(-1.0), v_all)
        return (row_off - p0).tolist(), d_all.tolist(), v_all.tolist()

    apc_prep = _prep_csr(apc_csr)
    gdca_prep = _prep_csr(gdca_csr) if gdca_active else None

    nbr_rows = [[0] * k_neighbors for _ in range(seq_len)]
    mask_rows = [[False] * k_neighbors for _ in range(seq_len)]
    apc_rows = [[0.0] * k_neighbors for _ in range(seq_len)]
    gdca_rows = [[0.0] * k_neighbors for _ in range(seq_len)]
    loc_rows = [[0.0] * k_neighbors for _ in range(seq_len)]
    row_slot_maps: list[dict[int, int]] = []

    for i in range(seq_len):
        apc_map: dict[int, float] = {}
        if apc_prep is not None:
            a_off, a_d, a_v = apc_prep
            for idx in range(a_off[i], a_off[i + 1]):
                if a_v[idx] > 0.0 and a_d[idx] != i:
                    apc_map[a_d[idx]] = a_v[idx]
        gdca_map: dict[int, float] = {}
        if gdca_prep is not None:
            g_off, g_d, g_v = gdca_prep
            for idx in range(g_off[i], g_off[i + 1]):
                if g_v[idx] > 0.0 and g_d[idx] != i:
                    gdca_map[g_d[idx]] = g_v[idx]
        if gdca_active:
            gdca_summary[i, 0] = 1.0
            if gdca_map:
                vals = sorted(gdca_map.values(), reverse=True)
                gdca_summary[i, 1] = min(vals[0], 20.0)
                top5 = vals[:5]
                gdca_summary[i, 2] = min(sum(top5) / len(top5), 20.0)

        chosen: list[int] = []
        chosen_set: set[int] = set()
        for dist in range(1, local_radius + 1):
            for c_cand in (i - dist, i + dist):
                if 0 <= c_cand < seq_len and len(chosen) < k_neighbors:
                    chosen.append(c_cand)
                    chosen_set.add(c_cand)
        for src_map in (gdca_map, apc_map):
            rem = k_neighbors - len(chosen)
            if rem > 0 and src_map:
                for _, j in sorted((-v, j) for j, v in src_map.items() if j not in chosen_set)[:rem]:
                    chosen.append(j)
                    chosen_set.add(j)

        slot_map: dict[int, int] = {}
        for k_slot, j in enumerate(chosen):
            nbr_rows[i][k_slot] = j
            mask_rows[i][k_slot] = True
            if apc_map:
                apc_rows[i][k_slot] = apc_map.get(j, 0.0)
            if gdca_map:
                gdca_rows[i][k_slot] = gdca_map.get(j, 0.0)
            if abs(j - i) <= local_radius:
                loc_rows[i][k_slot] = 1.0
            slot_map[j] = k_slot
        row_slot_maps.append(slot_map)

    rev_rows = [[-1] * k_neighbors for _ in range(seq_len)]
    for i in range(seq_len):
        for k_slot in range(k_neighbors):
            if not mask_rows[i][k_slot]:
                break
            rev = row_slot_maps[nbr_rows[i][k_slot]].get(i, -1)
            if rev >= 0:
                rev_rows[i][k_slot] = rev
    return (
        np.asarray(nbr_rows, dtype=np.int32),
        np.asarray(mask_rows, dtype=np.bool_),
        np.asarray(rev_rows, dtype=np.int16),
        np.asarray(apc_rows, dtype=np.float32),
        np.asarray(gdca_rows, dtype=np.float32),
        np.asarray(loc_rows, dtype=np.float32),
        gdca_summary,
    )


def compute_gauss_dca_j_edge_stats_single_numpy(j_block: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """4D WT-free, AA-permutation-invariant, transpose-invariant GaussDCA edge stats (fp64 -> fp32)."""
    arr = np.asarray(j_block, dtype=np.float64).reshape(-1)
    if arr.size != NUM_AA_CHANNELS * NUM_AA_CHANNELS:
        raise ValueError(f"GaussDCA J block must have {NUM_AA_CHANNELS * NUM_AA_CHANNELS} elements, got {arr.size}")
    vals = np.where(np.isfinite(arr), arr, 0.0)
    sq = vals * vals
    sum_sq = float(sq.sum())
    pos_sq = float(np.where(vals > 0.0, sq, 0.0).sum())
    max_abs = float(np.abs(vals).max()) if vals.size > 0 else 0.0
    frob = math.sqrt(sum_sq)
    s1 = np.float32(min(max(math.log1p(frob) * 0.5, 0.0), 4.0))
    s2 = np.float32(min(max(max_abs / frob, 0.0), 1.0)) if frob > 1.0e-6 else np.float32(0.0)
    s3 = np.float32(min(max(pos_sq / sum_sq, 0.0), 1.0)) if frob > 1.0e-6 else np.float32(0.0)
    return np.array([np.float32(1.0), s1, s2, s3], dtype=np.float32)


def compute_gauss_dca_j_edge_stats_batch_numpy(j_blocks: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Vectorized fp64 -> fp32 batch computation of 4D `GaussDCA` edge statistics `[G, 4]`."""
    arr = np.asarray(j_blocks, dtype=np.float64)
    if arr.ndim == 2 and arr.shape == (NUM_AA_CHANNELS, NUM_AA_CHANNELS):
        return compute_gauss_dca_j_edge_stats_single_numpy(j_blocks)[None, :]
    n = int(arr.shape[0])
    if n == 0:
        return np.zeros((0, _GAUSS_DCA_EDGE_STATS_DIM), dtype=np.float32)
    vals = np.where(np.isfinite(arr.reshape(n, NUM_AA_CHANNELS * NUM_AA_CHANNELS)), arr.reshape(n, -1), 0.0)
    sq = vals * vals
    sum_sq = sq.sum(axis=-1)
    pos_sq = np.where(vals > 0.0, sq, 0.0).sum(axis=-1)
    max_abs = np.abs(vals).max(axis=-1)
    frob = np.sqrt(sum_sq)
    has_norm = frob > 1.0e-6
    s0 = np.ones((n,), dtype=np.float32)
    s1 = np.clip(np.log1p(frob) * 0.5, 0.0, 4.0).astype(np.float32)
    s2 = np.where(has_norm, np.clip(max_abs / np.where(has_norm, frob, 1.0), 0.0, 1.0), 0.0).astype(np.float32)
    s3 = np.where(has_norm, np.clip(pos_sq / np.where(has_norm, sum_sq, 1.0), 0.0, 1.0), 0.0).astype(np.float32)
    return np.stack([s0, s1, s2, s3], axis=-1).astype(np.float32)


def compute_blosum62_pca4_bilinear_single_numpy(j_block: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Exact fp64 -> fp32 BLOSUM62 PCA-4 bilinear projection `B = U^T J U` (`[16]` row-major)."""
    j64 = np.asarray(j_block, dtype=np.float64).reshape(NUM_AA_CHANNELS, NUM_AA_CHANNELS)
    j64 = np.where(np.isfinite(j64), j64, 0.0)
    return (BLOSUM62_PCA4_U_F64.T @ j64 @ BLOSUM62_PCA4_U_F64).reshape(PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM).astype(np.float32)


def compute_blosum62_pca4_bilinear_batch_numpy(j_blocks: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Vectorized fp64 -> fp32 batch computation of `B = U^T J U` (`[G, 4, 4]`)."""
    arr = np.asarray(j_blocks, dtype=np.float64)
    if arr.ndim == 2 and arr.shape == (NUM_AA_CHANNELS, NUM_AA_CHANNELS):
        return compute_blosum62_pca4_bilinear_single_numpy(j_blocks).reshape(
            1, PVVEP08_EVO_BLOSUM_PCA4_RANK, PVVEP08_EVO_BLOSUM_PCA4_RANK
        )
    n = int(arr.shape[0])
    if n == 0:
        return np.zeros((0, PVVEP08_EVO_BLOSUM_PCA4_RANK, PVVEP08_EVO_BLOSUM_PCA4_RANK), dtype=np.float32)
    j64 = np.where(np.isfinite(arr), arr, 0.0).reshape(n, NUM_AA_CHANNELS, NUM_AA_CHANNELS)
    tmp = np.einsum("ap,nab->npb", BLOSUM62_PCA4_U_F64, j64)
    return np.asarray(np.einsum("npb,bq->npq", tmp, BLOSUM62_PCA4_U_F64), dtype=np.float32)


def build_evo_v6_gauss_dca_edge_features_numpy(
    seq_len: int,
    nbr_idx: npt.NDArray[np.int32],
    edge_mask: npt.NDArray[np.bool_],
    col_active: npt.NDArray[np.bool_],
    gauss_dca_j_pairs: npt.NDArray[np.void] | None,
    *,
    gdca_active: bool,
    crop_start: int = 0,
    collect_arm_b_pairs: bool = False,
    use_blosum_pca4: bool = False,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32] | None,
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int16],
    npt.NDArray[np.int16],
    npt.NDArray[np.float32],
]:
    """Single-pass extraction of 4D `GaussDCA` stats, optional 16D BLOSUM62 PCA-4 edges, and Arm-B pairs."""
    k = int(nbr_idx.shape[1]) if nbr_idx.ndim == 2 else 0
    edge_stats = np.zeros((seq_len, k, _GAUSS_DCA_EDGE_STATS_DIM), dtype=np.float32)
    pca4_edge = np.zeros((seq_len, k, PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM), dtype=np.float32) if use_blosum_pca4 else None
    empty_i32, empty_i16 = np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int16)
    empty_j = np.zeros((0, NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=np.float32)
    if (not gdca_active) or seq_len == 0 or k == 0 or gauss_dca_j_pairs is None or len(gauss_dca_j_pairs) == 0:
        return edge_stats, pca4_edge, empty_i32, empty_i32, empty_i16, empty_i16, empty_j

    em, nbr, ca = np.asarray(edge_mask, dtype=np.bool_), np.asarray(nbr_idx, dtype=np.int32), np.asarray(col_active, dtype=np.bool_)
    ei, ek = np.nonzero(em & ca[:, None] & ca[np.clip(nbr, 0, max(seq_len - 1, 0))])
    if ei.size == 0:
        return edge_stats, pca4_edge, empty_i32, empty_i32, empty_i16, empty_i16, empty_j

    pair_slots: dict[tuple[int, int], list[int | None]] = {}
    for i_v, j_v, k_v in zip(ei.tolist(), nbr[ei, ek].tolist(), ek.tolist(), strict=True):
        key, slot_i = ((i_v, j_v), 0) if i_v < j_v else ((j_v, i_v), 1)
        if i_v == j_v:
            continue
        ent = pair_slots.get(key)
        if ent is None:
            pair_slots[key] = [k_v, None] if slot_i == 0 else [None, k_v]
        else:
            ent[slot_i] = k_v

    src_arr: list[int] = (gauss_dca_j_pairs["src"].astype(np.int32) - int(crop_start)).tolist()
    dst_arr: list[int] = (gauss_dca_j_pairs["dst"].astype(np.int32) - int(crop_start)).tolist()
    m_p: list[int] = []
    m_u: list[int] = []
    m_v: list[int] = []
    m_kf: list[int | None] = []
    m_kr: list[int | None] = []
    m_sw: list[bool] = []
    for p_idx, (ru, rv) in enumerate(zip(src_arr, dst_arr, strict=True)):
        if ru == rv or ru < 0 or rv < 0 or ru >= seq_len or rv >= seq_len:
            continue
        u_l, v_l, sw = (ru, rv, False) if ru < rv else (rv, ru, True)
        slots = pair_slots.get((u_l, v_l))
        if slots is not None:
            m_p.append(p_idx)
            m_u.append(u_l)
            m_v.append(v_l)
            m_kf.append(slots[0])
            m_kr.append(slots[1])
            m_sw.append(sw)
    if not m_p:
        return edge_stats, pca4_edge, empty_i32, empty_i32, empty_i16, empty_i16, empty_j

    keep = np.asarray(m_p, dtype=np.intp)
    j_blocks = dequantize_gauss_dca_j_pair(gauss_dca_j_pairs["j_i8"][keep], gauss_dca_j_pairs["scale_f16"][keep])
    st_batch = compute_gauss_dca_j_edge_stats_batch_numpy(j_blocks)
    pca_batch = compute_blosum62_pca4_bilinear_batch_numpy(j_blocks) if use_blosum_pca4 else None

    gu: list[int] = []
    gv: list[int] = []
    gkf: list[int] = []
    gkr: list[int] = []
    gj: list[npt.NDArray[np.float32]] = []
    for idx_m, (ul, vl, kf, kr, sw) in enumerate(zip(m_u, m_v, m_kf, m_kr, m_sw, strict=True)):
        if kf is not None:
            edge_stats[ul, kf, :] = st_batch[idx_m]
        if kr is not None:
            edge_stats[vl, kr, :] = st_batch[idx_m]
        if pca4_edge is not None and pca_batch is not None:
            b_fwd, b_rev = (pca_batch[idx_m].T, pca_batch[idx_m]) if sw else (pca_batch[idx_m], pca_batch[idx_m].T)
            if kf is not None:
                pca4_edge[ul, kf, :] = b_fwd.reshape(PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM)
            if kr is not None:
                pca4_edge[vl, kr, :] = b_rev.reshape(PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM)
        if collect_arm_b_pairs and kf is not None and kr is not None:
            gu.append(ul)
            gv.append(vl)
            gkf.append(kf)
            gkr.append(kr)
            gj.append(j_blocks[idx_m].T.copy() if sw else j_blocks[idx_m])
    if gu:
        return (
            edge_stats, pca4_edge, np.asarray(gu, dtype=np.int32), np.asarray(gv, dtype=np.int32),
            np.asarray(gkf, dtype=np.int16), np.asarray(gkr, dtype=np.int16), np.stack(gj, axis=0).astype(np.float32),
        )
    return edge_stats, pca4_edge, empty_i32, empty_i32, empty_i16, empty_i16, empty_j


def compute_evo_v6_edge_features_numpy(
    nbr_idx: npt.NDArray[np.int32],
    edge_mask: npt.NDArray[np.bool_],
    rev_edge_slot: npt.NDArray[np.int16],
    apc_mi_val: npt.NDArray[np.float32],
    gauss_dca_frob: npt.NDArray[np.float32],
    is_local_seq: npt.NDArray[np.float32],
    gauss_dca_edge_stats: npt.NDArray[np.float32] | None = None,
    blosum_pca4_edge: npt.NDArray[np.float32] | None = None,
    *,
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
    use_blosum_pca4: bool = False,
) -> npt.NDArray[np.float32]:
    """Pure-NumPy fp32 `EvoTowerV6` edge features `[L, K, 75 or 91]`."""
    seq_len, k = int(nbr_idx.shape[0]), int(nbr_idx.shape[1])
    em = np.asarray(edge_mask, dtype=np.bool_)
    em_f = em.astype(np.float32)
    safe_j = np.clip(np.where(em, np.asarray(nbr_idx, dtype=np.int64), 0), 0, max(seq_len - 1, 0))
    n_pos_bins = 2 * int(max_rel_pos) + 1
    rel_pos = np.clip(safe_j - np.arange(seq_len, dtype=np.int64)[:, None], -max_rel_pos, max_rel_pos) + max_rel_pos
    rel_onehot = np.zeros((seq_len, k, n_pos_bins), dtype=np.float32)
    ii, kk = np.meshgrid(np.arange(seq_len), np.arange(k), indexing="ij")
    rel_onehot[ii, kk, rel_pos] = em_f

    apc_c = np.where(em, np.asarray(apc_mi_val, dtype=np.float32), np.float32(0.0))
    gdca_c = np.where(em, np.asarray(gauss_dca_frob, dtype=np.float32), np.float32(0.0))
    loc_f = np.where(em, np.asarray(is_local_seq, dtype=np.float32), np.float32(0.0))
    recip_f = ((np.asarray(rev_edge_slot, dtype=np.int64) >= 0) & em).astype(np.float32)
    scalars = np.stack([apc_c, ((apc_c > 0.0) & em).astype(np.float32), gdca_c, ((gdca_c > 0.0) & em).astype(np.float32), loc_f, recip_f], axis=-1).astype(np.float32)
    st_c = (
        np.where(em[:, :, None], np.nan_to_num(np.asarray(gauss_dca_edge_stats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0), np.float32(0.0))
        if gauss_dca_edge_stats is not None
        else np.zeros((seq_len, k, _GAUSS_DCA_EDGE_STATS_DIM), dtype=np.float32)
    )
    base = np.concatenate([rel_onehot, scalars, st_c], axis=-1).astype(np.float32)
    if not use_blosum_pca4:
        return base
    pca_c = (
        np.where(em[:, :, None], np.nan_to_num(np.asarray(blosum_pca4_edge, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0), np.float32(0.0))
        if blosum_pca4_edge is not None
        else np.zeros((seq_len, k, PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM), dtype=np.float32)
    )
    return np.concatenate([base, pca_c], axis=-1).astype(np.float32)
