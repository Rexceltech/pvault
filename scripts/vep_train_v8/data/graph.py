# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pure-NumPy zero-`torch` 3D kNN graph & backbone SE(3)/RBF/torsion geometry."""

from __future__ import annotations

import functools
import hashlib

import numpy as np
import numpy.typing as npt

from ..constants import (
    FRAME_EPS,
    PAIR_25_DST_NP,
    PAIR_25_SRC_NP,
    VEP_DEFAULT_K_NEIGHBORS,
    VEP_DEFAULT_MAX_REL_POS,
    VEP_DEFAULT_NUM_RBF,
    VEP_NUM_PAIR_ATOMS,
    VEP_RBF_D_MAX,
    VEP_RBF_D_MIN,
)


def make_sample_rng(base_seed: int, epoch: int, sample_idx: int) -> np.random.Generator:
    """Deterministic per-(seed, epoch, sample_idx) PCG64 RNG independent of worker count."""
    digest = hashlib.blake2b(f"{base_seed}:{epoch}:{sample_idx}".encode("ascii"), digest_size=16).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(digest, "little", signed=False)))


@functools.lru_cache(maxsize=2048)
def compute_local_seq_candidates(seq_len: int, max_k: int) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.bool_]]:
    """Vectorized nearest 1D sequence neighbors (`|i - j| = 1, 2, ...`, smaller index first)."""
    max_offsets = min(max_k * 2, max(2 * (seq_len - 1), 2))
    radii = np.arange(1, max_offsets // 2 + 1, dtype=np.int32)
    signed = np.empty(radii.size * 2, dtype=np.int32)
    signed[0::2], signed[1::2] = -radii, radii
    cand = np.arange(seq_len, dtype=np.int32)[:, None] + signed[None, :]
    in_b = (cand >= 0) & (cand < seq_len)
    prio = np.where(in_b, np.arange(signed.size, dtype=np.int32)[None, :], signed.size + 1)
    order = np.argsort(prio, axis=1, kind="stable")[:, :max_k]
    valid = np.take_along_axis(in_b, order, axis=1).astype(np.bool_)
    nbr = np.where(valid, np.take_along_axis(cand, order, axis=1), 0).astype(np.int32)
    if nbr.shape[1] < max_k:
        pad = max_k - nbr.shape[1]
        nbr = np.pad(nbr, ((0, 0), (0, pad)), constant_values=0)
        valid = np.pad(valid, ((0, 0), (0, pad)), constant_values=False)
    nbr.flags.writeable = valid.flags.writeable = False
    return nbr, valid


def merge_candidate_lists(
    seq_len: int,
    k_total: int,
    primary_dst: npt.NDArray[np.int32],
    primary_valid: npt.NDArray[np.bool_],
    primary_cap: int,
    fallback_dst: npt.NDArray[np.int32],
    fallback_valid: npt.NDArray[np.bool_],
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.bool_]]:
    """Merges primary and fallback neighbor pools into deduplicated `[L, k_total]` with zero self-edges."""
    all_d = np.concatenate([primary_dst[:, :primary_cap], primary_dst[:, primary_cap:], fallback_dst], axis=1)
    all_v = np.concatenate([primary_valid[:, :primary_cap], primary_valid[:, primary_cap:], fallback_valid], axis=1)
    self_idx = np.arange(seq_len, dtype=np.int32)[:, None]
    all_v = all_v & (all_d != self_idx) & (all_d >= 0) & (all_d < seq_len)
    m = int(all_d.shape[1])
    eq = (all_d[:, :, None] == all_d[:, None, :]) & all_v[:, None, :]
    tri = np.tril(np.ones((m, m), dtype=np.bool_), k=-1)
    keep = all_v & (~(eq & tri[None, :, :]).any(axis=-1))
    prio = np.where(keep, np.arange(m, dtype=np.int32)[None, :], m + 1)
    order = np.argsort(prio, axis=1, kind="stable")[:, :k_total]
    mask = np.take_along_axis(keep, order, axis=1).astype(np.bool_)
    nbr = np.where(mask, np.take_along_axis(all_d, order, axis=1), 0).astype(np.int32)
    return nbr, mask


def compute_reciprocal_edge_slots(
    nbr_idx: npt.NDArray[np.int32], edge_mask: npt.NDArray[np.bool_]
) -> npt.NDArray[np.int16]:
    """Exact reciprocal edge slot `rev_slot[L, K]` in int16 (`-1` if non-reciprocal)."""
    seq_len, k = int(nbr_idx.shape[0]), int(nbr_idx.shape[1])
    if seq_len == 0:
        return np.full((0, k), -1, dtype=np.int16)
    safe_j = np.where(edge_mask, nbr_idx, 0)
    row_ids = np.arange(seq_len, dtype=nbr_idx.dtype)[:, None, None]
    matches = (nbr_idx[safe_j] == row_ids) & edge_mask[safe_j] & edge_mask[:, :, None]
    return np.where(matches.any(axis=-1), matches.argmax(axis=-1), -1).astype(np.int16)


def build_struct3d_knn_graph_numpy(
    seq_len: int,
    ca_coords: npt.NDArray[np.float32] | None,
    coord_mask: npt.NDArray[np.bool_] | None,
    *,
    k_neighbors: int = VEP_DEFAULT_K_NEIGHBORS,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.bool_], npt.NDArray[np.bool_], npt.NDArray[np.int16]]:
    """Constructs `k`-nearest 3D C-alpha graph with local sequence fallback for unmodeled residues."""
    seq_dst, seq_valid = compute_local_seq_candidates(seq_len, k_neighbors)
    cmask_b = (
        np.asarray(coord_mask, dtype=np.bool_)
        if (coord_mask is not None and ca_coords is not None)
        else np.zeros(seq_len, dtype=np.bool_)
    )
    if ca_coords is not None and bool(np.any(cmask_b)):
        ca = np.where(cmask_b[:, None], np.asarray(ca_coords, dtype=np.float32), np.float32(0.0))
        sq_norm = np.sum(ca * ca, axis=1, dtype=np.float32)
        d2 = np.maximum(sq_norm[:, None] + sq_norm[None, :] - np.float32(2.0) * (ca @ ca.T), np.float32(0.0))
        pair_ok = cmask_b[:, None] & cmask_b[None, :]
        np.fill_diagonal(pair_ok, False)
        d2_m = np.where(pair_ok, d2, np.float32(np.inf))
        k_avail = min(k_neighbors, max(seq_len - 1, 1))
        if seq_len - 1 > k_avail:
            part = np.argpartition(d2_m, kth=k_avail - 1, axis=1)[:, :k_avail]
            part_d2 = np.take_along_axis(d2_m, part, axis=1)
            sub = np.argsort(part_d2 * 1.0 + part.astype(np.float64) * 1.0e-12, axis=1)
            knn_dst = np.take_along_axis(part, sub, axis=1).astype(np.int32)
            knn_d2 = np.take_along_axis(part_d2, sub, axis=1)
        else:
            sub = np.argsort(d2_m.astype(np.float64) + np.arange(seq_len, dtype=np.float64)[None, :] * 1.0e-12, axis=1)[:, :k_avail]
            knn_dst = sub.astype(np.int32)
            knn_d2 = np.take_along_axis(d2_m, sub, axis=1)
        knn_valid = (np.isfinite(knn_d2) & (knn_dst != np.arange(seq_len, dtype=np.int32)[:, None])).astype(np.bool_)
        if k_avail < k_neighbors:
            pad = k_neighbors - k_avail
            knn_dst = np.pad(knn_dst, ((0, 0), (0, pad)), constant_values=0)
            knn_valid = np.pad(knn_valid, ((0, 0), (0, pad)), constant_values=False)
        nbr_idx, edge_mask = merge_candidate_lists(seq_len, k_neighbors, knn_dst, knn_valid, k_neighbors, seq_dst, seq_valid)
    else:
        nbr_idx, edge_mask = merge_candidate_lists(seq_len, k_neighbors, seq_dst, seq_valid, k_neighbors, seq_dst, seq_valid)

    has_3d_edge = (edge_mask & cmask_b[:, None] & cmask_b[np.where(edge_mask, nbr_idx, 0)]).astype(np.bool_)
    rev_edge_slot = compute_reciprocal_edge_slots(nbr_idx, edge_mask)
    return nbr_idx, edge_mask, has_3d_edge, rev_edge_slot


def apply_symmetric_3d_edge_dropout_numpy(
    nbr_idx: npt.NDArray[np.int32],
    edge_mask: npt.NDArray[np.bool_],
    has_3d_edge: npt.NDArray[np.bool_],
    rev_edge_slot: npt.NDArray[np.int16],
    drop_prob: float,
    rng: np.random.Generator,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.bool_], npt.NDArray[np.bool_], npt.NDArray[np.int16]]:
    """Symmetric canonical undirected-pair 3D spatial edge dropout preserving `rev_edge_slot` involution."""
    if drop_prob <= 0.0 or nbr_idx.shape[0] == 0:
        return nbr_idx, edge_mask, has_3d_edge, rev_edge_slot
    src_rows, src_slots = np.nonzero(has_3d_edge & edge_mask)
    if src_rows.size == 0:
        return nbr_idx, edge_mask, has_3d_edge, rev_edge_slot
    seq_len = int(nbr_idx.shape[0])
    dst_nodes = nbr_idx[src_rows, src_slots].astype(np.int64)
    u, v = np.minimum(src_rows, dst_nodes), np.maximum(src_rows, dst_nodes)
    unique_keys, inv = np.unique(u * seq_len + v, return_inverse=True)
    drop_edge = (rng.random(unique_keys.size) < drop_prob)[inv]
    if not bool(np.any(drop_edge)):
        return nbr_idx, edge_mask, has_3d_edge, rev_edge_slot
    nbr_out, mask_out, h3d_out, rev_out = nbr_idx.copy(), edge_mask.copy(), has_3d_edge.copy(), rev_edge_slot.copy()
    d_rows, d_slots = src_rows[drop_edge], src_slots[drop_edge]
    d_rev, d_dst = rev_out[d_rows, d_slots], nbr_out[d_rows, d_slots]
    has_rev = d_rev >= 0
    mask_out[d_rows, d_slots] = h3d_out[d_rows, d_slots] = False
    rev_out[d_rows, d_slots] = -1
    nbr_out[d_rows, d_slots] = 0
    if bool(np.any(has_rev)):
        r_rows, r_slots = d_dst[has_rev], d_rev[has_rev]
        mask_out[r_rows, r_slots] = h3d_out[r_rows, r_slots] = False
        rev_out[r_rows, r_slots] = -1
        nbr_out[r_rows, r_slots] = 0
    return nbr_out, mask_out, h3d_out, rev_out


def compute_query_to_partner_knn(
    query_ca: npt.NDArray[np.float32],
    query_cmask: npt.NDArray[np.bool_],
    partner_ca: npt.NDArray[np.float32],
    partner_cmask: npt.NDArray[np.bool_],
    *,
    partner_k: int,
    cutoff_angstrom: float,
    partner_offset_idx: int,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.bool_]]:
    """Nearest `partner_k` partner nodes within `cutoff_angstrom` for each modeled query residue."""
    l_q, p_len = int(query_ca.shape[0]), int(partner_ca.shape[0])
    nbr_out = np.zeros((l_q, partner_k), dtype=np.int32)
    mask_out = np.zeros((l_q, partner_k), dtype=np.bool_)
    if partner_k <= 0 or l_q == 0 or p_len == 0 or (not bool(np.any(query_cmask))) or (not bool(np.any(partner_cmask))):
        return nbr_out, mask_out
    q_ca = np.where(query_cmask[:, None], query_ca.astype(np.float32), np.float32(0.0))
    p_ca = np.where(partner_cmask[:, None], partner_ca.astype(np.float32), np.float32(0.0))
    q_sq, p_sq = np.sum(q_ca * q_ca, axis=1, dtype=np.float32), np.sum(p_ca * p_ca, axis=1, dtype=np.float32)
    d2 = np.maximum(q_sq[:, None] + p_sq[None, :] - np.float32(2.0) * (q_ca @ p_ca.T), np.float32(0.0))
    d2_m = np.where(query_cmask[:, None] & partner_cmask[None, :] & (d2 <= np.float32(cutoff_angstrom * cutoff_angstrom)), d2, np.float32(np.inf))
    k_avail = min(partner_k, p_len)
    if p_len > k_avail:
        part = np.argpartition(d2_m, kth=k_avail - 1, axis=1)[:, :k_avail]
        part_d2 = np.take_along_axis(d2_m, part, axis=1)
        sub = np.argsort(part_d2.astype(np.float64) + part.astype(np.float64) * 1.0e-12, axis=1)
        sel_p, sel_d2 = np.take_along_axis(part, sub, axis=1).astype(np.int32), np.take_along_axis(part_d2, sub, axis=1)
    else:
        sub = np.argsort(d2_m.astype(np.float64) + np.arange(p_len, dtype=np.float64)[None, :] * 1.0e-12, axis=1)[:, :k_avail]
        sel_p, sel_d2 = sub.astype(np.int32), np.take_along_axis(d2_m, sub, axis=1)
    sel_valid = np.isfinite(sel_d2)
    nbr_out[:, :k_avail] = np.where(sel_valid, sel_p + int(partner_offset_idx), 0).astype(np.int32)
    mask_out[:, :k_avail] = sel_valid
    return nbr_out, mask_out


def dihedral_sin_cos_numpy(
    p0: npt.NDArray[np.float32], p1: npt.NDArray[np.float32], p2: npt.NDArray[np.float32], p3: npt.NDArray[np.float32]
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1_u = b1 / np.sqrt(np.sum(b1 * b1, axis=-1, keepdims=True) + np.float32(FRAME_EPS))
    v = b0 - np.sum(b0 * b1_u, axis=-1, keepdims=True) * b1_u
    w = b2 - np.sum(b2 * b1_u, axis=-1, keepdims=True) * b1_u
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1_u, v) * w, axis=-1)
    norm = np.sqrt(x * x + y * y + np.float32(FRAME_EPS))
    return (y / norm).astype(np.float32), (x / norm).astype(np.float32)


def compute_struct3d_geom_numpy(
    coord_n_ca_c_o: npt.NDArray[np.float32],
    coord_mask: npt.NDArray[np.bool_],
    torsion_pair_contig: npt.NDArray[np.bool_],
    nbr_idx: npt.NDArray[np.int32],
    edge_mask: npt.NDArray[np.bool_],
    has_3d_edge: npt.NDArray[np.bool_],
    rev_edge_slot: npt.NDArray[np.int16],
    same_chain: npt.NDArray[np.float32],
    *,
    num_rbf: int = VEP_DEFAULT_NUM_RBF,
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
    rbf_d_min: float = VEP_RBF_D_MIN,
    rbf_d_max: float = VEP_RBF_D_MAX,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Pure-NumPy fp32 seam-free 3D geometry `(torsions [N,9], edge_in [L_q, K_tot, 483])`."""
    n_tot, l_q, k_tot = int(coord_n_ca_c_o.shape[0]), int(nbr_idx.shape[0]), int(nbr_idx.shape[1])
    cm = np.asarray(coord_mask, dtype=np.bool_)
    coords = np.where(cm[:, None, None], np.asarray(coord_n_ca_c_o, dtype=np.float32), np.float32(0.0))
    n_xyz, ca_xyz, c_xyz, o_xyz = coords[:, 0, :], coords[:, 1, :], coords[:, 2, :], coords[:, 3, :]
    b, c = ca_xyz - n_xyz, c_xyz - ca_xyz
    cb_xyz = np.float32(-0.582_734_3) * np.cross(b, c) + np.float32(0.568_028_3) * b + np.float32(-0.540_674_7) * c + ca_xyz
    atoms5 = np.stack([n_xyz, ca_xyz, c_xyz, o_xyz, cb_xyz], axis=1)

    torsions = np.zeros((n_tot, 9), dtype=np.float32)
    if n_tot >= 2:
        pair_b = np.asarray(torsion_pair_contig, dtype=np.bool_) & cm[:-1] & cm[1:]
        pair_f = pair_b.astype(np.float32)
        s_phi, c_phi = dihedral_sin_cos_numpy(c_xyz[:-1], n_xyz[1:], ca_xyz[1:], c_xyz[1:])
        s_psi, c_psi = dihedral_sin_cos_numpy(n_xyz[:-1], ca_xyz[:-1], c_xyz[:-1], n_xyz[1:])
        s_omg, c_omg = dihedral_sin_cos_numpy(ca_xyz[:-1], c_xyz[:-1], n_xyz[1:], ca_xyz[1:])
        torsions[1:, 0], torsions[1:, 1], torsions[1:, 6] = np.where(pair_b, s_phi, 0.0), np.where(pair_b, c_phi, 0.0), pair_f
        torsions[:-1, 2], torsions[:-1, 3], torsions[:-1, 7] = np.where(pair_b, s_psi, 0.0), np.where(pair_b, c_psi, 0.0), pair_f
        torsions[1:, 4], torsions[1:, 5], torsions[1:, 8] = np.where(pair_b, s_omg, 0.0), np.where(pair_b, c_omg, 0.0), pair_f

    u1 = c_xyz - ca_xyz
    e1 = u1 / np.sqrt(np.sum(u1 * u1, axis=-1, keepdims=True) + np.float32(FRAME_EPS))
    u2 = n_xyz - ca_xyz
    v2 = u2 - np.sum(u2 * e1, axis=-1, keepdims=True) * e1
    e2 = v2 / np.sqrt(np.sum(v2 * v2, axis=-1, keepdims=True) + np.float32(FRAME_EPS))
    frames = np.where(cm[:, None, None], np.stack([e1, e2, np.cross(e1, e2)], axis=-1).astype(np.float32), np.float32(0.0))

    em = np.asarray(edge_mask, dtype=np.bool_)
    safe_j = np.clip(np.where(em, np.asarray(nbr_idx, dtype=np.int64), 0), 0, max(n_tot - 1, 0))
    h3d_f, em_f = (np.asarray(has_3d_edge, dtype=np.bool_) & em).astype(np.float32), em.astype(np.float32)

    diff = atoms5[:l_q, PAIR_25_SRC_NP, :][:, None, :, :] - atoms5[safe_j][:, :, PAIR_25_DST_NP, :]
    dists = np.sqrt(np.sum(diff * diff, axis=-1, dtype=np.float32) + np.float32(FRAME_EPS))
    d_mu = np.linspace(rbf_d_min, rbf_d_max, num_rbf, dtype=np.float32)
    d_sigma = np.float32((rbf_d_max - rbf_d_min) / float(num_rbf))
    rbf = np.exp(-(((dists[..., None] - d_mu[None, None, None, :]) / d_sigma) ** 2)).astype(np.float32)
    rbf = rbf.reshape(l_q, k_tot, VEP_NUM_PAIR_ATOMS * num_rbf) * h3d_f[:, :, None]

    frames_q, ca_q = frames[:l_q], ca_xyz[:l_q]
    d_ca = ca_xyz[safe_j] - ca_q[:, None, :]
    dir_ca = np.einsum("lij,lki->lkj", frames_q, d_ca / np.sqrt(np.sum(d_ca * d_ca, axis=-1, keepdims=True) + np.float32(FRAME_EPS)))
    d_cb = cb_xyz[safe_j] - ca_q[:, None, :]
    dir_cb = np.einsum("lij,lki->lkj", frames_q, d_cb / np.sqrt(np.sum(d_cb * d_cb, axis=-1, keepdims=True) + np.float32(FRAME_EPS)))
    rel_rot = np.einsum("lai,lkaj->lkij", frames_q, frames[safe_j]).reshape(l_q, k_tot, 9)
    se3_feat = np.concatenate([dir_ca, dir_cb, rel_rot], axis=-1).astype(np.float32) * h3d_f[:, :, None]

    n_pos_bins = 2 * max_rel_pos + 1
    rel_pos_same = np.clip(safe_j - np.arange(l_q, dtype=np.int64)[:, None], -max_rel_pos, max_rel_pos) + max_rel_pos
    same_chain_b = (np.asarray(same_chain, dtype=np.float32) > 0.5) & em
    rel_onehot = np.zeros((l_q, k_tot, n_pos_bins), dtype=np.float32)
    ii, kk = np.meshgrid(np.arange(l_q), np.arange(k_tot), indexing="ij")
    rel_onehot[ii, kk, np.where(same_chain_b, rel_pos_same, 2 * max_rel_pos)] = em_f
    is_recip = ((np.asarray(rev_edge_slot, dtype=np.int64) >= 0) & em & same_chain_b).astype(np.float32)
    scalars = np.stack([h3d_f, is_recip, same_chain_b.astype(np.float32)], axis=-1).astype(np.float32)
    return torsions, np.concatenate([rbf, se3_feat, rel_onehot, scalars], axis=-1).astype(np.float32)
