# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-`torch` pure-NumPy `PVVEP08` `Struct3dTowerV4` & `EvoTowerV6` inference.

Strictly ZERO `torch` imports (`INV-V8-ZERO-TORCH-1`).
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
import numpy.typing as npt

from ..constants import (
    EVO_V8_OFF_BOLTZ_B4,
    EVO_V8_OFF_BOLTZ_B16,
    EVO_V8_OFF_E_IND,
    EVO_V8_OFF_GAUSS_DCA_SUMMARY,
    HELIX_BASIS_KCAL_F32,
    MJ_1BODY_R_MINUS_MU_F32,
    MJ_2BODY_J_DC_F32,
    NUM_AA_CHANNELS,
    NUM_INDEL_HMM_CHANNELS,
    NUM_PHYLO_SHELLS_V4,
    POS_PHI_GLY_BASIS_KCAL_F32,
    PVVEP08_EVO_BOLTZ_GATE_OUT_DIM,
    PVVEP08_EVO_SKIP_GATE_IN_DIM,
    PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN,
    S3D_V4_CB_CUTOFF_SQ,
    S3D_V4_SIN_15_DEG,
    SHEET_BASIS_KCAL_F32,
)
from ..data.evo_graph import compute_evo_v6_edge_features_numpy
from ..data.graph import compute_struct3d_geom_numpy
from ..physics.fusion import EvoInferOutput, Struct3dInferOutput
from .format import MmapPvvep08Model, Pvvep08Header
from .layout import PvvepMemberView, blis_linear_numpy

_INV_SQRT2: Final[float] = 1.0 / math.sqrt(2.0)
_VEC_ERF = np.frompyfunc(math.erf, 1, 1)


def _gelu_exact_numpy(x: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    x32 = np.asarray(x, dtype=np.float32)
    erf_vals = np.asarray(_VEC_ERF((x32 * np.float32(_INV_SQRT2)).astype(np.float64)), dtype=np.float64)
    return (0.5 * x32.astype(np.float64) * (1.0 + erf_vals)).astype(np.float32)


def _sigmoid_numpy(x: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    x32 = np.clip(np.asarray(x, dtype=np.float32), np.float32(-60.0), np.float32(60.0))
    return (np.float32(1.0) / (np.float32(1.0) + np.exp(-x32))).astype(np.float32)


def _softplus_f32_numpy(x: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    x64 = np.asarray(x, dtype=np.float64)
    return np.where(x64 > 20.0, x64, np.log1p(np.exp(x64))).astype(np.float32)


def _layer_norm_numpy(x: npt.NDArray[np.float32], weight: npt.NDArray[np.float32], bias: npt.NDArray[np.float32], eps: float) -> npt.NDArray[np.float32]:
    x32 = np.asarray(x, dtype=np.float32)
    mean = x32.mean(axis=-1, keepdims=True)
    var = np.mean((x32 - mean) ** 2, axis=-1, keepdims=True)
    return np.asarray(((x32 - mean) / np.sqrt(var + np.float32(eps))) * weight.astype(np.float32) + bias.astype(np.float32), dtype=np.float32)


def _symmetrize_and_gauge_j_numpy(
    j_raw: npt.NDArray[np.float32], nbr_idx: npt.NDArray[np.int64], edge_mask: npt.NDArray[np.bool_], rev_edge_slot: npt.NDArray[np.int64],
) -> npt.NDArray[np.float32]:
    recip = (rev_edge_slot >= 0) & edge_mask
    j_rev = j_raw[np.where(recip, nbr_idx, 0), np.where(recip, rev_edge_slot, 0)]
    j_sym = np.float32(0.5) * (j_raw + np.swapaxes(j_rev, -1, -2))
    j_sym = j_sym - j_sym.mean(axis=-1, keepdims=True)
    j_sym = j_sym - j_sym.mean(axis=-2, keepdims=True)
    return np.asarray(j_sym * recip.astype(np.float32)[:, :, None, None], dtype=np.float32)


def quarantine_struct3d_query_edges_numpy(
    nbr_idx: npt.NDArray[np.int32], edge_mask: npt.NDArray[np.bool_], rev_edge_slot: npt.NDArray[np.int16],
    same_chain: npt.NDArray[np.float32], query_len: int, k_query: int,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_], npt.NDArray[np.int64]]:
    nbr_q_raw, em_q_raw = np.asarray(nbr_idx[:, :k_query], dtype=np.int64), np.asarray(edge_mask[:, :k_query], dtype=np.bool_)
    rev_q_raw, sc_q_raw = np.asarray(rev_edge_slot[:, :k_query], dtype=np.int64), np.asarray(same_chain[:, :k_query], dtype=np.float32)
    q_em = (em_q_raw & (nbr_q_raw >= 0) & (nbr_q_raw < int(query_len)) & (sc_q_raw > 0.5)).astype(np.bool_)
    rev_ok = q_em & (rev_q_raw >= 0) & (rev_q_raw < int(k_query))
    return np.where(q_em, nbr_q_raw, 0).astype(np.int64), q_em, np.where(rev_ok, rev_q_raw, -1).astype(np.int64)


def _compute_s3d_v4_phys_skip_numpy(
    *, base_node_feat: npt.NDArray[np.float32], torsions_q: npt.NDArray[np.float32], coord_n_ca_c_o: npt.NDArray[np.float32],
    coord_mask: npt.NDArray[np.bool_], query_len: int, nbr_idx: npt.NDArray[np.int32], edge_mask: npt.NDArray[np.bool_],
    has_3d_edge: npt.NDArray[np.bool_], rev_edge_slot: npt.NDArray[np.int16], same_chain: npt.NDArray[np.float32],
    k_q: int, phys_w: npt.NDArray[np.float32],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    cmask_q = np.asarray(coord_mask[:query_len], dtype=np.bool_)
    coords = np.asarray(coord_n_ca_c_o[:query_len], dtype=np.float32)
    n_xyz, ca_xyz, c_xyz = coords[:, 0, :], coords[:, 1, :], coords[:, 2, :]
    b_vec = ca_xyz - n_xyz
    c_vec = c_xyz - ca_xyz
    a_vec = np.cross(b_vec, c_vec)
    cb_q = (
        np.float32(-0.5827343) * a_vec
        + np.float32(0.5680283) * b_vec
        - np.float32(0.5406747) * c_vec
        + ca_xyz
    ).astype(np.float32)
    valid_3d_q = cmask_q & np.all(np.isfinite(cb_q), axis=-1)

    nbr_q = np.asarray(nbr_idx[:, :k_q], dtype=np.int64)
    em_q = (
        np.asarray(edge_mask[:, :k_q], dtype=np.bool_)
        & (np.asarray(same_chain[:, :k_q], dtype=np.float32) > 0.5)
        & (nbr_q < query_len)
    )
    rev_q = np.where(em_q, np.asarray(rev_edge_slot[:, :k_q], dtype=np.int64), -1)
    h3d_q = np.asarray(has_3d_edge[:, :k_q], dtype=np.bool_)

    a_ij = np.zeros((query_len, k_q), dtype=np.float32)
    for i in range(query_len):
        if not valid_3d_q[i]:
            continue
        for s in range(k_q):
            if not em_q[i, s] or not h3d_q[i, s]:
                continue
            r, j = int(rev_q[i, s]), int(nbr_q[i, s])
            if 0 <= r < k_q and 0 <= j < query_len and abs(i - j) >= 2 and valid_3d_q[j] and h3d_q[j, r]:
                d = cb_q[i] - cb_q[j]
                if float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) <= S3D_V4_CB_CUTOFF_SQ:
                    a_ij[i, s] = 1.0

    deg_8a = a_ij.sum(axis=-1)
    base_q = np.asarray(base_node_feat[:query_len], dtype=np.float32)
    tor_q = np.asarray(torsions_q[:query_len], dtype=np.float32)
    is_helix = ((base_q[:, 1] > 0.5) & cmask_q).astype(np.float32)
    is_sheet = ((base_q[:, 2] > 0.5) & cmask_q).astype(np.float32)
    is_pos_phi = ((tor_q[:, 6] > 0.5) & (tor_q[:, 0] > S3D_V4_SIN_15_DEG) & cmask_q).astype(np.float32)

    lam = np.asarray(phys_w[:PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN], dtype=np.float32)
    h_phys = (
        (lam[0] * deg_8a)[:, None] * MJ_1BODY_R_MINUS_MU_F32[None, :]
        + (lam[2] * is_helix)[:, None] * HELIX_BASIS_KCAL_F32[None, :]
        + (lam[3] * is_sheet)[:, None] * SHEET_BASIS_KCAL_F32[None, :]
        + (lam[4] * is_pos_phi)[:, None] * POS_PHI_GLY_BASIS_KCAL_F32[None, :]
    ).astype(np.float32)
    j_phys = ((lam[1] * a_ij)[:, :, None, None] * MJ_2BODY_J_DC_F32[None, None, :, :]).astype(np.float32)
    return h_phys, j_phys


def _run_mpnn_layers_numpy(
    t: dict[str, npt.NDArray[np.float32]],
    h: npt.NDArray[np.float32],
    e: npt.NDArray[np.float32],
    safe_nbr: npt.NDArray[np.int64],
    em_f: npt.NDArray[np.float32],
    deg: npt.NDArray[np.float32],
    *,
    num_layers: int,
    d: int,
    m: int,
    ffn: int,
    gb: int,
    eps: float,
    l_q: int,
    h_partner_tail: npt.NDArray[np.float32] | None = None,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    for layer_idx in range(num_layers):
        p = f"layers.{layer_idx}"
        h_n = _layer_norm_numpy(h, t[f"{p}.norm_node.weight"], t[f"{p}.norm_node.bias"], eps)
        e_n = _layer_norm_numpy(e, t[f"{p}.norm_edge.weight"], t[f"{p}.norm_edge.bias"], eps)
        m_self = blis_linear_numpy(h_n[:l_q], t[f"{p}.w1_self.weight"], t[f"{p}.w1_self.bias"], m, d)[:, None, :]
        m_nbr = blis_linear_numpy(h_n, t[f"{p}.w1_nbr.weight"], None, m, d)[safe_nbr]
        m_edge = blis_linear_numpy(e_n, t[f"{p}.w1_edge.weight"], None, m, d)
        m_mid = _gelu_exact_numpy(
            blis_linear_numpy(_gelu_exact_numpy(m_self + m_nbr + m_edge), t[f"{p}.w2.weight"], t[f"{p}.w2.bias"], m, m)
        )
        m_val = blis_linear_numpy(m_mid, t[f"{p}.w3.weight"], t[f"{p}.w3.bias"], d, m)
        m_gate = _sigmoid_numpy(blis_linear_numpy(m_mid, t[f"{p}.w_gate.weight"], t[f"{p}.w_gate.bias"], d, m))
        h_q = (h[:l_q] + ((m_gate * m_val) * em_f).sum(axis=1) / deg).astype(np.float32)

        g_mean = h_q.mean(axis=0, keepdims=True)
        g_max = h_q.max(axis=0, keepdims=True) if l_q > 0 else np.zeros((1, d), dtype=np.float32)
        gc1 = blis_linear_numpy(np.concatenate([g_mean, g_max], axis=-1), t[f"{p}.global_ctx.fc1.weight"], t[f"{p}.global_ctx.fc1.bias"], gb, d * 2)
        gc1 = _gelu_exact_numpy(_layer_norm_numpy(gc1, t[f"{p}.global_ctx.ln.weight"], t[f"{p}.global_ctx.ln.bias"], eps))
        gc2 = blis_linear_numpy(gc1, t[f"{p}.global_ctx.fc2.weight"], t[f"{p}.global_ctx.fc2.bias"], d * 2, gb)
        h_q = (h_q * (np.float32(2.0) * _sigmoid_numpy(gc2[:, :d])) + gc2[:, d:]).astype(np.float32)

        h_ffn = _layer_norm_numpy(h_q, t[f"{p}.norm_ffn.weight"], t[f"{p}.norm_ffn.bias"], eps)
        h_ffn = _gelu_exact_numpy(blis_linear_numpy(h_ffn, t[f"{p}.ffn1.weight"], t[f"{p}.ffn1.bias"], ffn, d))
        h_q = (h_q + blis_linear_numpy(h_ffn, t[f"{p}.ffn2.weight"], t[f"{p}.ffn2.bias"], d, ffn)).astype(np.float32)
        h = np.concatenate([h_q, h_partner_tail], axis=0) if h_partner_tail is not None else h_q

        h_en = _layer_norm_numpy(h, t[f"{p}.norm_edge_node.weight"], t[f"{p}.norm_edge_node.bias"], eps)
        e_self = blis_linear_numpy(h_en[:l_q], t[f"{p}.e1_self.weight"], t[f"{p}.e1_self.bias"], m, d)[:, None, :]
        e_nbr = blis_linear_numpy(h_en, t[f"{p}.e1_nbr.weight"], None, m, d)[safe_nbr]
        e_edge = blis_linear_numpy(e_n, t[f"{p}.e1_edge.weight"], None, m, d)
        de = blis_linear_numpy(_gelu_exact_numpy(e_self + e_nbr + e_edge), t[f"{p}.e2.weight"], t[f"{p}.e2.bias"], d, m)
        e = ((e + de) * em_f).astype(np.float32)
    return h, e


def _infer_single_struct3d_member(
    member: PvvepMemberView,
    hdr: Pvvep08Header,
    node_in: npt.NDArray[np.float32],
    edge_in: npt.NDArray[np.float32],
    query_len: int,
    nbr_idx: npt.NDArray[np.int32],
    edge_mask: npt.NDArray[np.bool_],
    rev_edge_slot: npt.NDArray[np.int16],
    same_chain: npt.NDArray[np.float32],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    t = member.tensors
    d, m, ffn, jh, gb = hdr.s3d_hidden_dim, hdr.s3d_msg_dim, hdr.s3d_ffn_dim, hdr.s3d_j_head_hidden, hdr.s3d_global_ctx_bottleneck
    eps, k_q = hdr.s3d_ln_eps, hdr.s3d_k_neighbors
    n_tot, l_q = int(node_in.shape[0]), int(query_len)
    em = np.asarray(edge_mask, dtype=np.bool_)
    em_f = em.astype(np.float32)[:, :, None]
    safe_nbr = np.clip(np.where(em, np.asarray(nbr_idx, dtype=np.int64), 0), 0, max(n_tot - 1, 0))
    deg = np.maximum(em.astype(np.float32).sum(axis=1, keepdims=True), np.float32(1.0))

    h_init = _layer_norm_numpy(
        blis_linear_numpy(node_in, t["node_proj.weight"], t["node_proj.bias"], d, hdr.s3d_node_in_dim),
        t["node_ln.weight"], t["node_ln.bias"], eps,
    )
    h_partner_tail = h_init[l_q:].copy() if n_tot > l_q else None
    e = (
        _layer_norm_numpy(
            blis_linear_numpy(edge_in * em_f, t["edge_proj.weight"], t["edge_proj.bias"], d, hdr.s3d_edge_in_dim),
            t["edge_ln.weight"], t["edge_ln.bias"], eps,
        )
        * em_f
    )
    h, e = _run_mpnn_layers_numpy(
        t, h_init, e, safe_nbr, em_f, deg,
        num_layers=hdr.s3d_num_layers, d=d, m=m, ffn=ffn, gb=gb, eps=eps, l_q=l_q, h_partner_tail=h_partner_tail,
    )

    h_out_q = _layer_norm_numpy(h[:l_q], t["out_node_ln.weight"], t["out_node_ln.bias"], eps)
    e_out = _layer_norm_numpy(e, t["out_edge_ln.weight"], t["out_edge_ln.bias"], eps) * em_f
    nbr_q, q_edge_mask, rev_q = quarantine_struct3d_query_edges_numpy(nbr_idx, em, rev_edge_slot, same_chain, l_q, k_q)
    e_out_q = e_out[:, :k_q] * q_edge_mask.astype(np.float32)[:, :, None]

    h_raw = blis_linear_numpy(h_out_q, t["head_h.weight"], t["head_h.bias"], NUM_AA_CHANNELS, d)
    h_i = (h_raw - h_raw.mean(axis=-1, keepdims=True)).astype(np.float32)
    j_mid = _gelu_exact_numpy(blis_linear_numpy(e_out_q, t["head_j1.weight"], t["head_j1.bias"], jh, d))
    j_raw = blis_linear_numpy(j_mid, t["head_j2.weight"], t["head_j2.bias"], NUM_AA_CHANNELS * NUM_AA_CHANNELS, jh)
    j_ij = _symmetrize_and_gauge_j_numpy(j_raw.reshape(l_q, k_q, NUM_AA_CHANNELS, NUM_AA_CHANNELS), nbr_q, q_edge_mask, rev_q)

    indel_hmm = blis_linear_numpy(h_out_q, t["head_indel_hmm.weight"], t["head_indel_hmm.bias"], NUM_INDEL_HMM_CHANNELS, d).astype(np.float32)
    hb_w = np.asarray(t["indel_hb_weights"], dtype=np.float32).reshape(2)
    base_q = np.asarray(node_in[:l_q], dtype=np.float32)
    hb_cv = np.float32(0.5) * (base_q[:, 56] + base_q[:, 57]) * base_q[:, 55]
    indel_hmm = indel_hmm.copy()
    indel_hmm[:, 0] -= hb_w[0] * hb_cv
    indel_hmm[:, 2] -= hb_w[1] * hb_cv
    ins_aa = blis_linear_numpy(h_out_q, t["head_ins_aa.weight"], t["head_ins_aa.bias"], NUM_AA_CHANNELS, d).astype(np.float32)
    return h_i, j_ij, indel_hmm, ins_aa


def numpy_infer_pvvep08_struct3d(
    model: MmapPvvep08Model, *, base_node_feat: npt.NDArray[np.float32], coord_n_ca_c_o: npt.NDArray[np.float32],
    coord_mask: npt.NDArray[np.bool_], torsion_pair_contig: npt.NDArray[np.bool_], query_len: int,
    nbr_idx: npt.NDArray[np.int32], edge_mask: npt.NDArray[np.bool_], has_3d_edge: npt.NDArray[np.bool_],
    rev_edge_slot: npt.NDArray[np.int16], same_chain: npt.NDArray[np.float32],
) -> Struct3dInferOutput:
    """Pure-NumPy zero-`torch` `PVVEP08` `Struct3dTowerV4` inference."""
    hdr = model.header
    if not hdr.has_struct3d:
        raise ValueError("PVVEP08 binary does not contain a Struct3dTowerV4 tower")
    bnf = np.asarray(base_node_feat, dtype=np.float32)
    torsions, edge_in = compute_struct3d_geom_numpy(
        coord_n_ca_c_o=coord_n_ca_c_o, coord_mask=coord_mask, torsion_pair_contig=torsion_pair_contig,
        nbr_idx=nbr_idx, edge_mask=edge_mask, has_3d_edge=has_3d_edge,
        rev_edge_slot=rev_edge_slot, same_chain=same_chain,
        num_rbf=hdr.s3d_num_rbf, max_rel_pos=hdr.s3d_max_rel_pos,
        rbf_d_min=hdr.s3d_rbf_d_min, rbf_d_max=hdr.s3d_rbf_d_max,
    )
    node_in = np.concatenate([bnf, torsions], axis=-1).astype(np.float32)
    inv_m = 1.0 / float(len(model.s3d_members))
    h_acc: npt.NDArray[np.float64] | None = None
    j_acc: npt.NDArray[np.float64] | None = None
    hmm_acc: npt.NDArray[np.float64] | None = None
    ins_acc: npt.NDArray[np.float64] | None = None
    for member in model.s3d_members:
        hm, jm, hmmm, insm = _infer_single_struct3d_member(
            member, hdr, node_in, edge_in, query_len, nbr_idx, edge_mask, rev_edge_slot, same_chain
        )
        h_phys, j_phys = _compute_s3d_v4_phys_skip_numpy(
            base_node_feat=bnf, torsions_q=torsions[:query_len], coord_n_ca_c_o=coord_n_ca_c_o,
            coord_mask=coord_mask, query_len=query_len, nbr_idx=nbr_idx, edge_mask=edge_mask,
            has_3d_edge=has_3d_edge, rev_edge_slot=rev_edge_slot, same_chain=same_chain,
            k_q=hdr.s3d_k_neighbors, phys_w=member.tensors["s3d_phys_skip_weights"],
        )
        hm_tot = (hm + h_phys).astype(np.float32)
        jm_tot = (jm + j_phys).astype(np.float32)
        if h_acc is None:
            h_acc = hm_tot.astype(np.float64) * inv_m
            j_acc = jm_tot.astype(np.float64) * inv_m
            hmm_acc = hmmm.astype(np.float64) * inv_m
            ins_acc = insm.astype(np.float64) * inv_m
        else:
            assert j_acc is not None and hmm_acc is not None and ins_acc is not None
            h_acc += hm_tot.astype(np.float64) * inv_m
            j_acc += jm_tot.astype(np.float64) * inv_m
            hmm_acc += hmmm.astype(np.float64) * inv_m
            ins_acc += insm.astype(np.float64) * inv_m
    assert h_acc is not None and j_acc is not None and hmm_acc is not None and ins_acc is not None
    k_q = hdr.s3d_k_neighbors
    nbr_q = np.asarray(nbr_idx[:, :k_q], dtype=np.int32)
    em_q = (
        np.asarray(edge_mask[:, :k_q], dtype=np.bool_)
        & (np.asarray(same_chain[:, :k_q], dtype=np.float32) > 0.5)
        & (nbr_q < query_len)
    )
    return Struct3dInferOutput(
        h_i=h_acc.astype(np.float32),
        j_ij=j_acc.astype(np.float32),
        nbr_idx=nbr_q,
        edge_mask=em_q,
        indel_hmm_logits=hmm_acc.astype(np.float32),
        ins_aa_logits=ins_acc.astype(np.float32),
    )


def _infer_single_evo_v6_member(
    member: PvvepMemberView,
    hdr: Pvvep08Header,
    node_feat: npt.NDArray[np.float32],
    nbr_idx: npt.NDArray[np.int32],
    edge_mask: npt.NDArray[np.bool_],
    rev_edge_slot: npt.NDArray[np.int16],
    apc_mi_val: npt.NDArray[np.float32],
    gauss_dca_frob: npt.NDArray[np.float32],
    is_local_seq: npt.NDArray[np.float32],
    *,
    gauss_dca_edge_stats: npt.NDArray[np.float32] | None,
    blosum_pca4_edge: npt.NDArray[np.float32] | None,
    gdca_u: npt.NDArray[np.int32] | None,
    gdca_v: npt.NDArray[np.int32] | None,
    gdca_k_fwd: npt.NDArray[np.int16] | None,
    gdca_k_rev: npt.NDArray[np.int16] | None,
    gdca_j: npt.NDArray[np.float32] | None,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32] | None,
    npt.NDArray[np.float32] | None,
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
]:
    t = member.tensors
    d, m, ffn, jh, gb = hdr.evo_hidden_dim, hdr.evo_msg_dim, hdr.evo_ffn_dim, hdr.evo_j_head_hidden, hdr.evo_global_ctx_bottleneck
    eps, r, r_phy = hdr.evo_ln_eps, hdr.evo_j_low_rank, hdr.evo_hopfield_rank
    nf32 = np.asarray(node_feat, dtype=np.float32)
    seq_len, k = int(nbr_idx.shape[0]), int(nbr_idx.shape[1])
    em = np.asarray(edge_mask, dtype=np.bool_)
    em_f = em.astype(np.float32)[:, :, None]
    safe_nbr = np.clip(np.where(em, np.asarray(nbr_idx, dtype=np.int64), 0), 0, max(seq_len - 1, 0))
    deg = np.maximum(em.astype(np.float32).sum(axis=1, keepdims=True), np.float32(1.0))

    edge_in = compute_evo_v6_edge_features_numpy(
        nbr_idx=nbr_idx, edge_mask=em, rev_edge_slot=rev_edge_slot,
        apc_mi_val=apc_mi_val, gauss_dca_frob=gauss_dca_frob, is_local_seq=is_local_seq,
        gauss_dca_edge_stats=gauss_dca_edge_stats, blosum_pca4_edge=blosum_pca4_edge,
        max_rel_pos=hdr.evo_max_rel_pos, use_blosum_pca4=hdr.evo_blosum_pca4_enabled,
    )
    h = _layer_norm_numpy(
        blis_linear_numpy(nf32, t["node_proj.weight"], t["node_proj.bias"], d, hdr.evo_node_in_dim),
        t["node_ln.weight"], t["node_ln.bias"], eps,
    )
    e = (
        _layer_norm_numpy(
            blis_linear_numpy(edge_in * em_f, t["edge_proj.weight"], t["edge_proj.bias"], d, hdr.evo_edge_in_dim),
            t["edge_ln.weight"], t["edge_ln.bias"], eps,
        )
        * em_f
    )
    h, e = _run_mpnn_layers_numpy(
        t, h, e, safe_nbr, em_f, deg,
        num_layers=hdr.evo_num_layers, d=d, m=m, ffn=ffn, gb=gb, eps=eps, l_q=seq_len,
    )

    h_out = _layer_norm_numpy(h, t["out_node_ln.weight"], t["out_node_ln.bias"], eps)
    e_out = _layer_norm_numpy(e, t["out_edge_ln.weight"], t["out_edge_ln.bias"], eps) * em_f

    has_col = nf32[:, 115] > 0.5
    raw_log = np.where(has_col, np.clip(nf32[:, 110], np.float32(0.0), np.float32(2.0)), np.float32(0.0))
    neff_col = np.where(has_col, np.expm1(np.float32(6.0) * raw_log), np.float32(0.0)).astype(np.float32)
    neff_prot = float(np.max(neff_col)) if seq_len > 0 else 0.0
    s_j = float(neff_prot / (neff_prot + float(hdr.evo_js_shrink_k)))

    h_raw = blis_linear_numpy(h_out, t["head_h.weight"], t["head_h.bias"], NUM_AA_CHANNELS, d)
    h_gnn = (h_raw - h_raw.mean(axis=-1, keepdims=True)).astype(np.float32)

    sh_pres = nf32[:, 100:105] > 0.5
    pair_pres = (sh_pres[:, :-1] & sh_pres[:, 1:]).astype(np.float32)
    pair_cnt = np.maximum(pair_pres.sum(axis=-1, keepdims=True), np.float32(1.0))
    mean_jsd = (nf32[:, 117:121] * pair_pres).sum(axis=-1, keepdims=True) / pair_cnt
    mean_dh = (nf32[:, 121:125] * pair_pres).sum(axis=-1, keepdims=True) / pair_cnt
    gate_in = np.concatenate(
        [nf32[:, 105:110], nf32[:, 110:111], nf32[:, 111:112], nf32[:, 113:114], mean_jsd, mean_dh], axis=-1
    ).astype(np.float32)

    shells_sqrt = nf32[:, :100].reshape(seq_len, NUM_PHYLO_SHELLS_V4, NUM_AA_CHANNELS)
    shells = np.maximum(shells_sqrt * shells_sqrt, np.float32(0.0))
    active_ctmc = (has_col & sh_pres.any(axis=-1)).astype(np.float32)[:, None]
    sh_logits = np.broadcast_to(t["pssm_shell_logits"].astype(np.float32)[None, :], (seq_len, NUM_PHYLO_SHELLS_V4))
    masked_l = np.where(sh_pres, sh_logits, np.float32(-1.0e9))
    ex = np.exp((masked_l - masked_l.max(axis=-1, keepdims=True)).astype(np.float32))
    w_sh = (ex / ex.sum(axis=-1, keepdims=True)) * sh_pres.astype(np.float32)
    w_sh = w_sh / np.maximum(w_sh.sum(axis=-1, keepdims=True), np.float32(1.0e-8))
    p_bar = np.maximum((shells * w_sh[:, :, None]).sum(axis=1), np.float32(0.0))
    p_sum = p_bar.sum(axis=-1, keepdims=True)
    p_norm = np.where(p_sum > 1.0e-6, p_bar / np.maximum(p_sum, np.float32(1.0e-6)), np.float32(1.0 / NUM_AA_CHANNELS))

    gap_frac = np.clip(nf32[:, 113], np.float32(0.0), np.float32(1.0))
    tau = t["ctmc_tau"].astype(np.float32)
    tau_scale = _softplus_f32_numpy(tau[0] + tau[1] * mean_jsd[:, 0] + tau[2] * mean_dh[:, 0])
    k_ctmc = np.float32(hdr.evo_ctmc_k)
    t_i = ((k_ctmc / (neff_col * (np.float32(1.0) - gap_frac) + k_ctmc)) * tau_scale).astype(np.float64)

    pi64, v64 = t["ctmc_pi"].astype(np.float64), t["ctmc_v"].astype(np.float64)
    lam64, rates64 = t["ctmc_lambda"].astype(np.float64), t["ctmc_gamma_rates"].astype(np.float64)
    x_tilde = (p_norm.astype(np.float64) / np.sqrt(pi64)[None, :]) @ v64
    tr = t_i[:, None] * rates64[None, :]
    exp_avg = 0.25 * np.exp(tr[:, :, None] * lam64[None, None, :]).sum(axis=1)
    p_smooth = np.maximum(((x_tilde * exp_avg) @ v64.T) * np.sqrt(pi64)[None, :], 0.0).astype(np.float32)

    log_p = np.log(p_smooth + np.float32(hdr.evo_pssm_skip_eps))
    log_p_c = log_p - log_p.mean(axis=-1, keepdims=True)
    pg1 = _gelu_exact_numpy(blis_linear_numpy(gate_in, t["pssm_gate_fc1.weight"], t["pssm_gate_fc1.bias"], hdr.evo_pssm_skip_hidden, PVVEP08_EVO_SKIP_GATE_IN_DIM))
    g_pssm = np.float32(hdr.evo_pssm_skip_max_scale) * _sigmoid_numpy(blis_linear_numpy(pg1, t["pssm_gate_fc2.weight"], t["pssm_gate_fc2.bias"], 1, hdr.evo_pssm_skip_hidden))
    ctmc_skip = (g_pssm * log_p_c) * active_ctmc

    c_jump, c_depth = nf32[:, 129:149], nf32[:, 149:169]
    act_j = (has_col & (np.abs(c_jump).sum(axis=-1) > 1.0e-6)).astype(np.float32)[:, None]
    act_d = (has_col & (np.abs(c_depth).sum(axis=-1) > 1.0e-6)).astype(np.float32)[:, None]
    cg1 = _gelu_exact_numpy(blis_linear_numpy(gate_in, t["clade_gate_fc1.weight"], t["clade_gate_fc1.bias"], hdr.evo_clade_skip_hidden, PVVEP08_EVO_SKIP_GATE_IN_DIM))
    g_clade = np.float32(hdr.evo_clade_skip_max_scale) * np.tanh(blis_linear_numpy(cg1, t["clade_gate_fc2.weight"], t["clade_gate_fc2.bias"], 2, hdr.evo_clade_skip_hidden)).astype(np.float32)
    clade_skip = g_clade[:, 0:1] * ((c_jump - c_jump.mean(axis=-1, keepdims=True)) * act_j) + g_clade[:, 1:2] * ((c_depth - c_depth.mean(axis=-1, keepdims=True)) * act_d)

    b4 = nf32[:, EVO_V8_OFF_BOLTZ_B4 : EVO_V8_OFF_BOLTZ_B4 + 20]
    b16 = nf32[:, EVO_V8_OFF_BOLTZ_B16 : EVO_V8_OFF_BOLTZ_B16 + 20]
    e_ind = nf32[:, EVO_V8_OFF_E_IND : EVO_V8_OFF_E_IND + 20]
    act_b4 = (has_col & (np.abs(b4).sum(axis=-1) > 1.0e-6)).astype(np.float32)[:, None]
    act_b16 = (has_col & (np.abs(b16).sum(axis=-1) > 1.0e-6)).astype(np.float32)[:, None]
    act_eind = (has_col & (np.abs(e_ind).sum(axis=-1) > 1.0e-6)).astype(np.float32)[:, None]
    bg1 = _gelu_exact_numpy(blis_linear_numpy(gate_in, t["boltz_gate_fc1.weight"], t["boltz_gate_fc1.bias"], hdr.evo_boltz_skip_hidden, PVVEP08_EVO_SKIP_GATE_IN_DIM))
    g_boltz = np.float32(hdr.evo_boltz_skip_max_scale) * _sigmoid_numpy(blis_linear_numpy(bg1, t["boltz_gate_fc2.weight"], t["boltz_gate_fc2.bias"], PVVEP08_EVO_BOLTZ_GATE_OUT_DIM, hdr.evo_boltz_skip_hidden))
    boltz_skip = (
        g_boltz[:, 0:1] * ((b4 - b4.mean(axis=-1, keepdims=True)) * act_b4)
        + g_boltz[:, 1:2] * ((b16 - b16.mean(axis=-1, keepdims=True)) * act_b16)
        + g_boltz[:, 2:3] * ((e_ind - e_ind.mean(axis=-1, keepdims=True)) * act_eind)
    )

    h_skip_raw = ctmc_skip + clade_skip + boltz_skip
    h_i = (h_gnn + (h_skip_raw - h_skip_raw.mean(axis=-1, keepdims=True))).astype(np.float32)

    u_dc = t["j_u_dc"].astype(np.float32)
    sym_r, anti_r = (r * (r + 1)) // 2, (r * (r - 1)) // 2
    sym_idx_r, sym_idx_c = np.triu_indices(r, k=0)
    skew_idx_r, skew_idx_c = np.triu_indices(r, k=1)

    j_ij = np.zeros((seq_len, k, NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=np.float32)
    row_i = np.arange(seq_len, dtype=np.int64)[:, None]
    rev_arr = np.asarray(rev_edge_slot, dtype=np.int64)
    u_loc, kf_loc = np.nonzero(em & (rev_arr >= 0) & (row_i < safe_nbr))
    if len(u_loc) > 0:
        v_loc, kr_loc = safe_nbr[u_loc, kf_loc], rev_arr[u_loc, kf_loc]
        u_fwd = _gelu_exact_numpy(blis_linear_numpy(e_out[u_loc, kf_loc], t["head_j1.weight"], t["head_j1.bias"], jh, d))
        u_rev = _gelu_exact_numpy(blis_linear_numpy(e_out[v_loc, kr_loc], t["head_j1.weight"], t["head_j1.bias"], jh, d))
        c_sym = blis_linear_numpy(np.float32(0.5) * (u_fwd + u_rev), t["head_c_sym.weight"], t["head_c_sym.bias"], sym_r, jh)
        c_p = np.zeros((len(u_loc), r, r), dtype=np.float32)
        c_p[:, sym_idx_r, sym_idx_c] = c_sym
        c_p[:, sym_idx_c, sym_idx_r] = c_sym
        if anti_r > 0:
            c_anti = blis_linear_numpy(np.float32(0.5) * (u_fwd - u_rev), t["head_c_anti.weight"], None, anti_r, jh)
            c_p[:, skew_idx_r, skew_idx_c] += c_anti
            c_p[:, skew_idx_c, skew_idx_r] -= c_anti
        c_p *= np.float32(s_j)
        j_p = np.einsum("ap,npq,bq->nab", u_dc, c_p, u_dc).astype(np.float32)
        j_ij[u_loc, kf_loc] = j_p
        j_ij[v_loc, kr_loc] = j_p.transpose(0, 2, 1)

    if (
        hdr.evo_use_gauss_dca_skip
        and gdca_u is not None and gdca_v is not None
        and gdca_k_fwd is not None and gdca_k_rev is not None
        and gdca_j is not None and len(gdca_u) > 0
    ):
        act_gdca = (has_col & (nf32[:, EVO_V8_OFF_GAUSS_DCA_SUMMARY] > 0.5)).astype(np.float32)
        gg1 = _gelu_exact_numpy(blis_linear_numpy(gate_in, t["gauss_dca_gate_fc1.weight"], t["gauss_dca_gate_fc1.bias"], hdr.evo_gauss_dca_skip_hidden, PVVEP08_EVO_SKIP_GATE_IN_DIM))
        g_site = np.float32(hdr.evo_gauss_dca_skip_max_scale) * _sigmoid_numpy(blis_linear_numpy(gg1, t["gauss_dca_gate_fc2.weight"], t["gauss_dca_gate_fc2.bias"], 1, hdr.evo_gauss_dca_skip_hidden))[:, 0] * act_gdca
        u_a, v_a = np.asarray(gdca_u, dtype=np.int64), np.asarray(gdca_v, dtype=np.int64)
        kf_a, kr_a = np.asarray(gdca_k_fwd, dtype=np.int64), np.asarray(gdca_k_rev, dtype=np.int64)
        g_pair = np.float32(0.5) * (g_site[u_a] + g_site[v_a]) * np.float32(s_j)
        j_add = np.asarray(gdca_j, dtype=np.float32) * g_pair[:, None, None]
        j_ij[u_a, kf_a] += j_add
        j_ij[v_a, kr_a] += j_add.transpose(0, 2, 1)

    if r_phy > 0:
        w_raw = blis_linear_numpy(h_out, t["head_hopfield.weight"], t["head_hopfield.bias"], NUM_AA_CHANNELS * r_phy, d).reshape(seq_len, NUM_AA_CHANNELS, r_phy)
        hop_w: npt.NDArray[np.float32] | None = (w_raw - w_raw.mean(axis=-2, keepdims=True)).astype(np.float32)
        gamma_eff: npt.NDArray[np.float32] | None = (t["hopfield_gamma"].astype(np.float32) * np.float32(s_j / math.sqrt(max(seq_len, 1)))).astype(np.float32)
    else:
        hop_w, gamma_eff = None, None
    indel_hmm = blis_linear_numpy(h_out, t["head_indel_hmm.weight"], t["head_indel_hmm.bias"], NUM_INDEL_HMM_CHANNELS, d).astype(np.float32)
    ins_aa = blis_linear_numpy(h_out, t["head_ins_aa.weight"], t["head_ins_aa.bias"], NUM_AA_CHANNELS, d).astype(np.float32)
    return h_i, j_ij, hop_w, gamma_eff, indel_hmm, ins_aa


def numpy_infer_pvvep08_evo(
    model: MmapPvvep08Model,
    *,
    node_feat: npt.NDArray[np.float32],
    nbr_idx: npt.NDArray[np.int32],
    edge_mask: npt.NDArray[np.bool_],
    rev_edge_slot: npt.NDArray[np.int16],
    apc_mi_val: npt.NDArray[np.float32],
    gauss_dca_frob: npt.NDArray[np.float32],
    is_local_seq: npt.NDArray[np.float32],
    gauss_dca_edge_stats: npt.NDArray[np.float32] | None = None,
    blosum_pca4_edge: npt.NDArray[np.float32] | None = None,
    gdca_u: npt.NDArray[np.int32] | None = None,
    gdca_v: npt.NDArray[np.int32] | None = None,
    gdca_k_fwd: npt.NDArray[np.int16] | None = None,
    gdca_k_rev: npt.NDArray[np.int16] | None = None,
    gdca_j: npt.NDArray[np.float32] | None = None,
) -> EvoInferOutput:
    """Pure-NumPy zero-`torch` `PVVEP08` `EvoTowerV6` inference."""
    hdr = model.header
    if not hdr.has_evo:
        raise ValueError("PVVEP08 binary does not contain an EvoTowerV6 tower")
    n_m = len(model.evo_members)
    if n_m == 1:
        hi, ji, hw, hg, hmm, ins = _infer_single_evo_v6_member(
            model.evo_members[0], hdr, node_feat, nbr_idx, edge_mask, rev_edge_slot,
            apc_mi_val, gauss_dca_frob, is_local_seq,
            gauss_dca_edge_stats=gauss_dca_edge_stats, blosum_pca4_edge=blosum_pca4_edge,
            gdca_u=gdca_u, gdca_v=gdca_v, gdca_k_fwd=gdca_k_fwd, gdca_k_rev=gdca_k_rev, gdca_j=gdca_j,
        )
        return EvoInferOutput(
            h_i=hi, j_ij=ji, nbr_idx=nbr_idx, edge_mask=edge_mask,
            hopfield_w=hw, hopfield_gamma_eff=hg, indel_hmm_logits=hmm, ins_aa_logits=ins,
        )
    inv_m = 1.0 / float(n_m)
    h_acc: npt.NDArray[np.float64] | None = None
    j_acc: npt.NDArray[np.float64] | None = None
    hmm_acc: npt.NDArray[np.float64] | None = None
    ins_acc: npt.NDArray[np.float64] | None = None
    hop_w_list: list[npt.NDArray[np.float32]] = []
    hop_g_list: list[npt.NDArray[np.float32]] = []
    for member in model.evo_members:
        hm, jm, hw, hg, hmmm, insm = _infer_single_evo_v6_member(
            member, hdr, node_feat, nbr_idx, edge_mask, rev_edge_slot,
            apc_mi_val, gauss_dca_frob, is_local_seq,
            gauss_dca_edge_stats=gauss_dca_edge_stats, blosum_pca4_edge=blosum_pca4_edge,
            gdca_u=gdca_u, gdca_v=gdca_v, gdca_k_fwd=gdca_k_fwd, gdca_k_rev=gdca_k_rev, gdca_j=gdca_j,
        )
        if hw is not None and hg is not None:
            hop_w_list.append(hw)
            hop_g_list.append((hg.astype(np.float64) * inv_m).astype(np.float32))
        if h_acc is None:
            h_acc = hm.astype(np.float64) * inv_m
            j_acc = jm.astype(np.float64) * inv_m
            hmm_acc = hmmm.astype(np.float64) * inv_m
            ins_acc = insm.astype(np.float64) * inv_m
        else:
            assert j_acc is not None and hmm_acc is not None and ins_acc is not None
            h_acc += hm.astype(np.float64) * inv_m
            j_acc += jm.astype(np.float64) * inv_m
            hmm_acc += hmmm.astype(np.float64) * inv_m
            ins_acc += insm.astype(np.float64) * inv_m
    assert h_acc is not None and j_acc is not None and hmm_acc is not None and ins_acc is not None
    return EvoInferOutput(
        h_i=h_acc.astype(np.float32), j_ij=j_acc.astype(np.float32),
        nbr_idx=nbr_idx, edge_mask=edge_mask,
        hopfield_w=(np.concatenate(hop_w_list, axis=-1).astype(np.float32) if hop_w_list else None),
        hopfield_gamma_eff=(np.concatenate(hop_g_list, axis=0).astype(np.float32) if hop_g_list else None),
        indel_hmm_logits=hmm_acc.astype(np.float32), ins_aa_logits=ins_acc.astype(np.float32),
    )
