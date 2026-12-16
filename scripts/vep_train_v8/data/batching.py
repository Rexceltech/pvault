# SPDX-License-Identifier: AGPL-3.0-or-later
"""Typed PyTorch batch `TypedDict`s, collators, token-budget sampler, and lazy `PVVSHD04` dataset."""

from __future__ import annotations

import sys
from typing import Literal, TypedDict

if sys.version_info >= (3, 11):
    from typing import NotRequired
else:
    from typing_extensions import NotRequired

import numpy as np
import torch
from torch import Tensor

from ..constants import (
    NUM_AA_CHANNELS,
    NUM_INDEL_HMM_CHANNELS,
    PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM,
    UNKNOWN_OR_GAP_AA_U8,
)
from .evo_features import EvoV6SampleRecord
from .sampler import (
    EpochSampleIndex,
    LazyWorkerShardCache,
    SampleIndexMeta,
    TokenBudgetBatchSampler,
    TowerShardDataset,
    scan_corpus_metadata,
)
from .struct3d_features import MAX_HOMOLOGS_S3D, Struct3dSampleRecord


class Struct3dBatch(TypedDict, total=True):
    accessions: list[str]
    lengths: Tensor
    query_lengths: Tensor
    partner_lengths: Tensor
    strata: Tensor
    aux_flags: Tensor
    has_msa: Tensor
    n_eff_full: Tensor
    res_mask: Tensor
    query_mask: Tensor
    partner_mask: Tensor
    base_node_feat: Tensor
    coord_n_ca_c_o: Tensor
    coord_mask: Tensor
    torsion_pair_contig: Tensor
    nbr_idx: Tensor
    edge_mask: Tensor
    has_3d_edge: Tensor
    rev_edge_slot: Tensor
    same_chain: Tensor
    aa_u8: Tensor
    homolog_aa_u8: Tensor
    homolog_valid: Tensor
    deep_aa_target: Tensor
    deep_msa_valid: Tensor
    deep_t_jet: Tensor
    indel_hmm_trans: Tensor
    indel_hmm_valid: Tensor
    indel_ins_aa_u8: Tensor
    aux_site_flags: Tensor


class EvoV6PaddedBatch(TypedDict, total=True):
    is_packed: Literal[False]
    num_proteins: int
    accessions: list[str]
    lengths: Tensor
    strata: Tensor
    aux_flags: Tensor
    has_msa: Tensor
    n_eff_full: Tensor
    res_mask: Tensor
    node_feat: Tensor
    nbr_idx: Tensor
    edge_mask: Tensor
    rev_edge_slot: Tensor
    apc_mi_val: Tensor
    gauss_dca_frob: Tensor
    is_local_seq: Tensor
    gauss_dca_edge_stats: Tensor
    blosum_pca4_edge: NotRequired[Tensor]
    pair_u: Tensor
    pair_v: Tensor
    pair_e_fwd: Tensor
    pair_e_rev: Tensor
    pair_b: Tensor
    pair_mask: Tensor
    gdca_u: Tensor
    gdca_v: Tensor
    gdca_b: Tensor
    gdca_e_fwd: Tensor
    gdca_e_rev: Tensor
    gdca_j: Tensor
    aa_u8: Tensor
    homolog_aa_u8: Tensor
    homolog_valid: Tensor
    deep_aa_target: Tensor
    deep_msa_valid: Tensor
    deep_t_jet: Tensor
    indel_hmm_trans: Tensor
    indel_hmm_valid: Tensor
    indel_ins_aa_u8: Tensor
    aux_site_flags: Tensor
    msa_col_masked: Tensor
    is_superres_tier: Tensor
    is_masked_view: Tensor


class EvoV6PackedBatch(TypedDict, total=True):
    is_packed: Literal[True]
    num_proteins: int
    n_tot: int
    n_pad: int
    accessions: list[str]
    lengths: Tensor
    offsets: Tensor
    strata: Tensor
    aux_flags: Tensor
    has_msa: Tensor
    n_eff_full: Tensor
    res_mask: Tensor
    batch_id: Tensor
    local_pos: Tensor
    node_feat: Tensor
    nbr_local_idx: Tensor
    flat_edge_idx: Tensor
    edge_mask: Tensor
    rev_edge_slot: Tensor
    apc_mi_val: Tensor
    gauss_dca_frob: Tensor
    is_local_seq: Tensor
    gauss_dca_edge_stats: Tensor
    blosum_pca4_edge: NotRequired[Tensor]
    pair_u: Tensor
    pair_v: Tensor
    pair_e_fwd: Tensor
    pair_e_rev: Tensor
    pair_b: Tensor
    pair_mask: Tensor
    gdca_u: Tensor
    gdca_v: Tensor
    gdca_b: Tensor
    gdca_e_fwd: Tensor
    gdca_e_rev: Tensor
    gdca_j: Tensor
    aa_u8: Tensor
    homolog_aa_u8: Tensor
    homolog_valid: Tensor
    deep_aa_target: Tensor
    deep_msa_valid: Tensor
    deep_t_jet: Tensor
    indel_hmm_trans: Tensor
    indel_hmm_valid: Tensor
    indel_ins_aa_u8: Tensor
    aux_site_flags: Tensor
    msa_col_masked: Tensor
    is_superres_tier: Tensor
    is_masked_view: Tensor


EvoV6Batch = EvoV6PaddedBatch | EvoV6PackedBatch


def extract_canonical_reciprocal_pairs_torch(
    nbr_idx: Tensor, rev_edge_slot: Tensor, edge_mask: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Canonical undirected reciprocal pairs `(u < v)` with `P >= 1` dummy fallback for `dynamic=True`."""
    device, seq_len, k = nbr_idx.device, nbr_idx.shape[1], nbr_idx.shape[2]
    nbr_l, rev_l, em = nbr_idx.to(torch.long), rev_edge_slot.to(torch.long), edge_mask.to(torch.bool)
    i_grid = torch.arange(seq_len, device=device, dtype=torch.long)[None, :, None]
    b_idx, i_idx, s_fwd = torch.nonzero((rev_l >= 0) & em & (i_grid < nbr_l), as_tuple=True)
    if b_idx.numel() == 0:
        z = torch.zeros((1,), device=device, dtype=torch.long)
        return z, z, z, z, z, torch.zeros((1,), device=device, dtype=torch.bool)
    pair_u = b_idx * seq_len + i_idx
    pair_v = b_idx * seq_len + nbr_l[b_idx, i_idx, s_fwd]
    return pair_u, pair_v, pair_u * k + s_fwd, pair_v * k + rev_l[b_idx, i_idx, s_fwd], b_idx, torch.ones_like(pair_u, dtype=torch.bool)


def collate_struct3d_batch(items: list[Struct3dSampleRecord]) -> Struct3dBatch:
    bsz = len(items)
    if bsz == 0:
        raise ValueError("Cannot collate empty Struct3dV4 batch")
    l_q_max = max(it.query_len for it in items)
    n_max = max(it.query_len + it.partner_len for it in items)
    k_tot, base_dim = int(items[0].nbr_idx.shape[1]), int(items[0].base_node_feat.shape[1])

    base = np.zeros((bsz, n_max, base_dim), dtype=np.float32)
    coords = np.zeros((bsz, n_max, 4, 3), dtype=np.float32)
    cmask = np.zeros((bsz, n_max), dtype=np.bool_)
    t_contig = np.zeros((bsz, max(n_max - 1, 0)), dtype=np.bool_)
    qmask = np.zeros((bsz, n_max), dtype=np.bool_)
    pmask = np.zeros((bsz, n_max), dtype=np.bool_)
    nbr = np.zeros((bsz, l_q_max, k_tot), dtype=np.int64)
    emask = np.zeros((bsz, l_q_max, k_tot), dtype=np.bool_)
    h3d = np.zeros((bsz, l_q_max, k_tot), dtype=np.bool_)
    rev = np.full((bsz, l_q_max, k_tot), -1, dtype=np.int64)
    schain = np.zeros((bsz, l_q_max, k_tot), dtype=np.float32)

    aa = np.full((bsz, l_q_max), UNKNOWN_OR_GAP_AA_U8, dtype=np.int64)
    hom_aa = np.full((bsz, MAX_HOMOLOGS_S3D, l_q_max), UNKNOWN_OR_GAP_AA_U8, dtype=np.int64)
    hom_v = np.zeros((bsz, MAX_HOMOLOGS_S3D), dtype=np.bool_)
    deep_aa = np.zeros((bsz, l_q_max, NUM_AA_CHANNELS), dtype=np.float32)
    deep_v = np.zeros((bsz, l_q_max), dtype=np.bool_)
    deep_tj = np.zeros((bsz, l_q_max), dtype=np.float32)
    ihmm = np.zeros((bsz, l_q_max, NUM_INDEL_HMM_CHANNELS), dtype=np.float32)
    ihmm_v = np.zeros((bsz, l_q_max), dtype=np.int64)
    iins = np.zeros((bsz, l_q_max, NUM_AA_CHANNELS), dtype=np.int64)
    asflags = np.zeros((bsz, l_q_max), dtype=np.int32)
    qlens, plens = np.zeros(bsz, dtype=np.int64), np.zeros(bsz, dtype=np.int64)
    hmsa, neff = np.zeros(bsz, dtype=np.bool_), np.zeros(bsz, dtype=np.float32)
    aflags, strata = np.zeros(bsz, dtype=np.int64), np.zeros(bsz, dtype=np.int64)
    accs: list[str] = []

    for b, it in enumerate(items):
        lq, lp = it.query_len, it.partner_len
        nt = lq + lp
        base[b, :nt], coords[b, :nt], cmask[b, :nt] = it.base_node_feat, it.coord_n_ca_c_o, it.coord_mask
        if nt >= 2:
            t_contig[b, : nt - 1] = it.torsion_pair_contig
        qmask[b, :lq] = True
        if lp > 0:
            pmask[b, lq:nt] = True
        nbr[b, :lq], emask[b, :lq], h3d[b, :lq], rev[b, :lq], schain[b, :lq] = it.nbr_idx, it.edge_mask, it.has_3d_edge, it.rev_edge_slot, it.same_chain
        aa[b, :lq], hom_aa[b, :, :lq], hom_v[b] = it.aa_u8, it.homolog_aa_u8, it.homolog_valid
        deep_aa[b, :lq], deep_v[b, :lq], deep_tj[b, :lq] = it.deep_aa_target, it.deep_msa_valid, it.deep_t_jet
        ihmm[b, :lq], ihmm_v[b, :lq], iins[b, :lq], asflags[b, :lq] = it.indel_hmm_trans, it.indel_hmm_valid, it.indel_ins_aa_u8, it.aux_site_flags.astype(np.int32)
        qlens[b], plens[b], hmsa[b], neff[b], aflags[b], strata[b] = lq, lp, it.has_msa, it.n_eff_full, it.aux_flags, it.stratum
        accs.append(it.accession)

    ql_t = torch.from_numpy(qlens)
    return Struct3dBatch(
        accessions=accs, lengths=ql_t, query_lengths=ql_t, partner_lengths=torch.from_numpy(plens),
        strata=torch.from_numpy(strata), aux_flags=torch.from_numpy(aflags), has_msa=torch.from_numpy(hmsa),
        n_eff_full=torch.from_numpy(neff), res_mask=torch.from_numpy(qmask[:, :l_q_max].copy()),
        query_mask=torch.from_numpy(qmask), partner_mask=torch.from_numpy(pmask),
        base_node_feat=torch.from_numpy(base), coord_n_ca_c_o=torch.from_numpy(coords),
        coord_mask=torch.from_numpy(cmask), torsion_pair_contig=torch.from_numpy(t_contig),
        nbr_idx=torch.from_numpy(nbr), edge_mask=torch.from_numpy(emask), has_3d_edge=torch.from_numpy(h3d),
        rev_edge_slot=torch.from_numpy(rev), same_chain=torch.from_numpy(schain),
        aa_u8=torch.from_numpy(aa), homolog_aa_u8=torch.from_numpy(hom_aa), homolog_valid=torch.from_numpy(hom_v),
        deep_aa_target=torch.from_numpy(deep_aa), deep_msa_valid=torch.from_numpy(deep_v),
        deep_t_jet=torch.from_numpy(deep_tj), indel_hmm_trans=torch.from_numpy(ihmm),
        indel_hmm_valid=torch.from_numpy(ihmm_v), indel_ins_aa_u8=torch.from_numpy(iins),
        aux_site_flags=torch.from_numpy(asflags),
    )


def _cat_gdca(
    gu: list[np.ndarray], gv: list[np.ndarray], gb: list[np.ndarray],
    gef: list[np.ndarray], ger: list[np.ndarray], gj: list[np.ndarray],
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    if gu:
        return (
            torch.from_numpy(np.concatenate(gu, axis=0)), torch.from_numpy(np.concatenate(gv, axis=0)),
            torch.from_numpy(np.concatenate(gb, axis=0)), torch.from_numpy(np.concatenate(gef, axis=0)),
            torch.from_numpy(np.concatenate(ger, axis=0)), torch.from_numpy(np.concatenate(gj, axis=0)),
        )
    z = torch.zeros((0,), dtype=torch.long)
    return z, z, z, z, z, torch.zeros((0, NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=torch.float32)


def collate_evo_v6_padded(items: list[EvoV6SampleRecord]) -> EvoV6PaddedBatch:
    bsz = len(items)
    if bsz == 0:
        raise ValueError("Cannot collate empty EvoV6 batch")
    l_max = max(it.seq_len for it in items)
    k, k_hom, d_in = int(items[0].nbr_idx.shape[1]), int(items[0].homolog_aa_u8.shape[0]), int(items[0].node_feat.shape[-1])
    has_pca4 = any(it.blosum_pca4_edge is not None for it in items)

    nf = np.zeros((bsz, l_max, d_in), dtype=np.float32)
    rmask = np.zeros((bsz, l_max), dtype=np.bool_)
    nbr = np.zeros((bsz, l_max, k), dtype=np.int64)
    emask = np.zeros((bsz, l_max, k), dtype=np.bool_)
    rev = np.full((bsz, l_max, k), -1, dtype=np.int64)
    apc = np.zeros((bsz, l_max, k), dtype=np.float32)
    gfrob = np.zeros((bsz, l_max, k), dtype=np.float32)
    iloc = np.zeros((bsz, l_max, k), dtype=np.float32)
    estats = np.zeros((bsz, l_max, k, 4), dtype=np.float32)
    pca4 = np.zeros((bsz, l_max, k, PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM), dtype=np.float32) if has_pca4 else None

    aa = np.full((bsz, l_max), UNKNOWN_OR_GAP_AA_U8, dtype=np.int64)
    hom_aa = np.full((bsz, k_hom, l_max), UNKNOWN_OR_GAP_AA_U8, dtype=np.int64)
    hom_v = np.zeros((bsz, k_hom), dtype=np.bool_)
    deep_aa = np.zeros((bsz, l_max, NUM_AA_CHANNELS), dtype=np.float32)
    deep_v = np.zeros((bsz, l_max), dtype=np.bool_)
    deep_tj = np.zeros((bsz, l_max), dtype=np.float32)
    ihmm = np.zeros((bsz, l_max, NUM_INDEL_HMM_CHANNELS), dtype=np.float32)
    ihmm_v = np.zeros((bsz, l_max), dtype=np.int64)
    iins = np.zeros((bsz, l_max, NUM_AA_CHANNELS), dtype=np.int64)
    asflags = np.zeros((bsz, l_max), dtype=np.int32)
    cmasked = np.zeros((bsz, l_max), dtype=np.bool_)
    lens, hmsa, neff = np.zeros(bsz, dtype=np.int64), np.zeros(bsz, dtype=np.bool_), np.zeros(bsz, dtype=np.float32)
    aflags, strata = np.zeros(bsz, dtype=np.int64), np.zeros(bsz, dtype=np.int64)
    is_sr, is_mv = np.zeros(bsz, dtype=np.bool_), np.zeros(bsz, dtype=np.bool_)
    accs: list[str] = []
    gu, gv, gb, gef, ger, gj = [], [], [], [], [], []

    for b, it in enumerate(items):
        lq = it.seq_len
        nf[b, :lq], rmask[b, :lq] = it.node_feat, True
        nbr[b, :lq], emask[b, :lq], rev[b, :lq] = it.nbr_idx, it.edge_mask, it.rev_edge_slot
        apc[b, :lq], gfrob[b, :lq], iloc[b, :lq], estats[b, :lq] = it.apc_mi_val, it.gauss_dca_frob, it.is_local_seq, it.gauss_dca_edge_stats
        if pca4 is not None and it.blosum_pca4_edge is not None:
            pca4[b, :lq] = it.blosum_pca4_edge
        aa[b, :lq], hom_aa[b, :, :lq], hom_v[b] = it.aa_u8, it.homolog_aa_u8, it.homolog_valid
        deep_aa[b, :lq], deep_v[b, :lq], deep_tj[b, :lq] = it.deep_aa_target, it.deep_msa_valid, it.deep_t_jet
        ihmm[b, :lq], ihmm_v[b, :lq], iins[b, :lq], asflags[b, :lq] = it.indel_hmm_trans, it.indel_hmm_valid, it.indel_ins_aa_u8, it.aux_site_flags.astype(np.int32)
        cmasked[b, :lq] = it.msa_col_masked
        lens[b], hmsa[b], neff[b], aflags[b], strata[b], is_sr[b], is_mv[b] = lq, it.has_msa, it.n_eff_full, it.aux_flags, it.stratum, it.is_superres_tier, it.is_masked_view
        accs.append(it.accession)
        if len(it.gdca_u) > 0:
            ug, vg = b * l_max + it.gdca_u.astype(np.int64), b * l_max + it.gdca_v.astype(np.int64)
            gu.append(ug)
            gv.append(vg)
            gb.append(np.full(len(ug), b, dtype=np.int64))
            gef.append(ug * k + it.gdca_k_fwd.astype(np.int64))
            ger.append(vg * k + it.gdca_k_rev.astype(np.int64))
            gj.append(it.gdca_j)

    nbr_t, rev_t, em_t = torch.from_numpy(nbr), torch.from_numpy(rev), torch.from_numpy(emask)
    pu, pv, pef, per, pb, pm = extract_canonical_reciprocal_pairs_torch(nbr_t, rev_t, em_t)
    gu_t, gv_t, gb_t, gef_t, ger_t, gj_t = _cat_gdca(gu, gv, gb, gef, ger, gj)
    out: EvoV6PaddedBatch = {
        "is_packed": False, "num_proteins": bsz, "accessions": accs,
        "lengths": torch.from_numpy(lens), "strata": torch.from_numpy(strata),
        "aux_flags": torch.from_numpy(aflags), "has_msa": torch.from_numpy(hmsa), "n_eff_full": torch.from_numpy(neff),
        "res_mask": torch.from_numpy(rmask), "node_feat": torch.from_numpy(nf),
        "nbr_idx": nbr_t, "edge_mask": em_t, "rev_edge_slot": rev_t,
        "apc_mi_val": torch.from_numpy(apc), "gauss_dca_frob": torch.from_numpy(gfrob),
        "is_local_seq": torch.from_numpy(iloc), "gauss_dca_edge_stats": torch.from_numpy(estats),
        "pair_u": pu, "pair_v": pv, "pair_e_fwd": pef, "pair_e_rev": per, "pair_b": pb, "pair_mask": pm,
        "gdca_u": gu_t, "gdca_v": gv_t, "gdca_b": gb_t, "gdca_e_fwd": gef_t, "gdca_e_rev": ger_t, "gdca_j": gj_t,
        "aa_u8": torch.from_numpy(aa), "homolog_aa_u8": torch.from_numpy(hom_aa), "homolog_valid": torch.from_numpy(hom_v),
        "deep_aa_target": torch.from_numpy(deep_aa), "deep_msa_valid": torch.from_numpy(deep_v),
        "deep_t_jet": torch.from_numpy(deep_tj), "indel_hmm_trans": torch.from_numpy(ihmm),
        "indel_hmm_valid": torch.from_numpy(ihmm_v), "indel_ins_aa_u8": torch.from_numpy(iins),
        "aux_site_flags": torch.from_numpy(asflags), "msa_col_masked": torch.from_numpy(cmasked),
        "is_superres_tier": torch.from_numpy(is_sr), "is_masked_view": torch.from_numpy(is_mv),
    }
    if pca4 is not None:
        out["blosum_pca4_edge"] = torch.from_numpy(pca4)
    return out


def collate_evo_v6_packed(items: list[EvoV6SampleRecord], *, pad_multiple: int = 256) -> EvoV6PackedBatch:
    bsz = len(items)
    if bsz == 0:
        raise ValueError("Cannot collate empty packed EvoV6 batch")
    k, k_hom, d_in = int(items[0].nbr_idx.shape[1]), int(items[0].homolog_aa_u8.shape[0]), int(items[0].node_feat.shape[-1])
    n_tot = sum(int(it.seq_len) for it in items)
    mult = max(int(pad_multiple), 1)
    n_pad = ((n_tot + mult - 1) // mult) * mult if n_tot > 0 else mult
    has_pca4 = any(it.blosum_pca4_edge is not None for it in items)

    nf = np.zeros((n_pad, d_in), dtype=np.float32)
    rmask = np.zeros((n_pad,), dtype=np.bool_)
    bid = np.full((n_pad,), bsz, dtype=np.int64)
    lpos = np.zeros((n_pad,), dtype=np.int64)
    nbr_loc = np.zeros((n_pad, k), dtype=np.int64)
    flat_e = np.repeat(np.arange(n_pad, dtype=np.int64)[:, None], k, axis=1)
    emask = np.zeros((n_pad, k), dtype=np.bool_)
    rev = np.full((n_pad, k), -1, dtype=np.int64)
    apc = np.zeros((n_pad, k), dtype=np.float32)
    gfrob = np.zeros((n_pad, k), dtype=np.float32)
    iloc = np.zeros((n_pad, k), dtype=np.float32)
    estats = np.zeros((n_pad, k, 4), dtype=np.float32)
    pca4 = np.zeros((n_pad, k, PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM), dtype=np.float32) if has_pca4 else None

    aa = np.full((n_pad,), UNKNOWN_OR_GAP_AA_U8, dtype=np.int64)
    hom_aa = np.full((k_hom, n_pad), UNKNOWN_OR_GAP_AA_U8, dtype=np.int64)
    hom_v = np.zeros((bsz, k_hom), dtype=np.bool_)
    deep_aa = np.zeros((n_pad, NUM_AA_CHANNELS), dtype=np.float32)
    deep_v = np.zeros((n_pad,), dtype=np.bool_)
    deep_tj = np.zeros((n_pad,), dtype=np.float32)
    ihmm = np.zeros((n_pad, NUM_INDEL_HMM_CHANNELS), dtype=np.float32)
    ihmm_v = np.zeros((n_pad,), dtype=np.int64)
    iins = np.zeros((n_pad, NUM_AA_CHANNELS), dtype=np.int64)
    asflags = np.zeros((n_pad,), dtype=np.int32)
    cmasked = np.zeros((n_pad,), dtype=np.bool_)
    lens, offs = np.zeros(bsz, dtype=np.int64), np.zeros(bsz, dtype=np.int64)
    hmsa, neff = np.zeros(bsz, dtype=np.bool_), np.zeros(bsz, dtype=np.float32)
    aflags, strata = np.zeros(bsz, dtype=np.int64), np.zeros(bsz, dtype=np.int64)
    is_sr, is_mv = np.zeros(bsz, dtype=np.bool_), np.zeros(bsz, dtype=np.bool_)
    accs: list[str] = []
    pu_l, pv_l, pef_l, per_l, pb_l = [], [], [], [], []
    gu, gv, gb, gef, ger, gj = [], [], [], [], [], []

    cur = 0
    for b, it in enumerate(items):
        lq = int(it.seq_len)
        sl = slice(cur, cur + lq)
        offs[b], lens[b] = cur, lq
        nf[sl], rmask[sl], bid[sl], lpos[sl] = it.node_feat, True, b, np.arange(lq, dtype=np.int64)
        nbr_loc[sl] = it.nbr_idx
        flat_e[sl] = np.where(it.edge_mask, cur + it.nbr_idx.astype(np.int64), np.arange(cur, cur + lq, dtype=np.int64)[:, None])
        emask[sl], rev[sl] = it.edge_mask, it.rev_edge_slot
        apc[sl], gfrob[sl], iloc[sl], estats[sl] = it.apc_mi_val, it.gauss_dca_frob, it.is_local_seq, it.gauss_dca_edge_stats
        if pca4 is not None and it.blosum_pca4_edge is not None:
            pca4[sl] = it.blosum_pca4_edge
        aa[sl], hom_aa[:, sl], hom_v[b] = it.aa_u8, it.homolog_aa_u8, it.homolog_valid
        deep_aa[sl], deep_v[sl], deep_tj[sl] = it.deep_aa_target, it.deep_msa_valid, it.deep_t_jet
        ihmm[sl], ihmm_v[sl], iins[sl], asflags[sl] = it.indel_hmm_trans, it.indel_hmm_valid, it.indel_ins_aa_u8, it.aux_site_flags.astype(np.int32)
        cmasked[sl] = it.msa_col_masked
        hmsa[b], neff[b], aflags[b], strata[b], is_sr[b], is_mv[b] = it.has_msa, it.n_eff_full, it.aux_flags, it.stratum, it.is_superres_tier, it.is_masked_view
        accs.append(it.accession)
        u_loc, k_fwd = np.nonzero(it.edge_mask & (it.rev_edge_slot >= 0) & (np.arange(lq, dtype=np.int64)[:, None] < it.nbr_idx.astype(np.int64)))
        if len(u_loc) > 0:
            u_g = cur + u_loc.astype(np.int64)
            v_g = cur + it.nbr_idx[u_loc, k_fwd].astype(np.int64)
            pu_l.append(u_g)
            pv_l.append(v_g)
            pef_l.append(u_g * k + k_fwd.astype(np.int64))
            per_l.append(v_g * k + it.rev_edge_slot[u_loc, k_fwd].astype(np.int64))
            pb_l.append(np.full(len(u_g), b, dtype=np.int64))
        if len(it.gdca_u) > 0:
            ug, vg = cur + it.gdca_u.astype(np.int64), cur + it.gdca_v.astype(np.int64)
            gu.append(ug)
            gv.append(vg)
            gb.append(np.full(len(ug), b, dtype=np.int64))
            gef.append(ug * k + it.gdca_k_fwd.astype(np.int64))
            ger.append(vg * k + it.gdca_k_rev.astype(np.int64))
            gj.append(it.gdca_j)
        cur += lq

    if pu_l:
        pu_a, pv_a = np.concatenate(pu_l, axis=0), np.concatenate(pv_l, axis=0)
        pef_a, per_a, pb_a = np.concatenate(pef_l, axis=0), np.concatenate(per_l, axis=0), np.concatenate(pb_l, axis=0)
        pm_a = np.ones(len(pu_a), dtype=np.bool_)
    else:
        pu_a = pv_a = pef_a = per_a = pb_a = np.zeros((0,), dtype=np.int64)
        pm_a = np.zeros((0,), dtype=np.bool_)
    gu_t, gv_t, gb_t, gef_t, ger_t, gj_t = _cat_gdca(gu, gv, gb, gef, ger, gj)
    out: EvoV6PackedBatch = {
        "is_packed": True, "num_proteins": bsz, "n_tot": n_tot, "n_pad": n_pad, "accessions": accs,
        "lengths": torch.from_numpy(lens), "offsets": torch.from_numpy(offs),
        "strata": torch.from_numpy(strata), "aux_flags": torch.from_numpy(aflags),
        "has_msa": torch.from_numpy(hmsa), "n_eff_full": torch.from_numpy(neff),
        "res_mask": torch.from_numpy(rmask), "batch_id": torch.from_numpy(bid), "local_pos": torch.from_numpy(lpos),
        "node_feat": torch.from_numpy(nf), "nbr_local_idx": torch.from_numpy(nbr_loc),
        "flat_edge_idx": torch.from_numpy(flat_e), "edge_mask": torch.from_numpy(emask),
        "rev_edge_slot": torch.from_numpy(rev), "apc_mi_val": torch.from_numpy(apc),
        "gauss_dca_frob": torch.from_numpy(gfrob), "is_local_seq": torch.from_numpy(iloc),
        "gauss_dca_edge_stats": torch.from_numpy(estats),
        "pair_u": torch.from_numpy(pu_a), "pair_v": torch.from_numpy(pv_a),
        "pair_e_fwd": torch.from_numpy(pef_a), "pair_e_rev": torch.from_numpy(per_a),
        "pair_b": torch.from_numpy(pb_a), "pair_mask": torch.from_numpy(pm_a),
        "gdca_u": gu_t, "gdca_v": gv_t, "gdca_b": gb_t, "gdca_e_fwd": gef_t, "gdca_e_rev": ger_t, "gdca_j": gj_t,
        "aa_u8": torch.from_numpy(aa), "homolog_aa_u8": torch.from_numpy(hom_aa), "homolog_valid": torch.from_numpy(hom_v),
        "deep_aa_target": torch.from_numpy(deep_aa), "deep_msa_valid": torch.from_numpy(deep_v),
        "deep_t_jet": torch.from_numpy(deep_tj), "indel_hmm_trans": torch.from_numpy(ihmm),
        "indel_hmm_valid": torch.from_numpy(ihmm_v), "indel_ins_aa_u8": torch.from_numpy(iins),
        "aux_site_flags": torch.from_numpy(asflags), "msa_col_masked": torch.from_numpy(cmasked),
        "is_superres_tier": torch.from_numpy(is_sr), "is_masked_view": torch.from_numpy(is_mv),
    }
    if pca4 is not None:
        out["blosum_pca4_edge"] = torch.from_numpy(pca4)
    return out


__all__ = [
    "EpochSampleIndex",
    "EvoV6Batch",
    "EvoV6PackedBatch",
    "EvoV6PaddedBatch",
    "LazyWorkerShardCache",
    "SampleIndexMeta",
    "Struct3dBatch",
    "TokenBudgetBatchSampler",
    "TowerShardDataset",
    "collate_evo_v6_packed",
    "collate_evo_v6_padded",
    "collate_struct3d_batch",
    "extract_canonical_reciprocal_pairs_torch",
    "scan_corpus_metadata",
]
