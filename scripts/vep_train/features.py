# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-WT-leakage multimodal featurization, unified k=32 dual-graph builder,
availability-clamped 3-regime modality dropout, strict padded token-budget batching,
and on-device fp32 25-pair Gaussian RBF / SE(3) frame / torsion geometry.

Module top-level imports strictly avoid PyTorch so pure-NumPy inference and
dataset verification remain zero-PyTorch; PyTorch Dataset / collation / on-device
geometry helpers import `torch` lazily only when called.
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass
import functools
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterator, NamedTuple
import weakref

import numpy as np

from .constants import (
    AuxPresenceFlags,
    BACKBONE_COORD_FLOATS,
    BLOSUM62_PCA4_U_F64,
    MAX_HOMOLOGS,
    MAX_VEP_SEQ_LEN,
    MsaDepthTier,
    NO_TIER_SLOT,
    NUM_AA_CHANNELS,
    NUM_AUX_CONT_CHANNELS,
    NUM_DEPTH_TIERS,
    NUM_KINGDOM_RATE_CHANNELS,
    NUM_PHYLO_SHELLS,
    NUM_PVTOPO_STATES,
    NUM_TIER_SCALAR_CHANNELS,
    PVVEP07_EVO_GAUSS_DCA_EDGE_STATS_DIM,
    PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM,
    PVVEP08_EVO_BLOSUM_PCA4_RANK,
    ResidueAuxBits,
    SHALLOWEST_PHYLO_SHELL_IDX,
    STATE3DI_UNMODELED_CODE,
    StructureModality,
    UNKNOWN_OR_GAP_AA_U8,
    VEP_BASE_NODE_DIM,
    VEP_DEFAULT_K_NEIGHBORS,
    VEP_DEFAULT_MAX_REL_POS,
    VEP_DEFAULT_NUM_RBF,
    VEP_DUAL_3D_NEIGHBORS,
    VEP_DUAL_APCMI_NEIGHBORS,
    VEP_MSA_APCMI_NEIGHBORS,
    VEP_MSA_LOCAL_NEIGHBORS,
    VEP_RBF_D_MAX,
    VEP_RBF_D_MIN,
    VepCorpusStratum,
    ModalityRegime,
    dequantize_gauss_dca_j_pair,
)
from .dataset import ApcMiCsrView, PvvshdCorpus, PvvshdSampleView, PvvshdShard

# Exact Dauparas et al. (2022) 25 atom-pair index pairs over (N=0, CA=1, C=2, O=3, CB=4),
# matching `pvault_3d::mpnn::features::pair_25_distances` bit-for-bit.
PAIR_25_SRC_ATOM: tuple[int, ...] = (
    1, 0, 2, 3, 4,
    1, 1, 1, 1,
    0, 0, 0,
    4, 4, 3,
    0, 2, 3, 4,
    2, 3, 4,
    2, 3, 2,
)
PAIR_25_DST_ATOM: tuple[int, ...] = (
    1, 0, 2, 3, 4,
    0, 2, 3, 4,
    2, 3, 4,
    2, 3, 2,
    1, 1, 1, 1,
    0, 0, 0,
    4, 4, 3,
)
_PAIR_25_SRC_NP = np.asarray(PAIR_25_SRC_ATOM, dtype=np.int64)
_PAIR_25_DST_NP = np.asarray(PAIR_25_DST_ATOM, dtype=np.int64)

_FRAME_EPS: float = 1.0e-6


# ---------------------------------------------------------------------------
# Typed Domain Configs (Anti-Primitive Obsession)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DualGraphConfig:
    """Typed configuration for unified k=32 dual-graph neighbor selection."""

    k_neighbors: int = VEP_DEFAULT_K_NEIGHBORS
    dual_3d_k: int = VEP_DUAL_3D_NEIGHBORS
    dual_apcmi_k: int = VEP_DUAL_APCMI_NEIGHBORS
    msa_local_k: int = VEP_MSA_LOCAL_NEIGHBORS
    msa_apcmi_k: int = VEP_MSA_APCMI_NEIGHBORS
    num_rbf: int = VEP_DEFAULT_NUM_RBF
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS

    @classmethod
    def for_k(
        cls,
        k_neighbors: int = VEP_DEFAULT_K_NEIGHBORS,
        num_rbf: int = VEP_DEFAULT_NUM_RBF,
        max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
    ) -> DualGraphConfig:
        if k_neighbors == VEP_DEFAULT_K_NEIGHBORS:
            return cls(
                k_neighbors=k_neighbors,
                dual_3d_k=VEP_DUAL_3D_NEIGHBORS,
                dual_apcmi_k=VEP_DUAL_APCMI_NEIGHBORS,
                msa_local_k=VEP_MSA_LOCAL_NEIGHBORS,
                msa_apcmi_k=VEP_MSA_APCMI_NEIGHBORS,
                num_rbf=num_rbf,
                max_rel_pos=max_rel_pos,
            )
        dual_3d = max(1, (k_neighbors * 3) // 4)
        msa_loc = max(1, (k_neighbors * 3) // 8)
        return cls(
            k_neighbors=k_neighbors,
            dual_3d_k=dual_3d,
            dual_apcmi_k=k_neighbors - dual_3d,
            msa_local_k=msa_loc,
            msa_apcmi_k=k_neighbors - msa_loc,
            num_rbf=num_rbf,
            max_rel_pos=max_rel_pos,
        )

    def __post_init__(self) -> None:
        if self.k_neighbors < 4:
            raise ValueError(f"k_neighbors must be >= 4, got {self.k_neighbors}")
        if self.dual_3d_k + self.dual_apcmi_k != self.k_neighbors:
            raise ValueError(
                f"dual_3d_k ({self.dual_3d_k}) + dual_apcmi_k ({self.dual_apcmi_k}) != k_neighbors ({self.k_neighbors})"
            )
        if self.msa_local_k + self.msa_apcmi_k != self.k_neighbors:
            raise ValueError(
                f"msa_local_k ({self.msa_local_k}) + msa_apcmi_k ({self.msa_apcmi_k}) != k_neighbors ({self.k_neighbors})"
            )
        if self.num_rbf < 4:
            raise ValueError(f"num_rbf must be >= 4, got {self.num_rbf}")
        if self.max_rel_pos < 4:
            raise ValueError(f"max_rel_pos must be >= 4, got {self.max_rel_pos}")


@dataclass(frozen=True)
class ModalityDropoutConfig:
    """Anti-shortcut 3-regime modality dropout, MSA corruption & 3D noise config."""

    p_3d_only: float = 0.35
    p_msa_only: float = 0.25
    p_dual: float = 0.40
    msa_col_mask_prob: float = 0.15
    # Training-only probability of dropping the shallowest MSA identity shell (`shell 0`: id > 70% + anchor row 0),
    # leaving deeper shells (`shell 1`: 40-70%, `shell 2`: <40%) and APC-MI intact (`0.0` = bit-for-bit disabled).
    shallow_shell_drop_prob: float = 0.0
    # Fraction of `msa_col_mask_prob` allocated to contiguous spans of length 3..=9 (`0.0` = 100% i.i.d.).
    msa_span_mask_frac: float = 0.0
    # Training-only symmetric canonical undirected-pair 3D spatial edge dropout (`0.0` = disabled).
    edge_3d_drop_prob: float = 0.0
    # Training-only per-residue `dssp_3di` masking to canonical unmodeled sentinel on 3D-active samples (`0.0` = disabled).
    token_3di_drop_prob: float = 0.0
    # Training-only synthetic PoET depth-thinning probability when MSA tier `N_eff > 4.0` (`0.0` = disabled).
    msa_depth_thin_prob: float = 0.0
    coord_noise_min_angstrom: float = 0.02
    coord_noise_max_angstrom: float = 0.30
    tier_probs: tuple[float, float, float] = (0.25, 0.35, 0.40)  # Shallow, Mid, Full
    max_train_crop_len: int = 512
    sample_random_conformer: bool = True

    def __post_init__(self) -> None:
        total = self.p_3d_only + self.p_msa_only + self.p_dual
        if not math.isclose(total, 1.0, abs_tol=1.0e-6):
            raise ValueError(f"Modality dropout probs must sum to 1.0, got {total}")
        if min(self.p_3d_only, self.p_msa_only, self.p_dual) < 0.0:
            raise ValueError("Modality dropout probabilities must be >= 0.0")
        if not (0.0 <= self.msa_col_mask_prob < 1.0):
            raise ValueError(f"msa_col_mask_prob must be in [0, 1), got {self.msa_col_mask_prob}")
        for name, val in (
            ("shallow_shell_drop_prob", self.shallow_shell_drop_prob),
            ("msa_span_mask_frac", self.msa_span_mask_frac),
            ("edge_3d_drop_prob", self.edge_3d_drop_prob),
            ("token_3di_drop_prob", self.token_3di_drop_prob),
            ("msa_depth_thin_prob", self.msa_depth_thin_prob),
        ):
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be finite in [0, 1], got {val}")
        if self.coord_noise_min_angstrom < 0.0 or self.coord_noise_max_angstrom < self.coord_noise_min_angstrom:
            raise ValueError("Invalid coord noise bounds")
        if len(self.tier_probs) != 3 or not math.isclose(sum(self.tier_probs), 1.0, abs_tol=1.0e-6):
            raise ValueError(f"tier_probs must be 3 probabilities summing to 1.0, got {self.tier_probs}")
        if self.max_train_crop_len < 32 or self.max_train_crop_len > MAX_VEP_SEQ_LEN:
            raise ValueError(f"max_train_crop_len must be in [32, {MAX_VEP_SEQ_LEN}]")


@dataclass(frozen=True)
class StratumWeightsConfig:
    """Natural cluster-uniform stratum multipliers for epoch sampling."""

    pdb100: float = 1.2
    afdb_swissprot: float = 1.0
    msa_only: float = 1.0

    def __post_init__(self) -> None:
        if min(self.pdb100, self.afdb_swissprot, self.msa_only) <= 0.0:
            raise ValueError("All stratum weights must be strictly positive")

    def weight_for(self, stratum: int) -> float:
        if stratum == int(VepCorpusStratum.PDB100):
            return self.pdb100
        if stratum == int(VepCorpusStratum.AFDB_SWISSPROT):
            return self.afdb_swissprot
        return self.msa_only


@dataclass(frozen=True)
class TokenBatchConfig:
    """Strict padded token-budget dynamic batcher configuration (`B * L_max <= max_tokens`)."""

    max_tokens: int = 16_384
    max_batch_size: int = 32
    eval_max_tokens: int = 16_384
    bucket_jitter: float = 0.05

    def __post_init__(self) -> None:
        if self.max_tokens < 64:
            raise ValueError(f"max_tokens must be >= 64, got {self.max_tokens}")
        if self.max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {self.max_batch_size}")
        if self.eval_max_tokens < 64:
            raise ValueError(f"eval_max_tokens must be >= 64, got {self.eval_max_tokens}")


@dataclass(frozen=True)
class CompactSampleRecord:
    """Compact CPU-emitted single-protein tensors (zero materialized RBFs, zero WT input leakage)."""

    accession: str
    stratum: int
    regime: ModalityRegime
    has_3d_avail: bool
    has_msa_avail: bool
    aux_flags: int
    seq_len: int
    base_node_feat: np.ndarray  # [L, 117] float32 (strictly WT/PVTOPO/BFactor-free)
    coord_n_ca_c_o: np.ndarray  # [L, 4, 3] float32 (zeroed when 3D inactive/unmodeled)
    coord_mask: np.ndarray  # [L] bool (False when 3D inactive/unmodeled)
    nbr_idx: np.ndarray  # [L, K] int32 in 0..L-1
    edge_mask: np.ndarray  # [L, K] bool
    has_3d_edge: np.ndarray  # [L, K] bool
    rev_edge_slot: np.ndarray  # [L, K] int16 (-1 if non-reciprocal)
    apc_mi_val: np.ndarray  # [L, K] float32
    # Training / evaluation targets (NEVER passed to encoder!)
    aa_u8: np.ndarray  # [L] uint8 (0..19, 20=gap/unk)
    homolog_aa_u8: np.ndarray  # [MAX_HOMOLOGS, L] uint8
    homolog_valid: np.ndarray  # [MAX_HOMOLOGS] bool
    deep_aa_target: np.ndarray  # [L, 20] float32
    deep_msa_valid: np.ndarray  # [L] bool
    aux_site_flags: np.ndarray  # [L] uint16
    aux_cont: np.ndarray  # [L, 4] float32 (rmsf, bfactor_z, deep_del, deep_ins)
    pvtopo_target: np.ndarray  # [L, 13] float32
    phylo_kingdom_rate: np.ndarray  # [L, 2] float32
    # v1.2 anti-shortcut supervision & target-only conservation metadata (NEVER passed to encoder!)
    msa_col_masked: np.ndarray  # [L] bool (True iff all 3 shell profiles & all 4 scalars zeroed)
    is_superres_tier: bool  # True iff sampled input tier is strictly shallower & distinct from FULL
    deep_t_jet: np.ndarray  # [L] float32 in [0, 1], FULL-tier t_jet (target-only, NEVER in base_node_feat)


# ---------------------------------------------------------------------------
# Deterministic Per-Sample RNG Stream (Worker-Count & Resume Invariant)
# ---------------------------------------------------------------------------


def make_sample_rng(base_seed: int, epoch: int, sample_idx: int) -> np.random.Generator:
    """Creates a deterministic per-(seed, epoch, sample_idx) PCG64 RNG independent of worker count."""
    digest = hashlib.blake2b(
        f"{base_seed}:{epoch}:{sample_idx}".encode("ascii"),
        digest_size=16,
    ).digest()
    seed_int = int.from_bytes(digest, "little", signed=False)
    return np.random.Generator(np.random.PCG64(seed_int))


# ---------------------------------------------------------------------------
# Vectorized Dual-Graph Builder (`INV-VEP-DUAL-GRAPH-1`)
# ---------------------------------------------------------------------------


def _extract_in_crop_apcmi_topk(
    csr: ApcMiCsrView | None,
    crop_start: int,
    crop_len: int,
    max_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized in-crop APC-MI extraction returning `(dst[L, max_k], val[L, max_k], valid[L, max_k])`."""
    dst_out = np.zeros((crop_len, max_k), dtype=np.int32)
    val_out = np.zeros((crop_len, max_k), dtype=np.float32)
    valid_out = np.zeros((crop_len, max_k), dtype=np.bool_)
    if csr is None or crop_len <= 1:
        return dst_out, val_out, valid_out

    row_offs = csr.row_offsets[crop_start : crop_start + crop_len + 1].astype(np.int64) - int(csr.base_offset)
    e0 = int(row_offs[0])
    e1 = int(row_offs[-1])
    if e1 <= e0:
        return dst_out, val_out, valid_out

    dst_raw = csr.edge_dst[e0:e1].astype(np.int64)
    val_raw = csr.edge_val_f16[e0:e1].astype(np.float32)
    counts = np.diff(row_offs)
    src_local = np.repeat(np.arange(crop_len, dtype=np.int64), counts)
    dst_local = dst_raw - crop_start

    keep = (
        (dst_local >= 0)
        & (dst_local < crop_len)
        & (dst_local != src_local)
        & np.isfinite(val_raw)
        & (val_raw > 0.0)
    )
    if not np.any(keep):
        return dst_out, val_out, valid_out

    src_k = src_local[keep]
    dst_k = dst_local[keep]
    val_k = np.clip(val_raw[keep], 0.0, 10.0)

    # Deterministic descending-value, ascending-dst order per source residue.
    order = np.lexsort((dst_k, -val_k, src_k))
    src_s = src_k[order]
    dst_s = dst_k[order]
    val_s = val_k[order]

    # Deduplicate (src, dst) pairs if any exist in CSR.
    if src_s.size > 1:
        uniq = np.ones(src_s.size, dtype=np.bool_)
        uniq[1:] = (src_s[1:] != src_s[:-1]) | (dst_s[1:] != dst_s[:-1])
        src_s = src_s[uniq]
        dst_s = dst_s[uniq]
        val_s = val_s[uniq]

    # Compute intra-row rank in O(E) without Python loops.
    is_new_row = np.ones(src_s.size, dtype=np.bool_)
    if src_s.size > 1:
        is_new_row[1:] = src_s[1:] != src_s[:-1]
    row_starts = np.nonzero(is_new_row)[0]
    row_counts = np.diff(np.append(row_starts, src_s.size))
    intra_rank = np.arange(src_s.size, dtype=np.int64) - np.repeat(row_starts, row_counts)

    keep_rank = intra_rank < max_k
    r_src = src_s[keep_rank]
    r_slot = intra_rank[keep_rank]
    dst_out[r_src, r_slot] = dst_s[keep_rank].astype(np.int32)
    val_out[r_src, r_slot] = val_s[keep_rank].astype(np.float32)
    valid_out[r_src, r_slot] = True
    return dst_out, val_out, valid_out


@functools.lru_cache(maxsize=2048)
def _compute_local_seq_candidates(seq_len: int, max_k: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized nearest 1D sequence neighbors (`|i - j| = 1, 2, ...`, smaller index first).

    Cached read-only arrays (`flags.writeable = False`) to avoid redundant O(L*K log K) sorts across epochs.
    """
    # Offsets: [-1, +1, -2, +2, ...] up to radius = max_k
    max_offsets = min(max_k * 2, max(2 * (seq_len - 1), 2))
    radii = np.arange(1, max_offsets // 2 + 1, dtype=np.int32)
    signed = np.empty(radii.size * 2, dtype=np.int32)
    signed[0::2] = -radii
    signed[1::2] = radii
    rows = np.arange(seq_len, dtype=np.int32)[:, None]
    cand = rows + signed[None, :]  # [L, 2*R]
    in_bounds = (cand >= 0) & (cand < seq_len)

    # Stable sort putting valid offsets first in priority order.
    prio = np.where(in_bounds, np.arange(signed.size, dtype=np.int32)[None, :], signed.size + 1)
    order = np.argsort(prio, axis=1, kind="stable")[:, :max_k]
    nbr = np.take_along_axis(cand, order, axis=1)
    valid = np.take_along_axis(in_bounds, order, axis=1)
    nbr = np.where(valid, nbr, 0).astype(np.int32)
    if nbr.shape[1] < max_k:
        pad = max_k - nbr.shape[1]
        nbr = np.pad(nbr, ((0, 0), (0, pad)), constant_values=0)
        valid = np.pad(valid, ((0, 0), (0, pad)), constant_values=False)
    nbr.flags.writeable = False
    valid.flags.writeable = False
    return nbr, valid


def _merge_candidate_lists_vectorized(
    seq_len: int,
    k_total: int,
    primary_dst: np.ndarray,
    primary_valid: np.ndarray,
    primary_cap: int,
    secondary_dst: np.ndarray,
    secondary_valid: np.ndarray,
    secondary_cap: int,
    fallback_dst: np.ndarray,
    fallback_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Merges up to `primary_cap` primary edges + `secondary_cap` unique secondary edges +
    unique fallback edges into fixed-width `[L, k_total]` with zero duplicates and zero self-edges.
    """
    # Concatenate priority pools in strict selection order:
    # 1. primary[:, :primary_cap]
    # 2. secondary (deduped against primary, capped at secondary_cap)
    # 3. primary[:, primary_cap:] (if primary had extra slots)
    # 4. fallback (local sequence neighbors)
    p_head_d = primary_dst[:, :primary_cap]
    p_head_v = primary_valid[:, :primary_cap]

    # Mask secondary entries already present in p_head
    if secondary_cap > 0 and secondary_dst.shape[1] > 0:
        dup_sec = (
            (secondary_dst[:, :, None] == p_head_d[:, None, :]) & p_head_v[:, None, :]
        ).any(axis=-1)
        sec_v = secondary_valid & (~dup_sec)
        # Keep only first `secondary_cap` valid secondary entries per row
        sec_csum = np.cumsum(sec_v, axis=1)
        sec_v = sec_v & (sec_csum <= secondary_cap)
    else:
        sec_v = np.zeros_like(secondary_valid, dtype=np.bool_)

    p_tail_d = primary_dst[:, primary_cap:]
    p_tail_v = primary_valid[:, primary_cap:]

    all_d = np.concatenate([p_head_d, secondary_dst, p_tail_d, fallback_dst], axis=1)
    all_v = np.concatenate([p_head_v, sec_v, p_tail_v, fallback_valid], axis=1)

    # Remove self-edges defensively
    self_idx = np.arange(seq_len, dtype=np.int32)[:, None]
    all_v = all_v & (all_d != self_idx) & (all_d >= 0) & (all_d < seq_len)

    # Deduplicate across all concatenated pools in O(L * M^2) with M <= 96 (tiny SIMD compare!)
    m = all_d.shape[1]
    eq = (all_d[:, :, None] == all_d[:, None, :]) & all_v[:, None, :]
    # Mask upper triangle + diagonal so only strictly earlier valid entries suppress later duplicates
    tri = np.tril(np.ones((m, m), dtype=np.bool_), k=-1)
    is_earlier_dup = (eq & tri[None, :, :]).any(axis=-1)
    keep = all_v & (~is_earlier_dup)

    # Compact first `k_total` valid entries per row via stable argsort
    prio = np.where(keep, np.arange(m, dtype=np.int32)[None, :], m + 1)
    order = np.argsort(prio, axis=1, kind="stable")[:, :k_total]
    nbr = np.take_along_axis(all_d, order, axis=1)
    mask = np.take_along_axis(keep, order, axis=1)
    nbr = np.where(mask, nbr, 0).astype(np.int32)
    return nbr, mask


def compute_reciprocal_edge_slots(nbr_idx: np.ndarray, edge_mask: np.ndarray) -> np.ndarray:
    """Computes exact reciprocal edge slot `rev_slot[L, K]` in int16 (`-1` if non-reciprocal).

    Guarantees exact involution: if `rev_slot[i, s] == t >= 0`, then
    `nbr_idx[i, s] == j`, `nbr_idx[j, t] == i`, and `rev_slot[j, t] == s`.
    """
    seq_len, k = nbr_idx.shape
    if seq_len == 0:
        return np.full((0, k), -1, dtype=np.int16)
    safe_j = np.where(edge_mask, nbr_idx, 0)
    nbr_of_j = nbr_idx[safe_j]  # [L, K, K]
    mask_of_j = edge_mask[safe_j]  # [L, K, K]
    row_ids = np.arange(seq_len, dtype=nbr_idx.dtype)[:, None, None]
    matches = (nbr_of_j == row_ids) & mask_of_j & edge_mask[:, :, None]
    has_rev = matches.any(axis=-1)
    rev_slot = np.where(has_rev, matches.argmax(axis=-1), -1).astype(np.int16)
    return rev_slot


def build_dual_graph_numpy(
    seq_len: int,
    regime: ModalityRegime,
    ca_coords: np.ndarray | None,
    coord_mask: np.ndarray | None,
    apc_csr: ApcMiCsrView | None,
    crop_start: int = 0,
    graph_cfg: DualGraphConfig = DualGraphConfig(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Constructs deterministic `k=32` dual-graph tensors:
    `(nbr_idx[L,K], edge_mask[L,K], has_3d_edge[L,K], rev_edge_slot[L,K], apc_mi_val[L,K])`.

    - `DUAL_3D_MSA`: `24` nearest 3D Cα + `top-8` unique non-local APC-MI (+ 3D/seq fill).
    - `STRUCT_3D_ONLY`: `32` nearest 3D Cα (+ seq fill for unmodeled residues).
    - `MSA_ONLY`: `12` local seq (`|i-j| <= 6`) + `top-20` unique APC-MI (+ seq fill).
    """
    k = graph_cfg.k_neighbors
    use_3d = regime in (ModalityRegime.DUAL_3D_MSA, ModalityRegime.STRUCT_3D_ONLY)
    use_msa = regime in (ModalityRegime.DUAL_3D_MSA, ModalityRegime.MSA_ONLY)

    seq_dst, seq_valid = _compute_local_seq_candidates(seq_len, k)
    if use_msa and apc_csr is not None:
        apc_dst, apc_val, apc_valid = _extract_in_crop_apcmi_topk(apc_csr, crop_start, seq_len, k)
    else:
        apc_dst = np.zeros((seq_len, k), dtype=np.int32)
        apc_val = np.zeros((seq_len, k), dtype=np.float32)
        apc_valid = np.zeros((seq_len, k), dtype=np.bool_)

    cmask_b = (
        np.asarray(coord_mask, dtype=np.bool_)
        if (use_3d and coord_mask is not None and ca_coords is not None)
        else np.zeros(seq_len, dtype=np.bool_)
    )

    if use_3d and ca_coords is not None and np.any(cmask_b):
        ca = np.where(cmask_b[:, None], np.asarray(ca_coords, dtype=np.float32), 0.0)
        # Pairwise squared distances via ||a||^2 + ||b||^2 - 2 a.b (fast BLAS GEMM, fp32)
        sq_norm = np.sum(ca * ca, axis=1, dtype=np.float32)
        d2 = np.maximum(sq_norm[:, None] + sq_norm[None, :] - 2.0 * (ca @ ca.T), 0.0)
        # Mask invalid endpoints and self-edges to +inf
        pair_ok = cmask_b[:, None] & cmask_b[None, :]
        np.fill_diagonal(pair_ok, False)
        d2_masked = np.where(pair_ok, d2, np.float32(np.inf))

        k_avail = min(k, max(seq_len - 1, 1))
        if seq_len - 1 > k_avail:
            part = np.argpartition(d2_masked, kth=k_avail - 1, axis=1)[:, :k_avail]
            part_d2 = np.take_along_axis(d2_masked, part, axis=1)
            # Break ties deterministically by smaller destination index
            row_ids = np.arange(seq_len)[:, None]
            # Sort within the k_avail candidates by (dist_sq, dst_idx)
            # Use structured sort key via lex-like rank: dist_sq + tiny tie-breaker is avoided by sorting per-axis
            sub_ord = np.argsort(part_d2 * 1.0 + part.astype(np.float64) * 1.0e-12, axis=1)
            knn_dst = np.take_along_axis(part, sub_ord, axis=1).astype(np.int32)
            knn_d2 = np.take_along_axis(part_d2, sub_ord, axis=1)
        else:
            sub_ord = np.argsort(d2_masked.astype(np.float64) + np.arange(seq_len)[None, :] * 1.0e-12, axis=1)[:, :k_avail]
            knn_dst = sub_ord.astype(np.int32)
            knn_d2 = np.take_along_axis(d2_masked, sub_ord, axis=1)

        knn_valid = np.isfinite(knn_d2) & (knn_dst != np.arange(seq_len, dtype=np.int32)[:, None])
        if k_avail < k:
            pad = k - k_avail
            knn_dst = np.pad(knn_dst, ((0, 0), (0, pad)), constant_values=0)
            knn_valid = np.pad(knn_valid, ((0, 0), (0, pad)), constant_values=False)

        if regime == ModalityRegime.DUAL_3D_MSA:
            nbr_idx, edge_mask = _merge_candidate_lists_vectorized(
                seq_len=seq_len,
                k_total=k,
                primary_dst=knn_dst,
                primary_valid=knn_valid,
                primary_cap=graph_cfg.dual_3d_k,
                secondary_dst=apc_dst,
                secondary_valid=apc_valid,
                secondary_cap=graph_cfg.dual_apcmi_k,
                fallback_dst=seq_dst,
                fallback_valid=seq_valid,
            )
        else:
            nbr_idx, edge_mask = _merge_candidate_lists_vectorized(
                seq_len=seq_len,
                k_total=k,
                primary_dst=knn_dst,
                primary_valid=knn_valid,
                primary_cap=k,
                secondary_dst=apc_dst[:, :0],
                secondary_valid=apc_valid[:, :0],
                secondary_cap=0,
                fallback_dst=seq_dst,
                fallback_valid=seq_valid,
            )
    else:
        # MSA-only (or 3D regime where all residues in crop are unmodeled)
        nbr_idx, edge_mask = _merge_candidate_lists_vectorized(
            seq_len=seq_len,
            k_total=k,
            primary_dst=seq_dst,
            primary_valid=seq_valid,
            primary_cap=graph_cfg.msa_local_k,
            secondary_dst=apc_dst,
            secondary_valid=apc_valid,
            secondary_cap=graph_cfg.msa_apcmi_k if use_msa else 0,
            fallback_dst=seq_dst,
            fallback_valid=seq_valid,
        )

    # Attach exact APC-MI scalar to EVERY selected edge that has a matching APC-MI entry.
    if use_msa and np.any(apc_valid):
        match_apc = (nbr_idx[:, :, None] == apc_dst[:, None, :]) & apc_valid[:, None, :] & edge_mask[:, :, None]
        has_match = match_apc.any(axis=-1)
        match_slot = np.argmax(match_apc, axis=-1)
        edge_apc_val = np.where(has_match, np.take_along_axis(apc_val, match_slot, axis=1), 0.0).astype(np.float32)
    else:
        edge_apc_val = np.zeros((seq_len, k), dtype=np.float32)

    has_3d_edge = (
        edge_mask & cmask_b[:, None] & cmask_b[np.where(edge_mask, nbr_idx, 0)]
        if use_3d
        else np.zeros((seq_len, k), dtype=np.bool_)
    )
    rev_edge_slot = compute_reciprocal_edge_slots(nbr_idx, edge_mask)
    return nbr_idx, edge_mask, has_3d_edge, rev_edge_slot, edge_apc_val


# ---------------------------------------------------------------------------
# Compact Sample Builder (`INV-VEP-NO-WT-LEAK-1`, `INV-VEP-ANTI-SHORTCUT-1`)
# ---------------------------------------------------------------------------


def _select_active_regime(
    has_3d: bool,
    has_msa: bool,
    is_training: bool,
    forced_regime: ModalityRegime | None,
    dropout_cfg: ModalityDropoutConfig,
    rng: np.random.Generator | None,
) -> ModalityRegime:
    """Availability-clamped regime selection preventing zero-modality blind samples."""
    if forced_regime is not None:
        return forced_regime
    if has_3d and not has_msa:
        return ModalityRegime.STRUCT_3D_ONLY
    if has_msa and not has_3d:
        return ModalityRegime.MSA_ONLY
    if not has_3d and not has_msa:
        return ModalityRegime.MSA_ONLY
    # Bimodal sample (has_3d && has_msa): never apply training modality dropout during eval.
    if (not is_training) or rng is None:
        return ModalityRegime.DUAL_3D_MSA
    u = float(rng.random())
    if u < dropout_cfg.p_3d_only:
        return ModalityRegime.STRUCT_3D_ONLY
    if u < dropout_cfg.p_3d_only + dropout_cfg.p_msa_only:
        return ModalityRegime.MSA_ONLY
    return ModalityRegime.DUAL_3D_MSA


def _select_msa_tier(
    record: np.void,
    is_training: bool,
    dropout_cfg: ModalityDropoutConfig,
    rng: np.random.Generator | None,
) -> MsaDepthTier:
    """Samples nested depth tier (Shallow/Mid/Full) during training or uses Full during eval."""
    tier_map = record["tier_dedup_map"]
    if not is_training or rng is None:
        for t in (MsaDepthTier.FULL, MsaDepthTier.MID, MsaDepthTier.SHALLOW):
            if int(tier_map[int(t)]) != NO_TIER_SLOT:
                return t
        return MsaDepthTier.FULL

    avail = [t for t in (MsaDepthTier.SHALLOW, MsaDepthTier.MID, MsaDepthTier.FULL) if int(tier_map[int(t)]) != NO_TIER_SLOT]
    if not avail:
        return MsaDepthTier.FULL
    weights = np.array([dropout_cfg.tier_probs[int(t)] for t in avail], dtype=np.float64)
    weights /= weights.sum()
    choice = int(rng.choice(len(avail), p=weights))
    return avail[choice]


def _sample_msa_col_mask_numpy(
    crop_len: int,
    mask_prob: float,
    span_mask_frac: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Samples per-column MSA mask combining contiguous `3..=9` spans and i.i.d. draws.

    When `span_mask_frac <= 0.0`, performs a single `rng.random(crop_len) < mask_prob`
    draw for bit-for-bit RNG parity with legacy i.i.d. column masking.
    """
    if span_mask_frac <= 0.0:
        return rng.random(crop_len) < mask_prob

    p_span = mask_prob * span_mask_frac
    p_iid = mask_prob * (1.0 - span_mask_frac)
    col_masked = np.zeros(crop_len, dtype=np.bool_)

    if crop_len >= 3 and p_span > 0.0:
        target_span_tokens = int(rng.binomial(crop_len, min(p_span, 1.0)))
        if 0 < target_span_tokens < 3:
            if float(rng.random()) < (float(target_span_tokens) / 3.0):
                start = int(rng.integers(0, crop_len - 2))
                col_masked[start : start + 3] = True
        elif target_span_tokens >= 3:
            max_span = min(9, crop_len)
            placed = 0
            max_iters = max(4, (target_span_tokens // 3) * 4 + 4)
            for _ in range(max_iters):
                if placed >= target_span_tokens:
                    break
                span_len = int(rng.integers(3, max_span + 1))
                start = int(rng.integers(0, crop_len - span_len + 1))
                col_masked[start : start + span_len] = True
                placed = int(col_masked.sum())

    if p_iid > 0.0:
        col_masked |= rng.random(crop_len) < p_iid
    return col_masked


def apply_symmetric_3d_edge_dropout_numpy(
    nbr_idx: np.ndarray,
    edge_mask: np.ndarray,
    has_3d_edge: np.ndarray,
    rev_edge_slot: np.ndarray,
    apc_mi_val: np.ndarray,
    drop_prob: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric canonical undirected-pair 3D spatial edge dropout.

    Drops each undirected 3D pair `(min(i, j), max(i, j))` with probability `drop_prob`,
    clearing BOTH forward `(i, s)` and reciprocal `(j, rev_edge_slot[i, s])` entries
    atomically so the exact `rev_edge_slot` involution invariant of `symmetrize_and_gauge_potts`
    is strictly preserved.
    """
    if drop_prob <= 0.0 or nbr_idx.shape[0] == 0:
        return nbr_idx, edge_mask, has_3d_edge, rev_edge_slot, apc_mi_val

    active_3d = has_3d_edge & edge_mask
    src_rows, src_slots = np.nonzero(active_3d)
    if src_rows.size == 0:
        return nbr_idx, edge_mask, has_3d_edge, rev_edge_slot, apc_mi_val

    seq_len = int(nbr_idx.shape[0])
    dst_nodes = nbr_idx[src_rows, src_slots].astype(np.int64)
    u = np.minimum(src_rows, dst_nodes)
    v = np.maximum(src_rows, dst_nodes)
    pair_keys = u * seq_len + v
    unique_keys, inv = np.unique(pair_keys, return_inverse=True)
    drop_pair = rng.random(unique_keys.size) < drop_prob
    drop_edge = drop_pair[inv]
    if not np.any(drop_edge):
        return nbr_idx, edge_mask, has_3d_edge, rev_edge_slot, apc_mi_val

    nbr_out = nbr_idx.copy()
    mask_out = edge_mask.copy()
    h3d_out = has_3d_edge.copy()
    rev_out = rev_edge_slot.copy()
    apc_out = apc_mi_val.copy()

    d_rows = src_rows[drop_edge]
    d_slots = src_slots[drop_edge]
    d_rev = rev_out[d_rows, d_slots]
    d_dst = nbr_out[d_rows, d_slots]
    has_rev = d_rev >= 0

    # Clear forward entries atomically
    mask_out[d_rows, d_slots] = False
    h3d_out[d_rows, d_slots] = False
    rev_out[d_rows, d_slots] = -1
    apc_out[d_rows, d_slots] = 0.0
    nbr_out[d_rows, d_slots] = 0

    # Defensively clear any reciprocal partner entries atomically
    if np.any(has_rev):
        r_rows = d_dst[has_rev]
        r_slots = d_rev[has_rev]
        mask_out[r_rows, r_slots] = False
        h3d_out[r_rows, r_slots] = False
        rev_out[r_rows, r_slots] = -1
        apc_out[r_rows, r_slots] = 0.0
        nbr_out[r_rows, r_slots] = 0

    return nbr_out, mask_out, h3d_out, rev_out, apc_out


def _probe_multinomial_2d_support() -> bool:
    try:
        np.random.default_rng(0).multinomial(2, np.full((2, 2), 0.5, dtype=np.float64))
        return True
    except ValueError:
        return False


_MULTINOMIAL_SUPPORTS_2D: bool = _probe_multinomial_2d_support()


def _thin_shell_profile_multinomial_numpy(
    prof_f: np.ndarray,
    active_mask: np.ndarray,
    n_draw: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Fast multinomial resampling of populated `[L, 20]` shell simplexes (NumPy 1.x & 2.x safe).

    Skips cleanly when `n_draw <= 0` so all returned probabilities stay finite,
    non-negative, and simplex-normalized.
    """
    if n_draw <= 0:
        return prof_f
    row_sums = prof_f.sum(axis=1)
    pop = active_mask & np.isfinite(row_sums) & (row_sums > 0.0)
    if not np.any(pop):
        return prof_f

    p64 = np.maximum(prof_f[pop].astype(np.float64), 0.0)
    p_sums = p64.sum(axis=1, keepdims=True)
    p64 = p64 / np.maximum(p_sums, 1.0e-12)
    # Enforce strict `sum(p[:, :-1]) <= 1.0` in float64 to satisfy NumPy multinomial invariants.
    prefix_sum = p64[:, :-1].sum(axis=1, keepdims=True)
    over = prefix_sum > 1.0
    if np.any(over):
        p64[:, :-1] = np.where(over, p64[:, :-1] / (prefix_sum + 1.0e-12), p64[:, :-1])
    p64[:, -1] = np.maximum(0.0, 1.0 - p64[:, :-1].sum(axis=1))

    n_i = int(n_draw)
    if _MULTINOMIAL_SUPPORTS_2D:
        counts = rng.multinomial(n_i, p64)
    else:
        counts = np.empty(p64.shape, dtype=np.int64)
        for r_idx in range(p64.shape[0]):
            counts[r_idx] = rng.multinomial(n_i, p64[r_idx])
    out = prof_f.copy()
    out[pop] = counts.astype(np.float32) / np.float32(n_i)
    return out


def build_compact_sample_numpy(
    sample: PvvshdSampleView,
    *,
    is_training: bool,
    forced_regime: ModalityRegime | None = None,
    graph_cfg: DualGraphConfig = DualGraphConfig(),
    dropout_cfg: ModalityDropoutConfig = ModalityDropoutConfig(),
    rng: np.random.Generator | None = None,
    eval_msa_col_mask_prob: float = 0.0,
) -> CompactSampleRecord:
    """Builds compact zero-WT-leakage, zero-PVTOPO-leakage, zero-BFactor-leakage sample tensors.

    Guarantees:
    - `base_node_feat` NEVER reads `sample.aa_u8`, `sample.homolog_aa_u8`,
      `sample.pvtopo_posteriors_f16`, or experimental `norm_bfactor_z`.
    - `512`-aa training crops compute 1D N/C-terminal positional encodings strictly in
      full-sequence `[crop_start..crop_end) / L_orig` coordinates.
    """
    rec = sample.record
    orig_len = int(rec["seq_len"])
    aux_flags = int(rec["aux_flags"])
    stratum = int(rec["stratum"])
    modality = int(rec["modality"])

    has_3d_avail = (sample.coord_n_ca_c_o_f32 is not None) and (
        (aux_flags & int(AuxPresenceFlags.HAS_3D_COORDS)) != 0
    )
    has_msa_avail = (sample.deep_aa_target_f16 is not None) and (
        (aux_flags & int(AuxPresenceFlags.HAS_MSA)) != 0
    )

    regime = _select_active_regime(
        has_3d_avail, has_msa_avail, is_training, forced_regime, dropout_cfg, rng
    )
    use_3d = has_3d_avail and regime in (ModalityRegime.DUAL_3D_MSA, ModalityRegime.STRUCT_3D_ONLY)
    use_msa = has_msa_avail and regime in (ModalityRegime.DUAL_3D_MSA, ModalityRegime.MSA_ONLY)

    # Random contiguous crop during training (`<= 512`), uncropped during eval (`<= 2048`).
    if is_training and orig_len > dropout_cfg.max_train_crop_len:
        crop_len = dropout_cfg.max_train_crop_len
        crop_start = int(rng.integers(0, orig_len - crop_len + 1)) if rng is not None else 0
    else:
        crop_len = orig_len
        crop_start = 0
    crop_end = crop_start + crop_len
    sl = slice(crop_start, crop_end)

    # ---- 3D Backbone Coordinates (conformer sampling + continuous Gaussian noise) ----
    if use_3d and sample.coord_n_ca_c_o_f32 is not None and sample.coord_mask_u8 is not None:
        num_conf = int(rec["num_conformers"])
        if (
            is_training
            and dropout_cfg.sample_random_conformer
            and rng is not None
            and num_conf > 1
            and sample.sec_conf_n_ca_c_o_f32 is not None
            and sample.sec_conf_mask_u8 is not None
        ):
            conf_idx = int(rng.integers(0, num_conf))
            if conf_idx == 0:
                raw_coord = np.array(sample.coord_n_ca_c_o_f32[sl], dtype=np.float32, copy=True)
                raw_cmask = np.array(sample.coord_mask_u8[sl], dtype=np.bool_, copy=True)
            else:
                raw_coord = np.array(sample.sec_conf_n_ca_c_o_f32[conf_idx - 1, sl], dtype=np.float32, copy=True)
                raw_cmask = np.array(sample.sec_conf_mask_u8[conf_idx - 1, sl], dtype=np.bool_, copy=True)
        else:
            raw_coord = np.array(sample.coord_n_ca_c_o_f32[sl], dtype=np.float32, copy=True)
            raw_cmask = np.array(sample.coord_mask_u8[sl], dtype=np.bool_, copy=True)

        coords = raw_coord.reshape(crop_len, 4, 3)
        finite_coord = np.all(np.isfinite(coords), axis=(1, 2))
        coord_mask = raw_cmask & finite_coord
        coords = np.where(coord_mask[:, None, None], coords, 0.0).astype(np.float32)

        if is_training and rng is not None and dropout_cfg.coord_noise_max_angstrom > 0.0:
            lo = max(dropout_cfg.coord_noise_min_angstrom, 1.0e-6)
            hi = max(dropout_cfg.coord_noise_max_angstrom, lo)
            sigma = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
            noise = rng.normal(0.0, sigma, size=coords.shape).astype(np.float32)
            coords = np.where(coord_mask[:, None, None], coords + noise, 0.0)
    else:
        coords = np.zeros((crop_len, 4, 3), dtype=np.float32)
        coord_mask = np.zeros(crop_len, dtype=np.bool_)

    # ---- Base Node Features [L, 117] (ZERO aa_u8, ZERO pvtopo, ZERO experimental B-factor!) ----
    base_node = np.zeros((crop_len, VEP_BASE_NODE_DIM), dtype=np.float32)
    off = 0

    # Block 1: 3D local geometry (35 channels)
    if use_3d and np.any(coord_mask):
        cm_f = coord_mask.astype(np.float32)
        if sample.dssp_3di_u8 is not None:
            packed = sample.dssp_3di_u8[sl]
            dssp_code = np.where(coord_mask, packed & 0x03, 0)
            s3di_code = np.where(coord_mask, np.minimum((packed >> 2) & 0x1F, STATE3DI_UNMODELED_CODE), STATE3DI_UNMODELED_CODE)
        else:
            dssp_code = np.zeros(crop_len, dtype=np.uint8)
            s3di_code = np.full(crop_len, STATE3DI_UNMODELED_CODE, dtype=np.uint8)

        # Training-only per-residue `dssp_3di` dropout to canonical unmodeled sentinel on 3D-active samples.
        if is_training and rng is not None and dropout_cfg.token_3di_drop_prob > 0.0:
            drop_3di = coord_mask & (rng.random(crop_len) < dropout_cfg.token_3di_drop_prob)
            dssp_code = np.where(drop_3di, 0, dssp_code)
            s3di_code = np.where(drop_3di, STATE3DI_UNMODELED_CODE, s3di_code)

        rows_idx = np.arange(crop_len)
        base_node[rows_idx, off + dssp_code] = cm_f  # [0..4)
        off += 4
        base_node[rows_idx, off + s3di_code] = cm_f  # [4..26)
        off += 22

        if sample.hse_up_down_f16 is not None:
            hse = np.nan_to_num(sample.hse_up_down_f16[sl].astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
            base_node[:, off : off + 2] = np.clip(hse, 0.0, 1.0) * cm_f[:, None]
        off += 2

        # STRICT AlphaFold-only pLDDT channel; Experimental B-factor is NEVER fed into encoder!
        if modality == int(StructureModality.ALPHAFOLD) and sample.coord_qual_f16 is not None:
            plddt = np.nan_to_num(sample.coord_qual_f16[sl].astype(np.float32), nan=0.0, posinf=100.0, neginf=0.0)
            base_node[:, off] = np.clip(plddt / 100.0, 0.0, 1.0) * cm_f
            base_node[:, off + 1] = cm_f
        off += 2

        # StructureModality one-hot (3) + experimental resolution scalar (1) + coord_mask (1)
        mod_clamped = modality if 0 <= modality <= 2 else 0
        base_node[:, off + mod_clamped] = cm_f
        off += 3
        if modality == int(StructureModality.EXPERIMENTAL):
            res_h = int(rec["resolution_hundredths"])
            if res_h > 0:
                base_node[:, off] = min(float(res_h) / 400.0, 1.0) * cm_f
        off += 1
        base_node[:, off] = cm_f
        off += 1
    else:
        off += 35

    # Block 2: Phylogenetic MSA Node Features (73 channels)
    msa_tier = _select_msa_tier(rec, is_training=is_training, dropout_cfg=dropout_cfg, rng=rng) if use_msa else MsaDepthTier.FULL
    apc_csr: ApcMiCsrView | None = None
    msa_col_masked = np.zeros(crop_len, dtype=np.bool_)
    is_superres_tier = False

    if use_msa:
        col_flags = sample.aux_site_flags_u16[sl]
        col_valid = (col_flags & int(ResidueAuxBits.HAS_MSA_COL)) != 0
        if is_training and rng is not None and dropout_cfg.msa_col_mask_prob > 0.0:
            raw_col_masked = _sample_msa_col_mask_numpy(
                crop_len=crop_len,
                mask_prob=dropout_cfg.msa_col_mask_prob,
                span_mask_frac=dropout_cfg.msa_span_mask_frac,
                rng=rng,
            )
            col_active = col_valid & (~raw_col_masked)
            msa_col_masked = col_valid & raw_col_masked
        elif (not is_training) and rng is not None and eval_msa_col_mask_prob > 0.0:
            raw_col_masked = rng.random(crop_len) < eval_msa_col_mask_prob
            col_active = col_valid & (~raw_col_masked)
            msa_col_masked = col_valid & raw_col_masked
        else:
            col_active = col_valid
        col_f = col_active.astype(np.float32)
        # Only draw from RNG when `shallow_shell_drop_prob > 0.0` so default `0.0` preserves exact RNG stream parity.
        drop_shallow_shell = (
            is_training
            and rng is not None
            and dropout_cfg.shallow_shell_drop_prob > 0.0
            and float(rng.random()) < dropout_cfg.shallow_shell_drop_prob
        )

        t_idx = int(msa_tier)
        dt_idx = int(rec["tier_dedup_map"][t_idx])
        full_dt_idx = int(rec["tier_dedup_map"][int(MsaDepthTier.FULL)])
        is_superres_tier = bool(
            msa_tier != MsaDepthTier.FULL
            and dt_idx != NO_TIER_SLOT
            and full_dt_idx != NO_TIER_SLOT
            and dt_idx != full_dt_idx
        )
        shell_log1p_all = np.nan_to_num(
            np.asarray(rec["shell_log1p_neff_f16"], dtype=np.float32),
            nan=0.0,
            posinf=12.0,
            neginf=0.0,
        )
        tier_neff = float(np.nan_to_num(np.float32(rec["n_eff_tier_f16"][t_idx]), nan=0.0, posinf=1e4, neginf=0.0))
        has_dt_slot = dt_idx != NO_TIER_SLOT and 0 <= dt_idx < NUM_DEPTH_TIERS
        shell_log1p_eff = [
            max(float(shell_log1p_all[dt_idx * NUM_PHYLO_SHELLS + sh]), 0.0) if has_dt_slot else 0.0
            for sh in range(NUM_PHYLO_SHELLS)
        ]

        # Training-only synthetic PoET depth-thinning when `tier_neff > 4.0`.
        thin_shell_draws: list[int] | None = None
        tier_neff_eff = tier_neff
        if (
            is_training
            and rng is not None
            and dropout_cfg.msa_depth_thin_prob > 0.0
            and tier_neff > 4.0
            and float(rng.random()) < dropout_cfg.msa_depth_thin_prob
        ):
            n_sub = float(math.exp(rng.uniform(math.log(2.0), math.log(tier_neff))))
            thin_ratio = n_sub / tier_neff
            tier_neff_eff = n_sub
            thin_shell_draws = []
            for sh in range(NUM_PHYLO_SHELLS):
                sh_neff_orig = math.expm1(shell_log1p_eff[sh])
                if sh_neff_orig > 0.0:
                    n_draw = int(round(sh_neff_orig * thin_ratio))
                    thin_shell_draws.append(n_draw)
                    if n_draw > 0:
                        shell_log1p_eff[sh] = math.log1p(float(n_draw))
                else:
                    thin_shell_draws.append(int(round(n_sub)))

        tier_log1p_scaled = min(math.log1p(max(tier_neff_eff, 0.0)) / 6.0, 2.0)

        shell_present_base = off + NUM_PHYLO_SHELLS * NUM_AA_CHANNELS
        for sh in range(NUM_PHYLO_SHELLS):
            if not (drop_shallow_shell and sh == SHALLOWEST_PHYLO_SHELL_IDX):
                sh_prof = sample.shell_profile_u8(msa_tier, sh)
                if sh_prof is not None:
                    prof_f = sh_prof[sl].astype(np.float32) * (1.0 / 255.0)
                    sh_has = (sh_prof[sl].sum(axis=1) > 0) & col_active
                    if thin_shell_draws is not None and rng is not None and thin_shell_draws[sh] > 0:
                        prof_f = _thin_shell_profile_multinomial_numpy(
                            prof_f, sh_has, thin_shell_draws[sh], rng
                        )
                    base_node[:, off : off + NUM_AA_CHANNELS] = prof_f * col_f[:, None]
                    base_node[:, shell_present_base + sh] = sh_has.astype(np.float32)
            off += NUM_AA_CHANNELS
        # Advance past shell_present (3) which was written at shell_present_base
        off += NUM_PHYLO_SHELLS
        # shell_log1p_neff (3) — indexed strictly by deduplicated tier slot `dt_idx = tier_dedup_map[t_idx]`
        if has_dt_slot:
            for sh in range(NUM_PHYLO_SHELLS):
                if drop_shallow_shell and sh == SHALLOWEST_PHYLO_SHELL_IDX:
                    continue
                val = shell_log1p_eff[sh]
                base_node[:, off + sh] = min(max(val, 0.0) / 6.0, 2.0) * col_f
        off += NUM_PHYLO_SHELLS
        # tier_log1p_neff (1)
        base_node[:, off] = tier_log1p_scaled * col_f
        off += 1
        # tier_scalars (4: t_jet, branch_rate, gap_frac, ins_rate)
        t_scalars = sample.tier_scalars_f16(msa_tier)
        if t_scalars is not None:
            sc_f = np.nan_to_num(t_scalars[sl].astype(np.float32), nan=0.0, posinf=5.0, neginf=0.0)
            base_node[:, off : off + NUM_TIER_SCALAR_CHANNELS] = np.clip(sc_f, -5.0, 5.0) * col_f[:, None]
        off += NUM_TIER_SCALAR_CHANNELS
        # has_msa_col (1) + has_msa_protein (1)
        base_node[:, off] = col_f
        base_node[:, off + 1] = 1.0
        off += 2

        apc_csr = sample.apc_mi_csr(msa_tier)
    else:
        off += 73

    # Block 3: 1D Full-Sequence Positional Encodings + Modality Regime (9 channels)
    pos_orig = np.arange(crop_start, crop_end, dtype=np.float32)
    dist_c = np.float32(max(orig_len - 1, 1)) - pos_orig
    base_node[:, off + 0] = np.exp(-pos_orig / 10.0)
    base_node[:, off + 1] = np.exp(-pos_orig / 40.0)
    base_node[:, off + 2] = np.exp(-dist_c / 10.0)
    base_node[:, off + 3] = np.exp(-dist_c / 40.0)
    base_node[:, off + 4] = pos_orig / np.float32(max(orig_len - 1, 1))
    base_node[:, off + 5] = np.float32(math.log1p(orig_len) / 8.0)
    base_node[:, off + 6 + int(regime)] = 1.0
    off += 9
    assert off == VEP_BASE_NODE_DIM

    # ---- Unified k=32 Dual-Graph ----
    nbr_idx, edge_mask, has_3d_edge, rev_edge_slot, apc_mi_val = build_dual_graph_numpy(
        seq_len=crop_len,
        regime=regime,
        ca_coords=coords[:, 1, :] if use_3d else None,
        coord_mask=coord_mask if use_3d else None,
        apc_csr=apc_csr,
        crop_start=crop_start,
        graph_cfg=graph_cfg,
    )
    if is_training and use_3d and rng is not None and dropout_cfg.edge_3d_drop_prob > 0.0:
        nbr_idx, edge_mask, has_3d_edge, rev_edge_slot, apc_mi_val = (
            apply_symmetric_3d_edge_dropout_numpy(
                nbr_idx,
                edge_mask,
                has_3d_edge,
                rev_edge_slot,
                apc_mi_val,
                dropout_cfg.edge_3d_drop_prob,
                rng,
            )
        )

    # ---- Targets (strictly segregated from encoder inputs!) ----
    aa_u8 = np.array(sample.aa_u8[sl], dtype=np.uint8, copy=True)
    homolog_aa = np.full((MAX_HOMOLOGS, crop_len), UNKNOWN_OR_GAP_AA_U8, dtype=np.uint8)
    homolog_valid = np.zeros(MAX_HOMOLOGS, dtype=np.bool_)
    if sample.homolog_aa_u8 is not None and sample.homolog_aa_u8.shape[0] > 0:
        n_h = min(int(sample.homolog_aa_u8.shape[0]), MAX_HOMOLOGS)
        homolog_aa[:n_h] = sample.homolog_aa_u8[:n_h, sl]
        homolog_valid[:n_h] = True

    aux_site_flags = np.array(sample.aux_site_flags_u16[sl], dtype=np.uint16, copy=True)
    # Preserve non-finite sentinels so `losses.py` `torch.isfinite(...)` masks remain authoritative (`INV-VEP-AUX-MASK-1`).
    aux_cont = sample.aux_cont_f16[sl].astype(np.float32)
    if sample.deep_aa_target_f16 is not None:
        deep_aa = np.nan_to_num(sample.deep_aa_target_f16[sl].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        deep_aa = np.clip(deep_aa, 0.0, 1.0)
        deep_sum = deep_aa.sum(axis=-1)
        deep_valid = (
            ((aux_flags & int(AuxPresenceFlags.HAS_MSA)) != 0)
            & ((aux_site_flags & int(ResidueAuxBits.HAS_MSA_COL)) != 0)
            & (deep_sum > 0.5)
        )
        # Re-normalize valid simplex targets to exact 1.0 in fp32
        deep_aa = np.where(deep_valid[:, None], deep_aa / np.maximum(deep_sum[:, None], 1.0e-8), 0.0).astype(np.float32)
    else:
        deep_aa = np.zeros((crop_len, NUM_AA_CHANNELS), dtype=np.float32)
        deep_valid = np.zeros(crop_len, dtype=np.bool_)

    if sample.pvtopo_posteriors_f16 is not None:
        pvtopo = np.nan_to_num(sample.pvtopo_posteriors_f16[sl].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        pvtopo = np.clip(pvtopo, 0.0, 1.0)
        pv_sum = pvtopo.sum(axis=-1, keepdims=True)
        pvtopo = np.where(pv_sum > 0.5, pvtopo / np.maximum(pv_sum, 1.0e-8), 0.0).astype(np.float32)
    else:
        pvtopo = np.zeros((crop_len, NUM_PVTOPO_STATES), dtype=np.float32)

    if sample.phylo_kingdom_rate_f16 is not None:
        krate = sample.phylo_kingdom_rate_f16[sl].astype(np.float32)
    else:
        krate = np.zeros((crop_len, NUM_KINGDOM_RATE_CHANNELS), dtype=np.float32)

    # Strictly target-only FULL-tier t_jet conservation score (NEVER fed into encoder inputs!)
    deep_t_jet = np.zeros(crop_len, dtype=np.float32)
    if (aux_flags & int(AuxPresenceFlags.HAS_MSA)) != 0:
        full_scalars = sample.tier_scalars_f16(MsaDepthTier.FULL)
        if full_scalars is not None:
            raw_tjet = full_scalars[sl, 0].astype(np.float32)
            has_msa_col = (aux_site_flags & int(ResidueAuxBits.HAS_MSA_COL)) != 0
            tjet_valid = has_msa_col & np.isfinite(raw_tjet)
            safe_tjet = np.where(tjet_valid, raw_tjet, 0.0)
            deep_t_jet = np.clip(safe_tjet, 0.0, 1.0).astype(np.float32)

    return CompactSampleRecord(
        accession=sample.accession,
        stratum=stratum,
        regime=regime,
        has_3d_avail=has_3d_avail,
        has_msa_avail=has_msa_avail,
        aux_flags=aux_flags,
        seq_len=crop_len,
        base_node_feat=base_node,
        coord_n_ca_c_o=coords,
        coord_mask=coord_mask,
        nbr_idx=nbr_idx,
        edge_mask=edge_mask,
        has_3d_edge=has_3d_edge,
        rev_edge_slot=rev_edge_slot,
        apc_mi_val=apc_mi_val,
        aa_u8=aa_u8,
        homolog_aa_u8=homolog_aa,
        homolog_valid=homolog_valid,
        deep_aa_target=deep_aa,
        deep_msa_valid=deep_valid,
        aux_site_flags=aux_site_flags,
        aux_cont=aux_cont,
        pvtopo_target=pvtopo,
        phylo_kingdom_rate=krate,
        msa_col_masked=msa_col_masked,
        is_superres_tier=is_superres_tier,
        deep_t_jet=deep_t_jet,
    )


# ---------------------------------------------------------------------------
# Pure-NumPy Exact fp32 On-Device Geometry (25-pair RBFs, SE(3) Frames, Torsions)
# ---------------------------------------------------------------------------


def _dihedral_sin_cos_numpy(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes smooth fp32 `(sin, cos)` of dihedral angle defined by 4 points `[..., 3]`."""
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1_norm = np.sqrt(np.sum(b1 * b1, axis=-1, keepdims=True) + _FRAME_EPS)
    b1_unit = b1 / b1_norm
    v = b0 - np.sum(b0 * b1_unit, axis=-1, keepdims=True) * b1_unit
    w = b2 - np.sum(b2 * b1_unit, axis=-1, keepdims=True) * b1_unit
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1_unit, v) * w, axis=-1)
    norm = np.sqrt(x * x + y * y + _FRAME_EPS)
    return (y / norm).astype(np.float32), (x / norm).astype(np.float32)


def compute_geom_features_numpy(
    coord_n_ca_c_o: np.ndarray,  # [L, 4, 3] float32
    coord_mask: np.ndarray,  # [L] bool
    nbr_idx: np.ndarray,  # [L, K] int32
    edge_mask: np.ndarray,  # [L, K] bool
    has_3d_edge: np.ndarray,  # [L, K] bool
    rev_edge_slot: np.ndarray,  # [L, K] int16
    apc_mi_val: np.ndarray,  # [L, K] float32
    *,
    num_rbf: int = VEP_DEFAULT_NUM_RBF,
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact fp32 pure-NumPy geometry builder returning `(torsions[L, 9], edge_in[L, K, E])`."""
    seq_len, k = nbr_idx.shape
    cm = np.asarray(coord_mask, dtype=np.bool_)
    coords = np.where(cm[:, None, None], np.asarray(coord_n_ca_c_o, dtype=np.float32), 0.0)
    n_xyz = coords[:, 0, :]
    ca_xyz = coords[:, 1, :]
    c_xyz = coords[:, 2, :]
    o_xyz = coords[:, 3, :]

    # Virtual C_beta matching `pvault_3d::mpnn::features::dauparas_virtual_cb`
    b = ca_xyz - n_xyz
    c = c_xyz - ca_xyz
    a = np.cross(b, c)
    cb_xyz = (
        np.float32(-0.582_734_3) * a
        + np.float32(0.568_028_3) * b
        + np.float32(-0.540_674_7) * c
        + ca_xyz
    )
    atoms5 = np.stack([n_xyz, ca_xyz, c_xyz, o_xyz, cb_xyz], axis=1)  # [L, 5, 3]

    # Backbone torsions (phi, psi, omega): [L, 9] = [sin_phi, cos_phi, sin_psi, cos_psi, sin_omg, cos_omg, m_phi, m_psi, m_omg]
    torsions = np.zeros((seq_len, 9), dtype=np.float32)
    if seq_len >= 2:
        pair_m = cm[:-1] & cm[1:]
        # phi_i for i in 1..L-1: C_{i-1}, N_i, CA_i, C_i
        s_phi, c_phi = _dihedral_sin_cos_numpy(c_xyz[:-1], n_xyz[1:], ca_xyz[1:], c_xyz[1:])
        m_phi = pair_m.astype(np.float32)
        torsions[1:, 0] = s_phi * m_phi
        torsions[1:, 1] = c_phi * m_phi
        torsions[1:, 6] = m_phi

        # psi_i for i in 0..L-2: N_i, CA_i, C_i, N_{i+1}
        s_psi, c_psi = _dihedral_sin_cos_numpy(n_xyz[:-1], ca_xyz[:-1], c_xyz[:-1], n_xyz[1:])
        m_psi = pair_m.astype(np.float32)
        torsions[:-1, 2] = s_psi * m_psi
        torsions[:-1, 3] = c_psi * m_psi
        torsions[:-1, 7] = m_psi

        # omega_i for i in 1..L-1: CA_{i-1}, C_{i-1}, N_i, CA_i
        s_omg, c_omg = _dihedral_sin_cos_numpy(ca_xyz[:-1], c_xyz[:-1], n_xyz[1:], ca_xyz[1:])
        m_omg = pair_m.astype(np.float32)
        torsions[1:, 4] = s_omg * m_omg
        torsions[1:, 5] = c_omg * m_omg
        torsions[1:, 8] = m_omg

    # Local SE(3) residue frame R_i = [e1, e2, e3] as columns [L, 3, 3]
    u1 = c_xyz - ca_xyz
    e1 = u1 / np.sqrt(np.sum(u1 * u1, axis=-1, keepdims=True) + _FRAME_EPS)
    u2 = n_xyz - ca_xyz
    v2 = u2 - np.sum(u2 * e1, axis=-1, keepdims=True) * e1
    e2 = v2 / np.sqrt(np.sum(v2 * v2, axis=-1, keepdims=True) + _FRAME_EPS)
    e3 = np.cross(e1, e2)
    frames = np.stack([e1, e2, e3], axis=-1).astype(np.float32)  # [L, 3, 3]
    frames = np.where(cm[:, None, None], frames, 0.0)

    safe_j = np.where(edge_mask, nbr_idx, 0)
    h3d_f = has_3d_edge.astype(np.float32)
    em_f = edge_mask.astype(np.float32)

    # 25-pair Gaussian RBFs [L, K, 25 * num_rbf]
    atoms_i = atoms5[:, _PAIR_25_SRC_NP, :][:, None, :, :]  # [L, 1, 25, 3]
    atoms_j = atoms5[safe_j][:, :, _PAIR_25_DST_NP, :]  # [L, K, 25, 3]
    diff = atoms_i - atoms_j
    dists = np.sqrt(np.sum(diff * diff, axis=-1, dtype=np.float32) + np.float32(_FRAME_EPS))  # [L, K, 25]

    d_mu = np.linspace(VEP_RBF_D_MIN, VEP_RBF_D_MAX, num_rbf, dtype=np.float32)
    d_sigma = np.float32((VEP_RBF_D_MAX - VEP_RBF_D_MIN) / float(num_rbf))
    rbf = np.exp(-(((dists[..., None] - d_mu[None, None, None, :]) / d_sigma) ** 2)).astype(np.float32)
    rbf = (rbf.reshape(seq_len, k, 25 * num_rbf)) * h3d_f[:, :, None]

    # SE(3) relative direction & rotation [L, K, 15]
    d_ca = ca_xyz[safe_j] - ca_xyz[:, None, :]
    d_ca_unit = d_ca / np.sqrt(np.sum(d_ca * d_ca, axis=-1, keepdims=True) + _FRAME_EPS)
    dir_ca = np.einsum("lij,lki->lkj", frames, d_ca_unit)  # R_i^T @ d_ca_unit

    d_cb = cb_xyz[safe_j] - ca_xyz[:, None, :]
    d_cb_unit = d_cb / np.sqrt(np.sum(d_cb * d_cb, axis=-1, keepdims=True) + _FRAME_EPS)
    dir_cb = np.einsum("lij,lki->lkj", frames, d_cb_unit)

    rel_rot = np.einsum("lai,lkaj->lkij", frames, frames[safe_j]).reshape(seq_len, k, 9)
    se3_feat = np.concatenate([dir_ca, dir_cb, rel_rot], axis=-1).astype(np.float32) * h3d_f[:, :, None]

    # Relative sequence separation one-hot [L, K, 2 * max_rel_pos + 1]
    n_pos_bins = 2 * max_rel_pos + 1
    rel_pos = np.clip(safe_j - np.arange(seq_len, dtype=np.int32)[:, None], -max_rel_pos, max_rel_pos) + max_rel_pos
    rel_onehot = np.zeros((seq_len, k, n_pos_bins), dtype=np.float32)
    ii, kk = np.meshgrid(np.arange(seq_len), np.arange(k), indexing="ij")
    rel_onehot[ii, kk, rel_pos] = em_f

    # 4 edge scalars: apc_mi_val, has_apc_mi, has_3d_edge, is_reciprocal
    apc_clean = np.where(edge_mask, apc_mi_val.astype(np.float32), 0.0)
    has_apc = ((apc_clean > 0.0) & edge_mask).astype(np.float32)
    is_recip = ((rev_edge_slot >= 0) & edge_mask).astype(np.float32)
    scalars = np.stack([apc_clean, has_apc, h3d_f, is_recip], axis=-1).astype(np.float32)

    edge_in = np.concatenate([rbf, se3_feat, rel_onehot, scalars], axis=-1).astype(np.float32)
    return torsions, edge_in


# ---------------------------------------------------------------------------
# On-Device fp32 PyTorch Geometry Mirror (called lazily inside model.py)
# ---------------------------------------------------------------------------


def _dihedral_sin_cos_torch(p0: Any, p1: Any, p2: Any, p3: Any) -> tuple[Any, Any]:
    import torch

    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1_unit = b1 / torch.sqrt((b1 * b1).sum(dim=-1, keepdim=True) + _FRAME_EPS)
    v = b0 - (b0 * b1_unit).sum(dim=-1, keepdim=True) * b1_unit
    w = b2 - (b2 * b1_unit).sum(dim=-1, keepdim=True) * b1_unit
    x = (v * w).sum(dim=-1)
    y = (torch.linalg.cross(b1_unit, v, dim=-1) * w).sum(dim=-1)
    norm = torch.sqrt(x * x + y * y + _FRAME_EPS)
    return y / norm, x / norm


def compute_geom_features_torch(
    coord_n_ca_c_o: Any,  # [B, L, 4, 3]
    coord_mask: Any,  # [B, L] bool
    nbr_idx: Any,  # [B, L, K] long
    edge_mask: Any,  # [B, L, K] bool
    has_3d_edge: Any,  # [B, L, K] bool
    rev_edge_slot: Any,  # [B, L, K] long
    apc_mi_val: Any,  # [B, L, K] float32
    *,
    num_rbf: int = VEP_DEFAULT_NUM_RBF,
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
    pair_src_atoms: Any = None,
    pair_dst_atoms: Any = None,
    rbf_mu: Any = None,
) -> tuple[Any, Any]:
    """Exact fp32 PyTorch on-device geometry matching `compute_geom_features_numpy` (< 1e-6)."""
    import torch
    import torch.nn.functional as F

    device = coord_n_ca_c_o.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        bsz, seq_len, k = nbr_idx.shape
        cm = coord_mask.to(torch.bool)
        coords = torch.where(cm[:, :, None, None], coord_n_ca_c_o.to(torch.float32), torch.zeros((), device=device, dtype=torch.float32))
        n_xyz = coords[:, :, 0, :]
        ca_xyz = coords[:, :, 1, :]
        c_xyz = coords[:, :, 2, :]
        o_xyz = coords[:, :, 3, :]

        b = ca_xyz - n_xyz
        c = c_xyz - ca_xyz
        a = torch.linalg.cross(b, c, dim=-1)
        cb_xyz = -0.582_734_3 * a + 0.568_028_3 * b - 0.540_674_7 * c + ca_xyz
        atoms5 = torch.stack([n_xyz, ca_xyz, c_xyz, o_xyz, cb_xyz], dim=2)  # [B, L, 5, 3]

        torsions = torch.zeros((bsz, seq_len, 9), device=device, dtype=torch.float32)
        if seq_len >= 2:
            pair_m = (cm[:, :-1] & cm[:, 1:]).to(torch.float32)
            s_phi, c_phi = _dihedral_sin_cos_torch(c_xyz[:, :-1], n_xyz[:, 1:], ca_xyz[:, 1:], c_xyz[:, 1:])
            torsions[:, 1:, 0] = s_phi * pair_m
            torsions[:, 1:, 1] = c_phi * pair_m
            torsions[:, 1:, 6] = pair_m

            s_psi, c_psi = _dihedral_sin_cos_torch(n_xyz[:, :-1], ca_xyz[:, :-1], c_xyz[:, :-1], n_xyz[:, 1:])
            torsions[:, :-1, 2] = s_psi * pair_m
            torsions[:, :-1, 3] = c_psi * pair_m
            torsions[:, :-1, 7] = pair_m

            s_omg, c_omg = _dihedral_sin_cos_torch(ca_xyz[:, :-1], c_xyz[:, :-1], n_xyz[:, 1:], ca_xyz[:, 1:])
            torsions[:, 1:, 4] = s_omg * pair_m
            torsions[:, 1:, 5] = c_omg * pair_m
            torsions[:, 1:, 8] = pair_m

        u1 = c_xyz - ca_xyz
        e1 = u1 / torch.sqrt((u1 * u1).sum(dim=-1, keepdim=True) + _FRAME_EPS)
        u2 = n_xyz - ca_xyz
        v2 = u2 - (u2 * e1).sum(dim=-1, keepdim=True) * e1
        e2 = v2 / torch.sqrt((v2 * v2).sum(dim=-1, keepdim=True) + _FRAME_EPS)
        e3 = torch.linalg.cross(e1, e2, dim=-1)
        frames = torch.stack([e1, e2, e3], dim=-1)  # [B, L, 3, 3]
        frames = torch.where(cm[:, :, None, None], frames, torch.zeros((), device=device, dtype=torch.float32))

        safe_j = torch.where(edge_mask, nbr_idx.to(torch.long), torch.zeros_like(nbr_idx, dtype=torch.long))
        b_idx = torch.arange(bsz, device=device, dtype=torch.long)[:, None, None]
        h3d_f = has_3d_edge.to(torch.float32)
        em_f = edge_mask.to(torch.float32)

        src_atoms = (
            pair_src_atoms
            if pair_src_atoms is not None
            else torch.tensor(PAIR_25_SRC_ATOM, device=device, dtype=torch.long)
        )
        dst_atoms = (
            pair_dst_atoms
            if pair_dst_atoms is not None
            else torch.tensor(PAIR_25_DST_ATOM, device=device, dtype=torch.long)
        )
        atoms_i = atoms5[:, :, src_atoms, :].unsqueeze(2)  # [B, L, 1, 25, 3]
        atoms_j_all = atoms5[b_idx, safe_j]  # [B, L, K, 5, 3]
        atoms_j = atoms_j_all[:, :, :, dst_atoms, :]  # [B, L, K, 25, 3]
        diff = atoms_i - atoms_j
        dists = torch.sqrt((diff * diff).sum(dim=-1) + _FRAME_EPS)  # [B, L, K, 25]

        d_mu = (
            rbf_mu
            if rbf_mu is not None
            else torch.linspace(VEP_RBF_D_MIN, VEP_RBF_D_MAX, num_rbf, device=device, dtype=torch.float32)
        )
        d_sigma = (VEP_RBF_D_MAX - VEP_RBF_D_MIN) / float(num_rbf)
        rbf = torch.exp(-(((dists.unsqueeze(-1) - d_mu) / d_sigma) ** 2))
        rbf = rbf.reshape(bsz, seq_len, k, 25 * num_rbf) * h3d_f.unsqueeze(-1)

        ca_j = ca_xyz[b_idx, safe_j]
        d_ca = ca_j - ca_xyz.unsqueeze(2)
        d_ca_unit = d_ca / torch.sqrt((d_ca * d_ca).sum(dim=-1, keepdim=True) + _FRAME_EPS)
        dir_ca = torch.einsum("blij,blki->blkj", frames, d_ca_unit)

        cb_j = cb_xyz[b_idx, safe_j]
        d_cb = cb_j - ca_xyz.unsqueeze(2)
        d_cb_unit = d_cb / torch.sqrt((d_cb * d_cb).sum(dim=-1, keepdim=True) + _FRAME_EPS)
        dir_cb = torch.einsum("blij,blki->blkj", frames, d_cb_unit)

        frames_j = frames[b_idx, safe_j]  # [B, L, K, 3, 3]
        rel_rot = torch.einsum("blai,blkaj->blkij", frames, frames_j).reshape(bsz, seq_len, k, 9)
        se3_feat = torch.cat([dir_ca, dir_cb, rel_rot], dim=-1) * h3d_f.unsqueeze(-1)

        n_pos_bins = 2 * max_rel_pos + 1
        pos_i = torch.arange(seq_len, device=device, dtype=torch.long)[None, :, None]
        rel_pos = (safe_j - pos_i).clamp(-max_rel_pos, max_rel_pos) + max_rel_pos
        rel_onehot = F.one_hot(rel_pos, num_classes=n_pos_bins).to(torch.float32) * em_f.unsqueeze(-1)

        apc_clean = torch.where(edge_mask, apc_mi_val.to(torch.float32), torch.zeros((), device=device, dtype=torch.float32))
        has_apc = ((apc_clean > 0.0) & edge_mask).to(torch.float32)
        is_recip = ((rev_edge_slot >= 0) & edge_mask).to(torch.float32)
        scalars = torch.stack([apc_clean, has_apc, h3d_f, is_recip], dim=-1)

        edge_in = torch.cat([rbf, se3_feat, rel_onehot, scalars], dim=-1)
        return torsions, edge_in


# ---------------------------------------------------------------------------
# Picklable Lazy Per-Worker Corpus Index & Strict Padded Token-Budget Sampler
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SampleIndexMeta:
    """Picklable lightweight metadata for one record inside a PVVSHD01 corpus."""

    shard_idx: int
    record_idx: int
    seq_len: int
    stratum: int
    fold_id: int
    has_3d: bool
    has_msa: bool


def scan_corpus_metadata(
    shard_dir: str | Path,
    *,
    folds: set[int] | None = None,
    max_samples: int | None = None,
    verify_checksums: bool = False,
) -> tuple[tuple[str, ...], list[SampleIndexMeta]]:
    """Reads only lightweight record headers once and closes mmaps cleanly (picklable)."""
    root = Path(shard_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    shard_files = tuple(str(entry["filename"]) for entry in manifest["shards"])
    metas: list[SampleIndexMeta] = []

    for s_idx, fname in enumerate(shard_files):
        with PvvshdShard(root / fname, verify_checksums=verify_checksums) as shard:
            n_rec = len(shard)
            fold_list = shard.records["fold_id"].tolist()
            len_list = shard.records["seq_len"].tolist()
            stratum_list = shard.records["stratum"].tolist()
            flags_list = shard.records["aux_flags"].tolist()
        for r_idx in range(n_rec):
            f_val = int(fold_list[r_idx])
            if folds is not None and f_val not in folds:
                continue
            fl = int(flags_list[r_idx])
            metas.append(
                SampleIndexMeta(
                    shard_idx=s_idx,
                    record_idx=r_idx,
                    seq_len=int(len_list[r_idx]),
                    stratum=int(stratum_list[r_idx]),
                    fold_id=f_val,
                    has_3d=(fl & int(AuxPresenceFlags.HAS_3D_COORDS)) != 0,
                    has_msa=(fl & int(AuxPresenceFlags.HAS_MSA)) != 0,
                )
            )
            if max_samples is not None and len(metas) >= max_samples:
                return shard_files, metas
    return shard_files, metas


class LazyWorkerShardCache:
    """Per-process read-only shard mmap cache opened lazily inside each DataLoader worker."""

    def __init__(self, shard_dir: str | Path, shard_files: tuple[str, ...]) -> None:
        self._shard_dir = Path(shard_dir)
        self._shard_files = shard_files
        self._open_shards: dict[int, PvvshdShard] = {}
        weakref.finalize(self, _close_shards_dict, self._open_shards)
        atexit.register(self.close)

    def get_shard(self, shard_idx: int) -> PvvshdShard:
        shard = self._open_shards.get(shard_idx)
        if shard is None:
            shard = PvvshdShard(self._shard_dir / self._shard_files[shard_idx], verify_checksums=False)
            self._open_shards[shard_idx] = shard
        return shard

    def close(self) -> None:
        _close_shards_dict(self._open_shards)


def _close_shards_dict(shards: dict[int, PvvshdShard]) -> None:
    for s in list(shards.values()):
        try:
            s.close()
        except Exception:
            pass
    shards.clear()


class EpochSampleIndex(NamedTuple):
    """Immutable sampler-to-worker request carrying `(sample_idx, epoch, forced_regime)`.

    Eliminates stale-epoch bugs under `DataLoader(..., persistent_workers=True)` without
    shared-memory FDs or cross-process races, while staying 100% stdlib/zero-PyTorch.
    """

    sample_idx: int
    epoch: int
    forced_regime: int | None = None


class TokenBudgetBatchSampler:
    """Length-bucketed dynamic batch sampler enforcing strict padded `B * L_max <= max_tokens`."""

    def __init__(
        self,
        metas: list[SampleIndexMeta],
        *,
        max_tokens: int,
        max_batch_size: int = 32,
        max_effective_len: int | None = None,
        stratum_weights: StratumWeightsConfig | None = None,
        shuffle: bool = True,
        seed: int = 42,
        bucket_jitter: float = 0.05,
        include_epoch: bool = False,
        forced_regime: ModalityRegime | None = None,
    ) -> None:
        self.metas = metas
        self.max_tokens = int(max_tokens)
        self.max_batch_size = int(max_batch_size)
        self.max_effective_len = max_effective_len
        self.stratum_weights = stratum_weights
        self.shuffle = shuffle
        self.seed = int(seed)
        self.bucket_jitter = float(bucket_jitter)
        self.include_epoch = bool(include_epoch)
        self._forced_regime: ModalityRegime | None = forced_regime
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def set_forced_regime(self, regime: ModalityRegime | None) -> None:
        self._forced_regime = regime

    def _effective_len(self, meta: SampleIndexMeta) -> int:
        if self.max_effective_len is not None:
            return min(meta.seq_len, self.max_effective_len)
        return meta.seq_len

    def build_batches(self) -> list[list[int]]:
        n = len(self.metas)
        if n == 0:
            return []

        rng = np.random.Generator(np.random.PCG64(self.seed + 1_000_003 * self._epoch))
        if self.shuffle and self.stratum_weights is not None:
            w = np.array([self.stratum_weights.weight_for(m.stratum) for m in self.metas], dtype=np.float64)
            w /= w.sum()
            selected = rng.choice(n, size=n, replace=True, p=w).tolist()
        else:
            selected = list(range(n))

        # Length-bucketed sorting with small multiplicative jitter during training
        if self.shuffle and self.bucket_jitter > 0.0:
            jitter = rng.uniform(1.0 - self.bucket_jitter, 1.0 + self.bucket_jitter, size=len(selected))
            keys = [self._effective_len(self.metas[idx]) * float(j) for idx, j in zip(selected, jitter)]
            order = np.argsort(keys)
            ordered = [selected[int(i)] for i in order]
        else:
            ordered = sorted(selected, key=lambda idx: (self._effective_len(self.metas[idx]), idx))

        # Pack batches enforcing strict padded budget `B * L_max <= max_tokens`
        batches: list[list[int]] = []
        cur: list[int] = []
        cur_max_len = 0
        for idx in ordered:
            l_eff = self._effective_len(self.metas[idx])
            cand_max = max(cur_max_len, l_eff)
            cand_size = len(cur) + 1
            if cur and (cand_size > self.max_batch_size or cand_size * cand_max > self.max_tokens):
                batches.append(cur)
                cur = [idx]
                cur_max_len = l_eff
            else:
                cur.append(idx)
                cur_max_len = cand_max
        if cur:
            batches.append(cur)

        if self.shuffle:
            perm = rng.permutation(len(batches))
            batches = [batches[int(i)] for i in perm]
        return batches

    def __iter__(self) -> Iterator[list[Any]]:
        batches = self.build_batches()
        if self.include_epoch or self._forced_regime is not None:
            ep = self._epoch
            reg_val = int(self._forced_regime) if self._forced_regime is not None else None
            for batch in batches:
                yield [EpochSampleIndex(idx, ep, reg_val) for idx in batch]
        else:
            yield from batches

    def __len__(self) -> int:
        return len(self.build_batches())


class VepShardTorchDataset:
    """Picklable PyTorch-compatible Dataset using lazy per-worker read-only shard mmaps."""

    def __init__(
        self,
        shard_dir: str | Path,
        shard_files: tuple[str, ...],
        metas: list[SampleIndexMeta],
        *,
        is_training: bool,
        forced_regime: ModalityRegime | None = None,
        graph_cfg: DualGraphConfig = DualGraphConfig(),
        dropout_cfg: ModalityDropoutConfig = ModalityDropoutConfig(),
        base_seed: int = 42,
        eval_msa_col_mask_prob: float = 0.0,
    ) -> None:
        if not math.isfinite(eval_msa_col_mask_prob) or not (0.0 <= eval_msa_col_mask_prob < 1.0):
            raise ValueError(
                f"eval_msa_col_mask_prob must be finite in [0, 1), got {eval_msa_col_mask_prob!r}"
            )
        self.shard_dir = str(Path(shard_dir))
        self.shard_files = shard_files
        self.metas = metas
        self.is_training = is_training
        self.forced_regime = forced_regime
        self.graph_cfg = graph_cfg
        self.dropout_cfg = dropout_cfg
        self.base_seed = int(base_seed)
        self.eval_msa_col_mask_prob = float(eval_msa_col_mask_prob)
        self.epoch = 0
        self._cache: LazyWorkerShardCache | None = None

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _get_cache(self) -> LazyWorkerShardCache:
        if self._cache is None:
            self._cache = LazyWorkerShardCache(self.shard_dir, self.shard_files)
        return self._cache

    def close(self) -> None:
        if self._cache is not None:
            self._cache.close()
            self._cache = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_cache"] = None
        return state

    def __len__(self) -> int:
        return len(self.metas)

    def __getitem__(self, item: int | EpochSampleIndex | tuple[int, ...]) -> CompactSampleRecord:
        if isinstance(item, EpochSampleIndex):
            idx = item.sample_idx
            epoch = item.epoch
            forced_regime = ModalityRegime(item.forced_regime) if item.forced_regime is not None else self.forced_regime
        elif isinstance(item, tuple):
            idx = int(item[0])
            epoch = int(item[1]) if len(item) >= 2 else self.epoch
            forced_regime = (
                ModalityRegime(int(item[2]))
                if (len(item) >= 3 and item[2] is not None)
                else self.forced_regime
            )
        else:
            idx = int(item)
            epoch = self.epoch
            forced_regime = self.forced_regime

        meta = self.metas[idx]
        shard = self._get_cache().get_shard(meta.shard_idx)
        sample = shard.sample(meta.record_idx)
        if self.is_training:
            rng: np.random.Generator | None = make_sample_rng(self.base_seed, epoch, idx)
        elif self.eval_msa_col_mask_prob > 0.0:
            rng = make_sample_rng(self.base_seed, 0, idx)
        else:
            rng = None
        return build_compact_sample_numpy(
            sample,
            is_training=self.is_training,
            forced_regime=forced_regime,
            graph_cfg=self.graph_cfg,
            dropout_cfg=self.dropout_cfg,
            rng=rng,
            eval_msa_col_mask_prob=self.eval_msa_col_mask_prob,
        )


def collate_vep_batch(items: list[CompactSampleRecord]) -> dict[str, Any]:
    """Collates compact CPU-emitted samples into contiguous padded PyTorch tensors."""
    import torch

    bsz = len(items)
    if bsz == 0:
        raise ValueError("Cannot collate empty VEP batch")
    l_max = max(item.seq_len for item in items)
    k = items[0].nbr_idx.shape[1]

    base_node = np.zeros((bsz, l_max, VEP_BASE_NODE_DIM), dtype=np.float32)
    coords = np.zeros((bsz, l_max, 4, 3), dtype=np.float32)
    coord_mask = np.zeros((bsz, l_max), dtype=np.bool_)
    res_mask = np.zeros((bsz, l_max), dtype=np.bool_)
    nbr_idx = np.zeros((bsz, l_max, k), dtype=np.int64)
    edge_mask = np.zeros((bsz, l_max, k), dtype=np.bool_)
    has_3d_edge = np.zeros((bsz, l_max, k), dtype=np.bool_)
    rev_edge_slot = np.full((bsz, l_max, k), -1, dtype=np.int64)
    apc_mi_val = np.zeros((bsz, l_max, k), dtype=np.float32)

    aa_u8 = np.full((bsz, l_max), UNKNOWN_OR_GAP_AA_U8, dtype=np.int64)
    homolog_aa = np.full((bsz, MAX_HOMOLOGS, l_max), UNKNOWN_OR_GAP_AA_U8, dtype=np.int64)
    homolog_valid = np.zeros((bsz, MAX_HOMOLOGS), dtype=np.bool_)
    deep_aa = np.zeros((bsz, l_max, NUM_AA_CHANNELS), dtype=np.float32)
    deep_msa_valid = np.zeros((bsz, l_max), dtype=np.bool_)
    aux_site_flags = np.zeros((bsz, l_max), dtype=np.int32)
    aux_cont = np.zeros((bsz, l_max, NUM_AUX_CONT_CHANNELS), dtype=np.float32)
    pvtopo_target = np.zeros((bsz, l_max, NUM_PVTOPO_STATES), dtype=np.float32)
    phylo_krate = np.zeros((bsz, l_max, NUM_KINGDOM_RATE_CHANNELS), dtype=np.float32)
    msa_col_masked = np.zeros((bsz, l_max), dtype=np.bool_)
    is_superres_tier = np.zeros(bsz, dtype=np.bool_)
    deep_t_jet = np.zeros((bsz, l_max), dtype=np.float32)

    regimes = np.zeros(bsz, dtype=np.int64)
    aux_flags = np.zeros(bsz, dtype=np.int64)
    strata = np.zeros(bsz, dtype=np.int64)
    lengths = np.zeros(bsz, dtype=np.int64)
    has_3d_avail = np.zeros(bsz, dtype=np.bool_)
    has_msa_avail = np.zeros(bsz, dtype=np.bool_)
    accessions: list[str] = []

    for b, it in enumerate(items):
        l = it.seq_len
        base_node[b, :l] = it.base_node_feat
        coords[b, :l] = it.coord_n_ca_c_o
        coord_mask[b, :l] = it.coord_mask
        res_mask[b, :l] = True
        nbr_idx[b, :l] = it.nbr_idx
        edge_mask[b, :l] = it.edge_mask
        has_3d_edge[b, :l] = it.has_3d_edge
        rev_edge_slot[b, :l] = it.rev_edge_slot
        apc_mi_val[b, :l] = it.apc_mi_val

        aa_u8[b, :l] = it.aa_u8
        homolog_aa[b, :, :l] = it.homolog_aa_u8
        homolog_valid[b] = it.homolog_valid
        deep_aa[b, :l] = it.deep_aa_target
        deep_msa_valid[b, :l] = it.deep_msa_valid
        aux_site_flags[b, :l] = it.aux_site_flags.astype(np.int32)
        aux_cont[b, :l] = it.aux_cont
        pvtopo_target[b, :l] = it.pvtopo_target
        phylo_krate[b, :l] = it.phylo_kingdom_rate
        msa_col_masked[b, :l] = it.msa_col_masked[:l]
        is_superres_tier[b] = it.is_superres_tier
        deep_t_jet[b, :l] = it.deep_t_jet[:l]

        regimes[b] = int(it.regime)
        aux_flags[b] = int(it.aux_flags)
        strata[b] = int(it.stratum)
        lengths[b] = l
        has_3d_avail[b] = it.has_3d_avail
        has_msa_avail[b] = it.has_msa_avail
        accessions.append(it.accession)

    return {
        "accessions": accessions,
        "lengths": torch.from_numpy(lengths),
        "strata": torch.from_numpy(strata),
        "regimes": torch.from_numpy(regimes),
        "aux_flags": torch.from_numpy(aux_flags),
        "has_3d_avail": torch.from_numpy(has_3d_avail),
        "has_msa_avail": torch.from_numpy(has_msa_avail),
        "res_mask": torch.from_numpy(res_mask),
        "base_node_feat": torch.from_numpy(base_node),
        "coord_n_ca_c_o": torch.from_numpy(coords),
        "coord_mask": torch.from_numpy(coord_mask),
        "nbr_idx": torch.from_numpy(nbr_idx),
        "edge_mask": torch.from_numpy(edge_mask),
        "has_3d_edge": torch.from_numpy(has_3d_edge),
        "rev_edge_slot": torch.from_numpy(rev_edge_slot),
        "apc_mi_val": torch.from_numpy(apc_mi_val),
        "aa_u8": torch.from_numpy(aa_u8),
        "homolog_aa_u8": torch.from_numpy(homolog_aa),
        "homolog_valid": torch.from_numpy(homolog_valid),
        "deep_aa_target": torch.from_numpy(deep_aa),
        "deep_msa_valid": torch.from_numpy(deep_msa_valid),
        "aux_site_flags": torch.from_numpy(aux_site_flags),
        "aux_cont": torch.from_numpy(aux_cont),
        "pvtopo_target": torch.from_numpy(pvtopo_target),
        "phylo_kingdom_rate": torch.from_numpy(phylo_krate),
        "msa_col_masked": torch.from_numpy(msa_col_masked),
        "is_superres_tier": torch.from_numpy(is_superres_tier),
        "deep_t_jet": torch.from_numpy(deep_t_jet),
    }


# ---------------------------------------------------------------------------
# PVVEP07 EvoTowerV5 4D WT-Free GaussDCA Edge Coupling Scalars (Zero Torch)
# ---------------------------------------------------------------------------


def compute_gauss_dca_j_edge_stats_single_numpy(j_block: np.ndarray) -> np.ndarray:
    """Computes 4 strictly WT-free, AA-permutation-invariant, transpose-invariant edge statistics
    from a double-centered `20x20` `GaussDCA` coupling block (`INV-V70-EVOV5-GDCA-EDGE-1`).

    Accumulates strictly in fp64 matching Rust `kernel_v2.rs::compute_gauss_dca_j_edge_stats`:
        s0 = 1.0 (matched GaussDCA J block present)
        s1 = clamp(ln(1 + F) / 2.0, 0.0, 4.0)   where F = sqrt(sum J_ab^2)
        s2 = clamp(max(|J_ab|) / F, 0.0, 1.0)   if F > 1e-6 else 0.0
        s3 = clamp(sum(max(J_ab, 0)^2) / F^2, 0.0, 1.0)  if F > 1e-6 else 0.0
    """
    arr = np.asarray(j_block, dtype=np.float64).reshape(-1)
    if arr.size != NUM_AA_CHANNELS * NUM_AA_CHANNELS:
        raise ValueError(
            f"GaussDCA J block must have {NUM_AA_CHANNELS * NUM_AA_CHANNELS} elements, got {arr.size}"
        )
    fin = np.isfinite(arr)
    vals = np.where(fin, arr, 0.0)
    sq = vals * vals
    sum_sq = float(sq.sum())
    pos_sq = float(np.where(vals > 0.0, sq, 0.0).sum())
    max_abs = float(np.abs(vals).max()) if vals.size > 0 else 0.0
    frob = math.sqrt(sum_sq)
    s0 = np.float32(1.0)
    s1 = np.float32(min(max(math.log1p(frob) * 0.5, 0.0), 4.0))
    if frob > 1.0e-6:
        s2 = np.float32(min(max(max_abs / frob, 0.0), 1.0))
        s3 = np.float32(min(max(pos_sq / sum_sq, 0.0), 1.0))
    else:
        s2 = np.float32(0.0)
        s3 = np.float32(0.0)
    return np.array([s0, s1, s2, s3], dtype=np.float32)


def compute_gauss_dca_j_edge_stats_batch_numpy(j_blocks: np.ndarray) -> np.ndarray:
    """Vectorized fp64 batch computation of 4D `GaussDCA` edge statistics `[G, 4]` fp32."""
    arr = np.asarray(j_blocks, dtype=np.float64)
    if arr.ndim == 2 and arr.shape == (NUM_AA_CHANNELS, NUM_AA_CHANNELS):
        return compute_gauss_dca_j_edge_stats_single_numpy(arr)[None, :]
    n = int(arr.shape[0])
    if n == 0:
        return np.zeros((0, PVVEP07_EVO_GAUSS_DCA_EDGE_STATS_DIM), dtype=np.float32)
    flat = arr.reshape(n, NUM_AA_CHANNELS * NUM_AA_CHANNELS)
    vals = np.where(np.isfinite(flat), flat, 0.0)
    sq = vals * vals
    sum_sq = sq.sum(axis=-1)
    pos_sq = np.where(vals > 0.0, sq, 0.0).sum(axis=-1)
    max_abs = np.abs(vals).max(axis=-1)
    frob = np.sqrt(sum_sq)
    s0 = np.ones((n,), dtype=np.float32)
    s1 = np.clip(np.log1p(frob) * 0.5, 0.0, 4.0).astype(np.float32)
    has_norm = frob > 1.0e-6
    safe_frob = np.where(has_norm, frob, 1.0)
    safe_sum_sq = np.where(has_norm, sum_sq, 1.0)
    s2 = np.where(has_norm, np.clip(max_abs / safe_frob, 0.0, 1.0), 0.0).astype(np.float32)
    s3 = np.where(has_norm, np.clip(pos_sq / safe_sum_sq, 0.0, 1.0), 0.0).astype(np.float32)
    return np.stack([s0, s1, s2, s3], axis=-1).astype(np.float32)


def build_evo_v5_gauss_dca_edge_stats_numpy(
    seq_len: int,
    nbr_idx: np.ndarray,  # [L, K] int
    edge_mask: np.ndarray,  # [L, K] bool
    col_active: np.ndarray,  # [L] bool (`has_msa_col & ~msa_col_masked`)
    gauss_dca_j_pairs: np.ndarray | None,
    *,
    gdca_active: bool,
    crop_start: int = 0,
    collect_arm_b_pairs: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass extraction of `EvoTowerV5` 4D WT-free `GaussDCA` edge stats `[L, K, 4]`
    and optional Arm B canonical reciprocal `(gdca_u, gdca_v, gdca_k_fwd, gdca_k_rev, gdca_j)`.

    Strictly enforces `INV-V2-ANTI-COPY-3` (`col_active[u] & col_active[v]`) and populates
    4D stats for BOTH Arm A (`collect_arm_b_pairs=False`) and Arm B (`collect_arm_b_pairs=True`)
    across all active directed edges matching `gauss_dca_j_pairs`.
    """
    k = int(nbr_idx.shape[1]) if nbr_idx.ndim == 2 else 0
    edge_stats = np.zeros((seq_len, k, PVVEP07_EVO_GAUSS_DCA_EDGE_STATS_DIM), dtype=np.float32)
    empty_i32 = np.zeros((0,), dtype=np.int32)
    empty_i16 = np.zeros((0,), dtype=np.int16)
    empty_j = np.zeros((0, NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=np.float32)

    if (
        (not gdca_active)
        or seq_len == 0
        or k == 0
        or gauss_dca_j_pairs is None
        or len(gauss_dca_j_pairs) == 0
    ):
        return edge_stats, empty_i32, empty_i32, empty_i16, empty_i16, empty_j

    em = np.asarray(edge_mask, dtype=np.bool_)
    nbr = np.asarray(nbr_idx, dtype=np.int32)
    ca = np.asarray(col_active, dtype=np.bool_)

    # Map every unordered active pair (u < v) with both endpoints col_active -> [slot_at_u, slot_at_v]
    valid_edge = em & ca[:, None] & ca[np.clip(nbr, 0, max(seq_len - 1, 0))]
    ei, ek = np.nonzero(valid_edge)
    if ei.size == 0:
        return edge_stats, empty_i32, empty_i32, empty_i16, empty_i16, empty_j

    ej = nbr[ei, ek]
    pair_slots: dict[tuple[int, int], list[int | None]] = {}
    for i_val, j_val, k_val in zip(ei.tolist(), ej.tolist(), ek.tolist()):
        if i_val < j_val:
            entry = pair_slots.get((i_val, j_val))
            if entry is None:
                pair_slots[(i_val, j_val)] = [k_val, None]
            else:
                entry[0] = k_val
        elif j_val < i_val:
            entry = pair_slots.get((j_val, i_val))
            if entry is None:
                pair_slots[(j_val, i_val)] = [None, k_val]
            else:
                entry[1] = k_val

    src_arr = (gauss_dca_j_pairs["src"].astype(np.int32) - int(crop_start)).tolist()
    dst_arr = (gauss_dca_j_pairs["dst"].astype(np.int32) - int(crop_start)).tolist()

    matched_p_idx: list[int] = []
    matched_u: list[int] = []
    matched_v: list[int] = []
    matched_kf: list[int | None] = []
    matched_kr: list[int | None] = []
    matched_swapped: list[bool] = []
    for p_idx, (raw_u, raw_v) in enumerate(zip(src_arr, dst_arr)):
        if raw_u == raw_v or raw_u < 0 or raw_v < 0 or raw_u >= seq_len or raw_v >= seq_len:
            continue
        if raw_u < raw_v:
            u_loc, v_loc, swapped = raw_u, raw_v, False
        else:
            u_loc, v_loc, swapped = raw_v, raw_u, True
        slots = pair_slots.get((u_loc, v_loc))
        if slots is not None:
            matched_p_idx.append(p_idx)
            matched_u.append(u_loc)
            matched_v.append(v_loc)
            matched_kf.append(slots[0])
            matched_kr.append(slots[1])
            matched_swapped.append(swapped)

    if not matched_p_idx:
        return edge_stats, empty_i32, empty_i32, empty_i16, empty_i16, empty_j

    keep_np = np.asarray(matched_p_idx, dtype=np.intp)
    j_blocks = dequantize_gauss_dca_j_pair(
        gauss_dca_j_pairs["j_i8"][keep_np],
        gauss_dca_j_pairs["scale_f16"][keep_np],
    )
    stats_batch = compute_gauss_dca_j_edge_stats_batch_numpy(j_blocks)

    gdca_u_list: list[int] = []
    gdca_v_list: list[int] = []
    gdca_kf_list: list[int] = []
    gdca_kr_list: list[int] = []
    gdca_j_list: list[np.ndarray] = []

    for idx_m, (u_loc, v_loc, kf, kr, swapped) in enumerate(
        zip(matched_u, matched_v, matched_kf, matched_kr, matched_swapped)
    ):
        st = stats_batch[idx_m]
        if kf is not None:
            edge_stats[u_loc, kf, :] = st
        if kr is not None:
            edge_stats[v_loc, kr, :] = st
        if collect_arm_b_pairs and kf is not None and kr is not None:
            gdca_u_list.append(u_loc)
            gdca_v_list.append(v_loc)
            gdca_kf_list.append(kf)
            gdca_kr_list.append(kr)
            jb = j_blocks[idx_m].T.copy() if swapped else j_blocks[idx_m]
            gdca_j_list.append(jb)

    if gdca_u_list:
        return (
            edge_stats,
            np.asarray(gdca_u_list, dtype=np.int32),
            np.asarray(gdca_v_list, dtype=np.int32),
            np.asarray(gdca_kf_list, dtype=np.int16),
            np.asarray(gdca_kr_list, dtype=np.int16),
            np.stack(gdca_j_list, axis=0).astype(np.float32),
        )
    return edge_stats, empty_i32, empty_i32, empty_i16, empty_i16, empty_j


def compute_evo_v5_edge_features_numpy(
    nbr_idx: np.ndarray,  # [L, K] int
    edge_mask: np.ndarray,  # [L, K] bool
    rev_edge_slot: np.ndarray,  # [L, K] int
    apc_mi_val: np.ndarray,  # [L, K] float32
    gauss_dca_frob: np.ndarray,  # [L, K] float32
    is_local_seq: np.ndarray,  # [L, K] float32
    gauss_dca_edge_stats: np.ndarray | None = None,  # [L, K, 4] float32
    *,
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
) -> np.ndarray:
    """Pure-NumPy fp32 `PVVEP07` `EvoTowerV5` edge features `[L, K, 75]` (`65` rel-pos + `10` scalars)."""
    seq_len, k = nbr_idx.shape
    em = np.asarray(edge_mask, dtype=np.bool_)
    em_f = em.astype(np.float32)
    safe_j = np.clip(np.where(em, np.asarray(nbr_idx, dtype=np.int64), 0), 0, max(seq_len - 1, 0))
    n_pos_bins = 2 * int(max_rel_pos) + 1
    rel_pos = np.clip(safe_j - np.arange(seq_len, dtype=np.int64)[:, None], -max_rel_pos, max_rel_pos) + max_rel_pos
    rel_onehot = np.zeros((seq_len, k, n_pos_bins), dtype=np.float32)
    ii, kk = np.meshgrid(np.arange(seq_len), np.arange(k), indexing="ij")
    rel_onehot[ii, kk, rel_pos] = em_f

    apc_clean = np.where(em, np.asarray(apc_mi_val, dtype=np.float32), np.float32(0.0))
    has_apc = ((apc_clean > 0.0) & em).astype(np.float32)
    gdca_clean = np.where(em, np.asarray(gauss_dca_frob, dtype=np.float32), np.float32(0.0))
    has_gdca = ((gdca_clean > 0.0) & em).astype(np.float32)
    local_f = np.where(em, np.asarray(is_local_seq, dtype=np.float32), np.float32(0.0))
    is_recip = ((np.asarray(rev_edge_slot, dtype=np.int64) >= 0) & em).astype(np.float32)
    base_scalars = np.stack([apc_clean, has_apc, gdca_clean, has_gdca, local_f, is_recip], axis=-1).astype(np.float32)

    if gauss_dca_edge_stats is not None:
        st_clean = np.where(
            em[:, :, None],
            np.nan_to_num(
                np.asarray(gauss_dca_edge_stats, dtype=np.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ),
            np.float32(0.0),
        )
    else:
        st_clean = np.zeros((seq_len, k, PVVEP07_EVO_GAUSS_DCA_EDGE_STATS_DIM), dtype=np.float32)
    return np.concatenate([rel_onehot, base_scalars, st_clean], axis=-1).astype(np.float32)


def compute_blosum62_pca4_bilinear_single_numpy(j_block: np.ndarray) -> np.ndarray:
    """Exact fp64->fp32 BLOSUM62 PCA-4 symmetric bilinear projection `B = U^T J U` (`[16]` row-major).

    Matches Rust `kernel_v2::compute_blosum62_pca4_bilinear` bit-for-bit (`B_vu == B_uv^T`).
    """
    j64 = np.asarray(j_block, dtype=np.float64).reshape(NUM_AA_CHANNELS, NUM_AA_CHANNELS)
    j64 = np.where(np.isfinite(j64), j64, 0.0)
    b4 = (BLOSUM62_PCA4_U_F64.T @ j64 @ BLOSUM62_PCA4_U_F64).reshape(PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM)
    return b4.astype(np.float32)


def compute_blosum62_pca4_bilinear_batch_numpy(j_blocks: np.ndarray) -> np.ndarray:
    """Vectorized fp64->fp32 batch computation of `B = U^T J U` (`[G, 4, 4]` fp32)."""
    arr = np.asarray(j_blocks, dtype=np.float64)
    if arr.ndim == 2 and arr.shape == (NUM_AA_CHANNELS, NUM_AA_CHANNELS):
        return compute_blosum62_pca4_bilinear_single_numpy(arr).reshape(
            1, PVVEP08_EVO_BLOSUM_PCA4_RANK, PVVEP08_EVO_BLOSUM_PCA4_RANK
        )
    n = int(arr.shape[0])
    if n == 0:
        return np.zeros((0, PVVEP08_EVO_BLOSUM_PCA4_RANK, PVVEP08_EVO_BLOSUM_PCA4_RANK), dtype=np.float32)
    j64 = np.where(np.isfinite(arr), arr, 0.0).reshape(n, NUM_AA_CHANNELS, NUM_AA_CHANNELS)
    tmp = np.einsum("ap,nab->npb", BLOSUM62_PCA4_U_F64, j64)
    b4 = np.einsum("npb,bq->npq", tmp, BLOSUM62_PCA4_U_F64)
    return b4.astype(np.float32)


def build_evo_v6_gauss_dca_edge_features_numpy(
    seq_len: int,
    nbr_idx: np.ndarray,  # [L, K] int
    edge_mask: np.ndarray,  # [L, K] bool
    col_active: np.ndarray,  # [L] bool
    gauss_dca_j_pairs: np.ndarray | None,
    *,
    gdca_active: bool,
    crop_start: int = 0,
    collect_arm_b_pairs: bool = False,
    use_blosum_pca4: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass extraction of `EvoTowerV6` 4D `GaussDCA` stats `[L, K, 4]`, optional 16D
    `BLOSUM62 PCA-4` bilinear summary `[L, K, 16]` (exact `B_vu == B_uv^T` equivariance), and
    optional Arm B pairs `(gdca_u, gdca_v, gdca_k_fwd, gdca_k_rev, gdca_j)`."""
    k = int(nbr_idx.shape[1]) if nbr_idx.ndim == 2 else 0
    edge_stats = np.zeros((seq_len, k, PVVEP07_EVO_GAUSS_DCA_EDGE_STATS_DIM), dtype=np.float32)
    pca4_edge = (
        np.zeros((seq_len, k, PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM), dtype=np.float32)
        if use_blosum_pca4
        else None
    )
    empty_i32 = np.zeros((0,), dtype=np.int32)
    empty_i16 = np.zeros((0,), dtype=np.int16)
    empty_j = np.zeros((0, NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=np.float32)

    if (
        (not gdca_active)
        or seq_len == 0
        or k == 0
        or gauss_dca_j_pairs is None
        or len(gauss_dca_j_pairs) == 0
    ):
        return edge_stats, pca4_edge, empty_i32, empty_i32, empty_i16, empty_i16, empty_j

    em = np.asarray(edge_mask, dtype=np.bool_)
    nbr = np.asarray(nbr_idx, dtype=np.int32)
    ca = np.asarray(col_active, dtype=np.bool_)

    valid_edge = em & ca[:, None] & ca[np.clip(nbr, 0, max(seq_len - 1, 0))]
    ei, ek = np.nonzero(valid_edge)
    if ei.size == 0:
        return edge_stats, pca4_edge, empty_i32, empty_i32, empty_i16, empty_i16, empty_j

    ej = nbr[ei, ek]
    pair_slots: dict[tuple[int, int], list[int | None]] = {}
    for i_val, j_val, k_val in zip(ei.tolist(), ej.tolist(), ek.tolist()):
        if i_val < j_val:
            entry = pair_slots.get((i_val, j_val))
            if entry is None:
                pair_slots[(i_val, j_val)] = [k_val, None]
            else:
                entry[0] = k_val
        elif j_val < i_val:
            entry = pair_slots.get((j_val, i_val))
            if entry is None:
                pair_slots[(j_val, i_val)] = [None, k_val]
            else:
                entry[1] = k_val

    src_arr = (gauss_dca_j_pairs["src"].astype(np.int32) - int(crop_start)).tolist()
    dst_arr = (gauss_dca_j_pairs["dst"].astype(np.int32) - int(crop_start)).tolist()

    matched_p_idx: list[int] = []
    matched_u: list[int] = []
    matched_v: list[int] = []
    matched_kf: list[int | None] = []
    matched_kr: list[int | None] = []
    matched_swapped: list[bool] = []
    for p_idx, (raw_u, raw_v) in enumerate(zip(src_arr, dst_arr)):
        if raw_u == raw_v or raw_u < 0 or raw_v < 0 or raw_u >= seq_len or raw_v >= seq_len:
            continue
        if raw_u < raw_v:
            u_loc, v_loc, swapped = raw_u, raw_v, False
        else:
            u_loc, v_loc, swapped = raw_v, raw_u, True
        slots = pair_slots.get((u_loc, v_loc))
        if slots is not None:
            matched_p_idx.append(p_idx)
            matched_u.append(u_loc)
            matched_v.append(v_loc)
            matched_kf.append(slots[0])
            matched_kr.append(slots[1])
            matched_swapped.append(swapped)

    if not matched_p_idx:
        return edge_stats, pca4_edge, empty_i32, empty_i32, empty_i16, empty_i16, empty_j

    keep_np = np.asarray(matched_p_idx, dtype=np.intp)
    j_blocks = dequantize_gauss_dca_j_pair(
        gauss_dca_j_pairs["j_i8"][keep_np],
        gauss_dca_j_pairs["scale_f16"][keep_np],
    )
    stats_batch = compute_gauss_dca_j_edge_stats_batch_numpy(j_blocks)
    pca4_batch = compute_blosum62_pca4_bilinear_batch_numpy(j_blocks) if use_blosum_pca4 else None

    gdca_u_list: list[int] = []
    gdca_v_list: list[int] = []
    gdca_kf_list: list[int] = []
    gdca_kr_list: list[int] = []
    gdca_j_list: list[np.ndarray] = []

    for idx_m, (u_loc, v_loc, kf, kr, swapped) in enumerate(
        zip(matched_u, matched_v, matched_kf, matched_kr, matched_swapped)
    ):
        st = stats_batch[idx_m]
        if kf is not None:
            edge_stats[u_loc, kf, :] = st
        if kr is not None:
            edge_stats[v_loc, kr, :] = st
        if pca4_edge is not None and pca4_batch is not None:
            b_raw = pca4_batch[idx_m]
            b_t = b_raw.T
            b_fwd, b_rev = (b_t, b_raw) if swapped else (b_raw, b_t)
            if kf is not None:
                pca4_edge[u_loc, kf, :] = b_fwd.reshape(PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM)
            if kr is not None:
                pca4_edge[v_loc, kr, :] = b_rev.reshape(PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM)
        if collect_arm_b_pairs and kf is not None and kr is not None:
            gdca_u_list.append(u_loc)
            gdca_v_list.append(v_loc)
            gdca_kf_list.append(kf)
            gdca_kr_list.append(kr)
            jb = j_blocks[idx_m].T.copy() if swapped else j_blocks[idx_m]
            gdca_j_list.append(jb)

    if gdca_u_list:
        return (
            edge_stats,
            pca4_edge,
            np.asarray(gdca_u_list, dtype=np.int32),
            np.asarray(gdca_v_list, dtype=np.int32),
            np.asarray(gdca_kf_list, dtype=np.int16),
            np.asarray(gdca_kr_list, dtype=np.int16),
            np.stack(gdca_j_list, axis=0).astype(np.float32),
        )
    return edge_stats, pca4_edge, empty_i32, empty_i32, empty_i16, empty_i16, empty_j


def compute_evo_v6_edge_features_numpy(
    nbr_idx: np.ndarray,  # [L, K] int
    edge_mask: np.ndarray,  # [L, K] bool
    rev_edge_slot: np.ndarray,  # [L, K] int
    apc_mi_val: np.ndarray,  # [L, K] float32
    gauss_dca_frob: np.ndarray,  # [L, K] float32
    is_local_seq: np.ndarray,  # [L, K] float32
    gauss_dca_edge_stats: np.ndarray | None = None,  # [L, K, 4] float32
    blosum_pca4_edge: np.ndarray | None = None,  # [L, K, 16] float32
    *,
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
    use_blosum_pca4: bool = False,
) -> np.ndarray:
    """Pure-NumPy fp32 `PVVEP08` `EvoTowerV6` edge features `[L, K, 75 or 91]`."""
    base = compute_evo_v5_edge_features_numpy(
        nbr_idx=nbr_idx,
        edge_mask=edge_mask,
        rev_edge_slot=rev_edge_slot,
        apc_mi_val=apc_mi_val,
        gauss_dca_frob=gauss_dca_frob,
        is_local_seq=is_local_seq,
        gauss_dca_edge_stats=gauss_dca_edge_stats,
        max_rel_pos=max_rel_pos,
    )
    if not use_blosum_pca4:
        return base
    seq_len, k = nbr_idx.shape
    em = np.asarray(edge_mask, dtype=np.bool_)
    if blosum_pca4_edge is not None:
        pca_clean = np.where(
            em[:, :, None],
            np.nan_to_num(
                np.asarray(blosum_pca4_edge, dtype=np.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ),
            np.float32(0.0),
        )
    else:
        pca_clean = np.zeros((seq_len, k, PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM), dtype=np.float32)
    return np.concatenate([base, pca_clean], axis=-1).astype(np.float32)
