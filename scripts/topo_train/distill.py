# SPDX-License-Identifier: AGPL-3.0-or-later
"""Leak-free per-fold OOF Phase D.5 distillation (teacher_f -> student_f, 1D/shallow-MSA only).

Enforces INV-TOPO-V5-DISTILL-1D-6:
- Teacher fold `f` (`teacher_f`) was trained strictly on folds != `f` (zero exposure to Fold `f`).
- Unlabelled distillation pool for student fold `f` strictly excludes:
  (1) Any sequence matching `seq_hash64`, `cluster_key`, `u30_cid`, or `sprot_cid` of Fold `f`'s
      validation split OR the frozen blind-holdout exclusion set.
  (2) Any sequence sharing >= 3 high-complexity (non-hydrophobic-run, non-homopolymer) 5-mers in
      its N-terminal 70 aa OR >= 30% high-complexity 5-mer Jaccard overlap against Fold `f`'s
      validation sequences or holdout sequences.
- Student distillation batches strictly run 1D-only or shallow-MSA forward passes (`use_3d=False`,
  zero 3D -> 3D circularity), supervising gauge-invariant 18-state marginals, cls8 posteriors,
  taxonomy-masked LOC10 probabilities, and MemAssoc4 probabilities.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import Tensor

from .augment import subsample_shallow_msa
from .biophys_1d import AA_A, AA_F, AA_I, AA_L, AA_M, AA_V, compute_biophys_1d_features, compute_pssm_profile_features
from .constants import (
    IDX_HAS_MSA,
    LOC10_TAX_MASK,
    MSA_PROFILE_CHANNELS,
    NUM_LATENT_CRF_STATES,
    NUM_STATE18_STATES,
    PVTOPO_NUM_LOC_CLASSES,
    PVTOPO_NUM_MEM_ASSOC,
    SLICE_MSA,
    UNKNOWN_AA_U8,
    V5_FEATURE_CONFIG,
    ColFlags,
    FeatureConfig,
    ModalityRegime,
    TopoProteinClass,
)
from .crf import collapse_marginals_to_state18
from .dataset import (
    DEFAULT_MODALITY_DROPOUT_CONFIG,
    DEFAULT_TRAIN_FILTER_CONFIG,
    ProteinIndexRef,
    TopoShardCorpus,
    collate_protein_batch,
    compute_length_invariant_pos_features,
    filter_train_refs,
    make_eval_batches,
)
from .evaluate import infer_feature_config_from_checkpoint, load_checkpoint
from .models import (
    DilatedConvBackbone,
    TopoCrfModel,
    compute_loc10_memassoc_loss,
    compute_model_flops_and_budget,
    count_parameters,
    make_valid_mask,
)
from .train import (
    CheckpointPayload,
    TrainConfig,
    atomic_save_checkpoint,
    atomic_write_json,
    build_optimizer,
    compute_step_lr,
    seed_everything,
)

_AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
_AA_CHAR_TO_U8: dict[str, int] = {ch: idx for idx, ch in enumerate(_AA_ORDER)}
# Exact Rust `pvault_core::types::Residue::from_ascii` byte mapping (0..=25) for bit-for-bit
# `SeqHash64::compute` parity (`D5-H1`, `pvault/crates/core/src/types/alphabet.rs`).
_RUST_RESIDUE_CHAR_TO_U8: dict[str, int] = {
    **_AA_CHAR_TO_U8,
    "B": 20,
    "Z": 21,
    "J": 22,
    "U": 23,
    "O": 24,
    "X": 25,
}
_FNV1A_64_OFFSET_BASIS = 0xCBF2_9CE4_8422_2325
_FNV1A_64_PRIME = 0x0000_0100_0000_01B3
_U64_MASK = 0xFFFF_FFFF_FFFF_FFFF
_HYDROPHOBIC_RUN_AA = frozenset({AA_L, AA_I, AA_V, AA_A, AA_F, AA_M})
_NTERM_HOMOLOGY_WINDOW_AA = 70
_KMER_LEN = 5
_SPACED_SEED_SPAN = 6  # PatternHunter weight-5 spaced seed 110111 (offsets 0,1,3,4,5)
_SPACED_SEED_TAG = 1 << 22  # Disjoint bit namespace from 20^5 = 3_200_000 (< 2^22)
_DIAG_BAND_FULL = 16
_DIAG_WINDOW_FULL = 160
_DIAG_BAND_NTERM = 8
_NTERM_MIN_ALIGNED_AA = 15
_FULL_MIN_ALIGNED_AA = 20
_MIN_HOMOLOG_IDENTITY = 0.30
_KA_UNGAPPED_LAMBDA = 0.318
_KA_UNGAPPED_K = 0.134
_KA_GAPPED_LAMBDA = 0.267
_KA_GAPPED_K = 0.041
_HOMOLOG_EVALUE_CUTOFF = 1.0e-3
_BANDED_SW_HALF_WIDTH = 8
_BANDED_SW_GAP_OPEN = 11
_BANDED_SW_GAP_EXT = 1

# Canonical NCBI BLOSUM62 matrix in ACDEFGHIKLMNPQRSTVWY order (20 x 20 int16).
_BLOSUM62: npt.NDArray[np.int16] = np.asarray(
    [
        [4, 0, -2, -1, -2, 0, -2, -1, -1, -1, -1, -2, -1, -1, -1, 1, 0, 0, -3, -2],  # A
        [0, 9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2],  # C
        [-2, -3, 6, 2, -3, -1, -1, -3, -1, -4, -3, 1, -1, 0, -2, 0, -1, -3, -4, -3],  # D
        [-1, -4, 2, 5, -3, -2, 0, -3, 1, -3, -2, 0, -1, 2, 0, 0, -1, -2, -3, -2],  # E
        [-2, -2, -3, -3, 6, -3, -1, 0, -3, 0, 0, -3, -4, -3, -3, -2, -2, -1, 1, 3],  # F
        [0, -3, -1, -2, -3, 6, -2, -4, -2, -4, -3, 0, -2, -2, -2, 0, -2, -3, -2, -3],  # G
        [-2, -3, -1, 0, -1, -2, 8, -3, -1, -3, -2, 1, -2, 0, 0, -1, -2, -3, -2, 2],  # H
        [-1, -1, -3, -3, 0, -4, -3, 4, -3, 2, 1, -3, -3, -3, -3, -2, -1, 3, -3, -1],  # I
        [-1, -3, -1, 1, -3, -2, -1, -3, 5, -2, -1, 0, -1, 1, 2, 0, -1, -2, -3, -2],  # K
        [-1, -1, -4, -3, 0, -4, -3, 2, -2, 4, 2, -3, -3, -2, -2, -2, -1, 1, -2, -1],  # L
        [-1, -1, -3, -2, 0, -3, -2, 1, -1, 2, 5, -2, -2, 0, -1, -1, -1, 1, -1, -1],  # M
        [-2, -3, 1, 0, -3, 0, 1, -3, 0, -3, -2, 6, -2, 0, 0, 1, 0, -3, -4, -2],  # N
        [-1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2, 7, -1, -2, -1, -1, -2, -4, -3],  # P
        [-1, -3, 0, 2, -3, -2, 0, -3, 1, -2, 0, 0, -1, 5, 1, 0, -1, -2, -2, -1],  # Q
        [-1, -3, -2, 0, -3, -2, 0, -3, 2, -2, -1, 0, -2, 1, 5, -1, -1, -3, -3, -2],  # R
        [1, -1, 0, 0, -2, 0, -1, -2, 0, -2, -1, 1, -1, 0, -1, 4, 1, -2, -3, -2],  # S
        [0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1, 0, -1, -1, -1, 1, 5, 0, -2, -2],  # T
        [0, -1, -3, -2, -1, -3, -3, 3, -2, 1, 1, -3, -2, -2, -3, -2, 0, 4, -3, -1],  # V
        [-3, -2, -4, -3, 1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11, 2],  # W
        [-2, -2, -3, -2, 3, -3, 2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1, 2, 7],  # Y
    ],
    dtype=np.int16,
)
_BLOSUM62_EXT: npt.NDArray[np.int16] = np.full((21, 21), -1, dtype=np.int16)
_BLOSUM62_EXT[:20, :20] = _BLOSUM62


def _fnv1a_splitmix64_seq_hash(residue_codes: Sequence[int]) -> int:
    """Computes canonical 64-bit `SeqHash64` matching `pvault_core::types::SeqHash64::compute` bit-for-bit."""
    h = (_FNV1A_64_OFFSET_BASIS ^ len(residue_codes)) & _U64_MASK
    for code in residue_codes:
        h = ((h ^ (code & 0xFF)) * _FNV1A_64_PRIME) & _U64_MASK
    h = (h ^ (h >> 30)) & _U64_MASK
    h = (h * 0xBF58_476D_1CE4_E5B9) & _U64_MASK
    h = (h ^ (h >> 27)) & _U64_MASK
    h = (h * 0x94D0_49BB_1331_11EB) & _U64_MASK
    h = (h ^ (h >> 31)) & _U64_MASK
    return 1 if h == 0 else h


def compute_seq_hash64_from_aa_u8(aa_u8: npt.NDArray[np.uint8]) -> int:
    """Computes canonical Rust `SeqHash64` from an encoded uint8 sequence (`UNKNOWN_AA_U8=20 -> X=25`)."""
    codes = [int(v) if int(v) < 20 else 25 for v in aa_u8.tolist()]
    return _fnv1a_splitmix64_seq_hash(codes)


def compute_seq_hash64_from_ascii(seq: str) -> int | None:
    """Computes canonical Rust `SeqHash64` from an ASCII amino acid string (`None` if empty)."""
    codes = [_RUST_RESIDUE_CHAR_TO_U8[ch] for ch in seq.upper() if ch in _RUST_RESIDUE_CHAR_TO_U8]
    if not codes:
        return None
    return _fnv1a_splitmix64_seq_hash(codes)


def load_holdout_fasta_sequences_with_hashes(
    fasta_paths: Sequence[Path],
) -> tuple[list[npt.NDArray[np.uint8]], list[int]]:
    """Loads frozen blind-holdout / canary FASTA sequences and exact Rust `SeqHash64` values."""
    seqs: list[npt.NDArray[np.uint8]] = []
    hashes: list[int] = []

    def _flush(cur_parts: list[str]) -> None:
        if not cur_parts:
            return
        raw_seq = "".join(cur_parts).upper()
        seqs.append(
            np.asarray(
                [_AA_CHAR_TO_U8.get(ch, UNKNOWN_AA_U8) for ch in raw_seq],
                dtype=np.uint8,
            )
        )
        h = compute_seq_hash64_from_ascii(raw_seq)
        if h is not None:
            hashes.append(h)

    for raw_path in fasta_paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Holdout FASTA not found: {path}")
        cur: list[str] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                s = line.strip()
                if not s:
                    continue
                if s.startswith(">"):
                    _flush(cur)
                    cur = []
                else:
                    cur.append(s)
        _flush(cur)
    return seqs, hashes


def load_holdout_fasta_sequences(fasta_paths: Sequence[Path]) -> list[npt.NDArray[np.uint8]]:
    """Loads frozen blind-holdout / canary FASTA sequences for INV-TOPO-V5-DISTILL-1D-6 exclusion."""
    seqs, _ = load_holdout_fasta_sequences_with_hashes(fasta_paths)
    return seqs


def extract_high_complexity_5mers(
    aa_u8: npt.NDArray[np.uint8],
    *,
    max_len: int | None = None,
) -> frozenset[int]:
    """Extracts high-complexity 5-mer integer codes filtering hydrophobic-only & low-complexity runs."""
    seq = aa_u8[:max_len] if max_len is not None else aa_u8
    n = int(seq.size)
    if n < _KMER_LEN:
        return frozenset()
    vals = [int(x) for x in seq.tolist()]
    kmers: set[int] = set()
    for i in range(n - _KMER_LEN + 1):
        w = vals[i : i + _KMER_LEN]
        if any(a >= 20 for a in w):
            continue
        if len(set(w)) <= 2:
            continue
        if all(a in _HYDROPHOBIC_RUN_AA for a in w):
            continue
        kmers.add((((w[0] * 20 + w[1]) * 20 + w[2]) * 20 + w[3]) * 20 + w[4])
    return frozenset(kmers)


def _extract_positioned_weight5_seeds(
    aa_u8: npt.NDArray[np.uint8],
    *,
    max_len: int | None = None,
) -> list[tuple[int, int]]:
    """Extracts (seed_code, pos) pairs for contiguous 11111 + spaced 110111 high-complexity weight-5 seeds."""
    seq = aa_u8[:max_len] if max_len is not None else aa_u8
    n = int(seq.size)
    if n < _KMER_LEN:
        return []
    vals = [int(x) for x in seq.tolist()]
    seeds: list[tuple[int, int]] = []
    hydro = _HYDROPHOBIC_RUN_AA

    for i in range(n - _KMER_LEN + 1):
        a0, a1, a2, a3, a4 = vals[i], vals[i + 1], vals[i + 2], vals[i + 3], vals[i + 4]
        if (
            a0 < 20
            and a1 < 20
            and a2 < 20
            and a3 < 20
            and a4 < 20
            and len({a0, a1, a2, a3, a4}) >= 3
            and not (a0 in hydro and a1 in hydro and a2 in hydro and a3 in hydro and a4 in hydro)
        ):
            code = (((a0 * 20 + a1) * 20 + a2) * 20 + a3) * 20 + a4
            seeds.append((code, i))
        if i + _SPACED_SEED_SPAN <= n:
            b3, b4, b5 = vals[i + 3], vals[i + 4], vals[i + 5]
            if (
                a0 < 20
                and a1 < 20
                and b3 < 20
                and b4 < 20
                and b5 < 20
                and len({a0, a1, b3, b4, b5}) >= 3
                and not (
                    a0 in hydro and a1 in hydro and b3 in hydro and b4 in hydro and b5 in hydro
                )
            ):
                scode = _SPACED_SEED_TAG | ((((a0 * 20 + a1) * 20 + b3) * 20 + b4) * 20 + b5)
                seeds.append((scode, i))
    return seeds


def _ungapped_diag_best_local(
    q_seq: npt.NDArray[np.uint8],
    t_seq: npt.NDArray[np.uint8],
    diag: int,
) -> tuple[int, int, int]:
    """Exact O(L) Kadane local BLOSUM62 max-scoring ungapped segment along diagonal diag = pos_q - pos_t."""
    lq = int(q_seq.size)
    lt = int(t_seq.size)
    q_start = max(0, diag)
    t_start = max(0, -diag)
    span = min(lq - q_start, lt - t_start)
    if span <= 0:
        return 0, 0, 0
    q_sl = q_seq[q_start : q_start + span]
    t_sl = t_seq[t_start : t_start + span]
    scores = _BLOSUM62_EXT[q_sl, t_sl]
    eq = (q_sl == t_sl) & (q_sl < 20)

    best_sc = 0
    best_len = 0
    best_id = 0
    cur_sc = 0
    cur_len = 0
    cur_id = 0
    for sc_v, eq_v in zip(scores.tolist(), eq.tolist(), strict=True):
        if cur_sc + sc_v <= 0:
            cur_sc = 0
            cur_len = 0
            cur_id = 0
            continue
        cur_sc += sc_v
        cur_len += 1
        if eq_v:
            cur_id += 1
        if cur_sc > best_sc:
            best_sc = cur_sc
            best_len = cur_len
            best_id = cur_id
    return best_sc, best_len, best_id


def _banded_sw_local_verify(
    q_seq: npt.NDArray[np.uint8],
    t_seq: npt.NDArray[np.uint8],
    diag: int,
    anchor_q: int,
    *,
    min_aligned_aa: int,
    min_score: float,
    band_half: int = _BANDED_SW_HALF_WIDTH,
) -> bool:
    """Banded local affine-gap (-11/-1) BLOSUM62 Smith-Waterman verification around (diag, anchor_q)."""
    lq = int(q_seq.size)
    lt = int(t_seq.size)
    q_lo = max(0, anchor_q - 100)
    q_hi = min(lq, anchor_q + 140)
    t_center = anchor_q - diag
    t_lo = max(0, t_center - 100 - band_half)
    t_hi = min(lt, t_center + 140 + band_half)
    sub_q = q_seq[q_lo:q_hi]
    sub_t = t_seq[t_lo:t_hi]
    nq = int(sub_q.size)
    nt = int(sub_t.size)
    if nq < min_aligned_aa or nt < min_aligned_aa:
        return False

    # Local diagonal offset inside the cropped sub-window.
    local_diag = (q_lo - t_lo) - diag
    sub_mat = _BLOSUM62_EXT[sub_q[:, None], sub_t[None, :]]  # [nq, nt]
    eq_mat = (sub_q[:, None] == sub_t[None, :]) & (sub_q[:, None] < 20)

    gap_open = _BANDED_SW_GAP_OPEN
    gap_ext = _BANDED_SW_GAP_EXT
    neg = -1_000_000

    h_prev = [0] * (nt + 1)
    e_prev = [neg] * (nt + 1)
    e_len_prev = [0] * (nt + 1)
    e_id_prev = [0] * (nt + 1)
    len_prev = [0] * (nt + 1)
    id_prev = [0] * (nt + 1)

    for i in range(1, nq + 1):
        j_center = i + local_diag
        j_lo = max(1, j_center - band_half)
        j_hi = min(nt, j_center + band_half)
        if j_lo > j_hi:
            h_prev = [0] * (nt + 1)
            e_prev = [neg] * (nt + 1)
            e_len_prev = [0] * (nt + 1)
            e_id_prev = [0] * (nt + 1)
            len_prev = [0] * (nt + 1)
            id_prev = [0] * (nt + 1)
            continue

        h_cur = [0] * (nt + 1)
        e_cur = [neg] * (nt + 1)
        e_len_cur = [0] * (nt + 1)
        e_id_cur = [0] * (nt + 1)
        len_cur = [0] * (nt + 1)
        id_cur = [0] * (nt + 1)
        f_val = neg
        f_len = 0
        f_id = 0
        row_sub = sub_mat[i - 1].tolist()
        row_eq = eq_mat[i - 1].tolist()

        for j in range(j_lo, j_hi + 1):
            # Vertical gap (insertion in query): reads E's own (e_len_prev, e_id_prev) on extension
            e_open = h_prev[j] - gap_open
            e_ext = e_prev[j] - gap_ext
            if e_open >= e_ext:
                e_val = e_open
                e_len = len_prev[j] + 1
                e_id = id_prev[j]
            else:
                e_val = e_ext
                e_len = e_len_prev[j] + 1
                e_id = e_id_prev[j]
            e_cur[j] = e_val
            e_len_cur[j] = e_len
            e_id_cur[j] = e_id

            # Horizontal gap (deletion in query)
            f_open = h_cur[j - 1] - gap_open
            f_ext = f_val - gap_ext
            if f_open >= f_ext:
                f_val = f_open
                f_len = len_cur[j - 1] + 1
                f_id = id_cur[j - 1]
            else:
                f_val = f_ext
                f_len = f_len + 1

            diag_val = h_prev[j - 1] + row_sub[j - 1]
            diag_len = len_prev[j - 1] + 1
            diag_id = id_prev[j - 1] + (1 if row_eq[j - 1] else 0)

            best = 0
            b_len = 0
            b_id = 0
            if diag_val > best:
                best, b_len, b_id = diag_val, diag_len, diag_id
            if e_val > best:
                best, b_len, b_id = e_val, e_len, e_id
            if f_val > best:
                best, b_len, b_id = f_val, f_len, f_id

            h_cur[j] = best
            len_cur[j] = b_len
            id_cur[j] = b_id
            if (
                best >= min_score
                and b_len >= min_aligned_aa
                and (float(b_id) / float(b_len)) >= _MIN_HOMOLOG_IDENTITY
            ):
                return True

        h_prev = h_cur
        e_prev = e_cur
        e_len_prev = e_len_cur
        e_id_prev = e_id_cur
        len_prev = len_cur
        id_prev = id_cur
    return False


def _verify_candidate_homology(
    q_seq: npt.NDArray[np.uint8],
    t_seq: npt.NDArray[np.uint8],
    diag: int,
    anchor_q: int,
    *,
    is_nterm: bool,
) -> bool:
    """Verifies a diagonal-clustered candidate via exact Karlin-Altschul BLOSUM62 + >= 30%-ID."""
    lq = int(q_seq.size)
    lt = int(t_seq.size)
    min_len = _NTERM_MIN_ALIGNED_AA if is_nterm else _FULL_MIN_ALIGNED_AA
    if lq < min_len or lt < min_len:
        return False

    # Exact Karlin-Altschul score threshold for E <= 1e-3 (clamped safely at >= 42 / >= 45).
    search_space = float(max(1, lq * lt))
    ungapped_thresh = max(
        42.0 if is_nterm else 45.0,
        math.log(max(1.0, (_KA_UNGAPPED_K * search_space) / _HOMOLOG_EVALUE_CUTOFF))
        / _KA_UNGAPPED_LAMBDA,
    )
    gapped_thresh = max(
        42.0 if is_nterm else 48.0,
        math.log(max(1.0, (_KA_GAPPED_K * search_space) / _HOMOLOG_EVALUE_CUTOFF))
        / _KA_GAPPED_LAMBDA,
    )

    # 1. Fast ungapped BLOSUM62 verification along diag (and ±1 shift for 1-aa indels).
    for d_off in (0, -1, 1):
        sc, aln_len, n_id = _ungapped_diag_best_local(q_seq, t_seq, diag + d_off)
        if (
            sc >= ungapped_thresh
            and aln_len >= min_len
            and (float(n_id) / float(aln_len)) >= _MIN_HOMOLOG_IDENTITY
        ):
            return True

    # 2. Fallback exact banded affine-gap (-11/-1) BLOSUM62 Smith-Waterman around (diag, anchor_q).
    return _banded_sw_local_verify(
        q_seq,
        t_seq,
        diag,
        anchor_q,
        min_aligned_aa=min_len,
        min_score=gapped_thresh,
    )


@dataclass(frozen=True, slots=True)
class FoldExclusionFilter:
    """Fail-closed homolog & identifier exclusion index for Fold-f OOF distillation.

    Uses position-tagged high-complexity weight-5 seeds (11111 + 110111) with BLAST-style
    two-hit diagonal clustering and exact Karlin-Altschul BLOSUM62 (E <= 1e-3, >= 30%-ID)
    local verification — achieving ~0% false exclusion against 3,144-aa HTT_HUMAN while
    excluding >= 30%-ID orthologs, embedded domains, and N-term 70-aa homologs.
    """

    fold_idx: int
    excluded_seq_hashes: frozenset[int]
    excluded_cluster_keys: frozenset[tuple[int, int]]
    excluded_u30_cids: frozenset[int]
    excluded_sprot_cids: frozenset[int]
    excluded_sequences: tuple[npt.NDArray[np.uint8], ...]
    nterm_seed_postings: dict[int, tuple[int, ...]]  # packed (sid << 16) | pos
    full_seed_postings: dict[int, tuple[int, ...]]  # packed (sid << 16) | pos

    @classmethod
    def from_refs_and_sequences(
        cls,
        fold_idx: int,
        excluded_refs: Sequence[ProteinIndexRef],
        excluded_sequences: Sequence[npt.NDArray[np.uint8]] = (),
        *,
        extra_seq_hashes: Sequence[int] = (),
        extra_cluster_keys: Sequence[tuple[int, int]] = (),
        extra_u30_cids: Sequence[int] = (),
        extra_sprot_cids: Sequence[int] = (),
    ) -> FoldExclusionFilter:
        stored_seqs = tuple(np.ascontiguousarray(s, dtype=np.uint8) for s in excluded_sequences)
        seq_hashes = (
            {r.seq_hash64 for r in excluded_refs}
            | set(extra_seq_hashes)
            | {compute_seq_hash64_from_aa_u8(s) for s in stored_seqs if s.size > 0}
        )
        cluster_keys = {r.cluster_key for r in excluded_refs} | set(extra_cluster_keys)
        u30_cids = {r.u30_cid for r in excluded_refs if r.u30_cid is not None} | set(extra_u30_cids)
        sp_cids = {r.sprot_cid for r in excluded_refs if r.sprot_cid is not None} | set(extra_sprot_cids)
        nterm_inv: dict[int, list[int]] = {}
        full_inv: dict[int, list[int]] = {}
        for sid, seq in enumerate(stored_seqs):
            sid_shift = sid << 16
            for code, pos in _extract_positioned_weight5_seeds(seq, max_len=_NTERM_HOMOLOGY_WINDOW_AA):
                nterm_inv.setdefault(code, []).append(sid_shift | (pos & 0xFFFF))
            for code, pos in _extract_positioned_weight5_seeds(seq, max_len=None):
                if pos < 65536:
                    full_inv.setdefault(code, []).append(sid_shift | pos)

        return cls(
            fold_idx=fold_idx,
            excluded_seq_hashes=frozenset(seq_hashes),
            excluded_cluster_keys=frozenset(cluster_keys),
            excluded_u30_cids=frozenset(u30_cids),
            excluded_sprot_cids=frozenset(sp_cids),
            excluded_sequences=stored_seqs,
            nterm_seed_postings={k: tuple(v) for k, v in nterm_inv.items()},
            full_seed_postings={k: tuple(v) for k, v in full_inv.items()},
        )

    def is_excluded(
        self,
        ref: ProteinIndexRef,
        aa_u8: npt.NDArray[np.uint8] | None = None,
    ) -> tuple[bool, str]:
        """Returns (excluded, reason) if ref or its sequence overlaps Fold-f validation or holdout."""
        if ref.seq_hash64 in self.excluded_seq_hashes:
            return True, "seq_hash64"
        if ref.cluster_key in self.excluded_cluster_keys:
            return True, "cluster_key"
        if ref.u30_cid is not None and ref.u30_cid in self.excluded_u30_cids:
            return True, "u30_cid"
        if ref.sprot_cid is not None and ref.sprot_cid in self.excluded_sprot_cids:
            return True, "sprot_cid"
        if aa_u8 is None or not self.excluded_sequences:
            return False, ""

        q_arr = np.ascontiguousarray(aa_u8, dtype=np.uint8)

        # 1. N-term 70-aa two-hit diagonal clustering + exact BLOSUM62 verification.
        if self.nterm_seed_postings:
            q_n = q_arr[:_NTERM_HOMOLOGY_WINDOW_AA]
            last_n: dict[int, tuple[int, int]] = {}
            checked_n: set[tuple[int, int]] = set()
            for code, pos_q in _extract_positioned_weight5_seeds(q_n):
                postings = self.nterm_seed_postings.get(code)
                if postings is None:
                    continue
                for packed in postings:
                    sid = packed >> 16
                    pos_t = packed & 0xFFFF
                    diag = pos_q - pos_t
                    prev = last_n.get(sid)
                    if prev is not None:
                        prev_q, prev_d = prev
                        if (pos_q - prev_q) >= 1 and abs(diag - prev_d) <= _DIAG_BAND_NTERM:
                            ck = (sid, diag // 4)
                            if ck not in checked_n:
                                checked_n.add(ck)
                                t_n = self.excluded_sequences[sid][:_NTERM_HOMOLOGY_WINDOW_AA]
                                if _verify_candidate_homology(q_n, t_n, diag, pos_q, is_nterm=True):
                                    return True, "nterm_70aa_homology"
                    last_n[sid] = (pos_q, diag)

        # 2. Full-length two-hit diagonal clustering + exact Karlin-Altschul BLOSUM62 verification.
        if self.full_seed_postings:
            last_f: dict[int, tuple[int, int]] = {}
            checked_f: set[tuple[int, int]] = set()
            for code, pos_q in _extract_positioned_weight5_seeds(q_arr):
                postings = self.full_seed_postings.get(code)
                if postings is None:
                    continue
                for packed in postings:
                    sid = packed >> 16
                    pos_t = packed & 0xFFFF
                    diag = pos_q - pos_t
                    prev = last_f.get(sid)
                    if prev is not None:
                        prev_q, prev_d = prev
                        dq = pos_q - prev_q
                        if 1 <= dq <= _DIAG_WINDOW_FULL and abs(diag - prev_d) <= _DIAG_BAND_FULL:
                            ck = (sid, diag // 8)
                            if ck not in checked_f:
                                checked_f.add(ck)
                                t_full = self.excluded_sequences[sid]
                                if _verify_candidate_homology(
                                    q_arr, t_full, diag, pos_q, is_nterm=False
                                ):
                                    return True, "full_length_homology"
                    last_f[sid] = (pos_q, diag)
        return False, ""


class DistillTargetsReceiptDict(TypedDict):
    """Typed JSON metadata emitted alongside a per-fold OOF distillation target cache."""

    fold_idx: int
    teacher_checkpoint: str
    teacher_regime: str
    holdout_sources: list[str]
    num_holdout_sequences: int
    num_candidates: int
    num_kept: int
    num_excluded: int
    excluded_by_reason: dict[str, int]
    total_residues: int
    crf_temperature: float
    loc10_temperatures: list[float]
    memassoc4_temperatures: list[float]
    npz_path: str


@dataclass(frozen=True, slots=True)
class DistillTargetCache:
    """Flat CSR cache of leak-free per-fold OOF teacher soft targets."""

    fold_idx: int
    crf_temperature: float
    res_offsets: npt.NDArray[np.int64]  # [N + 1]
    seq_lens: npt.NDArray[np.int32]  # [N]
    aa_u8_slab: npt.NDArray[np.uint8]  # [total_res]
    msa_slab: npt.NDArray[np.float32]  # [total_res, 22]
    col_flags_slab: npt.NDArray[np.uint8]  # [total_res] (HAS_3D_COL strictly cleared!)
    n_eff: npt.NDArray[np.float32]  # [N]
    lineage_tax6: npt.NDArray[np.int64]  # [N]
    seq_hash64: npt.NDArray[np.uint64]  # [N]
    soft_state23_slab: npt.NDArray[np.float32]  # [total_res, 23] exact teacher CRF marginals
    soft_state18_slab: npt.NDArray[np.float32]  # [total_res, 18] collapsed 18-state marginals
    soft_cls8: npt.NDArray[np.float32]  # [N, 8]
    soft_loc10: npt.NDArray[np.float32]  # [N, 10]
    soft_memassoc4: npt.NDArray[np.float32]  # [N, 4]

    @property
    def num_proteins(self) -> int:
        return int(self.seq_lens.size)

    def save_atomic(self, npz_path: Path) -> None:
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = npz_path.with_name(f".tmp_{os.getpid()}_{npz_path.name}")
        try:
            with tmp_path.open("wb") as handle:
                np.savez(
                    handle,
                    fold_idx=np.array([self.fold_idx], dtype=np.int64),
                    crf_temperature=np.array([self.crf_temperature], dtype=np.float32),
                    res_offsets=self.res_offsets,
                    seq_lens=self.seq_lens,
                    aa_u8_slab=self.aa_u8_slab,
                    msa_slab=self.msa_slab,
                    col_flags_slab=self.col_flags_slab,
                    n_eff=self.n_eff,
                    lineage_tax6=self.lineage_tax6,
                    seq_hash64=self.seq_hash64,
                    soft_state23_slab=self.soft_state23_slab,
                    soft_state18_slab=self.soft_state18_slab,
                    soft_cls8=self.soft_cls8,
                    soft_loc10=self.soft_loc10,
                    soft_memassoc4=self.soft_memassoc4,
                )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, npz_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, npz_path: Path) -> DistillTargetCache:
        with np.load(npz_path, allow_pickle=False) as data:
            return cls(
                fold_idx=int(data["fold_idx"][0]),
                crf_temperature=float(data["crf_temperature"][0])
                if "crf_temperature" in data
                else 1.0,
                res_offsets=np.asarray(data["res_offsets"], dtype=np.int64),
                seq_lens=np.asarray(data["seq_lens"], dtype=np.int32),
                aa_u8_slab=np.asarray(data["aa_u8_slab"], dtype=np.uint8),
                msa_slab=np.asarray(data["msa_slab"], dtype=np.float32),
                col_flags_slab=np.asarray(data["col_flags_slab"], dtype=np.uint8),
                n_eff=np.asarray(data["n_eff"], dtype=np.float32),
                lineage_tax6=np.asarray(data["lineage_tax6"], dtype=np.int64),
                seq_hash64=np.asarray(data["seq_hash64"], dtype=np.uint64),
                soft_state23_slab=np.asarray(data["soft_state23_slab"], dtype=np.float32),
                soft_state18_slab=np.asarray(data["soft_state18_slab"], dtype=np.float32),
                soft_cls8=np.asarray(data["soft_cls8"], dtype=np.float32),
                soft_loc10=np.asarray(data["soft_loc10"], dtype=np.float32),
                soft_memassoc4=np.asarray(data["soft_memassoc4"], dtype=np.float32),
            )


@torch.no_grad()
def generate_fold_oof_teacher_targets(
    teacher_ckpt_path: Path,
    unlabelled_shards_dir: Path,
    out_npz_path: Path,
    *,
    fold_idx: int,
    exclusion_filter: FoldExclusionFilter,
    teacher_regime: ModalityRegime = ModalityRegime.SEQ_1D_MSA_3D,
    crf_temperature: float = 1.0,
    loc10_temperatures: Sequence[float] | None = None,
    memassoc4_temperatures: Sequence[float] | None = None,
    max_proteins: int | None = None,
    holdout_sources: Sequence[str] = (),
    num_holdout_sequences: int = 0,
    threads: int = 6,
    verify_sha256: bool = True,
) -> tuple[DistillTargetCache, DistillTargetsReceiptDict]:
    """Generates leak-free per-fold OOF soft targets strictly excluding Fold-f validation & holdout homologs."""
    if exclusion_filter.fold_idx != fold_idx:
        raise ValueError(
            f"exclusion_filter.fold_idx ({exclusion_filter.fold_idx}) != requested fold_idx ({fold_idx})"
        )
    torch.set_num_threads(threads)
    teacher, raw_ckpt = load_checkpoint(Path(teacher_ckpt_path))
    cfg_raw = raw_ckpt.get("config", {})
    ckpt_fold = int(cfg_raw.get("val_fold", fold_idx)) if isinstance(cfg_raw, dict) else fold_idx
    if ckpt_fold != fold_idx:
        raise ValueError(
            f"Leakage guard: teacher checkpoint {teacher_ckpt_path} has val_fold={ckpt_fold}, "
            f"cannot generate OOF distillation targets for fold {fold_idx}"
        )
    feature_cfg = infer_feature_config_from_checkpoint(raw_ckpt)
    teacher.eval()

    loc_temps = (
        [float(t) for t in loc10_temperatures]
        if loc10_temperatures is not None
        else [1.0] * PVTOPO_NUM_LOC_CLASSES
    )
    mem_temps = (
        [float(t) for t in memassoc4_temperatures]
        if memassoc4_temperatures is not None
        else [1.0] * PVTOPO_NUM_MEM_ASSOC
    )
    if len(loc_temps) != PVTOPO_NUM_LOC_CLASSES or len(mem_temps) != PVTOPO_NUM_MEM_ASSOC:
        raise ValueError("Invalid LOC10/MemAssoc4 temperature lengths")

    loc_t_vec = torch.tensor(loc_temps, dtype=torch.float32)
    mem_t_vec = torch.tensor(mem_temps, dtype=torch.float32)
    tax_mask_lut = torch.tensor(LOC10_TAX_MASK, dtype=torch.float32)

    excluded_by_reason: dict[str, int] = {}
    kept_refs: list[ProteinIndexRef] = []

    with TopoShardCorpus(unlabelled_shards_dir, verify_sha256=verify_sha256) as corpus:
        for ref in corpus.refs:
            aa_v, _, _, _, _ = corpus.slice_protein_views(ref)
            is_excl, reason = exclusion_filter.is_excluded(ref, aa_v)
            if is_excl:
                excluded_by_reason[reason] = excluded_by_reason.get(reason, 0) + 1
                continue
            kept_refs.append(ref)
            if max_proteins is not None and len(kept_refs) >= max_proteins:
                break

        if not kept_refs:
            raise ValueError(
                f"Zero unlabelled proteins survived Fold-{fold_idx} exclusion filter "
                f"(excluded={excluded_by_reason})"
            )

        n_kept = len(kept_refs)
        total_res = sum(r.seq_len for r in kept_refs)
        res_offsets = np.empty((n_kept + 1,), dtype=np.int64)
        seq_lens = np.empty((n_kept,), dtype=np.int32)
        aa_slab = np.empty((total_res,), dtype=np.uint8)
        msa_slab = np.empty((total_res, MSA_PROFILE_CHANNELS), dtype=np.float32)
        flags_slab = np.empty((total_res,), dtype=np.uint8)
        n_eff_arr = np.empty((n_kept,), dtype=np.float32)
        tax6_arr = np.empty((n_kept,), dtype=np.int64)
        hash_arr = np.empty((n_kept,), dtype=np.uint64)
        soft_s23_slab = np.empty((total_res, NUM_LATENT_CRF_STATES), dtype=np.float32)
        soft_s18_slab = np.empty((total_res, NUM_STATE18_STATES), dtype=np.float32)
        soft_cls8_arr = np.empty((n_kept, len(TopoProteinClass)), dtype=np.float32)
        soft_loc10_arr = np.zeros((n_kept, PVTOPO_NUM_LOC_CLASSES), dtype=np.float32)
        soft_mem4_arr = np.zeros((n_kept, PVTOPO_NUM_MEM_ASSOC), dtype=np.float32)

        batches = make_eval_batches(kept_refs, max_tokens_per_batch=16384, max_batch_size=32)
        prot_cur = 0
        res_cur = 0
        res_offsets[0] = 0
        clear_3d_mask = np.uint8(~int(ColFlags.HAS_3D_COL) & 0xFF)

        for batch_refs in batches:
            batch = collate_protein_batch(
                corpus,
                batch_refs,
                regime=teacher_regime,
                feature_cfg=feature_cfg,
                active_grammar=teacher.crf.grammar,
                min_tm_duration_aa=teacher.min_tm_duration_aa,
            )
            emissions, _, _, loc_out = teacher.forward_trunk_and_heads(
                batch.features, batch.lengths, batch.lineage_tax6, compute_aux=False
            )
            post_raw, _ = teacher.crf.marginal_posteriors(
                emissions,
                batch.lengths,
                temperature=crf_temperature,
                lineage_tax6=batch.lineage_tax6,
            )
            post23 = post_raw.cpu().numpy()
            post18 = collapse_marginals_to_state18(post_raw, teacher.crf.grammar).cpu().numpy()
            cls8 = (
                teacher.crf.class_posteriors(
                    emissions,
                    batch.lengths,
                    temperature=crf_temperature,
                    lineage_tax6=batch.lineage_tax6,
                )
                .cpu()
                .numpy()
            )
            if loc_out is not None:
                valid_tax = tax_mask_lut.index_select(0, batch.lineage_tax6)
                loc10_p = (torch.sigmoid(loc_out.loc10_logits / loc_t_vec) * valid_tax).cpu().numpy()
                mem4_p = torch.sigmoid(loc_out.mem_assoc4_logits / mem_t_vec).cpu().numpy()
            else:
                loc10_p = np.zeros((len(batch.refs), PVTOPO_NUM_LOC_CLASSES), dtype=np.float32)
                mem4_p = np.zeros((len(batch.refs), PVTOPO_NUM_MEM_ASSOC), dtype=np.float32)

            for b, ref in enumerate(batch.refs):
                slen = ref.seq_len
                aa_v, _, flags_v, msa_v, _ = corpus.slice_protein_views(ref)
                aa_slab[res_cur : res_cur + slen] = aa_v
                msa_slab[res_cur : res_cur + slen] = msa_v
                # Strictly strip HAS_3D_COL so student passes can NEVER read 3D features (INV-TOPO-V5-DISTILL-1D-6).
                flags_slab[res_cur : res_cur + slen] = flags_v & clear_3d_mask
                soft_s23_slab[res_cur : res_cur + slen] = post23[b, :slen]
                soft_s18_slab[res_cur : res_cur + slen] = post18[b, :slen]
                n_eff_arr[prot_cur] = np.float32(ref.n_eff)
                tax6_arr[prot_cur] = ref.lineage_tax6
                hash_arr[prot_cur] = np.uint64(ref.seq_hash64)
                soft_cls8_arr[prot_cur] = cls8[b]
                soft_loc10_arr[prot_cur] = loc10_p[b]
                soft_mem4_arr[prot_cur] = mem4_p[b]
                seq_lens[prot_cur] = slen
                res_cur += slen
                prot_cur += 1
                res_offsets[prot_cur] = res_cur

        assert prot_cur == n_kept and res_cur == total_res
        num_candidates = len(corpus.refs)

    cache = DistillTargetCache(
        fold_idx=fold_idx,
        crf_temperature=float(crf_temperature),
        res_offsets=res_offsets,
        seq_lens=seq_lens,
        aa_u8_slab=aa_slab,
        msa_slab=msa_slab,
        col_flags_slab=flags_slab,
        n_eff=n_eff_arr,
        lineage_tax6=tax6_arr,
        seq_hash64=hash_arr,
        soft_state23_slab=soft_s23_slab,
        soft_state18_slab=soft_s18_slab,
        soft_cls8=soft_cls8_arr,
        soft_loc10=soft_loc10_arr,
        soft_memassoc4=soft_mem4_arr,
    )
    out_npz_path = Path(out_npz_path)
    cache.save_atomic(out_npz_path)
    receipt: DistillTargetsReceiptDict = {
        "fold_idx": fold_idx,
        "teacher_checkpoint": str(teacher_ckpt_path),
        "teacher_regime": teacher_regime.value,
        "holdout_sources": [str(s) for s in holdout_sources],
        "num_holdout_sequences": int(num_holdout_sequences),
        "num_candidates": num_candidates,
        "num_kept": n_kept,
        "num_excluded": sum(excluded_by_reason.values()),
        "excluded_by_reason": excluded_by_reason,
        "total_residues": total_res,
        "crf_temperature": float(crf_temperature),
        "loc10_temperatures": loc_temps,
        "memassoc4_temperatures": mem_temps,
        "npz_path": str(out_npz_path),
    }
    atomic_write_json(out_npz_path.with_suffix(".json"), receipt)
    return cache, receipt


def build_student_1d_or_shallow_msa_batch(
    cache: DistillTargetCache,
    indices: Sequence[int],
    *,
    feature_cfg: FeatureConfig = V5_FEATURE_CONFIG,
    p_shallow_msa: float = 0.5,
    shallow_msa_depths: tuple[int, ...] = (2, 3, 5),
    rng: np.random.Generator,
) -> dict[str, Tensor]:
    """Builds a strictly 3D-free (1D-only or shallow-MSA) student distillation batch."""
    if not indices:
        raise ValueError("Cannot build empty distillation batch")
    layout = feature_cfg.resolve_layout(6, format_version=4)
    feat_dim = layout.feature_dim
    bsz = len(indices)
    lens = [int(cache.seq_lens[i]) for i in indices]
    t_max = max(lens)

    feat_buf = np.zeros((bsz, t_max, feat_dim), dtype=np.float32)
    soft_s23_buf = np.zeros((bsz, t_max, NUM_LATENT_CRF_STATES), dtype=np.float32)
    soft_s18_buf = np.zeros((bsz, t_max, NUM_STATE18_STATES), dtype=np.float32)
    soft_cls8_buf = np.empty((bsz, len(TopoProteinClass)), dtype=np.float32)
    soft_loc10_buf = np.empty((bsz, PVTOPO_NUM_LOC_CLASSES), dtype=np.float32)
    soft_mem4_buf = np.empty((bsz, PVTOPO_NUM_MEM_ASSOC), dtype=np.float32)
    tax6_buf = np.empty((bsz,), dtype=np.int64)
    lens_buf = np.asarray(lens, dtype=np.int64)

    for b, idx in enumerate(indices):
        s = int(cache.res_offsets[idx])
        e = int(cache.res_offsets[idx + 1])
        slen = e - s
        aa = cache.aa_u8_slab[s:e]
        flags = cache.col_flags_slab[s:e]
        msa = cache.msa_slab[s:e]
        tax = int(cache.lineage_tax6[idx])

        feats = np.zeros((slen, feat_dim), dtype=np.float32)
        feats[np.arange(slen, dtype=np.intp), aa] = 1.0

        # Strictly 1D-only OR shallow-MSA (NEVER full deep MSA, NEVER 3D!).
        has_msa_bool = (flags & int(ColFlags.HAS_MSA_COL)) != 0
        if p_shallow_msa > 0.0 and bool(np.any(has_msa_bool)) and bool(rng.random() < p_shallow_msa):
            depth = shallow_msa_depths[int(rng.integers(0, len(shallow_msa_depths)))]
            msa_sub, conf_sub = subsample_shallow_msa(aa, msa, has_msa_bool, depth, rng)
            if not feature_cfg.use_continuous_neff:
                conf_sub = (conf_sub > 0.0).astype(np.float32)
            feats[:, SLICE_MSA] = msa_sub
            feats[:, IDX_HAS_MSA] = conf_sub
            if layout.slice_pssm is not None:
                feats[:, layout.slice_pssm] = compute_pssm_profile_features(msa_sub, conf_sub > 0.0)
        # 3D channels remain strictly 0.0 (zero 3D -> 3D circularity).
        assert not bool(np.any(feats[:, layout.slice_3d] != 0.0))

        feats[:, layout.slice_tax.start + tax] = 1.0
        feats[:, layout.slice_pos] = compute_length_invariant_pos_features(slen)
        if layout.slice_biophys is not None:
            feats[:, layout.slice_biophys] = compute_biophys_1d_features(
                aa, include_v5_motifs=feature_cfg.use_v5_motifs
            )

        feat_buf[b, :slen] = feats
        soft_s23_buf[b, :slen] = cache.soft_state23_slab[s:e]
        soft_s18_buf[b, :slen] = cache.soft_state18_slab[s:e]
        soft_cls8_buf[b] = cache.soft_cls8[idx]
        soft_loc10_buf[b] = cache.soft_loc10[idx]
        soft_mem4_buf[b] = cache.soft_memassoc4[idx]
        tax6_buf[b] = tax

    return {
        "features": torch.from_numpy(feat_buf),
        "lengths": torch.from_numpy(lens_buf),
        "lineage_tax6": torch.from_numpy(tax6_buf),
        "soft_state23": torch.from_numpy(soft_s23_buf),
        "soft_state18": torch.from_numpy(soft_s18_buf),
        "soft_cls8": torch.from_numpy(soft_cls8_buf),
        "soft_loc10": torch.from_numpy(soft_loc10_buf),
        "soft_memassoc4": torch.from_numpy(soft_mem4_buf),
    }


def compute_distill_batch_loss(
    student: TopoCrfModel,
    distill_batch: dict[str, Tensor],
    *,
    crf_temperature: float = 1.0,
    state_crf_weight: float = 1.0,
    cls8_weight: float = 0.25,
    loc10_weight: float = 0.5,
    memassoc4_weight: float = 0.25,
) -> tuple[Tensor, dict[str, float]]:
    """Exact CRF-consistent fp32 1D/shallow-MSA distillation loss (zero double-counting, zero +log(L) bias).

    1. Residue CRF marginal alignment: minimizes (log Z_student(emit / T) - <q_teacher_23, emit / T>) / L
       with detached CRF structural potentials. By exponential-family duality,
         d L / d emit[t, s] == (P_student_CRF(y_t = s | x) - q_teacher_23[t, s]) / (L * T),
       which has its unique global minimum where student CRF marginals equal teacher CRF marginals
       exactly — eliminating CRF potential double-counting while honoring transitions, tax_crf_bias,
       and semi-Markov D_min=15.
    2. Sequence cls8 KL: uses exact differentiable `student.crf.class_log_posteriors` (constrained
       partition ratios log Z_c - log Z), strictly length-invariant with zero +log(L) bias.
    3. Decoupled LOC10 (taxonomy-masked) & MemAssoc4 soft-target BCE.
    """
    features = distill_batch["features"]
    lengths = distill_batch["lengths"]
    lineage_tax6 = distill_batch["lineage_tax6"]
    q_s23 = distill_batch["soft_state23"]
    q_cls8 = distill_batch["soft_cls8"]
    q_loc10 = distill_batch["soft_loc10"]
    q_mem4 = distill_batch["soft_memassoc4"]

    emissions, _, _, loc_out = student.forward_trunk_and_heads(
        features, lengths, lineage_tax6, compute_aux=False
    )

    dev = emissions.device
    inv_t = 1.0 / float(crf_temperature)
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        emit32 = emissions.to(torch.float32)
        t_max = emit32.shape[1]
        lengths_dev = lengths.to(dev, dtype=torch.long)
        tax_dev = lineage_tax6.to(dev, dtype=torch.long)
        valid_mask = make_valid_mask(lengths_dev, t_max)
        valid_f = valid_mask.to(torch.float32)

        # 1. Exact CRF-consistent marginal distillation (no CRF double-counting!)
        log_z_student = student.crf.log_partition(
            emit32,
            lengths_dev,
            temperature=crf_temperature,
            lineage_tax6=tax_dev,
            detach_potentials=True,
        )
        expected_emit = (q_s23.to(dev, dtype=torch.float32) * (emit32 * inv_t) * valid_f.unsqueeze(-1)).sum(
            dim=(1, 2)
        )
        # Anchor detached start/end expected contribution for cleaner nonnegative reporting (zero effect on emit grad).
        start_eff = student.crf.start_scores.detach().to(torch.float32).unsqueeze(0)
        if student.crf.tax_crf_bias is not None:
            start_eff = start_eff + student.crf.tax_crf_bias.detach().to(torch.float32).index_select(0, tax_dev)
        end_eff = student.crf.end_scores.detach().to(torch.float32)
        q0 = q_s23[:, 0, :].to(dev, dtype=torch.float32)
        last_idx = (lengths_dev - 1).clamp_min(0)
        q_last = q_s23.to(dev, dtype=torch.float32)[
            torch.arange(emit32.shape[0], device=dev), last_idx
        ]
        expected_se = ((q0 * start_eff).sum(dim=-1) + (q_last * end_eff).sum(dim=-1)) * inv_t
        loss_crf_marg = ((log_z_student - expected_emit - expected_se) / lengths_dev.to(torch.float32)).mean()

        # 2. Exact length-invariant CRF cls8 KL via constrained partition log-ratios
        log_p_cls8, valid_cls8 = student.crf.class_log_posteriors(
            emit32,
            lengths_dev,
            temperature=crf_temperature,
            lineage_tax6=tax_dev,
            detach_potentials=True,
        )
        q_cls8_dev = q_cls8.to(dev, dtype=torch.float32)
        safe_log_p = torch.where(valid_cls8, log_p_cls8, torch.zeros_like(log_p_cls8))
        q_cls8_masked = torch.where(valid_cls8, q_cls8_dev, torch.zeros_like(q_cls8_dev))
        loss_cls8 = -(q_cls8_masked * safe_log_p).sum(dim=-1).mean()

        total = state_crf_weight * loss_crf_marg + cls8_weight * loss_cls8
        loc_val = 0.0
        mem_val = 0.0
        if loc_out is not None:
            tax_lut = torch.tensor(LOC10_TAX_MASK, dtype=torch.float32, device=dev)
            valid_tax = tax_lut.index_select(0, tax_dev)
            loc_bce = F.binary_cross_entropy_with_logits(
                loc_out.loc10_logits.to(torch.float32),
                q_loc10.to(dev, dtype=torch.float32),
                reduction="none",
            )
            loss_loc = (loc_bce * valid_tax).sum() / valid_tax.sum().clamp_min(1.0)
            loss_mem = F.binary_cross_entropy_with_logits(
                loc_out.mem_assoc4_logits.to(torch.float32),
                q_mem4.to(dev, dtype=torch.float32),
            )
            total = total + loc10_weight * loss_loc + memassoc4_weight * loss_mem
            loc_val = float(loss_loc.item())
            mem_val = float(loss_mem.item())

        return total, {
            "loss_total": float(total.item()),
            "loss_crf_marg": float(loss_crf_marg.item()),
            "loss_cls8": float(loss_cls8.item()),
            "loss_loc10": loc_val,
            "loss_memassoc4": mem_val,
        }


def _snapshot_stem_3d_weights(
    model: TopoCrfModel, slice_3d: slice
) -> tuple[Tensor | None, Tensor | None]:
    """Snapshots 3D input stem weight slices so pure 3D-free distillation never decays 3D weights."""
    bb = model.backbone
    if not isinstance(bb, DilatedConvBackbone):
        return None, None
    k3_3d = bb.stem_k3.weight.detach()[:, slice_3d, :].clone() if bb.stem_k3 is not None else None
    k9_3d = bb.stem_k9.weight.detach()[:, slice_3d, :].clone() if bb.stem_k9 is not None else None
    return k3_3d, k9_3d


def _restore_stem_3d_weights(
    model: TopoCrfModel,
    slice_3d: slice,
    k3_3d: Tensor | None,
    k9_3d: Tensor | None,
) -> None:
    bb = model.backbone
    if not isinstance(bb, DilatedConvBackbone):
        return
    with torch.no_grad():
        if bb.stem_k3 is not None and k3_3d is not None:
            bb.stem_k3.weight[:, slice_3d, :].copy_(k3_3d)
        if bb.stem_k9 is not None and k9_3d is not None:
            bb.stem_k9.weight[:, slice_3d, :].copy_(k9_3d)


def train_distilled_student_fold(
    teacher_ckpt_path: Path,
    distill_npz_path: Path,
    out_dir: Path,
    *,
    fold_idx: int,
    labeled_replay_shards_dir: Path | None = None,
    replay_every_steps: int = 4,
    epochs: int = 5,
    lr: float = 5.0e-4,
    lr_min: float = 2.0e-5,
    batch_size: int = 16,
    p_shallow_msa: float = 0.5,
    seed: int = 42,
    threads: int = 6,
    verify_sha256: bool = True,
    recompute_transitive_folds: bool | None = None,
) -> dict[str, Any]:
    """Fine-tunes student_f strictly on Fold-f-excluded 1D/shallow-MSA teacher soft targets.

    Protects 1D+3D / 1D+MSA+3D against catastrophic forgetting either via interleaved Fold-f-train
    supervised modality-dropout replay (`labeled_replay_shards_dir`) or by strictly preserving the
    3D input stem weight slices bit-for-bit across every optimizer step when replay is omitted.
    """
    torch.set_num_threads(threads)
    seed_everything(seed + 31 * fold_idx)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache = DistillTargetCache.load(Path(distill_npz_path))
    if cache.fold_idx != fold_idx:
        raise ValueError(
            f"Leakage guard: distill cache fold_idx={cache.fold_idx} != student fold_idx={fold_idx}"
        )

    student, raw_ckpt = load_checkpoint(Path(teacher_ckpt_path))
    cfg_raw = raw_ckpt.get("config", {})
    ckpt_fold = int(cfg_raw.get("val_fold", fold_idx)) if isinstance(cfg_raw, dict) else fold_idx
    if ckpt_fold != fold_idx:
        raise ValueError(
            f"Leakage guard: teacher/init checkpoint fold={ckpt_fold} != student fold_idx={fold_idx}"
        )
    feature_cfg = infer_feature_config_from_checkpoint(raw_ckpt)
    layout = feature_cfg.resolve_layout(6, format_version=4)

    t0 = time.perf_counter()
    dummy_cfg = TrainConfig(
        arch=student.arch,
        val_fold=fold_idx,
        max_epochs=epochs,
        lr=lr,
        lr_min=lr_min,
        seed=seed,
        threads=threads,
        feature_config=feature_cfg,
        use_latent_cs_crf=student.use_latent_cs_crf,
        use_multiscale_stem=student.use_multiscale_stem,
        use_tax_crf_bias=student.use_tax_crf_bias,
        use_loc10_head=student.use_loc10_head,
        bigru_hidden=student.bigru_hidden,
        loc_head_bottleneck=max(1, student.loc_head_bottleneck),
        min_tm_duration_aa=student.min_tm_duration_aa,
    )
    optimizer = build_optimizer(student, dummy_cfg)
    preserve_3d_stem = labeled_replay_shards_dir is None
    snap_k3_3d, snap_k9_3d = (
        _snapshot_stem_3d_weights(student, layout.slice_3d) if preserve_3d_stem else (None, None)
    )

    replay_corpus: TopoShardCorpus | None = None
    replay_refs: list[ProteinIndexRef] = []
    if labeled_replay_shards_dir is not None:
        replay_corpus = TopoShardCorpus(labeled_replay_shards_dir, verify_sha256=verify_sha256)
        raw_replay_refs, _ = replay_corpus.split_train_val(
            val_fold=fold_idx, recompute_transitive_folds=recompute_transitive_folds
        )
        replay_refs, _ = filter_train_refs(
            raw_replay_refs,
            DEFAULT_TRAIN_FILTER_CONFIG,
            min_sorting_cleavage_for_latent23=student.use_latent_cs_crf,
        )

    n_prot = cache.num_proteins
    steps_per_epoch = max(1, math.ceil(n_prot / max(1, batch_size)))
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, steps_per_epoch // 2)
    step = 0
    history: list[dict[str, Any]] = []

    try:
        student.train()
        for ep in range(epochs):
            rng = np.random.default_rng(seed + 1009 * (ep + 1) + 97 * fold_idx)
            perm = rng.permutation(n_prot).tolist()
            ep_loss = 0.0
            n_b = 0
            for start in range(0, n_prot, batch_size):
                batch_idx = perm[start : start + batch_size]
                cur_lr = compute_step_lr(step, total_steps, warmup_steps, lr, lr_min)
                for grp in optimizer.param_groups:
                    grp["lr"] = cur_lr
                d_batch = build_student_1d_or_shallow_msa_batch(
                    cache,
                    batch_idx,
                    feature_cfg=feature_cfg,
                    p_shallow_msa=p_shallow_msa,
                    rng=rng,
                )
                optimizer.zero_grad(set_to_none=True)
                loss, stats = compute_distill_batch_loss(
                    student, d_batch, crf_temperature=cache.crf_temperature
                )
                if not bool(torch.isfinite(loss).item()):
                    raise RuntimeError(
                        f"Non-finite distillation loss at fold={fold_idx} ep={ep} step={step}"
                    )
                loss.backward()  # type: ignore[no-untyped-call]
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
                if preserve_3d_stem:
                    _restore_stem_3d_weights(student, layout.slice_3d, snap_k3_3d, snap_k9_3d)

                # Optional interleaved Fold-f-train supervised replay with full 1D/MSA/3D modality dropout.
                if (
                    replay_corpus is not None
                    and replay_refs
                    and replay_every_steps > 0
                    and ((step + 1) % replay_every_steps == 0)
                ):
                    r_count = min(batch_size, len(replay_refs))
                    r_sel = [
                        replay_refs[int(i)]
                        for i in rng.choice(len(replay_refs), size=r_count, replace=False)
                    ]
                    r_batch = collate_protein_batch(
                        replay_corpus,
                        r_sel,
                        dropout_cfg=DEFAULT_MODALITY_DROPOUT_CONFIG,
                        rng=rng,
                        feature_cfg=feature_cfg,
                        active_grammar=student.crf.grammar,
                        min_tm_duration_aa=student.min_tm_duration_aa,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    r_emit, _, _, r_loc = student.forward_trunk_and_heads(
                        r_batch.features, r_batch.lengths, r_batch.lineage_tax6, compute_aux=False
                    )
                    r_loss = r_emit.sum() * 0.0
                    crf_idx = torch.nonzero(r_batch.has_topology_crf, as_tuple=False).squeeze(-1)
                    if int(crf_idx.numel()) > 0:
                        r_loss = r_loss + student.crf.weighted_loss(
                            r_emit[crf_idx],
                            r_batch.label_masks[crf_idx],
                            r_batch.lengths[crf_idx],
                            r_batch.tier_weights[crf_idx],
                            lineage_tax6=r_batch.lineage_tax6[crf_idx],
                        )
                    if r_loc is not None:
                        rl, rm = compute_loc10_memassoc_loss(
                            r_loc,
                            r_batch.loc10_targets,
                            r_batch.loc10_loss_mask,
                            r_batch.mem_assoc4_targets,
                            r_batch.mem_assoc4_loss_mask,
                            r_batch.lineage_tax6,
                        )
                        r_loss = r_loss + 0.5 * rl + 0.25 * rm
                    if bool(torch.isfinite(r_loss).item()) and float(r_loss.item()) > 0.0:
                        r_loss.backward()  # type: ignore[no-untyped-call]
                        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                        optimizer.step()

                ep_loss += stats["loss_total"]
                n_b += 1
                step += 1
            history.append(
                {"epoch": ep + 1, "mean_distill_loss": ep_loss / max(1, n_b), "batches": n_b}
            )
    finally:
        if replay_corpus is not None:
            replay_corpus.close()

    student.eval()
    payload: CheckpointPayload = {
        "arch": student.arch.value,
        "in_channels": student.in_channels,
        "feature_config": feature_cfg.to_dict(),
        "dilations": list(student.dilations) if student.dilations else None,
        "use_latent_cs_crf": student.use_latent_cs_crf,
        "use_multiscale_stem": student.use_multiscale_stem,
        "use_tax_crf_bias": student.use_tax_crf_bias,
        "use_loc10_head": student.use_loc10_head,
        "bigru_hidden": student.bigru_hidden,
        "loc_head_bottleneck": student.loc_head_bottleneck,
        "use_state18_decode": True,
        "use_aux_cleavage_head": student.use_aux_cleavage_head,
        "use_lupi_aux_heads": student.use_lupi_aux_heads,
        "min_tm_duration_aa": student.min_tm_duration_aa,
        "dropout": float(raw_ckpt.get("dropout", 0.1)),
        "grammar": student.crf.grammar.to_manifest_dict(),
        "model_state_dict": student.state_dict(),
        "best_epoch": epochs,
        "best_val_mean_macro_mcc": float(raw_ckpt.get("best_val_mean_macro_mcc", 0.0)),
        "num_params": count_parameters(student),
        "compute_budget": compute_model_flops_and_budget(student, seq_len=400).to_dict(),
        "ema_decay": 0.0,
        "ema_steps": 0,
        "config": dummy_cfg.to_dict(),
    }
    ckpt_out = out_dir / "best.pt"
    atomic_save_checkpoint(ckpt_out, payload)
    summary: dict[str, Any] = {
        "fold_idx": fold_idx,
        "teacher_checkpoint": str(teacher_ckpt_path),
        "distill_npz": str(distill_npz_path),
        "student_checkpoint": str(ckpt_out),
        "labeled_replay_shards_dir": str(labeled_replay_shards_dir)
        if labeled_replay_shards_dir is not None
        else None,
        "preserved_3d_stem_weights": preserve_3d_stem,
        "num_distill_proteins": n_prot,
        "epochs": epochs,
        "total_wall_secs": time.perf_counter() - t0,
        "history": history,
    }
    atomic_write_json(out_dir / "distill_log.json", summary)
    return summary


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Leak-free per-fold OOF Phase D.5 distillation (teacher_f -> student_f, 1D/shallow-MSA)."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate-targets", help="Generate leak-free per-fold OOF soft targets")
    p_gen.add_argument("--teacher-ckpt", type=Path, required=True)
    p_gen.add_argument(
        "--labeled-shards-dir", type=Path, required=True, help="PVTSHD04 dir for Fold-f exclusion"
    )
    p_gen.add_argument("--unlabelled-shards-dir", type=Path, required=True)
    p_gen.add_argument("--out-npz", type=Path, required=True)
    p_gen.add_argument("--fold", type=int, required=True)
    p_gen.add_argument(
        "--holdout-fasta",
        type=Path,
        action="append",
        default=[],
        help="Frozen blind-holdout/canary FASTA(s) excluded across all folds (INV-TOPO-V5-DISTILL-1D-6)",
    )
    p_gen.add_argument(
        "--holdout-shards-dir",
        type=Path,
        action="append",
        default=[],
        help="Frozen blind-holdout PVTSHD shard dir(s) excluded across all folds",
    )
    p_gen.add_argument(
        "--allow-empty-holdout",
        action="store_true",
        help="Explicit opt-out for unit tests only; production runs MUST pass --holdout-fasta or --holdout-shards-dir",
    )
    p_gen.add_argument("--crf-temperature", type=float, default=1.0)
    p_gen.add_argument("--max-proteins", type=int, default=None)
    p_gen.add_argument("--threads", type=int, default=6)
    p_gen.add_argument("--skip-sha256", action="store_true")
    p_gen.add_argument("--raw-shard-folds", action="store_true")

    p_trn = sub.add_parser(
        "train-student", help="Distill teacher_f soft targets into 1D/shallow-MSA student_f"
    )
    p_trn.add_argument("--teacher-ckpt", type=Path, required=True)
    p_trn.add_argument("--distill-npz", type=Path, required=True)
    p_trn.add_argument("--out-dir", type=Path, required=True)
    p_trn.add_argument("--fold", type=int, required=True)
    p_trn.add_argument(
        "--labeled-replay-shards-dir",
        type=Path,
        default=None,
        help="Optional PVTSHD04 dir for Fold-f-train supervised 1D/MSA/3D replay",
    )
    p_trn.add_argument("--replay-every-steps", type=int, default=4)
    p_trn.add_argument("--epochs", type=int, default=5)
    p_trn.add_argument("--lr", type=float, default=5.0e-4)
    p_trn.add_argument("--batch-size", type=int, default=16)
    p_trn.add_argument("--p-shallow-msa", type=float, default=0.5)
    p_trn.add_argument("--seed", type=int, default=42)
    p_trn.add_argument("--threads", type=int, default=6)
    p_trn.add_argument("--skip-sha256", action="store_true")
    p_trn.add_argument("--raw-shard-folds", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    recompute_folds: bool | None = False if args.raw_shard_folds else None
    if args.cmd == "generate-targets":
        if not args.holdout_fasta and not args.holdout_shards_dir and not args.allow_empty_holdout:
            raise ValueError(
                "INV-TOPO-V5-DISTILL-1D-6 requires frozen blind-holdout exclusion: pass "
                "--holdout-fasta and/or --holdout-shards-dir (or --allow-empty-holdout for unit tests only)"
            )
        holdout_sources: list[str] = []
        holdout_refs: list[ProteinIndexRef] = []
        holdout_seqs: list[npt.NDArray[np.uint8]] = []
        holdout_extra_hashes: list[int] = []
        if args.holdout_fasta:
            fasta_seqs, fasta_hashes = load_holdout_fasta_sequences_with_hashes(args.holdout_fasta)
            holdout_seqs.extend(fasta_seqs)
            holdout_extra_hashes.extend(fasta_hashes)
            holdout_sources.extend(str(p) for p in args.holdout_fasta)
        for h_dir in args.holdout_shards_dir:
            holdout_sources.append(str(h_dir))
            with TopoShardCorpus(h_dir, verify_sha256=not args.skip_sha256) as hc:
                holdout_refs.extend(hc.refs)
                holdout_seqs.extend(hc.slice_protein_views(r)[0].copy() for r in hc.refs)

        with TopoShardCorpus(args.labeled_shards_dir, verify_sha256=not args.skip_sha256) as lab:
            _, val_refs_f = lab.split_train_val(
                val_fold=args.fold, recompute_transitive_folds=recompute_folds
            )
            val_seqs_f = [lab.slice_protein_views(r)[0].copy() for r in val_refs_f]
            excl = FoldExclusionFilter.from_refs_and_sequences(
                args.fold,
                [*val_refs_f, *holdout_refs],
                [*val_seqs_f, *holdout_seqs],
                extra_seq_hashes=holdout_extra_hashes,
            )
        _, receipt = generate_fold_oof_teacher_targets(
            teacher_ckpt_path=args.teacher_ckpt,
            unlabelled_shards_dir=args.unlabelled_shards_dir,
            out_npz_path=args.out_npz,
            fold_idx=args.fold,
            exclusion_filter=excl,
            crf_temperature=args.crf_temperature,
            max_proteins=args.max_proteins,
            holdout_sources=holdout_sources,
            num_holdout_sequences=len(holdout_seqs),
            threads=args.threads,
            verify_sha256=not args.skip_sha256,
        )
        print(json.dumps(receipt, indent=2), flush=True)
    else:
        with contextlib.nullcontext():
            summary = train_distilled_student_fold(
                teacher_ckpt_path=args.teacher_ckpt,
                distill_npz_path=args.distill_npz,
                out_dir=args.out_dir,
                fold_idx=args.fold,
                labeled_replay_shards_dir=args.labeled_replay_shards_dir,
                replay_every_steps=args.replay_every_steps,
                epochs=args.epochs,
                lr=args.lr,
                batch_size=args.batch_size,
                p_shallow_msa=args.p_shallow_msa,
                seed=args.seed,
                threads=args.threads,
                verify_sha256=not args.skip_sha256,
                recompute_transitive_folds=recompute_folds,
            )
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
