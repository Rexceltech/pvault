# SPDX-License-Identifier: AGPL-3.0-or-later
"""Strictly typed on-the-fly shallow-MSA, N-term masking, and construct-aware augmentations (INV-TOPO-V4-SHALLOW-MSA-AUG-5)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TypedDict

import numpy as np
import numpy.typing as npt

from .constants import (
    ALL_SORTING_MASK,
    ALL_SORTING_PRESENCE_FLAGS,
    ALPHA_LOOP_MASK,
    ALPHA_TM_MASK,
    BETA_OMP_MASK,
    MSA_PROFILE_CHANNELS,
    OMP_LOOP_MASK,
    UNKNOWN_AA_U8,
    ColFlags,
    CrfState,
    PresenceFlags,
    TopoProteinClass,
    V5SupervisionFlags,
    neff_to_confidence,
)

_AA_CHARS = "ACDEFGHIKLMNPQRSTVWY"
_AA_CHAR_TO_U8: dict[str, int] = {ch: idx for idx, ch in enumerate(_AA_CHARS)}
_LOG2_20 = math.log2(20.0)

# Canonical N-terminal purification tag library for mature cytosolic Globular chains.
SYNTHETIC_NTERM_TAGS: tuple[str, ...] = (
    "MGSSHHHHHHSSGLVPRGSHM",  # His6-thrombin (pET-15b / pET-28a)
    "MGSSHHHHHHENLYFQG",  # His6-TEV
    "MWSHPQFEKGS",  # Strep-tag II
    "MHHHHHHGS",  # Minimal His6-GS
)
HIS6_TEV_TAG_SEQ = "MGSSHHHHHHENLYFQG"


def encode_tag_aa_u8(seq: str) -> npt.NDArray[np.uint8]:
    """Encodes an ASCII amino-acid tag string into canonical 0..=20 uint8 tokens."""
    out = np.empty((len(seq),), dtype=np.uint8)
    for i, ch in enumerate(seq):
        out[i] = _AA_CHAR_TO_U8.get(ch.upper(), UNKNOWN_AA_U8)
    return out


class AugmentConfigDict(TypedDict):
    """Typed JSON representation of AugmentConfig."""

    p_shallow_msa: float
    shallow_msa_depths: list[int]
    p_nterm_msa_mask: float
    nterm_msa_min: int
    nterm_msa_max: int
    p_mature_crop: float
    mature_crop_min_len: int
    p_synthetic_tag: float
    p_benign_mut_jitter: float
    benign_mut_rate_min: float
    benign_mut_rate_max: float
    p_chimera: float
    chimera_ecto_min_len: int
    chimera_ecto_max_len: int
    chimera_stalk_collar_min: int
    chimera_stalk_collar_max: int


def _require_prob(name: str, val: float) -> None:
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"{name} must be finite and in [0.0, 1.0], got {val!r}")


@dataclass(frozen=True, slots=True)
class AugmentConfig:
    """Training-only shallow-MSA, chimera & construct-aware augmentation probabilities (0 inference cost)."""

    p_shallow_msa: float = 0.0
    shallow_msa_depths: tuple[int, ...] = (2, 3, 5)
    p_nterm_msa_mask: float = 0.0
    nterm_msa_min: int = 5
    nterm_msa_max: int = 30
    p_mature_crop: float = 0.0
    mature_crop_min_len: int = 40
    p_synthetic_tag: float = 0.0
    p_benign_mut_jitter: float = 0.0
    benign_mut_rate_min: float = 0.01
    benign_mut_rate_max: float = 0.02
    p_chimera: float = 0.0
    chimera_ecto_min_len: int = 40
    chimera_ecto_max_len: int = 240
    chimera_stalk_collar_min: int = 5
    chimera_stalk_collar_max: int = 25

    def __post_init__(self) -> None:
        _require_prob("p_shallow_msa", self.p_shallow_msa)
        _require_prob("p_nterm_msa_mask", self.p_nterm_msa_mask)
        _require_prob("p_mature_crop", self.p_mature_crop)
        _require_prob("p_synthetic_tag", self.p_synthetic_tag)
        _require_prob("p_benign_mut_jitter", self.p_benign_mut_jitter)
        _require_prob("p_chimera", self.p_chimera)
        if not self.shallow_msa_depths or any(d < 2 for d in self.shallow_msa_depths):
            raise ValueError(
                f"shallow_msa_depths must contain integers >= 2, got {self.shallow_msa_depths!r}"
            )
        if self.nterm_msa_min < 1 or self.nterm_msa_min > self.nterm_msa_max:
            raise ValueError(
                f"Invalid nterm_msa range [{self.nterm_msa_min}, {self.nterm_msa_max}]"
            )
        if self.mature_crop_min_len < 16:
            raise ValueError(
                f"mature_crop_min_len must be >= 16, got {self.mature_crop_min_len}"
            )
        if (
            not math.isfinite(self.benign_mut_rate_min)
            or not math.isfinite(self.benign_mut_rate_max)
            or self.benign_mut_rate_min < 0.0
            or self.benign_mut_rate_min > self.benign_mut_rate_max
            or self.benign_mut_rate_max > 0.25
        ):
            raise ValueError(
                f"Invalid benign_mut_rate range [{self.benign_mut_rate_min}, {self.benign_mut_rate_max}]"
            )
        if self.chimera_ecto_min_len < 16 or self.chimera_ecto_min_len > self.chimera_ecto_max_len:
            raise ValueError(
                f"Invalid chimera_ecto range [{self.chimera_ecto_min_len}, {self.chimera_ecto_max_len}]"
            )
        if (
            self.chimera_stalk_collar_min < 0
            or self.chimera_stalk_collar_min > self.chimera_stalk_collar_max
        ):
            raise ValueError(
                f"Invalid chimera_stalk_collar range [{self.chimera_stalk_collar_min}, {self.chimera_stalk_collar_max}]"
            )

    @property
    def any_enabled(self) -> bool:
        return (
            self.p_shallow_msa > 0.0
            or self.p_nterm_msa_mask > 0.0
            or self.p_mature_crop > 0.0
            or self.p_synthetic_tag > 0.0
            or self.p_benign_mut_jitter > 0.0
            or self.p_chimera > 0.0
        )

    def to_dict(self) -> AugmentConfigDict:
        return {
            "p_shallow_msa": self.p_shallow_msa,
            "shallow_msa_depths": list(self.shallow_msa_depths),
            "p_nterm_msa_mask": self.p_nterm_msa_mask,
            "nterm_msa_min": self.nterm_msa_min,
            "nterm_msa_max": self.nterm_msa_max,
            "p_mature_crop": self.p_mature_crop,
            "mature_crop_min_len": self.mature_crop_min_len,
            "p_synthetic_tag": self.p_synthetic_tag,
            "p_benign_mut_jitter": self.p_benign_mut_jitter,
            "benign_mut_rate_min": self.benign_mut_rate_min,
            "benign_mut_rate_max": self.benign_mut_rate_max,
            "p_chimera": self.p_chimera,
            "chimera_ecto_min_len": self.chimera_ecto_min_len,
            "chimera_ecto_max_len": self.chimera_ecto_max_len,
            "chimera_stalk_collar_min": self.chimera_stalk_collar_min,
            "chimera_stalk_collar_max": self.chimera_stalk_collar_max,
        }


DEFAULT_AUGMENT_CONFIG = AugmentConfig()
V4_TRAIN_AUGMENT_CONFIG = AugmentConfig(
    p_shallow_msa=0.35,
    shallow_msa_depths=(2, 3, 5),
    p_nterm_msa_mask=0.25,
    nterm_msa_min=5,
    nterm_msa_max=30,
    p_mature_crop=0.20,
    mature_crop_min_len=40,
    p_synthetic_tag=0.15,
    p_benign_mut_jitter=0.20,
    benign_mut_rate_min=0.01,
    benign_mut_rate_max=0.02,
)
V5_TRAIN_AUGMENT_CONFIG = AugmentConfig(
    p_shallow_msa=0.35,
    shallow_msa_depths=(2, 3, 5),
    p_nterm_msa_mask=0.25,
    nterm_msa_min=5,
    nterm_msa_max=30,
    p_mature_crop=0.20,
    mature_crop_min_len=40,
    p_synthetic_tag=0.15,
    p_benign_mut_jitter=0.20,
    benign_mut_rate_min=0.01,
    benign_mut_rate_max=0.02,
    p_chimera=0.08,
    chimera_ecto_min_len=40,
    chimera_ecto_max_len=240,
    chimera_stalk_collar_min=5,
    chimera_stalk_collar_max=25,
)


@dataclass(frozen=True, slots=True)
class RawProteinSample:
    """Mutable-safe owned raw per-residue arrays operated on prior to derived feature/target computation."""

    aa_u8: npt.NDArray[np.uint8]
    label_mask_u16: npt.NDArray[np.uint16]
    col_flags_u8: npt.NDArray[np.uint8]
    msa_f32: npt.NDArray[np.float32]
    s3d_f32: npt.NDArray[np.float32]
    n_eff: float
    cleavage_pos: int
    presence_flags: int
    primary_class: int
    loc10_mask: int = 0
    mem_assoc4_mask: int = 0
    v5_supervision_flags: int = int(V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL)
    is_synthetic_chimera: bool = False


def subsample_shallow_msa(
    aa_u8: npt.NDArray[np.uint8],
    msa_f32: npt.NDArray[np.float32],
    has_msa_col: npt.NDArray[np.bool_],
    n_depth: int,
    rng: np.random.Generator,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Resamples a shallow MSA of depth N >= 2 using exact conditional multinomial sampling.

    Matches pvault::service::pvtopo::summarize_pvtopo_flat_msa:
    - Input msa_f32[t, :20] stores conditional non-gap AA probabilities (sum == 1 when non_gap > 0)
      and msa_f32[t, 20] stores gap_frac g in [0, 1].
    - Generative 21-outcome distribution for each of (N - 1) synthetic homologs:
        P(GAP) = g,  P(AA = a) = (1 - g) * max(p_aa[a], 0) / sum_b max(p_aa[b], 0)
      (falling back to P(GAP) = 1.0 when sum(p_aa) <= 0 or g >= 1.0).
    - Anchors query residue aa_u8[t] once (aa_u8 < 20 as AA; aa_u8 == 20 unknown X as gap).
    - Recomputes exact conditional 20-AA freqs, exact gap_frac = c_gap / N, exact normalized
      Shannon entropy H_2 / log2(20) (with all-gap fallback gap_frac=1.0, norm_entropy=1.0),
      and exact matching continuous N_eff confidence clamp(log2(1 + N) / 6.0, 0, 1).
    """
    if n_depth < 2:
        raise ValueError(f"shallow MSA n_depth must be >= 2, got {n_depth}")
    seq_len = int(aa_u8.shape[0])
    out_msa = np.zeros((seq_len, MSA_PROFILE_CHANNELS), dtype=np.float32)
    out_conf = np.zeros((seq_len,), dtype=np.float32)
    if seq_len == 0:
        return out_msa, out_conf

    depth_conf = np.float32(neff_to_confidence(float(n_depth)))
    n_homologs = n_depth - 1
    inv_n = 1.0 / float(n_depth)

    active_indices = np.flatnonzero(has_msa_col)
    m = int(active_indices.size)
    if m == 0:
        return out_msa, out_conf

    msa_act = msa_f32[active_indices].astype(np.float64, copy=False)
    g_raw = msa_act[:, 20]
    g = np.clip(np.where(np.isfinite(g_raw), g_raw, 0.0), 0.0, 1.0)

    p_raw = msa_act[:, :20]
    p_clean = np.where(np.isfinite(p_raw) & (p_raw > 0.0), p_raw, 0.0)
    p_sum = p_clean.sum(axis=1)

    probs_21 = np.zeros((m, 21), dtype=np.float64)
    has_aa = (p_sum > 0.0) & (g < 1.0)
    if bool(np.any(has_aa)):
        probs_21[has_aa, :20] = (1.0 - g[has_aa, None]) * (
            p_clean[has_aa] / p_sum[has_aa, None]
        )
        probs_21[has_aa, 20] = g[has_aa]
    probs_21[~has_aa, 20] = 1.0

    row_tot = probs_21.sum(axis=1)
    good_tot = row_tot > 0.0
    probs_21[good_tot] /= row_tot[good_tot, None]
    probs_21[~good_tot, :20] = 0.0
    probs_21[~good_tot, 20] = 1.0

    # Vectorized exact Multinomial(n_homologs, probs_21) sampling.
    draws = np.zeros((m, 21), dtype=np.int32)
    row_ids = np.arange(m, dtype=np.intp)
    if n_homologs <= 16:
        cdf = np.cumsum(probs_21, axis=1)
        cdf[:, 20] = 1.0
        u = rng.random((m, n_homologs))
        cats = np.sum(u[:, :, None] > cdf[:, None, :], axis=2)
        for k in range(n_homologs):
            draws[row_ids, cats[:, k]] += 1
    else:
        for row_i in range(m):
            draws[row_i] = rng.multinomial(n_homologs, probs_21[row_i])

    # Anchor query residue once (aa_u8 < 20 as AA; aa_u8 == 20 unknown X as gap).
    q_aa = aa_u8[active_indices].astype(np.intp, copy=False)
    q_col = np.where((q_aa >= 0) & (q_aa < 20), q_aa, 20)
    draws[row_ids, q_col] += 1

    gap_count = draws[:, 20]
    non_gap = n_depth - gap_count
    gap_frac = gap_count.astype(np.float64) * inv_n

    res_msa = np.zeros((m, MSA_PROFILE_CHANNELS), dtype=np.float32)
    has_ng = non_gap > 0
    if bool(np.any(has_ng)):
        freqs = draws[has_ng, :20].astype(np.float64) / non_gap[has_ng, None].astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_f = np.where(freqs > 0.0, np.log2(freqs), 0.0)
        ent_bits = -np.sum(freqs * log_f, axis=1)
        norm_ent = np.clip(ent_bits / _LOG2_20, 0.0, 1.0)
        res_msa[has_ng, :20] = freqs.astype(np.float32)
        res_msa[has_ng, 20] = gap_frac[has_ng].astype(np.float32)
        res_msa[has_ng, 21] = norm_ent.astype(np.float32)
    if bool(np.any(~has_ng)):
        res_msa[~has_ng, 20] = 1.0
        res_msa[~has_ng, 21] = 1.0

    out_msa[active_indices] = res_msa
    out_conf[active_indices] = depth_conf
    return out_msa, out_conf


def apply_nterm_msa_prefix_mask(
    aa_u8: npt.NDArray[np.uint8],
    msa_f32: npt.NDArray[np.float32],
    msa_conf: npt.NDArray[np.float32],
    rng: np.random.Generator,
    *,
    min_width: int = 5,
    max_width: int = 30,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Masks or gap-inflates N-terminal MSA columns 0..U[min_width, max_width] in-place copy."""
    seq_len = int(aa_u8.shape[0])
    out_msa = msa_f32.copy()
    out_conf = msa_conf.copy()
    if seq_len <= min_width:
        return out_msa, out_conf

    hi = min(max_width, seq_len - 1)
    lo = min(min_width, hi)
    width = int(rng.integers(lo, hi + 1))

    if bool(rng.random() < 0.5):
        # Full N-terminal MSA drop (truncated alignment).
        out_msa[:width, :] = 0.0
        out_conf[:width] = 0.0
    else:
        # High-gap inflation simulating truncated orthologs (e.g. Q8IWF2 mouse ortholog).
        high_gap = float(rng.uniform(0.85, 0.95))
        low_conf = np.float32(neff_to_confidence(1.5))
        for t in range(width):
            if float(out_conf[t]) <= 0.0:
                continue
            q_aa = int(aa_u8[t])
            out_msa[t, :20] = 0.0
            if 0 <= q_aa < 20:
                out_msa[t, q_aa] = 1.0
                out_msa[t, 20] = np.float32(high_gap)
                out_msa[t, 21] = 0.0
            else:
                out_msa[t, 20] = 1.0
                out_msa[t, 21] = 1.0
            out_conf[t] = min(out_conf[t], low_conf)
    return out_msa, out_conf


_SORTING_PRIMARY_CLASSES: tuple[int, ...] = (
    int(TopoProteinClass.SEC_SPI),
    int(TopoProteinClass.SEC_SPII),
    int(TopoProteinClass.TAT),
    int(TopoProteinClass.MTP),
    int(TopoProteinClass.CTP),
)
_MET_AA_U8 = np.uint8(_AA_CHAR_TO_U8["M"])


def _prepend_initiator_met(sample: RawProteinSample) -> RawProteinSample:
    """Prepends a synthetic initiator Met onto a cleaved mature chain preserving legal loop state."""
    if sample.aa_u8.size == 0 or int(sample.aa_u8[0]) == int(_MET_AA_U8):
        return sample
    inside_bit = 1 << int(CrfState.INSIDE)
    outside_bit = 1 << int(CrfState.OUTSIDE)
    first_mask = int(sample.label_mask_u16[0])
    if (first_mask & inside_bit) != 0:
        met_mask = np.uint16(inside_bit)
    elif (first_mask & outside_bit) != 0:
        met_mask = np.uint16(outside_bit)
    else:
        return sample
    return RawProteinSample(
        aa_u8=np.concatenate([np.array([_MET_AA_U8], dtype=np.uint8), sample.aa_u8]),
        label_mask_u16=np.concatenate(
            [np.array([met_mask], dtype=np.uint16), sample.label_mask_u16]
        ),
        col_flags_u8=np.concatenate(
            [np.zeros((1,), dtype=np.uint8), sample.col_flags_u8]
        ),
        msa_f32=np.concatenate(
            [np.zeros((1, sample.msa_f32.shape[1]), dtype=np.float32), sample.msa_f32],
            axis=0,
        ),
        s3d_f32=np.concatenate(
            [np.zeros((1, sample.s3d_f32.shape[1]), dtype=np.float32), sample.s3d_f32],
            axis=0,
        ),
        n_eff=sample.n_eff,
        cleavage_pos=0,
        presence_flags=sample.presence_flags,
        primary_class=sample.primary_class,
        loc10_mask=sample.loc10_mask,
        mem_assoc4_mask=sample.mem_assoc4_mask,
        v5_supervision_flags=sample.v5_supervision_flags,
        is_synthetic_chimera=sample.is_synthetic_chimera,
    )


def apply_mature_core_crop(
    sample: RawProteinSample,
    rng: np.random.Generator,
    *,
    min_len: int = 40,
    min_tm_duration_aa: int = 1,
) -> RawProteinSample:
    """Randomly crops mature core strictly past all sorting-signal residues while keeping TM spans intact.

    Supports both native Globular/AlphaTM chains and cleaved mature chains derived from exact-cleavage
    Sec/SPI, Sec/SPII, Tat, mTP, and cTP precursors (paired uncleaved vs. cleaved mature training).
    Enforces start >= max(cleavage_pos, last_sorting_bit_idx + 1) so uncertain-cleavage (1..?)
    sorting peptides and Anti-SP-marginalized prefixes are never sliced into and 0 ALL_SORTING_MASK
    bits remain in the cropped fragment.
    """
    seq_len = int(sample.aa_u8.shape[0])
    if seq_len < max(60, min_len):
        return sample
    # Never crop LOC10-only rows (placeholder GLOBULAR class, label_mask_u16 == 0).
    if (sample.v5_supervision_flags & int(V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL)) == 0:
        return sample

    is_sorting_precursor = sample.primary_class in _SORTING_PRIMARY_CLASSES
    if (
        not is_sorting_precursor
        and sample.primary_class
        not in (
            int(TopoProteinClass.GLOBULAR),
            int(TopoProteinClass.ALPHA_TM),
        )
    ):
        return sample

    masks = sample.label_mask_u16
    sorting_positions = np.flatnonzero((masks & np.uint16(ALL_SORTING_MASK)) != 0)
    last_sorting_end = int(sorting_positions[-1]) + 1 if sorting_positions.size > 0 else 0
    min_start = max(sample.cleavage_pos, last_sorting_end)

    new_primary_class = sample.primary_class
    prepend_met = False

    if is_sorting_precursor:
        # Cleaved mature chain training requires an exact biological cleavage coordinate.
        has_exact_cs = (sample.presence_flags & int(PresenceFlags.HAS_EXACT_CLEAVAGE)) != 0
        if not has_exact_cs or sample.cleavage_pos <= 0 or min_start > seq_len - min_len:
            return sample
        tail_masks = masks[min_start:]
        # Never slice partial beta-barrel OMPs.
        if bool(np.any((tail_masks & np.uint16(BETA_OMP_MASK)) != 0)):
            return sample
        strict_tm_tail = ((tail_masks & np.uint16(ALPHA_TM_MASK)) != 0) & (
            (tail_masks & np.uint16(ALPHA_LOOP_MASK)) == 0
        )
        if bool(np.any(strict_tm_tail)):
            tm_idx = np.flatnonzero(strict_tm_tail) + min_start
            first_tm = int(tm_idx[0])
            last_tm_end = int(tm_idx[-1]) + 1
            if (last_tm_end - first_tm) < min_tm_duration_aa:
                return sample
            max_start = first_tm - 5
            min_end = last_tm_end + 5
            if min_start > max_start or min_end > seq_len:
                return sample
            start = min_start if bool(rng.random() < 0.70) else int(rng.integers(min_start, max_start + 1))
            end_lo = max(min_end, start + min_len)
            if end_lo > seq_len:
                return sample
            end = seq_len if bool(rng.random() < 0.70) else int(rng.integers(end_lo, seq_len + 1))
            new_primary_class = int(TopoProteinClass.ALPHA_TM)
        else:
            max_start = seq_len - min_len
            if bool(rng.random() < 0.70):
                # Exact cleaved mature N-terminus (optionally with recombinant initiator Met).
                start = min_start
                end = seq_len if bool(rng.random() < 0.70) else int(rng.integers(start + min_len, seq_len + 1))
                prepend_met = bool(rng.random() < 0.35)
            else:
                hi_start = min(max_start, min_start + max(1, (seq_len - min_start) // 2))
                start = int(rng.integers(min_start, hi_start + 1))
                end = int(rng.integers(start + min_len, seq_len + 1))
            new_primary_class = int(TopoProteinClass.GLOBULAR)
    elif sample.primary_class == int(TopoProteinClass.GLOBULAR):
        if seq_len < max(80, min_len):
            return sample
        max_start = seq_len - min_len
        if min_start > max_start:
            return sample
        # Cap crop start to avoid discarding > 60% of the mature chain.
        hi_start = min(max_start, min_start + max(1, (seq_len - min_start) // 2))
        start = int(rng.integers(min_start, hi_start + 1))
        min_end = start + min_len
        end = int(rng.integers(min_end, seq_len + 1))
    else:
        if seq_len < max(80, min_len):
            return sample
        # AlphaTM: crop strictly within flanking pure-loop regions, keeping all TM spans + 5 aa collar intact.
        strict_tm = ((masks & np.uint16(ALPHA_TM_MASK)) != 0) & (
            (masks & np.uint16(ALPHA_LOOP_MASK)) == 0
        )
        tm_idx = np.flatnonzero(strict_tm)
        if tm_idx.size == 0:
            return sample
        first_tm = int(tm_idx[0])
        last_tm_end = int(tm_idx[-1]) + 1
        # Verify intact TM span length bound before cropping.
        if (last_tm_end - first_tm) < min_tm_duration_aa:
            return sample
        max_start = first_tm - 5
        min_end = last_tm_end + 5
        if min_start > max_start or min_end > seq_len or (seq_len - min_start) < min_len:
            return sample
        start = int(rng.integers(min_start, max_start + 1))
        end_lo = max(min_end, start + min_len)
        if end_lo > seq_len:
            return sample
        end = int(rng.integers(end_lo, seq_len + 1))

    if start == 0 and end == seq_len:
        return sample
    cropped_masks = masks[start:end].copy()
    if bool(np.any((cropped_masks & np.uint16(ALL_SORTING_MASK)) != 0)):
        return sample

    cleared_flags = sample.presence_flags & ~(
        int(ALL_SORTING_PRESENCE_FLAGS)
        | int(PresenceFlags.HAS_EXACT_CLEAVAGE)
        | int(PresenceFlags.HAS_GOLD269_CLEAVAGE)
    )
    # Trimming either terminus may slice off N-term (SP/mTP/cTP/PTS2) or C-term (KDEL/KKXX/PTS1/GPI)
    # targeting motifs or TM stalks, so always clear LOC10/MemAssoc4 supervision on any cropped sample.
    cleared_v5_flags = sample.v5_supervision_flags & ~(
        int(V5SupervisionFlags.HAS_LOC10_LABEL) | int(V5SupervisionFlags.HAS_MEM_ASSOC4_LABEL)
    )
    cropped = RawProteinSample(
        aa_u8=sample.aa_u8[start:end].copy(),
        label_mask_u16=cropped_masks,
        col_flags_u8=sample.col_flags_u8[start:end].copy(),
        msa_f32=sample.msa_f32[start:end].copy(),
        s3d_f32=sample.s3d_f32[start:end].copy(),
        n_eff=sample.n_eff,
        cleavage_pos=0,
        presence_flags=cleared_flags,
        primary_class=new_primary_class,
        loc10_mask=0,
        mem_assoc4_mask=0,
        v5_supervision_flags=cleared_v5_flags,
        is_synthetic_chimera=sample.is_synthetic_chimera,
    )
    if prepend_met:
        return _prepend_initiator_met(cropped)
    return cropped


def apply_synthetic_nterm_tag(
    sample: RawProteinSample,
    rng: np.random.Generator,
    *,
    tag_seq: str | None = None,
) -> RawProteinSample:
    """Prepends a synthetic N-terminal purification tag onto mature Globular chains.

    Guarantees legal INSIDE -> INSIDE (or OUTSIDE -> OUTSIDE for cleaved secreted mature chains)
    CRF transition and sets col_flags_u8 = 0 (HAS_MSA_COL=0, HAS_3D_COL=0, state_3di=0) on the
    tag prefix so LUPI aux heads never supervise zero-filled tag coords.
    """
    if sample.primary_class != int(TopoProteinClass.GLOBULAR):
        return sample
    if sample.cleavage_pos > 0 or (sample.presence_flags & int(ALL_SORTING_PRESENCE_FLAGS)) != 0:
        return sample
    if sample.aa_u8.size == 0:
        return sample
    inside_bit = 1 << int(CrfState.INSIDE)
    outside_bit = 1 << int(CrfState.OUTSIDE)
    first_mask = int(sample.label_mask_u16[0])
    if (first_mask & inside_bit) != 0:
        loop_bit = inside_bit
    elif (first_mask & outside_bit) != 0:
        loop_bit = outside_bit
    else:
        return sample

    chosen = tag_seq if tag_seq is not None else SYNTHETIC_NTERM_TAGS[int(rng.integers(0, len(SYNTHETIC_NTERM_TAGS)))]
    tag_aa = encode_tag_aa_u8(chosen)
    t_len = int(tag_aa.size)
    if t_len == 0:
        return sample

    tag_masks = np.full((t_len,), loop_bit, dtype=np.uint16)
    tag_flags = np.zeros((t_len,), dtype=np.uint8)
    tag_msa = np.zeros((t_len, sample.msa_f32.shape[1]), dtype=np.float32)
    tag_s3d = np.zeros((t_len, sample.s3d_f32.shape[1]), dtype=np.float32)

    return RawProteinSample(
        aa_u8=np.concatenate([tag_aa, sample.aa_u8]),
        label_mask_u16=np.concatenate([tag_masks, sample.label_mask_u16]),
        col_flags_u8=np.concatenate([tag_flags, sample.col_flags_u8]),
        msa_f32=np.concatenate([tag_msa, sample.msa_f32], axis=0),
        s3d_f32=np.concatenate([tag_s3d, sample.s3d_f32], axis=0),
        n_eff=sample.n_eff,
        cleavage_pos=0,
        presence_flags=sample.presence_flags,
        primary_class=sample.primary_class,
        loc10_mask=sample.loc10_mask,
        mem_assoc4_mask=sample.mem_assoc4_mask,
        v5_supervision_flags=sample.v5_supervision_flags,
        is_synthetic_chimera=sample.is_synthetic_chimera,
    )


def apply_synthetic_chimera(
    ectodomain: RawProteinSample,
    tm_stalk_donor: RawProteinSample,
    rng: np.random.Generator,
    *,
    min_tm_duration_aa: int = 1,
    ecto_min_len: int = 40,
    ecto_max_len: int = 240,
    collar_min: int = 5,
    collar_max: int = 25,
) -> tuple[RawProteinSample, bool]:
    """Splices a soluble/ectodomain loop onto a single-pass AlphaTM stalk with an MSA-depth step jump.

    Enforces INV-TOPO-V5-PARTIAL-SPTM-AND-HARDNEG-1:
    - Produces a 100% legal AlphaTM CRF mask under min_tm_duration_aa.
    - Injects a realistic MSA-depth step jump across the chimera splice junction.
    - STRICTLY zeros loc10_mask, mem_assoc4_mask, HAS_LOC10_LABEL, and HAS_MEM_ASSOC4_LABEL,
      and marks is_synthetic_chimera=True so synthetic chimeras NEVER contaminate LOC10 or
      MemAssoc4 supervision losses.
    """
    if (
        (ectodomain.v5_supervision_flags & int(V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL)) == 0
        or (tm_stalk_donor.v5_supervision_flags & int(V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL)) == 0
    ):
        return ectodomain, False
    if tm_stalk_donor.primary_class != int(TopoProteinClass.ALPHA_TM):
        return ectodomain, False

    d_masks = tm_stalk_donor.label_mask_u16
    d_len = int(tm_stalk_donor.aa_u8.shape[0])
    if d_len < max(30, min_tm_duration_aa + 10):
        return ectodomain, False
    if bool(np.any((d_masks & np.uint16(BETA_OMP_MASK)) != 0)):
        return ectodomain, False

    strict_tm = ((d_masks & np.uint16(ALPHA_TM_MASK)) != 0) & (
        (d_masks & np.uint16(ALPHA_LOOP_MASK)) == 0
    )
    tm_idx = np.flatnonzero(strict_tm)
    if tm_idx.size < min_tm_duration_aa:
        return ectodomain, False
    first_tm = int(tm_idx[0])
    tm_end = first_tm
    while tm_end < d_len and bool(strict_tm[tm_end]):
        tm_end += 1
    if (tm_end - first_tm) < min_tm_duration_aa:
        return ectodomain, False

    d_sort_pos = np.flatnonzero((d_masks & np.uint16(ALL_SORTING_MASK)) != 0)
    d_min_start = int(d_sort_pos[-1]) + 1 if d_sort_pos.size > 0 else 0
    if d_min_start > first_tm:
        return ectodomain, False

    avail_collar = first_tm - d_min_start
    c_hi = min(collar_max, avail_collar)
    c_lo = min(collar_min, c_hi)
    collar = int(rng.integers(c_lo, c_hi + 1)) if c_hi > 0 else 0
    stalk_start = first_tm - collar
    stalk_masks = d_masks[stalk_start:].copy()
    if bool(np.any((stalk_masks & np.uint16(ALL_SORTING_MASK)) != 0)):
        return ectodomain, False

    in_bit = 1 << int(CrfState.INSIDE)
    out_bit = 1 << int(CrfState.OUTSIDE)
    tm_in2out_bit = 1 << int(CrfState.ALPHA_TM_IN_TO_OUT)
    tm_out2in_bit = 1 << int(CrfState.ALPHA_TM_OUT_TO_IN)

    if collar > 0:
        boundary_mask = int(stalk_masks[0])
        if (boundary_mask & out_bit) != 0 and (boundary_mask & in_bit) == 0:
            ecto_loop_bit = out_bit
        elif (boundary_mask & in_bit) != 0 and (boundary_mask & out_bit) == 0:
            ecto_loop_bit = in_bit
        elif (boundary_mask & ALPHA_LOOP_MASK) != 0:
            ecto_loop_bit = boundary_mask & ALPHA_LOOP_MASK
        else:
            return ectodomain, False
    else:
        tm0_mask = int(d_masks[first_tm])
        if (tm0_mask & tm_out2in_bit) != 0 and (tm0_mask & tm_in2out_bit) == 0:
            ecto_loop_bit = out_bit
        elif (tm0_mask & tm_in2out_bit) != 0 and (tm0_mask & tm_out2in_bit) == 0:
            ecto_loop_bit = in_bit
        else:
            ecto_loop_bit = ALPHA_LOOP_MASK

    e_masks = ectodomain.label_mask_u16
    e_len = int(ectodomain.aa_u8.shape[0])
    e_sort_pos = np.flatnonzero((e_masks & np.uint16(ALL_SORTING_MASK)) != 0)
    e_min_start = max(
        ectodomain.cleavage_pos,
        int(e_sort_pos[-1]) + 1 if e_sort_pos.size > 0 else 0,
    )
    if e_len - e_min_start < ecto_min_len:
        return ectodomain, False
    tail_e = e_masks[e_min_start:]
    if bool(np.any((tail_e & np.uint16(ALPHA_TM_MASK | BETA_OMP_MASK | ALL_SORTING_MASK)) != 0)):
        return ectodomain, False

    avail_e = e_len - e_min_start
    frag_hi = min(ecto_max_len, avail_e)
    frag_len = int(rng.integers(ecto_min_len, frag_hi + 1))
    max_e_start = e_len - frag_len
    e_start = (
        int(rng.integers(e_min_start, max_e_start + 1))
        if max_e_start > e_min_start
        else e_min_start
    )
    e_end = e_start + frag_len

    ecto_aa = ectodomain.aa_u8[e_start:e_end].copy()
    ecto_flags = ectodomain.col_flags_u8[e_start:e_end].copy()
    ecto_msa = ectodomain.msa_f32[e_start:e_end].copy()
    ecto_s3d = ectodomain.s3d_f32[e_start:e_end].copy()
    ecto_lmask = np.full((frag_len,), ecto_loop_bit, dtype=np.uint16)

    stalk_aa = tm_stalk_donor.aa_u8[stalk_start:].copy()
    stalk_flags = tm_stalk_donor.col_flags_u8[stalk_start:].copy()
    stalk_msa = tm_stalk_donor.msa_f32[stalk_start:].copy()
    stalk_s3d = tm_stalk_donor.s3d_f32[stalk_start:].copy()

    # Realistic MSA-depth step jump across splice junction: drop or shallow-resample one half.
    msa_bit = np.uint8(int(ColFlags.HAS_MSA_COL))
    if bool(rng.random() < 0.5):
        if bool(rng.random() < 0.5):
            stalk_msa[:] = 0.0
            stalk_flags &= np.uint8(~int(ColFlags.HAS_MSA_COL) & 0xFF)
        else:
            has_m = (stalk_flags & msa_bit) != 0
            if bool(np.any(has_m)):
                stalk_msa, _ = subsample_shallow_msa(
                    stalk_aa, stalk_msa, has_m, int(rng.choice([2, 3, 5])), rng
                )
        out_n_eff = ectodomain.n_eff
    else:
        if bool(rng.random() < 0.5):
            ecto_msa[:] = 0.0
            ecto_flags &= np.uint8(~int(ColFlags.HAS_MSA_COL) & 0xFF)
        else:
            has_m = (ecto_flags & msa_bit) != 0
            if bool(np.any(has_m)):
                ecto_msa, _ = subsample_shallow_msa(
                    ecto_aa, ecto_msa, has_m, int(rng.choice([2, 3, 5])), rng
                )
        out_n_eff = tm_stalk_donor.n_eff

    cleared_pres = (
        tm_stalk_donor.presence_flags
        & ~(
            int(ALL_SORTING_PRESENCE_FLAGS)
            | int(PresenceFlags.HAS_EXACT_CLEAVAGE)
            | int(PresenceFlags.HAS_GOLD269_CLEAVAGE)
        )
    ) | int(PresenceFlags.HAS_ALPHA_TM)

    chimera = RawProteinSample(
        aa_u8=np.concatenate([ecto_aa, stalk_aa]),
        label_mask_u16=np.concatenate([ecto_lmask, stalk_masks]),
        col_flags_u8=np.concatenate([ecto_flags, stalk_flags]),
        msa_f32=np.concatenate([ecto_msa, stalk_msa], axis=0),
        s3d_f32=np.concatenate([ecto_s3d, stalk_s3d], axis=0),
        n_eff=out_n_eff,
        cleavage_pos=0,
        presence_flags=cleared_pres,
        primary_class=int(TopoProteinClass.ALPHA_TM),
        loc10_mask=0,
        mem_assoc4_mask=0,
        v5_supervision_flags=int(V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL),
        is_synthetic_chimera=True,
    )
    return chimera, True


def _compute_protected_mutation_mask(sample: RawProteinSample) -> npt.NDArray[np.bool_]:
    """Marks residues protected from benign point-mutation jitter (cleavage ±5, TM/OMP boundary ±2, sorting prefix)."""
    seq_len = int(sample.aa_u8.shape[0])
    protected = np.zeros((seq_len,), dtype=np.bool_)
    if seq_len == 0:
        return protected

    # Protect initiator Met at position 0.
    protected[0] = True

    # Protect cleavage site ±5 aa (and N-terminal 0..5 if any sorting bits exist).
    masks = sample.label_mask_u16
    if sample.cleavage_pos > 0:
        cs0 = sample.cleavage_pos - 1
        lo = max(0, cs0 - 5)
        hi = min(seq_len, cs0 + 6)
        protected[lo:hi] = True
    if bool(np.any((masks & np.uint16(ALL_SORTING_MASK)) != 0)):
        protected[: min(seq_len, 5)] = True
        # Protect putative lipobox (+1 Cys) / Tat (RR) regions inside sorting prefix.
        sort_idx = np.flatnonzero((masks & np.uint16(ALL_SORTING_MASK)) != 0)
        if sort_idx.size > 0:
            s_end = min(seq_len, int(sort_idx[-1]) + 6)
            if (sample.presence_flags & int(PresenceFlags.HAS_SEC_SPII | PresenceFlags.HAS_TAT)) != 0:
                protected[:s_end] = True

    # Protect TM and BetaOMP boundary residues (±2 aa around any strict TM/OMP boundary).
    for tm_mask, loop_mask in ((ALPHA_TM_MASK, ALPHA_LOOP_MASK), (BETA_OMP_MASK, OMP_LOOP_MASK)):
        strict_tm = ((masks & np.uint16(tm_mask)) != 0) & (
            (masks & np.uint16(loop_mask)) == 0
        )
        if not bool(np.any(strict_tm)):
            continue
        padded = np.zeros((seq_len + 2,), dtype=np.bool_)
        padded[1:-1] = strict_tm
        boundaries = np.flatnonzero(padded[1:] != padded[:-1])
        for b_pos in boundaries:
            bi = int(b_pos)
            lo = max(0, bi - 2)
            hi = min(seq_len, bi + 3)
            protected[lo:hi] = True

    return protected


def apply_benign_mutation_jitter(
    sample: RawProteinSample,
    rng: np.random.Generator,
    *,
    rate_min: float = 0.01,
    rate_max: float = 0.02,
) -> RawProteinSample:
    """Applies 1-2% canonical AA substitution jitter strictly away from cleavage (±5) and TM boundaries (±2)."""
    seq_len = int(sample.aa_u8.shape[0])
    if seq_len < 10:
        return sample
    protected = _compute_protected_mutation_mask(sample)
    eligible = np.flatnonzero(~protected)
    if eligible.size == 0:
        return sample

    rate = float(rng.uniform(rate_min, rate_max))
    n_mut = round(rate * float(eligible.size))
    if n_mut <= 0:
        return sample
    n_mut = min(n_mut, int(eligible.size))

    aa_out = sample.aa_u8.copy()
    chosen_pos = rng.choice(eligible, size=n_mut, replace=False)
    for pos_raw in chosen_pos:
        pos = int(pos_raw)
        orig = int(aa_out[pos])
        if orig < 20:
            # Draw uniformly from the 19 alternative canonical AAs.
            step = int(rng.integers(1, 20))
            aa_out[pos] = (orig + step) % 20
        else:
            aa_out[pos] = int(rng.integers(0, 20))

    return RawProteinSample(
        aa_u8=aa_out,
        label_mask_u16=sample.label_mask_u16,
        col_flags_u8=sample.col_flags_u8,
        msa_f32=sample.msa_f32,
        s3d_f32=sample.s3d_f32,
        n_eff=sample.n_eff,
        cleavage_pos=sample.cleavage_pos,
        presence_flags=sample.presence_flags,
        primary_class=sample.primary_class,
        loc10_mask=sample.loc10_mask,
        mem_assoc4_mask=sample.mem_assoc4_mask,
        v5_supervision_flags=sample.v5_supervision_flags,
        is_synthetic_chimera=sample.is_synthetic_chimera,
    )


def apply_nterm_3d_jitter_or_dropout(
    s3d_out: npt.NDArray[np.float32],
    has_3d_bool: npt.NDArray[np.bool_],
    rng: np.random.Generator,
    *,
    min_width: int = 1,
    max_width: int = 45,
) -> tuple[int, int, bool]:
    """Applies N-terminal 1..45 aa 3D dropout (50%) or continuous HSE/pLDDT/DSSP jitter (50%) in-place."""
    seq_len = int(s3d_out.shape[0])
    if seq_len <= 1:
        return 0, 0, False
    hi = min(max_width, seq_len - 1)
    lo = min(max(1, min_width), hi)
    width = int(rng.integers(lo, hi + 1))

    if bool(rng.random() < 0.5):
        s3d_out[:width, :] = 0.0
        return 0, width, True

    # Respect already-masked/zeroed residues (s3d_out[:, 5] == has_3d_col > 0.5) so jitter never
    # writes non-zero values back into residues dropped by apply_nterm_3d_prefix_mask (LUPI safety).
    active = has_3d_bool[:width] & (s3d_out[:width, 5] > 0.5)
    if bool(np.any(active)):
        idx = np.flatnonzero(active)
        hse_noise = rng.normal(0.0, 0.08, size=idx.size).astype(np.float32)
        plddt_drop = rng.uniform(0.05, 0.25, size=idx.size).astype(np.float32)
        plddt_noise = rng.normal(0.0, 0.05, size=idx.size).astype(np.float32)
        s3d_out[idx, 3] = np.clip(s3d_out[idx, 3] + hse_noise, 0.0, 1.0)
        s3d_out[idx, 4] = np.clip(s3d_out[idx, 4] - plddt_drop + plddt_noise, 0.0, 1.0)
        flip_mask = rng.random(size=idx.size) < 0.20
        if bool(np.any(flip_mask)):
            f_idx = idx[flip_mask]
            s3d_out[f_idx, 0] = 0.0
            s3d_out[f_idx, 1] = 0.0
            s3d_out[f_idx, 2] = 1.0
    return 0, width, False


def apply_construct_augmentations(
    sample: RawProteinSample,
    cfg: AugmentConfig,
    rng: np.random.Generator,
    *,
    min_tm_duration_aa: int = 1,
    chimera_donor: RawProteinSample | None = None,
) -> RawProteinSample:
    """Applies construct-level augmentations strictly BEFORE derived feature/target/mask construction."""
    cur = sample
    if (
        cfg.p_chimera > 0.0
        and chimera_donor is not None
        and cur.primary_class == int(TopoProteinClass.GLOBULAR)
        and (cur.v5_supervision_flags & int(V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL)) != 0
        and bool(rng.random() < cfg.p_chimera)
    ):
        chimera, applied = apply_synthetic_chimera(
            cur,
            chimera_donor,
            rng,
            min_tm_duration_aa=min_tm_duration_aa,
            ecto_min_len=cfg.chimera_ecto_min_len,
            ecto_max_len=cfg.chimera_ecto_max_len,
            collar_min=cfg.chimera_stalk_collar_min,
            collar_max=cfg.chimera_stalk_collar_max,
        )
        if applied:
            cur = chimera
    if not cur.is_synthetic_chimera and cfg.p_mature_crop > 0.0 and bool(rng.random() < cfg.p_mature_crop):
        cur = apply_mature_core_crop(
            cur,
            rng,
            min_len=cfg.mature_crop_min_len,
            min_tm_duration_aa=min_tm_duration_aa,
        )
    if not cur.is_synthetic_chimera and cfg.p_synthetic_tag > 0.0 and bool(rng.random() < cfg.p_synthetic_tag):
        cur = apply_synthetic_nterm_tag(cur, rng)
    if cfg.p_benign_mut_jitter > 0.0 and bool(rng.random() < cfg.p_benign_mut_jitter):
        cur = apply_benign_mutation_jitter(
            cur,
            rng,
            rate_min=cfg.benign_mut_rate_min,
            rate_max=cfg.benign_mut_rate_max,
        )
    return cur


def apply_msa_augmentations(
    aa_u8: npt.NDArray[np.uint8],
    msa_f32: npt.NDArray[np.float32],
    col_flags_u8: npt.NDArray[np.uint8],
    n_eff: float,
    cfg: AugmentConfig,
    rng: np.random.Generator,
    *,
    use_continuous_neff: bool = True,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Constructs active MSA features and per-residue N_eff confidence with optional shallow/N-term augmentations."""
    has_msa_bool = (col_flags_u8 & int(ColFlags.HAS_MSA_COL)) != 0
    if cfg.p_shallow_msa > 0.0 and bool(np.any(has_msa_bool)) and bool(rng.random() < cfg.p_shallow_msa):
        depth_idx = int(rng.integers(0, len(cfg.shallow_msa_depths)))
        n_depth = cfg.shallow_msa_depths[depth_idx]
        msa_out, conf_out = subsample_shallow_msa(aa_u8, msa_f32, has_msa_bool, n_depth, rng)
        if not use_continuous_neff:
            conf_out = (conf_out > 0.0).astype(np.float32)
    else:
        has_msa_f = has_msa_bool.astype(np.float32)
        msa_out = (msa_f32 * has_msa_f[:, None]).astype(np.float32, copy=False)
        base_conf = np.float32(neff_to_confidence(n_eff)) if use_continuous_neff else np.float32(1.0)
        conf_out = has_msa_f * base_conf

    if cfg.p_nterm_msa_mask > 0.0 and bool(np.any(has_msa_bool)) and bool(rng.random() < cfg.p_nterm_msa_mask):
        msa_out, conf_out = apply_nterm_msa_prefix_mask(
            aa_u8,
            msa_out,
            conf_out,
            rng,
            min_width=cfg.nterm_msa_min,
            max_width=cfg.nterm_msa_max,
        )
        if not use_continuous_neff:
            conf_out = (conf_out > 0.0).astype(np.float32)

    return msa_out, conf_out
