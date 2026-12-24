# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exact 13-state & 23-state Latent-CS graph-disjoint partial-label semi-Markov CRF in float32.

Uses @torch.jit.script C++ loops with an analytical Forward-Backward autograd.Function
(Lafferty 2001; Sutton & McCallum 2012) so long chains (L = 4,000+) build zero O(L)
autograd tape while computing exact NaN-free log Z(x), log Z_allowed(x, M), gradients,
and legal-path Viterbi decodings.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypedDict, cast

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor, nn

from .constants import (
    ALL_SORTING_MASK,
    ALL_VALID_CRF_MASK,
    ALL_VALID_LATENT_CRF_MASK,
    ALL_VALID_STATE18_MASK,
    ALPHA_LOOP_MASK,
    ALPHA_TM_MASK,
    ALPHA_WILDCARD_MASK,
    BETA_OMP_MASK,
    LATENT23_ALPHA_LOOP_MASK,
    LATENT23_ALPHA_TM_MASK,
    LATENT23_ALPHA_WILDCARD_MASK,
    LATENT23_BETA_OMP_MASK,
    LATENT23_OMP_LOOP_MASK,
    LATENT23_TO_CANON13,
    LATENT23_TO_STATE18,
    LATENT_SORTING_FAMILIES,
    LINEAGE_TAX6_CHANNELS,
    NUM_CRF_STATES,
    NUM_LATENT_CRF_STATES,
    NUM_STATE18_STATES,
    OMP_LOOP_MASK,
    PVTOPO_MAX_MIN_TM_DURATION_AA,
    STATE18_CS_INDICES,
    STATE18_LEGAL_END_MASK,
    STATE18_LEGAL_START_MASK,
    STATE18_NEXT_STATE_MASKS,
    STATE18_TO_CANON13,
    CrfState,
    LatentCrfState,
    PresenceFlags,
    TopoProteinClass,
)
from .crf_native import (
    crf_backward_dp_native,
    crf_forward_dp_native,
    crf_marginals_dp_native,
    crf_viterbi_dp_native,
)

_MASKED_SENTINEL = -1.0e30
_POSTERIOR_LOG_FLOOR = 1.0e-30
_SUPPORTED_CRF_STATE_COUNTS = (NUM_CRF_STATES, NUM_STATE18_STATES, NUM_LATENT_CRF_STATES)


class CrfGrammarDict(TypedDict):
    """Typed JSON representation of CrfGrammar."""

    num_states: int
    state_names: list[str]
    legal_start_mask: int
    legal_end_mask: int
    next_state_masks: list[int]


def validate_min_tm_duration_aa(min_tm_duration_aa: int) -> int:
    """Validates semi-Markov minimum AlphaTM duration D in 1..=32."""
    d_val = int(min_tm_duration_aa)
    if d_val < 1 or d_val > PVTOPO_MAX_MIN_TM_DURATION_AA:
        raise ValueError(
            f"min_tm_duration_aa must be in 1..={PVTOPO_MAX_MIN_TM_DURATION_AA}, got {min_tm_duration_aa!r}"
        )
    return d_val


def _bitmask(*states: int) -> int:
    m = 0
    for s in states:
        m |= 1 << int(s)
    return m


@dataclass(frozen=True, slots=True)
class CrfGrammar:
    """Immutable 13-state or 23-state Latent-CS graph-disjoint CRF transition grammar."""

    num_states: int
    state_names: tuple[str, ...]
    legal_start_mask: int
    legal_end_mask: int
    next_state_masks: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.num_states not in _SUPPORTED_CRF_STATE_COUNTS:
            raise ValueError(
                f"CrfGrammar expects {NUM_CRF_STATES}, {NUM_STATE18_STATES}, or {NUM_LATENT_CRF_STATES} states, "
                f"got {self.num_states}"
            )
        all_valid = self.all_valid_mask
        if len(self.state_names) != self.num_states:
            raise ValueError("CrfGrammar state_names length mismatch")
        if len(self.next_state_masks) != self.num_states:
            raise ValueError("CrfGrammar next_state_masks length mismatch")
        if self.legal_start_mask == 0 or (self.legal_start_mask & ~all_valid) != 0:
            raise ValueError(f"Invalid legal_start_mask: {self.legal_start_mask:#x}")
        if self.legal_end_mask == 0 or (self.legal_end_mask & ~all_valid) != 0:
            raise ValueError(f"Invalid legal_end_mask: {self.legal_end_mask:#x}")
        for idx, mask in enumerate(self.next_state_masks):
            if mask == 0 or (mask & ~all_valid) != 0:
                raise ValueError(f"Invalid next_state_masks[{idx}]: {mask:#x}")

    @property
    def is_latent23(self) -> bool:
        return self.num_states == NUM_LATENT_CRF_STATES

    @property
    def is_state18(self) -> bool:
        return self.num_states == NUM_STATE18_STATES

    @property
    def all_valid_mask(self) -> int:
        if self.num_states == NUM_LATENT_CRF_STATES:
            return ALL_VALID_LATENT_CRF_MASK
        if self.num_states == NUM_STATE18_STATES:
            return ALL_VALID_STATE18_MASK
        return ALL_VALID_CRF_MASK

    @property
    def alpha_tm_in_to_out_idx(self) -> int:
        return int(LatentCrfState.ALPHA_TM_IN_TO_OUT) if self.is_latent23 else int(CrfState.ALPHA_TM_IN_TO_OUT)

    @property
    def alpha_tm_out_to_in_idx(self) -> int:
        return int(LatentCrfState.ALPHA_TM_OUT_TO_IN) if self.is_latent23 else int(CrfState.ALPHA_TM_OUT_TO_IN)

    @property
    def beta_omp_in_to_out_idx(self) -> int:
        return int(LatentCrfState.BETA_OMP_IN_TO_OUT) if self.is_latent23 else int(CrfState.BETA_OMP_IN_TO_OUT)

    @property
    def beta_omp_out_to_in_idx(self) -> int:
        return int(LatentCrfState.BETA_OMP_OUT_TO_IN) if self.is_latent23 else int(CrfState.BETA_OMP_OUT_TO_IN)

    @property
    def alpha_loop_mask(self) -> int:
        return LATENT23_ALPHA_LOOP_MASK if self.is_latent23 else ALPHA_LOOP_MASK

    @property
    def alpha_tm_mask(self) -> int:
        return LATENT23_ALPHA_TM_MASK if self.is_latent23 else ALPHA_TM_MASK

    @property
    def alpha_wildcard_mask(self) -> int:
        return LATENT23_ALPHA_WILDCARD_MASK if self.is_latent23 else ALPHA_WILDCARD_MASK

    @property
    def omp_loop_mask(self) -> int:
        return LATENT23_OMP_LOOP_MASK if self.is_latent23 else OMP_LOOP_MASK

    @property
    def beta_omp_mask(self) -> int:
        return LATENT23_BETA_OMP_MASK if self.is_latent23 else BETA_OMP_MASK

    @classmethod
    def from_manifest_dict(cls, raw: Mapping[str, object]) -> CrfGrammar:
        raw_names = raw["state_names"]
        raw_masks = raw["next_state_masks"]
        if not isinstance(raw_names, Sequence) or isinstance(raw_names, (str, bytes)):
            raise ValueError("CrfGrammar state_names must be a sequence of strings")
        if not isinstance(raw_masks, Sequence) or isinstance(raw_masks, (str, bytes)):
            raise ValueError("CrfGrammar next_state_masks must be a sequence of ints")
        return cls(
            num_states=int(cast(int, raw["num_states"])),
            state_names=tuple(str(s) for s in raw_names),
            legal_start_mask=int(cast(int, raw["legal_start_mask"])),
            legal_end_mask=int(cast(int, raw["legal_end_mask"])),
            next_state_masks=tuple(int(cast(int, m)) for m in raw_masks),
        )

    @classmethod
    def canonical(cls) -> CrfGrammar:
        """Canonical 13-state graph-disjoint topology grammar matching pvault-topo-train."""
        return cls(
            num_states=13,
            state_names=(
                "Inside",
                "Outside",
                "OmpPeriplasm",
                "OmpOutside",
                "SecSpi",
                "SecSpii",
                "Tat",
                "Mtp",
                "Ctp",
                "AlphaTmInToOut",
                "AlphaTmOutToIn",
                "BetaOmpInToOut",
                "BetaOmpOutToIn",
            ),
            legal_start_mask=8191,
            legal_end_mask=7695,
            next_state_masks=(
                513,
                1026,
                2052,
                4104,
                3094,
                34,
                66,
                1667,
                1795,
                514,
                1025,
                2056,
                4100,
            ),
        )

    @classmethod
    def state18(cls) -> CrfGrammar:
        """Gauge-invariant 18-state semi-Markov decode grammar preserving *_CS spikes (INV-TOPO-V5-STATE18-CS-DECODE-4)."""
        return cls(
            num_states=NUM_STATE18_STATES,
            state_names=(
                "Inside",
                "Outside",
                "OmpPeriplasm",
                "OmpOutside",
                "SecSpiBody",
                "SecSpiiBody",
                "TatBody",
                "MtpBody",
                "CtpBody",
                "AlphaTmInToOut",
                "AlphaTmOutToIn",
                "BetaOmpInToOut",
                "BetaOmpOutToIn",
                "SecSpiCs",
                "SecSpiiCs",
                "TatCs",
                "MtpCs",
                "CtpCs",
            ),
            legal_start_mask=STATE18_LEGAL_START_MASK,
            legal_end_mask=STATE18_LEGAL_END_MASK,
            next_state_masks=STATE18_NEXT_STATE_MASKS,
        )

    @classmethod
    def latent23(cls) -> CrfGrammar:
        """Canonical 23-state Latent Region Sub-State CRF grammar (PVTOPO04, INV-TOPO-V4-CLEAVAGE-AUX-4)."""
        s = LatentCrfState
        next_masks = (
            _bitmask(s.INSIDE, s.ALPHA_TM_IN_TO_OUT),  # 0: INSIDE
            _bitmask(s.OUTSIDE, s.ALPHA_TM_OUT_TO_IN),  # 1: OUTSIDE
            _bitmask(s.OMP_PERIPLASM, s.BETA_OMP_IN_TO_OUT),  # 2: OMP_PERIPLASM
            _bitmask(s.OMP_OUTSIDE, s.BETA_OMP_OUT_TO_IN),  # 3: OMP_OUTSIDE
            _bitmask(s.ALPHA_TM_IN_TO_OUT, s.OUTSIDE),  # 4: ALPHA_TM_IN_TO_OUT
            _bitmask(s.ALPHA_TM_OUT_TO_IN, s.INSIDE),  # 5: ALPHA_TM_OUT_TO_IN
            _bitmask(s.BETA_OMP_IN_TO_OUT, s.OMP_OUTSIDE),  # 6: BETA_OMP_IN_TO_OUT
            _bitmask(s.BETA_OMP_OUT_TO_IN, s.OMP_PERIPLASM),  # 7: BETA_OMP_OUT_TO_IN
            _bitmask(s.SP_N, s.SP_H),  # 8: SP_N
            _bitmask(s.SP_H, s.SP_C),  # 9: SP_H
            _bitmask(s.SP_C, s.SP_CS),  # 10: SP_C
            _bitmask(s.OUTSIDE, s.OMP_PERIPLASM, s.ALPHA_TM_OUT_TO_IN, s.BETA_OMP_IN_TO_OUT),  # 11: SP_CS (1 aa)
            _bitmask(s.LIPO_N, s.LIPO_H),  # 12: LIPO_N
            _bitmask(s.LIPO_H, s.LIPO_CS),  # 13: LIPO_H
            _bitmask(s.OUTSIDE),  # 14: LIPO_CS (1 aa)
            _bitmask(s.TAT_N, s.TAT_H),  # 15: TAT_N
            _bitmask(s.TAT_H, s.TAT_C),  # 16: TAT_H
            _bitmask(s.TAT_C, s.TAT_CS),  # 17: TAT_C
            _bitmask(s.OUTSIDE),  # 18: TAT_CS (1 aa)
            _bitmask(s.MTP_BODY, s.MTP_CS),  # 19: MTP_BODY
            _bitmask(s.INSIDE, s.OUTSIDE, s.ALPHA_TM_IN_TO_OUT, s.ALPHA_TM_OUT_TO_IN),  # 20: MTP_CS (1 aa)
            _bitmask(s.CTP_BODY, s.CTP_CS),  # 21: CTP_BODY
            _bitmask(s.INSIDE, s.OUTSIDE, s.ALPHA_TM_IN_TO_OUT, s.ALPHA_TM_OUT_TO_IN),  # 22: CTP_CS (1 aa)
        )
        legal_start = _bitmask(
            s.INSIDE,
            s.OUTSIDE,
            s.OMP_PERIPLASM,
            s.OMP_OUTSIDE,
            s.ALPHA_TM_IN_TO_OUT,
            s.ALPHA_TM_OUT_TO_IN,
            s.BETA_OMP_IN_TO_OUT,
            s.BETA_OMP_OUT_TO_IN,
            s.SP_N,
            s.LIPO_N,
            s.TAT_N,
            s.MTP_BODY,
            s.CTP_BODY,
        )
        legal_end = _bitmask(
            s.INSIDE,
            s.OUTSIDE,
            s.OMP_PERIPLASM,
            s.OMP_OUTSIDE,
            s.ALPHA_TM_IN_TO_OUT,
            s.ALPHA_TM_OUT_TO_IN,
            s.BETA_OMP_IN_TO_OUT,
            s.BETA_OMP_OUT_TO_IN,
        )
        return cls(
            num_states=NUM_LATENT_CRF_STATES,
            state_names=(
                "Inside",
                "Outside",
                "OmpPeriplasm",
                "OmpOutside",
                "AlphaTmInToOut",
                "AlphaTmOutToIn",
                "BetaOmpInToOut",
                "BetaOmpOutToIn",
                "SpN",
                "SpH",
                "SpC",
                "SpCs",
                "LipoN",
                "LipoH",
                "LipoCs",
                "TatN",
                "TatH",
                "TatC",
                "TatCs",
                "MtpBody",
                "MtpCs",
                "CtpBody",
                "CtpCs",
            ),
            legal_start_mask=legal_start,
            legal_end_mask=legal_end,
            next_state_masks=next_masks,
        )

    def to_manifest_dict(self) -> CrfGrammarDict:
        return {
            "num_states": self.num_states,
            "state_names": list(self.state_names),
            "legal_start_mask": self.legal_start_mask,
            "legal_end_mask": self.legal_end_mask,
            "next_state_masks": list(self.next_state_masks),
        }

    def start_allowed_bool(self) -> Tensor:
        return torch.tensor(
            [bool((self.legal_start_mask >> s) & 1) for s in range(self.num_states)],
            dtype=torch.bool,
        )

    def end_allowed_bool(self) -> Tensor:
        return torch.tensor(
            [bool((self.legal_end_mask >> s) & 1) for s in range(self.num_states)],
            dtype=torch.bool,
        )

    def trans_allowed_bool(self) -> Tensor:
        mat = [
            [bool((self.next_state_masks[u] >> v) & 1) for v in range(self.num_states)]
            for u in range(self.num_states)
        ]
        return torch.tensor(mat, dtype=torch.bool)

    def is_canonical_subgraph(self) -> bool:
        """Returns True iff this grammar is a graph-disjoint subgraph of canonical() or latent23()."""
        canon = CrfGrammar.latent23() if self.is_latent23 else CrfGrammar.canonical()
        if (self.legal_start_mask & ~canon.legal_start_mask) != 0:
            return False
        if (self.legal_end_mask & ~canon.legal_end_mask) != 0:
            return False
        for mask, canon_mask in zip(self.next_state_masks, canon.next_state_masks, strict=True):
            if (mask & ~canon_mask) != 0:
                return False
        return True

    def is_legal_path(
        self,
        path: list[int] | Tensor,
        *,
        min_tm_duration_aa: int = 1,
    ) -> bool:
        """Checks whether a decoded state sequence satisfies start, transition, end, and duration grammar."""
        d_min = validate_min_tm_duration_aa(min_tm_duration_aa)
        seq = [int(x) for x in path.tolist()] if isinstance(path, Tensor) else list(path)
        if not seq:
            return False
        first = seq[0]
        if first < 0 or first >= self.num_states or ((self.legal_start_mask >> first) & 1) == 0:
            return False
        for prev_s, curr_s in itertools.pairwise(seq):
            if curr_s < 0 or curr_s >= self.num_states:
                return False
            if ((self.next_state_masks[prev_s] >> curr_s) & 1) == 0:
                return False
        last = seq[-1]
        if ((self.legal_end_mask >> last) & 1) == 0:
            return False
        if d_min >= 2:
            tm_states = (self.alpha_tm_in_to_out_idx, self.alpha_tm_out_to_in_idx)
            i = 0
            n = len(seq)
            while i < n:
                s = seq[i]
                if s in tm_states:
                    j = i + 1
                    while j < n and seq[j] == s:
                        j += 1
                    if (j - i) < d_min:
                        return False
                    i = j
                else:
                    i += 1
        return True


def collapse_path_to_canon13(path: Sequence[int], grammar: CrfGrammar) -> list[int]:
    """Maps a 13-, 18-, or 23-state decoded path surjectively onto canonical 13-state CrfState indices."""
    if grammar.is_latent23:
        return [LATENT23_TO_CANON13[int(s)] for s in path]
    if grammar.is_state18:
        return [STATE18_TO_CANON13[int(s)] for s in path]
    return [int(s) for s in path]


def collapse_marginals_to_state18(post: Tensor, grammar: CrfGrammar) -> Tensor:
    """Collapses [B, T, 23] latent posteriors onto gauge-invariant [B, T, 18] (*_CS-preserving) posteriors."""
    if grammar.is_state18:
        return post
    if not grammar.is_latent23:
        raise ValueError(
            f"collapse_marginals_to_state18 requires 23-state latent or 18-state grammar, got {grammar.num_states}"
        )
    idx = torch.tensor(LATENT23_TO_STATE18, dtype=torch.long, device=post.device)
    out = torch.zeros(
        (post.shape[0], post.shape[1], NUM_STATE18_STATES),
        dtype=post.dtype,
        device=post.device,
    )
    out.index_add_(2, idx, post)
    return out


def collapse_state18_marginals_to_canon13(post18: Tensor) -> tuple[Tensor, Tensor]:
    """Re-collapses [B, T, 18] posteriors onto canonical [B, T, 13] + separate [B, T, 5] *_CS posteriors."""
    idx = torch.tensor(STATE18_TO_CANON13, dtype=torch.long, device=post18.device)
    c13 = torch.zeros(
        (post18.shape[0], post18.shape[1], NUM_CRF_STATES),
        dtype=post18.dtype,
        device=post18.device,
    )
    c13.index_add_(2, idx, post18)
    cs_idx = torch.tensor(STATE18_CS_INDICES, dtype=torch.long, device=post18.device)
    cs5 = post18.index_select(2, cs_idx).contiguous()
    return c13, cs5


def collapse_marginals_to_canon13(post: Tensor, grammar: CrfGrammar) -> Tensor:
    """Collapses [B, T, S] marginal posteriors onto canonical [B, T, 13] simplex posteriors."""
    if grammar.is_state18:
        c13, _ = collapse_state18_marginals_to_canon13(post)
        return c13
    if not grammar.is_latent23:
        return post
    idx = torch.tensor(LATENT23_TO_CANON13, dtype=torch.long, device=post.device)
    out = torch.zeros(
        (post.shape[0], post.shape[1], NUM_CRF_STATES),
        dtype=post.dtype,
        device=post.device,
    )
    out.index_add_(2, idx, post)
    return out


@torch.no_grad()
def posterior_viterbi_decode_state18(
    post18: Tensor,
    lengths: Tensor,
    *,
    min_tm_duration_aa: int = 1,
) -> tuple[list[list[int]], list[list[int]]]:
    """Gauge-invariant 18-state semi-Markov Posterior-Viterbi returning (canon13_paths, state18_paths)."""
    grammar18 = CrfGrammar.state18()
    dev = post18.device
    log_post = torch.log(post18.to(torch.float32).clamp_min(_POSTERIOR_LOG_FLOOR))
    zeros_s = torch.zeros((NUM_STATE18_STATES,), dtype=torch.float32, device=dev)
    zeros_ss = torch.zeros((NUM_STATE18_STATES, NUM_STATE18_STATES), dtype=torch.float32, device=dev)
    paths18 = crf_viterbi_from_potentials(
        log_post,
        zeros_s,
        zeros_s,
        zeros_ss,
        lengths,
        grammar18,
        min_tm_duration_aa=min_tm_duration_aa,
    )
    paths13 = [[STATE18_TO_CANON13[s] for s in p] for p in paths18]
    return paths13, paths18


_CANON13_NON_SORTING_TO_LATENT23: tuple[tuple[int, int], ...] = (
    (int(CrfState.INSIDE), int(LatentCrfState.INSIDE)),
    (int(CrfState.OUTSIDE), int(LatentCrfState.OUTSIDE)),
    (int(CrfState.OMP_PERIPLASM), int(LatentCrfState.OMP_PERIPLASM)),
    (int(CrfState.OMP_OUTSIDE), int(LatentCrfState.OMP_OUTSIDE)),
    (int(CrfState.ALPHA_TM_IN_TO_OUT), int(LatentCrfState.ALPHA_TM_IN_TO_OUT)),
    (int(CrfState.ALPHA_TM_OUT_TO_IN), int(LatentCrfState.ALPHA_TM_OUT_TO_IN)),
    (int(CrfState.BETA_OMP_IN_TO_OUT), int(LatentCrfState.BETA_OMP_IN_TO_OUT)),
    (int(CrfState.BETA_OMP_OUT_TO_IN), int(LatentCrfState.BETA_OMP_OUT_TO_IN)),
)


def expand_13state_mask_to_latent23(
    label_mask_u16: npt.NDArray[np.uint16],
    *,
    cleavage_pos: int,
    presence_flags: int,
    primary_class: int = int(TopoProteinClass.GLOBULAR),
    widen_clamped_membrane_prefix: bool = False,
) -> npt.NDArray[np.int32]:
    """Deterministically expands 13-state PVTSHD03 uint16 masks into 23-state Latent-CS int32 masks.

    Implements INV-B3:
    - Inspects the actual contiguous sorting-bit prefix [0..prefix_len) for each sorting family.
    - When exact cleavage is active and eff_end = min(cleavage_pos, prefix_len) >= min_chain_len,
      pins *_CS strictly to cs_idx = eff_end - 1 and allows pre_cs_states on 0 <= t < cs_idx.
    - When cleavage is unknown or marginalized, allows pre_cs_states | cs_state on 0..prefix_len.
    - When 0 < prefix_len < min_chain_len (or eff_end < min_chain_len): drops unsatisfiable sorting
      bits if non-sorting bits already exist; widens ultra-short clamped AlphaTM/BetaOMP prefixes
      to loop mask when widen_clamped_membrane_prefix=True; otherwise fails closed with ValueError.
    """
    m13 = np.asarray(label_mask_u16, dtype=np.uint16)
    seq_len = int(m13.shape[0])
    out = np.zeros((seq_len,), dtype=np.int32)
    if seq_len == 0:
        return out

    # 1. Copy all 8 non-sorting state bits directly.
    for c13, l23 in _CANON13_NON_SORTING_TO_LATENT23:
        has_bit = (m13 & np.uint16(1 << c13)) != 0
        out[has_bit] |= np.int32(1 << l23)

    has_exact_cleave = (presence_flags & int(PresenceFlags.HAS_EXACT_CLEAVAGE)) != 0
    non_sort_present = (m13 & np.uint16(~ALL_SORTING_MASK & 0xFFFF)) != 0

    # 2. Expand each sorting family cleanly.
    for fam in LATENT_SORTING_FAMILIES:
        fam_bit = np.uint16(1 << int(fam.canon_state))
        has_fam = (m13 & fam_bit) != 0
        if not bool(np.any(has_fam)):
            continue

        # Actual contiguous prefix length starting at t = 0.
        prefix_len = 0
        while prefix_len < seq_len and bool(has_fam[prefix_len]):
            prefix_len += 1

        if prefix_len == 0:
            # Non-prefix sorting bits cannot be legally entered from t > 0; drop cleanly if non-sorting exists.
            continue

        is_exact_fam = (
            has_exact_cleave
            and ((presence_flags & int(fam.presence_flag)) != 0)
            and cleavage_pos > 0
        )
        eff_end = min(cleavage_pos, prefix_len) if is_exact_fam else prefix_len

        if eff_end < fam.min_chain_len:
            strict_only_prefix = bool(np.any(~non_sort_present[:prefix_len]))
            if not strict_only_prefix:
                # Non-sorting bits already cover 0..prefix_len (marginalized); safely drop unsatisfiable sorting bits.
                continue
            if widen_clamped_membrane_prefix and primary_class in (
                int(TopoProteinClass.ALPHA_TM),
                int(TopoProteinClass.BETA_OMP),
            ):
                loop_fill = (
                    LATENT23_ALPHA_LOOP_MASK
                    if primary_class == int(TopoProteinClass.ALPHA_TM)
                    else LATENT23_OMP_LOOP_MASK
                )
                out[:prefix_len] |= np.int32(loop_fill)
                continue
            raise ValueError(
                f"Sorting prefix length {eff_end} (cleavage_pos={cleavage_pos}, prefix_len={prefix_len}) "
                f"< minimum latent chain length {fam.min_chain_len} for {fam.protein_class.display_name}"
            )

        if is_exact_fam:
            cs_idx = eff_end - 1
            if cs_idx > 0:
                out[:cs_idx] |= np.int32(fam.pre_cs_mask)
            out[cs_idx] |= np.int32(fam.cs_mask)
        else:
            out[:prefix_len] |= np.int32(fam.all_states_mask)

    if bool(np.any(out == 0)):
        bad_idx = int(np.flatnonzero(out == 0)[0])
        raise ValueError(
            f"13-to-23 latent mask expansion produced empty mask at position {bad_idx} "
            f"(orig_mask={int(m13[bad_idx]):#x}, cleavage_pos={cleavage_pos})"
        )
    return out


def verify_mask_satisfiable_with_min_tm_duration(
    label_mask: npt.NDArray[np.uint16] | npt.NDArray[np.int32] | Sequence[int],
    grammar: CrfGrammar,
    min_tm_duration_aa: int = 1,
) -> bool:
    """Verifies that a 13-state or 23-state mask admits >= 1 legal start-to-end path under duration D."""
    d_min = validate_min_tm_duration_aa(min_tm_duration_aa)
    masks = [int(v) for v in np.asarray(label_mask, dtype=np.int64).tolist()]
    if not masks:
        return False
    all_valid = grammar.all_valid_mask
    first = masks[0]
    if first == 0 or (first & ~all_valid) != 0:
        return False
    if d_min == 1:
        reach = first & grammar.legal_start_mask
        if reach == 0:
            return False
        for m in masks[1:]:
            if m == 0 or (m & ~all_valid) != 0:
                return False
            nxt = 0
            for u, adj in enumerate(grammar.next_state_masks):
                if (reach >> u) & 1:
                    nxt |= adj
            reach = nxt & m
            if reach == 0:
                return False
        return (reach & grammar.legal_end_mask) != 0

    tm_a_idx = grammar.alpha_tm_in_to_out_idx
    tm_b_idx = grammar.alpha_tm_out_to_in_idx
    tm_a_bit = 1 << tm_a_idx
    tm_b_bit = 1 << tm_b_idx
    alpha_tm_bits = tm_a_bit | tm_b_bit

    start_allowed = first & grammar.legal_start_mask
    reach_non_tm = start_allowed & ~alpha_tm_bits
    reach_tm_a = 1 if (start_allowed & tm_a_bit) else 0
    reach_tm_b = 1 if (start_allowed & tm_b_bit) else 0
    if reach_non_tm == 0 and reach_tm_a == 0 and reach_tm_b == 0:
        return False

    full_bit = 1 << (d_min - 1)
    step_mask = (1 << d_min) - 1
    next_masks = grammar.next_state_masks
    for m in masks[1:]:
        if m == 0 or (m & ~all_valid) != 0:
            return False
        tm_a_c = (reach_tm_a & full_bit) != 0
        tm_b_c = (reach_tm_b & full_bit) != 0
        eff_prev = reach_non_tm | (tm_a_bit if tm_a_c else 0) | (tm_b_bit if tm_b_c else 0)
        next_from_base = 0
        next_from_non_tm = 0
        for u, adj in enumerate(next_masks):
            b = 1 << u
            if eff_prev & b:
                next_from_base |= adj
            if reach_non_tm & b:
                next_from_non_tm |= adj
        next_non_tm = next_from_base & ~alpha_tm_bits & m
        next_tm_a = ((reach_tm_a << 1) & step_mask) | (full_bit if tm_a_c else 0)
        if next_from_non_tm & tm_a_bit:
            next_tm_a |= 1
        if (m & tm_a_bit) == 0:
            next_tm_a = 0
        next_tm_b = ((reach_tm_b << 1) & step_mask) | (full_bit if tm_b_c else 0)
        if next_from_non_tm & tm_b_bit:
            next_tm_b |= 1
        if (m & tm_b_bit) == 0:
            next_tm_b = 0
        reach_non_tm, reach_tm_a, reach_tm_b = next_non_tm, next_tm_a, next_tm_b
        if reach_non_tm == 0 and reach_tm_a == 0 and reach_tm_b == 0:
            return False

    eff_end = (
        reach_non_tm
        | (tm_a_bit if (reach_tm_a & full_bit) else 0)
        | (tm_b_bit if (reach_tm_b & full_bit) else 0)
    )
    return (eff_end & grammar.legal_end_mask) != 0


def ensure_mask_satisfiable_for_min_tm_duration(
    label_mask: npt.NDArray[np.uint16] | npt.NDArray[np.int32],
    primary_class: int,
    grammar: CrfGrammar,
    min_tm_duration_aa: int = 1,
) -> npt.NDArray[np.int32]:
    """Deterministic multi-step AlphaTM duration-satisfiability relaxation in active 13- or 23-state space."""
    d_min = validate_min_tm_duration_aa(min_tm_duration_aa)
    out = np.asarray(label_mask, dtype=np.int32).copy()
    if d_min == 1 or primary_class != int(TopoProteinClass.ALPHA_TM):
        return out
    if verify_mask_satisfiable_with_min_tm_duration(out, grammar, d_min):
        return out

    tm_mask = grammar.alpha_tm_mask
    loop_mask = grammar.alpha_loop_mask
    wildcard_mask = grammar.alpha_wildcard_mask
    seq_len = int(out.shape[0])
    if seq_len < d_min:
        out[(out & tm_mask) != 0] |= np.int32(wildcard_mask)
        return out

    def _is_strict_tm(val: int) -> bool:
        return (val & tm_mask) != 0 and (val & loop_mask) == 0

    def _is_junction(val: int) -> bool:
        return (val & tm_mask) != 0 and (val & loop_mask) != 0

    runs: list[tuple[int, int]] = []
    i = 0
    while i < seq_len:
        if _is_strict_tm(int(out[i])):
            s = i
            while i < seq_len and _is_strict_tm(int(out[i])):
                i += 1
            runs.append((s, i))
        else:
            i += 1

    # Pass 1: outward collar expansion, preferring right expansion when left boundary is pinned to a sorting CS state.
    cs_bits = (
        _bitmask(
            LatentCrfState.SP_CS,
            LatentCrfState.LIPO_CS,
            LatentCrfState.TAT_CS,
            LatentCrfState.MTP_CS,
            LatentCrfState.CTP_CS,
        )
        if grammar.is_latent23
        else 0
    )
    for s, e in runs:
        run_len = e - s
        touches_j = (s > 0 and _is_junction(int(out[s - 1]))) or (
            e < seq_len and _is_junction(int(out[e]))
        )
        needed = d_min + 1 if touches_j else d_min
        if run_len >= needed:
            continue
        deficit = needed - run_len
        # Do not expand left across a pinned 23-state *_CS boundary (pre_cs cannot transition to AlphaTM).
        left_blocked = s > 0 and ((int(out[s - 1]) & cs_bits) != 0)
        left_avail = 0 if left_blocked else s
        right_avail = seq_len - e
        left_take = min(deficit // 2, left_avail)
        right_take = min(deficit - left_take, right_avail)
        if left_take + right_take < deficit:
            left_take = min(deficit - right_take, left_avail)
        if left_take > 0:
            out[s - left_take : s] |= np.int32(wildcard_mask)
        if right_take > 0:
            out[e : e + right_take] |= np.int32(wildcard_mask)

    if verify_mask_satisfiable_with_min_tm_duration(out, grammar, d_min):
        return out

    # Pass 2: widen remaining short/junction runs themselves (topology-disjoint wildcard).
    for s, e in runs:
        run_len = e - s
        touches_j = (s > 0 and _is_junction(int(out[s - 1]))) or (
            e < seq_len and _is_junction(int(out[e]))
        )
        if run_len < d_min or (touches_j and run_len <= d_min + 1):
            out[s:e] |= np.int32(wildcard_mask)
    if verify_mask_satisfiable_with_min_tm_duration(out, grammar, d_min):
        return out

    # Pass 3: final safety net on conflicting oriented labels (never adds BetaOmp).
    out |= np.int32(wildcard_mask)
    return out


def prepare_nll_label_masks(
    label_mask_u16: npt.NDArray[np.uint16],
    *,
    primary_class: int,
    cleavage_pos: int,
    presence_flags: int,
    grammar: CrfGrammar,
    min_tm_duration_aa: int = 1,
) -> npt.NDArray[np.int32]:
    """Single canonical NLL mask-preparation pipeline shared identically by training and OOF evaluation (INV-B3).

    Order of operations:
    1. If grammar.is_latent23: expand 13-state uint16 -> 23-state int32 with clamped-prefix safety.
    2. Else: cast 13-state uint16 -> int32.
    3. If min_tm_duration_aa > 1: run active-space D_min relaxation directly in the active grammar.
    """
    if grammar.is_latent23:
        active = expand_13state_mask_to_latent23(
            label_mask_u16,
            cleavage_pos=cleavage_pos,
            presence_flags=presence_flags,
            primary_class=primary_class,
            widen_clamped_membrane_prefix=True,
        )
    else:
        active = np.asarray(label_mask_u16, dtype=np.int32)

    if min_tm_duration_aa > 1:
        active = ensure_mask_satisfiable_for_min_tm_duration(
            active, primary_class, grammar, min_tm_duration_aa
        )
    if not verify_mask_satisfiable_with_min_tm_duration(active, grammar, min_tm_duration_aa):
        raise ValueError(
            f"Prepared CRF mask unsatisfiable under {grammar.num_states}-state grammar "
            f"(D_min={min_tm_duration_aa}, primary_class={primary_class}, cleavage_pos={cleavage_pos})"
        )
    return active


def build_expanded_crf_spec(
    grammar: CrfGrammar,
    min_tm_duration_aa: int = 1,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Builds expanded-state semi-Markov CRF mapping & boolean masks for D = min_tm_duration_aa.

    Returns (exp_to_base [E], start_allowed_exp [E], end_allowed_exp [E], trans_allowed_exp [E, E]).
    When D == 1, E == grammar.num_states and tensors equal the base grammar identically.
    """
    d_min = validate_min_tm_duration_aa(min_tm_duration_aa)
    base_start = grammar.start_allowed_bool()
    base_end = grammar.end_allowed_bool()
    base_trans = grammar.trans_allowed_bool()
    if d_min == 1:
        return (
            torch.arange(grammar.num_states, dtype=torch.long),
            base_start,
            base_end,
            base_trans,
        )

    tm_a = grammar.alpha_tm_in_to_out_idx
    tm_b = grammar.alpha_tm_out_to_in_idx
    num_base = grammar.num_states
    num_exp = num_base + 2 * (d_min - 1)
    exp_to_base = list(range(num_base))
    tm_a_steps = [tm_a]
    for _ in range(1, d_min):
        tm_a_steps.append(len(exp_to_base))
        exp_to_base.append(tm_a)
    tm_b_steps = [tm_b]
    for _ in range(1, d_min):
        tm_b_steps.append(len(exp_to_base))
        exp_to_base.append(tm_b)
    assert len(exp_to_base) == num_exp

    start_exp = torch.zeros((num_exp,), dtype=torch.bool)
    end_exp = torch.zeros((num_exp,), dtype=torch.bool)
    trans_exp = torch.zeros((num_exp, num_exp), dtype=torch.bool)

    for b in range(num_base):
        start_exp[b] = base_start[b]
        if b not in (tm_a, tm_b):
            end_exp[b] = base_end[b]
    end_exp[tm_a_steps[-1]] = base_end[tm_a]
    end_exp[tm_b_steps[-1]] = base_end[tm_b]

    for u in range(num_base):
        if u in (tm_a, tm_b):
            continue
        for v in range(num_base):
            if bool(base_trans[u, v]):
                trans_exp[u, v] = True

    for tm_base, steps in ((tm_a, tm_a_steps), (tm_b, tm_b_steps)):
        if bool(base_trans[tm_base, tm_base]):
            for k in range(d_min - 1):
                trans_exp[steps[k], steps[k + 1]] = True
            trans_exp[steps[-1], steps[-1]] = True
        for v in range(num_base):
            if v != tm_base and bool(base_trans[tm_base, v]):
                trans_exp[steps[-1], v] = True

    return (
        torch.tensor(exp_to_base, dtype=torch.long),
        start_exp,
        end_exp,
        trans_exp,
    )


def _build_class_automaton_spec(
    grammar: CrfGrammar,
    min_tm_duration_aa: int,
    protein_class: TopoProteinClass,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Constructs exact zero-subtraction forward automaton for one TopoProteinClass (13- or 23-state)."""
    base_start = grammar.start_allowed_bool()
    base_end = grammar.end_allowed_bool()
    base_trans = grammar.trans_allowed_bool()

    def _subset_spec(
        states: list[int], allowed_starts: set[int]
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        k = len(states)
        s_mask = torch.tensor(
            [bool(base_start[b]) and (b in allowed_starts) for b in states],
            dtype=torch.bool,
        )
        e_mask = torch.tensor([bool(base_end[b]) for b in states], dtype=torch.bool)
        t_mask = torch.zeros((k, k), dtype=torch.bool)
        for i, u in enumerate(states):
            for j, v in enumerate(states):
                if bool(base_trans[u, v]):
                    t_mask[i, j] = True
        return torch.tensor(states, dtype=torch.long), s_mask, e_mask, t_mask

    if protein_class is TopoProteinClass.GLOBULAR:
        return _subset_spec([0, 1, 2, 3], {0, 1, 2, 3})

    if grammar.is_latent23:
        s = LatentCrfState
        if protein_class is TopoProteinClass.SEC_SPI:
            return _subset_spec([int(s.SP_N), int(s.SP_H), int(s.SP_C), int(s.SP_CS), 1, 2], {int(s.SP_N)})
        if protein_class is TopoProteinClass.SEC_SPII:
            return _subset_spec([int(s.LIPO_N), int(s.LIPO_H), int(s.LIPO_CS), 1], {int(s.LIPO_N)})
        if protein_class is TopoProteinClass.TAT:
            return _subset_spec([int(s.TAT_N), int(s.TAT_H), int(s.TAT_C), int(s.TAT_CS), 1], {int(s.TAT_N)})
        if protein_class is TopoProteinClass.MTP:
            return _subset_spec([int(s.MTP_BODY), int(s.MTP_CS), 0, 1], {int(s.MTP_BODY)})
        if protein_class is TopoProteinClass.CTP:
            return _subset_spec([int(s.CTP_BODY), int(s.CTP_CS), 0, 1], {int(s.CTP_BODY)})
        pre_alpha_bases = [0, 1, *range(8, 23)]
        pre_beta_bases = [2, 3, int(s.SP_N), int(s.SP_H), int(s.SP_C), int(s.SP_CS)]
    else:
        if protein_class is TopoProteinClass.SEC_SPI:
            return _subset_spec([4, 1, 2], {4})
        if protein_class is TopoProteinClass.SEC_SPII:
            return _subset_spec([5, 1], {5})
        if protein_class is TopoProteinClass.TAT:
            return _subset_spec([6, 1], {6})
        if protein_class is TopoProteinClass.MTP:
            return _subset_spec([7, 0, 1], {7})
        if protein_class is TopoProteinClass.CTP:
            return _subset_spec([8, 0, 1], {8})
        pre_alpha_bases = [0, 1, 4, 5, 6, 7, 8]
        pre_beta_bases = [2, 3, 4]

    tm_a = grammar.alpha_tm_in_to_out_idx
    tm_b = grammar.alpha_tm_out_to_in_idx
    beta_a = grammar.beta_omp_in_to_out_idx
    beta_b = grammar.beta_omp_out_to_in_idx

    if protein_class is TopoProteinClass.ALPHA_TM:
        d_min = min_tm_duration_aa
        exp_to_base: list[int] = list(pre_alpha_bases)
        pre_idx = {b: i for i, b in enumerate(pre_alpha_bases)}
        tm_a_idx: list[int] = []
        for _ in range(d_min):
            tm_a_idx.append(len(exp_to_base))
            exp_to_base.append(tm_a)
        tm_b_idx: list[int] = []
        for _ in range(d_min):
            tm_b_idx.append(len(exp_to_base))
            exp_to_base.append(tm_b)
        post0 = len(exp_to_base)
        exp_to_base.append(0)
        post1 = len(exp_to_base)
        exp_to_base.append(1)
        post_idx = {0: post0, 1: post1}

        n_st = len(exp_to_base)
        s_mask = torch.zeros((n_st,), dtype=torch.bool)
        e_mask = torch.zeros((n_st,), dtype=torch.bool)
        t_mask = torch.zeros((n_st, n_st), dtype=torch.bool)

        for b, idx in pre_idx.items():
            s_mask[idx] = base_start[b]
        s_mask[tm_a_idx[0]] = base_start[tm_a]
        s_mask[tm_b_idx[0]] = base_start[tm_b]

        e_mask[tm_a_idx[-1]] = base_end[tm_a]
        e_mask[tm_b_idx[-1]] = base_end[tm_b]
        e_mask[post0] = base_end[0]
        e_mask[post1] = base_end[1]

        for u_b, u_i in pre_idx.items():
            for v_b, v_i in pre_idx.items():
                if bool(base_trans[u_b, v_b]):
                    t_mask[u_i, v_i] = True
            if bool(base_trans[u_b, tm_a]):
                t_mask[u_i, tm_a_idx[0]] = True
            if bool(base_trans[u_b, tm_b]):
                t_mask[u_i, tm_b_idx[0]] = True

        for tm_base, steps in ((tm_a, tm_a_idx), (tm_b, tm_b_idx)):
            if bool(base_trans[tm_base, tm_base]):
                for k in range(d_min - 1):
                    t_mask[steps[k], steps[k + 1]] = True
                t_mask[steps[-1], steps[-1]] = True
            for v_b, v_i in post_idx.items():
                if bool(base_trans[tm_base, v_b]):
                    t_mask[steps[-1], v_i] = True

        for u_b, u_i in post_idx.items():
            for v_b, v_i in post_idx.items():
                if bool(base_trans[u_b, v_b]):
                    t_mask[u_i, v_i] = True
            if bool(base_trans[u_b, tm_a]):
                t_mask[u_i, tm_a_idx[0]] = True
            if bool(base_trans[u_b, tm_b]):
                t_mask[u_i, tm_b_idx[0]] = True

        return torch.tensor(exp_to_base, dtype=torch.long), s_mask, e_mask, t_mask

    # TopoProteinClass.BETA_OMP: 1-bit has_seen_beta product automaton
    exp_to_base = [*pre_beta_bases, beta_a, beta_b, 2, 3]
    pre_idx = {b: i for i, b in enumerate(pre_beta_bases)}
    beta_offset = len(pre_beta_bases)
    beta_idx = {beta_a: beta_offset, beta_b: beta_offset + 1}
    post_idx = {2: beta_offset + 2, 3: beta_offset + 3}
    n_st = len(exp_to_base)
    s_mask = torch.zeros((n_st,), dtype=torch.bool)
    e_mask = torch.zeros((n_st,), dtype=torch.bool)
    t_mask = torch.zeros((n_st, n_st), dtype=torch.bool)

    for b, idx in pre_idx.items():
        s_mask[idx] = base_start[b]
    for b, idx in beta_idx.items():
        s_mask[idx] = base_start[b]
        e_mask[idx] = base_end[b]
    for b, idx in post_idx.items():
        e_mask[idx] = base_end[b]

    for u_b, u_i in pre_idx.items():
        for v_b, v_i in pre_idx.items():
            if bool(base_trans[u_b, v_b]):
                t_mask[u_i, v_i] = True
        for v_b, v_i in beta_idx.items():
            if bool(base_trans[u_b, v_b]):
                t_mask[u_i, v_i] = True
    for u_b, u_i in beta_idx.items():
        for v_b, v_i in beta_idx.items():
            if bool(base_trans[u_b, v_b]):
                t_mask[u_i, v_i] = True
        for v_b, v_i in post_idx.items():
            if bool(base_trans[u_b, v_b]):
                t_mask[u_i, v_i] = True
    for u_b, u_i in post_idx.items():
        for v_b, v_i in post_idx.items():
            if bool(base_trans[u_b, v_b]):
                t_mask[u_i, v_i] = True
        for v_b, v_i in beta_idx.items():
            if bool(base_trans[u_b, v_b]):
                t_mask[u_i, v_i] = True

    return torch.tensor(exp_to_base, dtype=torch.long), s_mask, e_mask, t_mask


def unpack_label_mask_u16(label_masks: Tensor, num_states: int = NUM_CRF_STATES) -> Tensor:
    """Converts integer bitmasks [B, T] (int32/int64) into boolean state masks [B, T, S] (13 or 23)."""
    bits = torch.arange(num_states, device=label_masks.device, dtype=torch.int32)
    return ((label_masks.to(torch.int32).unsqueeze(-1) >> bits) & 1).ne(0)


@torch.jit.script
def _masked_lse_script(scores: Tensor, valid: Tensor, dim: int) -> tuple[Tensor, Tensor]:
    any_valid = valid.any(dim=dim)
    sentinel = torch.full_like(scores, -1.0e30)
    safe_scores = torch.where(valid, scores, sentinel)
    max_vals = safe_scores.max(dim=dim, keepdim=True).values
    shifted = torch.where(valid, safe_scores - max_vals, sentinel)
    exp_sum = torch.exp(shifted).sum(dim=dim).clamp_min(1.0e-38)
    lse = max_vals.squeeze(dim) + torch.log(exp_sum)
    out = torch.where(any_valid, lse, torch.zeros_like(lse))
    return out, any_valid


@torch.jit.script
def _crf_forward_dp_script(
    emit_t: Tensor,
    start_s: Tensor,
    end_s: Tensor,
    trans_s: Tensor,
    lengths: Tensor,
    allowed_t: Tensor,
    start_allowed: Tensor,
    end_allowed: Tensor,
    trans_allowed: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    t_max = emit_t.shape[0]
    batch_size = emit_t.shape[1]
    num_states = emit_t.shape[2]

    alpha = torch.zeros((t_max, batch_size, num_states), dtype=torch.float32, device=emit_t.device)
    alpha_valid = torch.zeros((t_max, batch_size, num_states), dtype=torch.bool, device=emit_t.device)
    zeros_bs = torch.zeros((batch_size, num_states), dtype=torch.float32, device=emit_t.device)

    v0 = start_allowed.unsqueeze(0) & allowed_t[0]
    a0 = torch.where(v0, start_s.unsqueeze(0) + emit_t[0], zeros_bs)
    alpha[0] = a0
    alpha_valid[0] = v0

    trans_1ss = trans_s.unsqueeze(0)
    trans_allowed_1ss = trans_allowed.unsqueeze(0)
    prev_a = a0
    prev_v = v0

    for t in range(1, t_max):
        cand = prev_a.unsqueeze(2) + trans_1ss + emit_t[t].unsqueeze(1)
        cand_v = prev_v.unsqueeze(2) & trans_allowed_1ss & allowed_t[t].unsqueeze(1)
        next_a, next_v = _masked_lse_script(cand, cand_v, 1)
        alpha[t] = next_a
        alpha_valid[t] = next_v
        prev_a = next_a
        prev_v = next_v

    b_idx = torch.arange(batch_size, device=emit_t.device)
    last_idx = lengths - 1
    last_a = alpha[last_idx, b_idx]
    last_v = alpha_valid[last_idx, b_idx] & end_allowed.unsqueeze(0)
    log_z, end_any = _masked_lse_script(last_a + end_s.unsqueeze(0), last_v, 1)
    return log_z, end_any, alpha, alpha_valid


@torch.jit.script
def _crf_backward_dp_script(
    grad_log_z: Tensor,
    emit_t: Tensor,
    end_s: Tensor,
    trans_s: Tensor,
    lengths: Tensor,
    allowed_t: Tensor,
    end_allowed: Tensor,
    trans_allowed: Tensor,
    log_z: Tensor,
    alpha: Tensor,
    alpha_valid: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    t_max = emit_t.shape[0]
    batch_size = emit_t.shape[1]
    num_states = emit_t.shape[2]

    grad_emit_t = torch.zeros_like(emit_t)
    grad_trans = torch.zeros((num_states, num_states), dtype=torch.float32, device=emit_t.device)
    grad_end = torch.zeros((num_states,), dtype=torch.float32, device=emit_t.device)
    grad_start = torch.zeros((num_states,), dtype=torch.float32, device=emit_t.device)

    zeros_bs = torch.zeros((batch_size, num_states), dtype=torch.float32, device=emit_t.device)
    zeros_bss = torch.zeros((batch_size, num_states, num_states), dtype=torch.float32, device=emit_t.device)
    beta_next = zeros_bs
    beta_next_v = torch.zeros((batch_size, num_states), dtype=torch.bool, device=emit_t.device)

    trans_1ss = trans_s.unsqueeze(0)
    trans_allowed_1ss = trans_allowed.unsqueeze(0)
    end_1s = end_s.unsqueeze(0)
    end_allowed_1s = end_allowed.unsqueeze(0)
    log_z_b1 = log_z.unsqueeze(1)
    log_z_b11 = log_z.unsqueeze(1).unsqueeze(2)
    gz_b1 = grad_log_z.unsqueeze(1)
    gz_b11 = grad_log_z.unsqueeze(1).unsqueeze(2)
    last_idx = lengths - 1

    for t in range(t_max - 1, -1, -1):
        is_last = (last_idx == t).unsqueeze(1)
        is_active = (t < lengths).unsqueeze(1)
        end_v_here = end_allowed_1s & allowed_t[t]
        end_b_here = torch.where(end_v_here, end_1s, zeros_bs)

        if t == t_max - 1:
            beta_cur = torch.where(is_last, end_b_here, zeros_bs)
            beta_cur_v = is_last & end_v_here
        else:
            emit_plus_beta = emit_t[t + 1] + beta_next
            cand_b = trans_1ss + emit_plus_beta.unsqueeze(1)
            cand_bv = trans_allowed_1ss & beta_next_v.unsqueeze(1) & allowed_t[t].unsqueeze(2)
            from_next_b, from_next_bv = _masked_lse_script(cand_b, cand_bv, 2)

            beta_cur = torch.where(is_last, end_b_here, from_next_b)
            beta_cur_v = torch.where(is_last, end_v_here, from_next_bv)

            edge_active = ((t + 1) < lengths).unsqueeze(1).unsqueeze(2)
            edge_v = (
                edge_active
                & alpha_valid[t].unsqueeze(2)
                & trans_allowed_1ss
                & beta_next_v.unsqueeze(1)
            )
            edge_log_p = (alpha[t].unsqueeze(2) + cand_b - log_z_b11).clamp_max(20.0)
            edge_p = torch.where(edge_v, torch.exp(edge_log_p), zeros_bss)
            grad_trans = grad_trans + (edge_p * gz_b11).sum(dim=0)

        st_v = is_active & alpha_valid[t] & beta_cur_v
        st_log_p = (alpha[t] + beta_cur - log_z_b1).clamp_max(20.0)
        st_p = torch.where(st_v, torch.exp(st_log_p), zeros_bs)
        w_st_p = st_p * gz_b1
        grad_emit_t[t] = w_st_p
        grad_end = grad_end + torch.where(is_last, w_st_p, zeros_bs).sum(dim=0)
        if t == 0:
            grad_start = w_st_p.sum(dim=0)

        beta_next = beta_cur
        beta_next_v = beta_cur_v

    return grad_emit_t, grad_start, grad_end, grad_trans


@torch.jit.script
def _viterbi_dp_script(
    emit_t: Tensor,
    start_s: Tensor,
    end_s: Tensor,
    trans_s: Tensor,
    lengths: Tensor,
    start_allowed: Tensor,
    end_allowed: Tensor,
    trans_allowed: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    t_max = emit_t.shape[0]
    batch_size = emit_t.shape[1]
    num_states = emit_t.shape[2]

    neg_inf = torch.full((batch_size, num_states), -1.0e30, dtype=torch.float32, device=emit_t.device)
    valid = start_allowed.unsqueeze(0).expand(batch_size, num_states)
    score = torch.where(valid, start_s.unsqueeze(0) + emit_t[0], neg_inf)

    backpointers = torch.zeros((t_max, batch_size, num_states), dtype=torch.int64, device=emit_t.device)
    trans_1ss = trans_s.unsqueeze(0)
    trans_allowed_1ss = trans_allowed.unsqueeze(0)
    neg_bss = torch.full((batch_size, num_states, num_states), -1.0e30, dtype=torch.float32, device=emit_t.device)
    steps = torch.arange(t_max, device=emit_t.device)
    active_tb = steps.unsqueeze(1) < lengths.unsqueeze(0)

    for t in range(1, t_max):
        cand = score.unsqueeze(2) + trans_1ss + emit_t[t].unsqueeze(1)
        cand_valid = valid.unsqueeze(2) & trans_allowed_1ss
        safe_cand = torch.where(cand_valid, cand, neg_bss)
        best_scores, best_prev = safe_cand.max(dim=1)
        next_valid = cand_valid.any(dim=1)
        active = active_tb[t].unsqueeze(1)
        score = torch.where(active, torch.where(next_valid, best_scores, neg_inf), score)
        valid = torch.where(active, next_valid, valid)
        backpointers[t] = best_prev

    final_valid = valid & end_allowed.unsqueeze(0)
    final_scores = torch.where(final_valid, score + end_s.unsqueeze(0), neg_inf)
    best_last = final_scores.argmax(dim=1)
    return best_last, final_valid.any(dim=1), backpointers


@torch.jit.script
def _crf_marginals_dp_script(
    emit_t: Tensor,
    start_s: Tensor,
    end_s: Tensor,
    trans_s: Tensor,
    lengths: Tensor,
    start_allowed: Tensor,
    end_allowed: Tensor,
    trans_allowed: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact fp32 Forward-Backward marginal posteriors P(y_t = s | x) and log Z(x)."""
    t_max = emit_t.shape[0]
    batch_size = emit_t.shape[1]
    num_states = emit_t.shape[2]

    ones_t = torch.ones((t_max, batch_size, num_states), dtype=torch.bool, device=emit_t.device)
    log_z, end_any, alpha, alpha_valid = _crf_forward_dp_script(
        emit_t,
        start_s,
        end_s,
        trans_s,
        lengths,
        ones_t,
        start_allowed,
        end_allowed,
        trans_allowed,
    )

    post_t = torch.zeros((t_max, batch_size, num_states), dtype=torch.float32, device=emit_t.device)
    zeros_bs = torch.zeros((batch_size, num_states), dtype=torch.float32, device=emit_t.device)
    beta_next = zeros_bs
    beta_next_v = torch.zeros((batch_size, num_states), dtype=torch.bool, device=emit_t.device)

    trans_1ss = trans_s.unsqueeze(0)
    trans_allowed_1ss = trans_allowed.unsqueeze(0)
    end_1s = end_s.unsqueeze(0)
    end_allowed_1s = end_allowed.unsqueeze(0)
    last_idx = lengths - 1

    for t in range(t_max - 1, -1, -1):
        is_last = (last_idx == t).unsqueeze(1)
        is_active = (t < lengths).unsqueeze(1)
        end_b_here = torch.where(end_allowed_1s, end_1s, zeros_bs)

        if t == t_max - 1:
            beta_cur = torch.where(is_last, end_b_here, zeros_bs)
            beta_cur_v = is_last & end_allowed_1s
        else:
            emit_plus_beta = emit_t[t + 1] + beta_next
            cand_b = trans_1ss + emit_plus_beta.unsqueeze(1)
            cand_bv = trans_allowed_1ss & beta_next_v.unsqueeze(1)
            from_next_b, from_next_bv = _masked_lse_script(cand_b, cand_bv, 2)

            beta_cur = torch.where(is_last, end_b_here, from_next_b)
            beta_cur_v = torch.where(is_last, end_allowed_1s, from_next_bv)

        st_v = is_active & alpha_valid[t] & beta_cur_v
        joint_log = alpha[t] + beta_cur
        sentinel = torch.full_like(joint_log, -1.0e30)
        safe_joint = torch.where(st_v, joint_log, sentinel)
        row_max = safe_joint.max(dim=1, keepdim=True).values
        shifted = torch.where(st_v, safe_joint - row_max, sentinel)
        weights = torch.where(st_v, torch.exp(shifted), zeros_bs)
        row_sum = weights.sum(dim=1, keepdim=True).clamp_min(1.0e-38)
        row_any = st_v.any(dim=1, keepdim=True)
        st_p = torch.where(st_v & row_any, weights / row_sum, zeros_bs)
        post_t[t] = st_p

        beta_next = beta_cur
        beta_next_v = beta_cur_v

    return post_t.transpose(0, 1).contiguous(), log_z, end_any


def _require_positive_temperature(temperature: float) -> float:
    t_val = float(temperature)
    if not math.isfinite(t_val) or t_val <= 0.0:
        raise ValueError(f"CRF temperature must be finite and > 0.0, got {temperature!r}")
    return t_val


def _apply_start_bias_t0(
    emit_t: Tensor,
    start_bias: Tensor | None,
) -> Tensor:
    """Applies O(1) per-sequence start potential bias [B, S] strictly at t=0 (never t>=1)."""
    if start_bias is None:
        return emit_t
    if start_bias.ndim != 2 or start_bias.shape[0] != emit_t.shape[1] or start_bias.shape[1] != emit_t.shape[2]:
        raise ValueError(
            f"start_bias shape {tuple(start_bias.shape)} != expected ({emit_t.shape[1]}, {emit_t.shape[2]})"
        )
    out = emit_t.clone()
    out[0] = out[0] + start_bias.to(device=emit_t.device, dtype=emit_t.dtype)
    return out


@torch.no_grad()
def crf_viterbi_from_potentials(
    emissions: Tensor,
    start_scores: Tensor,
    end_scores: Tensor,
    transitions: Tensor,
    lengths: Tensor,
    grammar: CrfGrammar,
    *,
    min_tm_duration_aa: int = 1,
    start_bias: Tensor | None = None,
) -> list[list[int]]:
    """Exact fp32 legal-path Viterbi decoding from explicit potential tensors."""
    d_min = validate_min_tm_duration_aa(min_tm_duration_aa)
    with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
        emit_t = _apply_start_bias_t0(
            emissions.to(torch.float32).transpose(0, 1).contiguous(), start_bias
        )
        t_max = emit_t.shape[0]
        if t_max == 0:
            raise ValueError("CRF cannot Viterbi-decode 0-length sequences")
        if int(lengths.min().item()) <= 0 or int(lengths.max().item()) > t_max:
            raise ValueError(f"Invalid CRF sequence lengths for T={t_max}")
        dev = emit_t.device
        exp_to_base, start_al, end_al, trans_al = build_expanded_crf_spec(grammar, d_min)
        exp_to_base_dev = exp_to_base.to(dev)
        start_f = start_scores.to(device=dev, dtype=torch.float32)
        end_f = end_scores.to(device=dev, dtype=torch.float32)
        trans_f = transitions.to(device=dev, dtype=torch.float32)
        if d_min > 1:
            emit_exp = emit_t.index_select(2, exp_to_base_dev).contiguous()
            start_exp = start_f.index_select(0, exp_to_base_dev)
            end_exp = end_f.index_select(0, exp_to_base_dev)
            trans_exp = trans_f[exp_to_base_dev[:, None], exp_to_base_dev[None, :]].contiguous()
        else:
            emit_exp, start_exp, end_exp, trans_exp = emit_t, start_f, end_f, trans_f
        native_vit = crf_viterbi_dp_native(
            emit_exp,
            start_exp,
            end_exp,
            trans_exp,
            lengths,
            start_al.to(dev),
            end_al.to(dev),
            trans_al.to(dev),
        )
        if native_vit is not None:
            best_last, valid_end, backpointers = native_vit
        else:
            best_last, valid_end, backpointers = _viterbi_dp_script(
                emit_exp,
                start_exp,
                end_exp,
                trans_exp,
                lengths,
                start_al.to(dev),
                end_al.to(dev),
                trans_al.to(dev),
            )
        if not bool(valid_end.all().item()):
            raise ValueError("No legal end state reachable during Viterbi decode")
        bp_cpu = backpointers.cpu().numpy()
        last_list = [int(v) for v in best_last.cpu().tolist()]
        lengths_list = [int(v) for v in lengths.cpu().tolist()]
        base_map = [int(v) for v in exp_to_base.tolist()]

        paths: list[list[int]] = []
        for b, seq_len in enumerate(lengths_list):
            curr = last_list[b]
            rev_path = [base_map[curr]]
            for t in range(seq_len - 1, 0, -1):
                curr = int(bp_cpu[t, b, curr])
                rev_path.append(base_map[curr])
            rev_path.reverse()
            paths.append(rev_path)
        return paths


@torch.no_grad()
def crf_marginals_from_potentials(
    emissions: Tensor,
    start_scores: Tensor,
    end_scores: Tensor,
    transitions: Tensor,
    lengths: Tensor,
    grammar: CrfGrammar,
    *,
    temperature: float = 1.0,
    min_tm_duration_aa: int = 1,
    start_bias: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Exact fp32 Forward-Backward collapsed base marginals [B, T, S] and log Z(x) [B] at temperature T."""
    t_val = _require_positive_temperature(temperature)
    d_min = validate_min_tm_duration_aa(min_tm_duration_aa)
    inv_t = 1.0 / t_val
    with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
        emit_t = _apply_start_bias_t0(
            emissions.to(torch.float32).transpose(0, 1).contiguous(), start_bias
        )
        t_max = emit_t.shape[0]
        if t_max == 0:
            raise ValueError("CRF cannot compute marginals on 0-length sequences")
        if int(lengths.min().item()) <= 0 or int(lengths.max().item()) > t_max:
            raise ValueError(f"Invalid CRF sequence lengths for T={t_max}")
        dev = emit_t.device
        exp_to_base, start_al, end_al, trans_al = build_expanded_crf_spec(grammar, d_min)
        exp_to_base_dev = exp_to_base.to(dev)
        start_f = start_scores.to(device=dev, dtype=torch.float32) * inv_t
        end_f = end_scores.to(device=dev, dtype=torch.float32) * inv_t
        trans_f = transitions.to(device=dev, dtype=torch.float32) * inv_t
        emit_s = emit_t * inv_t
        if d_min > 1:
            emit_exp = emit_s.index_select(2, exp_to_base_dev).contiguous()
            start_exp = start_f.index_select(0, exp_to_base_dev)
            end_exp = end_f.index_select(0, exp_to_base_dev)
            trans_exp = trans_f[exp_to_base_dev[:, None], exp_to_base_dev[None, :]].contiguous()
        else:
            emit_exp, start_exp, end_exp, trans_exp = emit_s, start_f, end_f, trans_f
        native_marg = crf_marginals_dp_native(
            emit_exp,
            start_exp,
            end_exp,
            trans_exp,
            lengths,
            start_al.to(dev),
            end_al.to(dev),
            trans_al.to(dev),
        )
        if native_marg is not None:
            post_exp, log_z, end_any = native_marg
        else:
            post_exp, log_z, end_any = _crf_marginals_dp_script(
                emit_exp,
                start_exp,
                end_exp,
                trans_exp,
                lengths,
                start_al.to(dev),
                end_al.to(dev),
                trans_al.to(dev),
            )
        if not bool(end_any.all().item()):
            raise ValueError("No legal end state reachable during Forward-Backward marginals")
        if d_min == 1:
            return post_exp, log_z
        post_base = torch.zeros(
            (post_exp.shape[0], post_exp.shape[1], grammar.num_states),
            dtype=torch.float32,
            device=dev,
        )
        post_base.index_add_(2, exp_to_base_dev, post_exp)
        return post_base, log_z


@torch.no_grad()
def crf_class_log_partitions_from_potentials(
    emissions: Tensor,
    start_scores: Tensor,
    end_scores: Tensor,
    transitions: Tensor,
    lengths: Tensor,
    grammar: CrfGrammar,
    *,
    temperature: float = 1.0,
    min_tm_duration_aa: int = 1,
    start_bias: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Computes exact constrained forward log-partitions [B, 8] and validity mask [B, 8]."""
    if not grammar.is_canonical_subgraph():
        raise ValueError(
            "crf_class_posteriors requires a graph-disjoint subgraph of CrfGrammar.canonical() or latent23()"
        )
    t_val = _require_positive_temperature(temperature)
    d_min = validate_min_tm_duration_aa(min_tm_duration_aa)
    inv_t = 1.0 / t_val
    with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
        emit_t = _apply_start_bias_t0(
            emissions.to(torch.float32).transpose(0, 1).contiguous(), start_bias
        )
        t_max, batch_size, _ = emit_t.shape
        if t_max == 0:
            raise ValueError("CRF cannot compute class partitions on 0-length sequences")
        if int(lengths.min().item()) <= 0 or int(lengths.max().item()) > t_max:
            raise ValueError(f"Invalid CRF sequence lengths for T={t_max}")
        dev = emit_t.device
        emit_s = emit_t * inv_t
        start_s = start_scores.to(device=dev, dtype=torch.float32) * inv_t
        end_s = end_scores.to(device=dev, dtype=torch.float32) * inv_t
        trans_s = transitions.to(device=dev, dtype=torch.float32) * inv_t

        class_log_z = torch.zeros((batch_size, len(TopoProteinClass)), dtype=torch.float32, device=dev)
        class_valid = torch.zeros((batch_size, len(TopoProteinClass)), dtype=torch.bool, device=dev)
        for cls in TopoProteinClass:
            e2b, s_al, e_al, t_al = _build_class_automaton_spec(grammar, d_min, cls)
            e2b_dev = e2b.to(dev)
            emit_c = emit_s.index_select(2, e2b_dev).contiguous()
            ones_c = torch.ones_like(emit_c, dtype=torch.bool)
            native_fwd = crf_forward_dp_native(
                emit_c,
                start_s.index_select(0, e2b_dev),
                end_s.index_select(0, e2b_dev),
                trans_s[e2b_dev[:, None], e2b_dev[None, :]].contiguous(),
                lengths,
                ones_c,
                s_al.to(dev),
                e_al.to(dev),
                t_al.to(dev),
            )
            if native_fwd is not None:
                lz_c, valid_c, _, _ = native_fwd
            else:
                lz_c, valid_c, _, _ = _crf_forward_dp_script(
                    emit_c,
                    start_s.index_select(0, e2b_dev),
                    end_s.index_select(0, e2b_dev),
                    trans_s[e2b_dev[:, None], e2b_dev[None, :]].contiguous(),
                    lengths,
                    ones_c,
                    s_al.to(dev),
                    e_al.to(dev),
                    t_al.to(dev),
                )
            class_log_z[:, int(cls)] = lz_c
            class_valid[:, int(cls)] = valid_c
        return class_log_z, class_valid


@torch.no_grad()
def crf_class_posteriors_from_potentials(
    emissions: Tensor,
    start_scores: Tensor,
    end_scores: Tensor,
    transitions: Tensor,
    lengths: Tensor,
    grammar: CrfGrammar,
    *,
    temperature: float = 1.0,
    min_tm_duration_aa: int = 1,
    start_bias: Tensor | None = None,
) -> Tensor:
    """Computes exact sequence-level class posteriors P(class | x) [B, 8] via partition ratios."""
    class_log_z, class_valid = crf_class_log_partitions_from_potentials(
        emissions,
        start_scores,
        end_scores,
        transitions,
        lengths,
        grammar,
        temperature=temperature,
        min_tm_duration_aa=min_tm_duration_aa,
        start_bias=start_bias,
    )
    if not bool(class_valid.any(dim=1).all().item()):
        raise ValueError("No legal CRF path exists during class posterior computation")
    sentinel = torch.full_like(class_log_z, _MASKED_SENTINEL)
    safe = torch.where(class_valid, class_log_z, sentinel)
    row_max = safe.max(dim=1, keepdim=True).values
    shifted = torch.where(class_valid, safe - row_max, sentinel)
    weights = torch.where(class_valid, torch.exp(shifted), torch.zeros_like(class_log_z))
    denom = weights.sum(dim=1, keepdim=True).clamp_min(1.0e-38)
    return weights / denom


class _CrfLogPartitionFn(torch.autograd.Function):
    """Exact fp32 Forward-Backward autograd.Function for log Z(x) / log Z_allowed(x, M)."""

    @staticmethod
    def forward(
        ctx: Any,
        emit_t: Tensor,
        start_s: Tensor,
        end_s: Tensor,
        trans_s: Tensor,
        lengths: Tensor,
        allowed_t: Tensor,
        start_allowed: Tensor,
        end_allowed: Tensor,
        trans_allowed: Tensor,
    ) -> Tensor:
        native_fwd = crf_forward_dp_native(
            emit_t,
            start_s,
            end_s,
            trans_s,
            lengths,
            allowed_t,
            start_allowed,
            end_allowed,
            trans_allowed,
        )
        if native_fwd is not None:
            log_z, end_any, alpha, alpha_valid = native_fwd
        else:
            log_z, end_any, alpha, alpha_valid = _crf_forward_dp_script(
                emit_t,
                start_s,
                end_s,
                trans_s,
                lengths,
                allowed_t,
                start_allowed,
                end_allowed,
                trans_allowed,
            )
        if not bool(end_any.all().item()):
            bad = (~end_any).nonzero(as_tuple=False).flatten().tolist()
            raise ValueError(
                f"Unsatisfiable CRF path/mask detected for batch indices {bad}; "
                "zero legal start-to-end paths exist"
            )
        ctx.save_for_backward(
            emit_t,
            end_s,
            trans_s,
            lengths,
            allowed_t,
            end_allowed,
            trans_allowed,
            log_z,
            alpha,
            alpha_valid,
        )
        return log_z

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor | None, ...]:
        grad_log_z = grad_outputs[0]
        (
            emit_t,
            end_s,
            trans_s,
            lengths,
            allowed_t,
            end_allowed,
            trans_allowed,
            log_z,
            alpha,
            alpha_valid,
        ) = ctx.saved_tensors
        native_bwd = crf_backward_dp_native(
            grad_log_z.to(torch.float32).contiguous(),
            emit_t,
            end_s,
            trans_s,
            lengths,
            allowed_t,
            end_allowed,
            trans_allowed,
            log_z,
            alpha,
            alpha_valid,
        )
        if native_bwd is not None:
            grad_emit_t, grad_start, grad_end, grad_trans = native_bwd
        else:
            grad_emit_t, grad_start, grad_end, grad_trans = _crf_backward_dp_script(
                grad_log_z.to(torch.float32).contiguous(),
                emit_t,
                end_s,
                trans_s,
                lengths,
                allowed_t,
                end_allowed,
                trans_allowed,
                log_z,
                alpha,
                alpha_valid,
            )
        return grad_emit_t, grad_start, grad_end, grad_trans, None, None, None, None, None


class PartialLabelCrf(nn.Module):
    """Exact fp32 partial-label linear-chain / duration-tied semi-Markov CRF (13-state or 23-state)."""

    start_allowed: Tensor
    end_allowed: Tensor
    trans_allowed: Tensor
    exp_to_base: Tensor
    start_allowed_exp: Tensor
    end_allowed_exp: Tensor
    trans_allowed_exp: Tensor

    def __init__(
        self,
        grammar: CrfGrammar,
        *,
        min_tm_duration_aa: int = 1,
        use_tax_crf_bias: bool = False,
    ) -> None:
        super().__init__()
        self.grammar = grammar
        self.num_states = grammar.num_states
        self.min_tm_duration_aa = validate_min_tm_duration_aa(min_tm_duration_aa)
        self.use_tax_crf_bias = bool(use_tax_crf_bias)

        self.start_scores = nn.Parameter(torch.zeros(self.num_states, dtype=torch.float32))
        self.end_scores = nn.Parameter(torch.zeros(self.num_states, dtype=torch.float32))
        self.transitions = nn.Parameter(
            torch.zeros(self.num_states, self.num_states, dtype=torch.float32)
        )
        # O(1) learned 6 x S LineageTax6 prior added strictly to CRF start potentials (INV-TOPO-V5-PROFILE-AND-MOTIF-FEATS-3).
        if self.use_tax_crf_bias:
            self.tax_crf_bias: nn.Parameter | None = nn.Parameter(
                torch.zeros(LINEAGE_TAX6_CHANNELS, self.num_states, dtype=torch.float32)
            )
        else:
            self.tax_crf_bias = None

        self.register_buffer("start_allowed", grammar.start_allowed_bool())
        self.register_buffer("end_allowed", grammar.end_allowed_bool())
        self.register_buffer("trans_allowed", grammar.trans_allowed_bool())

        e2b, s_exp, e_exp, t_exp = build_expanded_crf_spec(grammar, self.min_tm_duration_aa)
        self.register_buffer("exp_to_base", e2b, persistent=False)
        self.register_buffer("start_allowed_exp", s_exp, persistent=False)
        self.register_buffer("end_allowed_exp", e_exp, persistent=False)
        self.register_buffer("trans_allowed_exp", t_exp, persistent=False)

        with torch.no_grad():
            for s in range(self.num_states):
                if bool(self.trans_allowed[s, s]):
                    self.transitions[s, s] = 1.0

    def resolve_start_bias(
        self,
        batch_size: int,
        device: torch.device,
        lineage_tax6: Tensor | None,
    ) -> Tensor | None:
        """Resolves O(1) per-sequence start potential offset [B, S] masked strictly to legal starts."""
        if self.tax_crf_bias is None:
            return None
        if lineage_tax6 is None:
            tax_idx = torch.zeros((batch_size,), dtype=torch.long, device=device)
        else:
            tax_idx = lineage_tax6.to(device=device, dtype=torch.long)
            if tax_idx.ndim != 1 or tax_idx.shape[0] != batch_size:
                raise ValueError(
                    f"lineage_tax6 shape {tuple(tax_idx.shape)} != expected ({batch_size},)"
                )
        raw_bias = self.tax_crf_bias.to(device=device, dtype=torch.float32).index_select(0, tax_idx)
        return torch.where(self.start_allowed.to(device).unsqueeze(0), raw_bias, torch.zeros_like(raw_bias))

    def _expand_potentials(
        self,
        emit_t: Tensor,
        allowed_t: Tensor,
        inv_t: float = 1.0,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        start_f = self.start_scores.to(torch.float32) * inv_t
        end_f = self.end_scores.to(torch.float32) * inv_t
        trans_f = self.transitions.to(torch.float32) * inv_t
        emit_s = emit_t * inv_t if inv_t != 1.0 else emit_t
        if self.min_tm_duration_aa == 1:
            return emit_s, start_f, end_f, trans_f, allowed_t
        e2b = self.exp_to_base
        emit_exp = emit_s.index_select(2, e2b).contiguous()
        allowed_exp = allowed_t.index_select(2, e2b).contiguous()
        start_exp = start_f.index_select(0, e2b)
        end_exp = end_f.index_select(0, e2b)
        trans_exp = trans_f[e2b[:, None], e2b[None, :]].contiguous()
        return emit_exp, start_exp, end_exp, trans_exp, allowed_exp

    def _run_partition(
        self,
        emit_t: Tensor,
        lengths: Tensor,
        allowed_t: Tensor,
        *,
        inv_t: float = 1.0,
        detach_potentials: bool = False,
    ) -> Tensor:
        t_max = emit_t.shape[0]
        if t_max == 0:
            raise ValueError("CRF cannot evaluate 0-length sequences")
        if int(lengths.min().item()) <= 0 or int(lengths.max().item()) > t_max:
            raise ValueError(f"Invalid CRF sequence lengths for T={t_max}")
        emit_exp, start_exp, end_exp, trans_exp, allowed_exp = self._expand_potentials(
            emit_t, allowed_t, inv_t=inv_t
        )
        if detach_potentials:
            start_exp = start_exp.detach()
            end_exp = end_exp.detach()
            trans_exp = trans_exp.detach()
        out = _CrfLogPartitionFn.apply(
            emit_exp,
            start_exp,
            end_exp,
            trans_exp,
            lengths,
            allowed_exp,
            self.start_allowed_exp,
            self.end_allowed_exp,
            self.trans_allowed_exp,
        )
        return cast(Tensor, out)

    def log_partition(
        self,
        emissions: Tensor,
        lengths: Tensor,
        *,
        temperature: float = 1.0,
        lineage_tax6: Tensor | None = None,
        detach_potentials: bool = False,
    ) -> Tensor:
        """Exact unconstrained log Z_T(x) in fp32 for emissions [B, T, S]."""
        inv_t = 1.0 / _require_positive_temperature(temperature)
        with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
            emit_t = emissions.to(torch.float32).transpose(0, 1).contiguous()
            bias = self.resolve_start_bias(emit_t.shape[1], emit_t.device, lineage_tax6)
            if detach_potentials and bias is not None:
                bias = bias.detach()
            emit_t = _apply_start_bias_t0(emit_t, bias)
            allowed_t = torch.ones_like(emit_t, dtype=torch.bool)
            return self._run_partition(
                emit_t, lengths, allowed_t, inv_t=inv_t, detach_potentials=detach_potentials
            )

    def log_partition_allowed(
        self,
        emissions: Tensor,
        label_masks: Tensor,
        lengths: Tensor,
        *,
        lineage_tax6: Tensor | None = None,
    ) -> Tensor:
        """Exact constrained partial-label log Z_allowed(x, M) in fp32."""
        with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
            emit_t = emissions.to(torch.float32).transpose(0, 1).contiguous()
            bias = self.resolve_start_bias(emit_t.shape[1], emit_t.device, lineage_tax6)
            emit_t = _apply_start_bias_t0(emit_t, bias)
            allowed_t = unpack_label_mask_u16(label_masks, self.num_states).transpose(0, 1).contiguous()
            return self._run_partition(emit_t, lengths, allowed_t)

    def per_sequence_nll(
        self,
        emissions: Tensor,
        label_masks: Tensor,
        lengths: Tensor,
        *,
        lineage_tax6: Tensor | None = None,
    ) -> Tensor:
        """Computes exact per-sequence partial-label NLL = log Z(x) - log Z_allowed(x, M) in fp32."""
        with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
            emit_t = emissions.to(torch.float32).transpose(0, 1).contiguous()
            t_max, batch_size, num_states = emit_t.shape
            bias = self.resolve_start_bias(batch_size, emit_t.device, lineage_tax6)
            emit_eff = _apply_start_bias_t0(emit_t, bias)
            allowed_constrained_t = (
                unpack_label_mask_u16(label_masks, num_states).transpose(0, 1).contiguous()
            )
            ones_t = torch.ones((t_max, batch_size, num_states), dtype=torch.bool, device=emit_t.device)

            emit_both = torch.cat([emit_eff, emit_eff], dim=1)
            allowed_both = torch.cat([ones_t, allowed_constrained_t], dim=1)
            lengths_both = torch.cat([lengths, lengths], dim=0)

            log_z_both = self._run_partition(emit_both, lengths_both, allowed_both)
            return log_z_both[:batch_size] - log_z_both[batch_size:]

    @torch.no_grad()
    def per_sequence_nll_at_temperature(
        self,
        emissions: Tensor,
        label_masks: Tensor,
        lengths: Tensor,
        *,
        temperature: float = 1.0,
        lineage_tax6: Tensor | None = None,
    ) -> Tensor:
        """Exact forward-only partial-label NLL = log Z_T(x) - log Z_{T,allowed}(x, M) in fp32."""
        t_val = _require_positive_temperature(temperature)
        inv_t = 1.0 / t_val
        with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
            emit_t = emissions.to(torch.float32).transpose(0, 1).contiguous()
            t_max, batch_size, num_states = emit_t.shape
            if t_max == 0:
                raise ValueError("CRF cannot evaluate 0-length sequences")
            if int(lengths.min().item()) <= 0 or int(lengths.max().item()) > t_max:
                raise ValueError(f"Invalid CRF sequence lengths for T={t_max}")
            bias = self.resolve_start_bias(batch_size, emit_t.device, lineage_tax6)
            emit_eff = _apply_start_bias_t0(emit_t, bias)

            allowed_constrained_t = (
                unpack_label_mask_u16(label_masks, num_states).transpose(0, 1).contiguous()
            )
            ones_t = torch.ones((t_max, batch_size, num_states), dtype=torch.bool, device=emit_t.device)
            emit_both = torch.cat([emit_eff, emit_eff], dim=1)
            allowed_both = torch.cat([ones_t, allowed_constrained_t], dim=1)
            lengths_both = torch.cat([lengths, lengths], dim=0)
            emit_exp, start_exp, end_exp, trans_exp, allowed_exp = self._expand_potentials(
                emit_both, allowed_both, inv_t=inv_t
            )

            native_fwd = crf_forward_dp_native(
                emit_exp,
                start_exp,
                end_exp,
                trans_exp,
                lengths_both,
                allowed_exp,
                self.start_allowed_exp,
                self.end_allowed_exp,
                self.trans_allowed_exp,
            )
            if native_fwd is not None:
                log_z_both, end_any, _, _ = native_fwd
            else:
                log_z_both, end_any, _, _ = _crf_forward_dp_script(
                    emit_exp,
                    start_exp,
                    end_exp,
                    trans_exp,
                    lengths_both,
                    allowed_exp,
                    self.start_allowed_exp,
                    self.end_allowed_exp,
                    self.trans_allowed_exp,
                )
            if not bool(end_any.all().item()):
                bad = (~end_any).nonzero(as_tuple=False).flatten().tolist()
                raise ValueError(
                    f"Unsatisfiable CRF path/mask detected for batch indices {bad}; "
                    "zero legal start-to-end paths exist"
                )
            return log_z_both[:batch_size] - log_z_both[batch_size:]

    @torch.no_grad()
    def marginal_posteriors(
        self,
        emissions: Tensor,
        lengths: Tensor,
        *,
        temperature: float = 1.0,
        lineage_tax6: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Exact fp32 Forward-Backward collapsed base marginals [B, T, S] and log Z_T(x) [B]."""
        t_val = _require_positive_temperature(temperature)
        inv_t = 1.0 / t_val
        with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
            emit_t = emissions.to(torch.float32).transpose(0, 1).contiguous()
            t_max = emit_t.shape[0]
            if t_max == 0:
                raise ValueError("CRF cannot compute marginals on 0-length sequences")
            if int(lengths.min().item()) <= 0 or int(lengths.max().item()) > t_max:
                raise ValueError(f"Invalid CRF sequence lengths for T={t_max}")
            bias = self.resolve_start_bias(emit_t.shape[1], emit_t.device, lineage_tax6)
            emit_eff = _apply_start_bias_t0(emit_t, bias)
            ones_t = torch.ones_like(emit_eff, dtype=torch.bool)
            emit_exp, start_exp, end_exp, trans_exp, _ = self._expand_potentials(
                emit_eff, ones_t, inv_t=inv_t
            )
            native_marg = crf_marginals_dp_native(
                emit_exp,
                start_exp,
                end_exp,
                trans_exp,
                lengths,
                self.start_allowed_exp,
                self.end_allowed_exp,
                self.trans_allowed_exp,
            )
            if native_marg is not None:
                post_exp, log_z, end_any = native_marg
            else:
                post_exp, log_z, end_any = _crf_marginals_dp_script(
                    emit_exp,
                    start_exp,
                    end_exp,
                    trans_exp,
                    lengths,
                    self.start_allowed_exp,
                    self.end_allowed_exp,
                    self.trans_allowed_exp,
                )
            if not bool(end_any.all().item()):
                raise ValueError("No legal end state reachable during Forward-Backward marginals")
            if self.min_tm_duration_aa == 1:
                return post_exp, log_z
            post_base = torch.zeros(
                (post_exp.shape[0], post_exp.shape[1], self.num_states),
                dtype=torch.float32,
                device=emit_t.device,
            )
            post_base.index_add_(2, self.exp_to_base, post_exp)
            return post_base, log_z

    @torch.no_grad()
    def class_posteriors(
        self,
        emissions: Tensor,
        lengths: Tensor,
        *,
        temperature: float = 1.0,
        lineage_tax6: Tensor | None = None,
    ) -> Tensor:
        """Exact sequence-level class posteriors P(class | x) [B, 8] via constrained forward ratios."""
        bias = self.resolve_start_bias(emissions.shape[0], emissions.device, lineage_tax6)
        return crf_class_posteriors_from_potentials(
            emissions,
            self.start_scores,
            self.end_scores,
            self.transitions,
            lengths,
            self.grammar,
            temperature=temperature,
            min_tm_duration_aa=self.min_tm_duration_aa,
            start_bias=bias,
        )

    def class_log_posteriors(
        self,
        emissions: Tensor,
        lengths: Tensor,
        *,
        temperature: float = 1.0,
        lineage_tax6: Tensor | None = None,
        detach_potentials: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Differentiable exact sequence-level log P(class | x) [B, 8] and reachability mask [B, 8].

        Uses exact per-class constrained CRF log-partitions via `_CrfLogPartitionFn` so sequence
        class probabilities are 100% length-invariant (zero +log(L) bias) and fully differentiable.
        """
        inv_t = 1.0 / _require_positive_temperature(temperature)
        with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
            emit_t = emissions.to(torch.float32).transpose(0, 1).contiguous()
            t_max, batch_size, _ = emit_t.shape
            if t_max == 0:
                raise ValueError("CRF cannot compute class log posteriors on 0-length sequences")
            dev = emit_t.device
            bias = self.resolve_start_bias(batch_size, dev, lineage_tax6)
            if detach_potentials and bias is not None:
                bias = bias.detach()
            emit_eff = _apply_start_bias_t0(emit_t, bias) * inv_t

            start_f = (
                self.start_scores.to(torch.float32) * inv_t
                if not detach_potentials
                else (self.start_scores.detach().to(torch.float32) * inv_t)
            )
            end_f = (
                self.end_scores.to(torch.float32) * inv_t
                if not detach_potentials
                else (self.end_scores.detach().to(torch.float32) * inv_t)
            )
            trans_f = (
                self.transitions.to(torch.float32) * inv_t
                if not detach_potentials
                else (self.transitions.detach().to(torch.float32) * inv_t)
            )

            lengths_dev = lengths.to(device=dev, dtype=torch.long)
            lengths_list = [int(v) for v in lengths.detach().cpu().tolist()]
            max_len = max(lengths_list)
            neg_inf = torch.tensor(-1.0e9, dtype=torch.float32, device=dev)
            log_z_cols: list[Tensor] = []
            valid_cols: list[Tensor] = []

            for cls in TopoProteinClass:
                e2b, s_m, e_m, t_m = _build_class_automaton_spec(
                    self.grammar, self.min_tm_duration_aa, cls
                )
                # Exact O(S) integer bitmask reachability by sequence length (zero FP DP, < 5 us).
                # Fixed-point termination completes in <= D_min + 2 iterations even for L = 4000+.
                s_bits = 0
                for idx_s, ok_s in enumerate(s_m.tolist()):
                    if ok_s:
                        s_bits |= 1 << idx_s
                e_bits = 0
                for idx_e, ok_e in enumerate(e_m.tolist()):
                    if ok_e:
                        e_bits |= 1 << idx_e
                adj_bits: list[int] = []
                for row_t in t_m.tolist():
                    rb = 0
                    for idx_v, ok_v in enumerate(row_t):
                        if ok_v:
                            rb |= 1 << idx_v
                    adj_bits.append(rb)

                reach = s_bits
                reach_by_len: list[bool] = [False, bool(reach & e_bits)]
                fixed_ok: bool | None = None
                for _step in range(2, max_len + 1):
                    nxt = 0
                    tmp = reach
                    while tmp:
                        lsb = tmp & -tmp
                        nxt |= adj_bits[lsb.bit_length() - 1]
                        tmp ^= lsb
                    if nxt == reach:
                        fixed_ok = bool(reach & e_bits)
                        break
                    reach = nxt
                    reach_by_len.append(bool(reach & e_bits))

                end_any_list = [
                    reach_by_len[slen]
                    if slen < len(reach_by_len)
                    else bool(fixed_ok if fixed_ok is not None else reach_by_len[-1])
                    for slen in lengths_list
                ]
                end_any_c = torch.tensor(end_any_list, dtype=torch.bool, device=dev)
                valid_cols.append(end_any_c)

                e2b_d = e2b.to(dev)
                s_m_d = s_m.to(dev)
                e_m_d = e_m.to(dev)
                t_m_d = t_m.to(dev)
                emit_c = emit_eff.index_select(2, e2b_d).contiguous()
                start_c = start_f.index_select(0, e2b_d)
                end_c = end_f.index_select(0, e2b_d)
                trans_c = trans_f[e2b_d[:, None], e2b_d[None, :]].contiguous()
                ones_c = torch.ones_like(emit_c, dtype=torch.bool)

                if bool(end_any_c.all().item()):
                    lz_c = cast(
                        Tensor,
                        _CrfLogPartitionFn.apply(
                            emit_c,
                            start_c,
                            end_c,
                            trans_c,
                            lengths_dev,
                            ones_c,
                            s_m_d,
                            e_m_d,
                            t_m_d,
                        ),
                    )
                    log_z_cols.append(lz_c)
                elif bool(end_any_c.any().item()):
                    idx_ok = torch.nonzero(end_any_c, as_tuple=False).squeeze(-1)
                    lz_sub = cast(
                        Tensor,
                        _CrfLogPartitionFn.apply(
                            emit_c[:, idx_ok, :].contiguous(),
                            start_c,
                            end_c,
                            trans_c,
                            lengths_dev[idx_ok],
                            ones_c[:, idx_ok, :].contiguous(),
                            s_m_d,
                            e_m_d,
                            t_m_d,
                        ),
                    )
                    lz_full = neg_inf.expand(batch_size).clone()
                    lz_full.index_copy_(0, idx_ok, lz_sub)
                    log_z_cols.append(lz_full)
                else:
                    log_z_cols.append(neg_inf.expand(batch_size))

            log_z_mat = torch.stack(log_z_cols, dim=-1)  # [B, 8]
            valid_mat = torch.stack(valid_cols, dim=-1)  # [B, 8]
            if not bool(valid_mat.any(dim=-1).all().item()):
                raise ValueError("No legal CRF class reachable during class_log_posteriors")
            masked_lz = torch.where(valid_mat, log_z_mat, neg_inf)
            log_denom = torch.logsumexp(masked_lz, dim=-1, keepdim=True)
            log_probs = torch.where(valid_mat, log_z_mat - log_denom, neg_inf)
            return log_probs, valid_mat

    def weighted_loss(
        self,
        emissions: Tensor,
        label_masks: Tensor,
        lengths: Tensor,
        tier_weights: Tensor,
        *,
        lineage_tax6: Tensor | None = None,
    ) -> Tensor:
        """Length-normalized, tier-weighted batch loss in nats/residue (fp32)."""
        with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
            nll = self.per_sequence_nll(
                emissions, label_masks, lengths, lineage_tax6=lineage_tax6
            )
            nll_per_res = nll / lengths.to(torch.float32)
            w = tier_weights.to(torch.float32)
            w_sum = w.sum().clamp_min(1.0e-8)
            return (w * nll_per_res).sum() / w_sum

    @torch.no_grad()
    def viterbi_decode(
        self,
        emissions: Tensor,
        lengths: Tensor,
        *,
        lineage_tax6: Tensor | None = None,
    ) -> list[list[int]]:
        """Exact legal-path Viterbi decoding in fp32 (in grammar's native 13- or 23-state space)."""
        with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
            emit_t = emissions.to(torch.float32).transpose(0, 1).contiguous()
            if emit_t.shape[0] == 0:
                raise ValueError("CRF cannot Viterbi-decode 0-length sequences")
            bias = self.resolve_start_bias(emit_t.shape[1], emit_t.device, lineage_tax6)
            emit_eff = _apply_start_bias_t0(emit_t, bias)
            ones_t = torch.ones_like(emit_eff, dtype=torch.bool)
            emit_exp, start_exp, end_exp, trans_exp, _ = self._expand_potentials(emit_eff, ones_t)
            native_vit = crf_viterbi_dp_native(
                emit_exp,
                start_exp,
                end_exp,
                trans_exp,
                lengths,
                self.start_allowed_exp,
                self.end_allowed_exp,
                self.trans_allowed_exp,
            )
            if native_vit is not None:
                best_last, valid_end, backpointers = native_vit
            else:
                best_last, valid_end, backpointers = _viterbi_dp_script(
                    emit_exp,
                    start_exp,
                    end_exp,
                    trans_exp,
                    lengths,
                    self.start_allowed_exp,
                    self.end_allowed_exp,
                    self.trans_allowed_exp,
                )
            if not bool(valid_end.all().item()):
                raise ValueError("No legal end state reachable during Viterbi decode")
            bp_cpu = backpointers.cpu().numpy()
            last_list = [int(v) for v in best_last.cpu().tolist()]
            lengths_list = [int(v) for v in lengths.cpu().tolist()]
            base_map = [int(v) for v in self.exp_to_base.cpu().tolist()]

            paths: list[list[int]] = []
            for b, seq_len in enumerate(lengths_list):
                curr = last_list[b]
                rev_path = [base_map[curr]]
                for t in range(seq_len - 1, 0, -1):
                    curr = int(bp_cpu[t, b, curr])
                    rev_path.append(base_map[curr])
                rev_path.reverse()
                paths.append(rev_path)
            return paths

    @torch.no_grad()
    def viterbi_decode_canon13(
        self,
        emissions: Tensor,
        lengths: Tensor,
        *,
        lineage_tax6: Tensor | None = None,
    ) -> list[list[int]]:
        """Decodes optimal legal paths and collapses 23-state latent paths onto canonical 13-state paths."""
        raw_paths = self.viterbi_decode(emissions, lengths, lineage_tax6=lineage_tax6)
        if not self.grammar.is_latent23:
            return raw_paths
        return [collapse_path_to_canon13(p, self.grammar) for p in raw_paths]

    @torch.no_grad()
    def posterior_viterbi_decode_state18(
        self,
        emissions: Tensor,
        lengths: Tensor,
        *,
        temperature: float = 1.0,
        lineage_tax6: Tensor | None = None,
    ) -> tuple[list[list[int]], list[list[int]], Tensor, Tensor]:
        """Gauge-invariant 18-state *_CS Posterior-Viterbi returning (paths13, paths18, post13, cs5)."""
        post_raw, _ = self.marginal_posteriors(
            emissions, lengths, temperature=temperature, lineage_tax6=lineage_tax6
        )
        post18 = collapse_marginals_to_state18(post_raw, self.grammar)
        paths13, paths18 = posterior_viterbi_decode_state18(
            post18, lengths, min_tm_duration_aa=self.min_tm_duration_aa
        )
        post13, cs5 = collapse_state18_marginals_to_canon13(post18)
        return paths13, paths18, post13, cs5
