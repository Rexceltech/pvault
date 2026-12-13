# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exact 13-state graph-disjoint partial-label linear-chain CRF in float32.

Uses @torch.jit.script C++ loops with an analytical Forward-Backward autograd.Function
(Lafferty 2001; Sutton & McCallum 2012) so long chains (L = 4,000+) build zero O(L)
autograd tape while computing exact NaN-free log Z(x), log Z_allowed(x, M), gradients,
and legal-path Viterbi decodings.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn

from .constants import (
    ALL_VALID_CRF_MASK,
    CrfState,
    NUM_CRF_STATES,
    PVTOPO_MAX_MIN_TM_DURATION_AA,
    TopoProteinClass,
)

_MASKED_SENTINEL = -1.0e30
_ALPHA_TM_IN_TO_OUT = int(CrfState.ALPHA_TM_IN_TO_OUT)
_ALPHA_TM_OUT_TO_IN = int(CrfState.ALPHA_TM_OUT_TO_IN)


def validate_min_tm_duration_aa(min_tm_duration_aa: int) -> int:
    """Validates semi-Markov minimum AlphaTM duration D in 1..=32."""
    d_val = int(min_tm_duration_aa)
    if d_val < 1 or d_val > PVTOPO_MAX_MIN_TM_DURATION_AA:
        raise ValueError(
            f"min_tm_duration_aa must be in 1..={PVTOPO_MAX_MIN_TM_DURATION_AA}, got {min_tm_duration_aa!r}"
        )
    return d_val


@dataclass(frozen=True)
class CrfGrammar:
    """Immutable 13-state graph-disjoint CRF transition grammar parsed from manifest.json."""

    num_states: int
    state_names: tuple[str, ...]
    legal_start_mask: int
    legal_end_mask: int
    next_state_masks: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.num_states != NUM_CRF_STATES:
            raise ValueError(
                f"CrfGrammar expects {NUM_CRF_STATES} states, got {self.num_states}"
            )
        if len(self.state_names) != self.num_states:
            raise ValueError("CrfGrammar state_names length mismatch")
        if len(self.next_state_masks) != self.num_states:
            raise ValueError("CrfGrammar next_state_masks length mismatch")
        if self.legal_start_mask == 0 or (self.legal_start_mask & ~ALL_VALID_CRF_MASK) != 0:
            raise ValueError(f"Invalid legal_start_mask: {self.legal_start_mask:#x}")
        if self.legal_end_mask == 0 or (self.legal_end_mask & ~ALL_VALID_CRF_MASK) != 0:
            raise ValueError(f"Invalid legal_end_mask: {self.legal_end_mask:#x}")
        for idx, mask in enumerate(self.next_state_masks):
            if mask == 0 or (mask & ~ALL_VALID_CRF_MASK) != 0:
                raise ValueError(f"Invalid next_state_masks[{idx}]: {mask:#x}")

    @classmethod
    def from_manifest_dict(cls, raw: dict[str, Any]) -> CrfGrammar:
        return cls(
            num_states=int(raw["num_states"]),
            state_names=tuple(str(s) for s in raw["state_names"]),
            legal_start_mask=int(raw["legal_start_mask"]),
            legal_end_mask=int(raw["legal_end_mask"]),
            next_state_masks=tuple(int(m) for m in raw["next_state_masks"]),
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

    def to_manifest_dict(self) -> dict[str, Any]:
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
        """Returns True iff this grammar is a graph-disjoint subgraph of CrfGrammar.canonical()."""
        canon = CrfGrammar.canonical()
        if (self.legal_end_mask & ~canon.legal_end_mask) != 0:
            return False
        for mask, canon_mask in zip(self.next_state_masks, canon.next_state_masks):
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
        seq = path.tolist() if isinstance(path, Tensor) else list(path)
        if not seq:
            return False
        first = seq[0]
        if first < 0 or first >= self.num_states or ((self.legal_start_mask >> first) & 1) == 0:
            return False
        for prev_s, curr_s in zip(seq[:-1], seq[1:]):
            if curr_s < 0 or curr_s >= self.num_states:
                return False
            if ((self.next_state_masks[prev_s] >> curr_s) & 1) == 0:
                return False
        last = seq[-1]
        if ((self.legal_end_mask >> last) & 1) == 0:
            return False
        if d_min >= 2:
            i = 0
            n = len(seq)
            while i < n:
                s = seq[i]
                if s in (_ALPHA_TM_IN_TO_OUT, _ALPHA_TM_OUT_TO_IN):
                    j = i + 1
                    while j < n and seq[j] == s:
                        j += 1
                    if (j - i) < d_min:
                        return False
                    i = j
                else:
                    i += 1
        return True


def build_expanded_crf_spec(
    grammar: CrfGrammar,
    min_tm_duration_aa: int = 1,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Builds expanded-state semi-Markov CRF mapping & boolean masks for D = min_tm_duration_aa.

    Returns (exp_to_base [E], start_allowed_exp [E], end_allowed_exp [E], trans_allowed_exp [E, E]).
    When D == 1, E == 13 and tensors equal the canonical base grammar identically.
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

    num_base = grammar.num_states
    num_exp = num_base + 2 * (d_min - 1)
    exp_to_base = list(range(num_base))
    tm9_steps = [_ALPHA_TM_IN_TO_OUT]
    for _ in range(1, d_min):
        tm9_steps.append(len(exp_to_base))
        exp_to_base.append(_ALPHA_TM_IN_TO_OUT)
    tm10_steps = [_ALPHA_TM_OUT_TO_IN]
    for _ in range(1, d_min):
        tm10_steps.append(len(exp_to_base))
        exp_to_base.append(_ALPHA_TM_OUT_TO_IN)
    assert len(exp_to_base) == num_exp

    start_exp = torch.zeros((num_exp,), dtype=torch.bool)
    end_exp = torch.zeros((num_exp,), dtype=torch.bool)
    trans_exp = torch.zeros((num_exp, num_exp), dtype=torch.bool)

    for b in range(num_base):
        start_exp[b] = base_start[b]
        if b not in (_ALPHA_TM_IN_TO_OUT, _ALPHA_TM_OUT_TO_IN):
            end_exp[b] = base_end[b]
    end_exp[tm9_steps[-1]] = base_end[_ALPHA_TM_IN_TO_OUT]
    end_exp[tm10_steps[-1]] = base_end[_ALPHA_TM_OUT_TO_IN]

    # Non-TM -> Non-TM and Non-TM -> TM[0]
    for u in range(num_base):
        if u in (_ALPHA_TM_IN_TO_OUT, _ALPHA_TM_OUT_TO_IN):
            continue
        for v in range(num_base):
            if bool(base_trans[u, v]):
                trans_exp[u, v] = True

    # Duration progression, completion self-loop, and completion exit for TM9 & TM10
    for tm_base, steps in ((_ALPHA_TM_IN_TO_OUT, tm9_steps), (_ALPHA_TM_OUT_TO_IN, tm10_steps)):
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
    """Constructs exact zero-subtraction forward automaton for one TopoProteinClass."""
    base_start = grammar.start_allowed_bool()
    base_end = grammar.end_allowed_bool()
    base_trans = grammar.trans_allowed_bool()

    def _subset_spec(states: list[int], allowed_starts: set[int]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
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
    if protein_class is TopoProteinClass.ALPHA_TM:
        # 1-bit has_seen_tm product automaton:
        # pre: [0_pre, 1_pre, 4, 5, 6, 7, 8] -> TM9[0..D-1], TM10[0..D-1] -> post: [0_post, 1_post]
        d_min = min_tm_duration_aa
        pre_bases = [0, 1, 4, 5, 6, 7, 8]
        exp_to_base: list[int] = list(pre_bases)
        pre_idx = {b: i for i, b in enumerate(pre_bases)}
        tm9_idx: list[int] = []
        for _ in range(d_min):
            tm9_idx.append(len(exp_to_base))
            exp_to_base.append(_ALPHA_TM_IN_TO_OUT)
        tm10_idx: list[int] = []
        for _ in range(d_min):
            tm10_idx.append(len(exp_to_base))
            exp_to_base.append(_ALPHA_TM_OUT_TO_IN)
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
        s_mask[tm9_idx[0]] = base_start[_ALPHA_TM_IN_TO_OUT]
        s_mask[tm10_idx[0]] = base_start[_ALPHA_TM_OUT_TO_IN]

        e_mask[tm9_idx[-1]] = base_end[_ALPHA_TM_IN_TO_OUT]
        e_mask[tm10_idx[-1]] = base_end[_ALPHA_TM_OUT_TO_IN]
        e_mask[post0] = base_end[0]
        e_mask[post1] = base_end[1]

        # Pre -> Pre and Pre -> TM[0]
        for u_b, u_i in pre_idx.items():
            for v_b, v_i in pre_idx.items():
                if bool(base_trans[u_b, v_b]):
                    t_mask[u_i, v_i] = True
            if bool(base_trans[u_b, _ALPHA_TM_IN_TO_OUT]):
                t_mask[u_i, tm9_idx[0]] = True
            if bool(base_trans[u_b, _ALPHA_TM_OUT_TO_IN]):
                t_mask[u_i, tm10_idx[0]] = True

        # TM progression, self-loop, and exit to post loop states
        for tm_b, steps in ((_ALPHA_TM_IN_TO_OUT, tm9_idx), (_ALPHA_TM_OUT_TO_IN, tm10_idx)):
            if bool(base_trans[tm_b, tm_b]):
                for k in range(d_min - 1):
                    t_mask[steps[k], steps[k + 1]] = True
                t_mask[steps[-1], steps[-1]] = True
            for v_b, v_i in post_idx.items():
                if bool(base_trans[tm_b, v_b]):
                    t_mask[steps[-1], v_i] = True

        # Post -> Post and Post -> TM[0]
        for u_b, u_i in post_idx.items():
            for v_b, v_i in post_idx.items():
                if bool(base_trans[u_b, v_b]):
                    t_mask[u_i, v_i] = True
            if bool(base_trans[u_b, _ALPHA_TM_IN_TO_OUT]):
                t_mask[u_i, tm9_idx[0]] = True
            if bool(base_trans[u_b, _ALPHA_TM_OUT_TO_IN]):
                t_mask[u_i, tm10_idx[0]] = True

        return torch.tensor(exp_to_base, dtype=torch.long), s_mask, e_mask, t_mask

    # TopoProteinClass.BETA_OMP: 1-bit has_seen_beta product automaton:
    # pre: [2_pre, 3_pre, 4] -> [11, 12] -> post: [2_post, 3_post]
    exp_to_base = [2, 3, 4, 11, 12, 2, 3]
    pre_idx = {2: 0, 3: 1, 4: 2}
    beta_idx = {11: 3, 12: 4}
    post_idx = {2: 5, 3: 6}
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
    """Converts integer bitmasks [B, T] (int32/int64) into boolean state masks [B, T, S]."""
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
            emit_plus_beta = emit_t[t + 1] + beta_next  # [B, S]
            cand_b = trans_1ss + emit_plus_beta.unsqueeze(1)  # [B, S, S]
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
    """Exact fp32 Forward-Backward marginal posteriors P(y_t = s | x) and log Z(x).

    Uses masked per-position log-softmax over (alpha + beta) so every active residue row
    sums to exact 1.0 even on L >= 4,000 chains while preserving exact log Z(x).
    """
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
        # Subtract per-row max directly before exp() to avoid float32 cancellation when |alpha+beta| >> 1.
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
) -> list[list[int]]:
    """Exact fp32 legal-path Viterbi decoding from explicit potential tensors."""
    d_min = validate_min_tm_duration_aa(min_tm_duration_aa)
    with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
        emit_t = emissions.to(torch.float32).transpose(0, 1).contiguous()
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
        last_list = best_last.cpu().tolist()
        lengths_list = lengths.cpu().tolist()
        base_map = exp_to_base.tolist()

        paths: list[list[int]] = []
        for b, seq_len_raw in enumerate(lengths_list):
            seq_len = int(seq_len_raw)
            curr = int(last_list[b])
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
) -> tuple[Tensor, Tensor]:
    """Exact fp32 Forward-Backward collapsed base marginals [B, T, 13] and log Z(x) [B] at temperature T."""
    t_val = _require_positive_temperature(temperature)
    d_min = validate_min_tm_duration_aa(min_tm_duration_aa)
    inv_t = 1.0 / t_val
    with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
        emit_t = emissions.to(torch.float32).transpose(0, 1).contiguous()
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
) -> tuple[Tensor, Tensor]:
    """Computes exact constrained forward log-partitions [B, 8] and validity mask [B, 8]."""
    if not grammar.is_canonical_subgraph():
        raise ValueError(
            "crf_class_posteriors requires a graph-disjoint subgraph of CrfGrammar.canonical()"
        )
    t_val = _require_positive_temperature(temperature)
    d_min = validate_min_tm_duration_aa(min_tm_duration_aa)
    inv_t = 1.0 / t_val
    with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
        emit_t = emissions.to(torch.float32).transpose(0, 1).contiguous()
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
    def forward(  # type: ignore[override]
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
    def backward(ctx: Any, grad_log_z: Tensor) -> tuple[Tensor | None, ...]:  # type: ignore[override]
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
    """Exact fp32 partial-label linear-chain / duration-tied semi-Markov CRF with hard grammar masking."""

    start_allowed: Tensor
    end_allowed: Tensor
    trans_allowed: Tensor
    exp_to_base: Tensor
    start_allowed_exp: Tensor
    end_allowed_exp: Tensor
    trans_allowed_exp: Tensor

    def __init__(self, grammar: CrfGrammar, *, min_tm_duration_aa: int = 1) -> None:
        super().__init__()
        self.grammar = grammar
        self.num_states = grammar.num_states
        self.min_tm_duration_aa = validate_min_tm_duration_aa(min_tm_duration_aa)

        self.start_scores = nn.Parameter(torch.zeros(self.num_states, dtype=torch.float32))
        self.end_scores = nn.Parameter(torch.zeros(self.num_states, dtype=torch.float32))
        self.transitions = nn.Parameter(
            torch.zeros(self.num_states, self.num_states, dtype=torch.float32)
        )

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

    def _run_partition(self, emit_t: Tensor, lengths: Tensor, allowed_t: Tensor) -> Tensor:
        t_max = emit_t.shape[0]
        if t_max == 0:
            raise ValueError("CRF cannot evaluate 0-length sequences")
        if int(lengths.min().item()) <= 0 or int(lengths.max().item()) > t_max:
            raise ValueError(f"Invalid CRF sequence lengths for T={t_max}")
        emit_exp, start_exp, end_exp, trans_exp, allowed_exp = self._expand_potentials(
            emit_t, allowed_t
        )
        out: Tensor = _CrfLogPartitionFn.apply(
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
        return out

    def log_partition(self, emissions: Tensor, lengths: Tensor) -> Tensor:
        """Exact unconstrained log Z(x) in fp32 for emissions [B, T, S]."""
        with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
            emit_t = emissions.to(torch.float32).transpose(0, 1).contiguous()
            allowed_t = torch.ones_like(emit_t, dtype=torch.bool)
            return self._run_partition(emit_t, lengths, allowed_t)

    def log_partition_allowed(
        self,
        emissions: Tensor,
        label_masks: Tensor,
        lengths: Tensor,
    ) -> Tensor:
        """Exact constrained partial-label log Z_allowed(x, M) in fp32."""
        with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
            emit_t = emissions.to(torch.float32).transpose(0, 1).contiguous()
            allowed_t = unpack_label_mask_u16(label_masks, self.num_states).transpose(0, 1).contiguous()
            return self._run_partition(emit_t, lengths, allowed_t)

    def per_sequence_nll(
        self,
        emissions: Tensor,
        label_masks: Tensor,
        lengths: Tensor,
    ) -> Tensor:
        """Computes exact per-sequence partial-label NLL = log Z(x) - log Z_allowed(x, M) in fp32."""
        with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
            emit_t = emissions.to(torch.float32).transpose(0, 1).contiguous()
            t_max, batch_size, num_states = emit_t.shape
            allowed_constrained_t = (
                unpack_label_mask_u16(label_masks, num_states).transpose(0, 1).contiguous()
            )
            ones_t = torch.ones((t_max, batch_size, num_states), dtype=torch.bool, device=emit_t.device)

            emit_both = torch.cat([emit_t, emit_t], dim=1)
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
    ) -> Tensor:
        """Exact forward-only partial-label NLL = log Z_T(x) - log Z_{T,allowed}(x, M) in fp32.

        Uniformly scales all CRF potentials (emissions, start, end, transitions) by 1 / T.
        """
        t_val = _require_positive_temperature(temperature)
        inv_t = 1.0 / t_val
        with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
            emit_t = emissions.to(torch.float32).transpose(0, 1).contiguous()
            t_max, batch_size, num_states = emit_t.shape
            if t_max == 0:
                raise ValueError("CRF cannot evaluate 0-length sequences")
            if int(lengths.min().item()) <= 0 or int(lengths.max().item()) > t_max:
                raise ValueError(f"Invalid CRF sequence lengths for T={t_max}")

            allowed_constrained_t = (
                unpack_label_mask_u16(label_masks, num_states).transpose(0, 1).contiguous()
            )
            ones_t = torch.ones((t_max, batch_size, num_states), dtype=torch.bool, device=emit_t.device)
            emit_both = torch.cat([emit_t, emit_t], dim=1)
            allowed_both = torch.cat([ones_t, allowed_constrained_t], dim=1)
            lengths_both = torch.cat([lengths, lengths], dim=0)
            emit_exp, start_exp, end_exp, trans_exp, allowed_exp = self._expand_potentials(
                emit_both, allowed_both, inv_t=inv_t
            )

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
    ) -> tuple[Tensor, Tensor]:
        """Exact fp32 Forward-Backward collapsed marginal posteriors [B, T, 13] and log Z_T(x) [B].

        Scales all CRF potentials uniformly by 1 / temperature so Viterbi argmax is invariant.
        """
        t_val = _require_positive_temperature(temperature)
        inv_t = 1.0 / t_val
        with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
            emit_t = emissions.to(torch.float32).transpose(0, 1).contiguous()
            t_max = emit_t.shape[0]
            if t_max == 0:
                raise ValueError("CRF cannot compute marginals on 0-length sequences")
            if int(lengths.min().item()) <= 0 or int(lengths.max().item()) > t_max:
                raise ValueError(f"Invalid CRF sequence lengths for T={t_max}")
            ones_t = torch.ones_like(emit_t, dtype=torch.bool)
            emit_exp, start_exp, end_exp, trans_exp, _ = self._expand_potentials(
                emit_t, ones_t, inv_t=inv_t
            )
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
    ) -> Tensor:
        """Exact sequence-level class posteriors P(class | x) [B, 8] via constrained forward ratios."""
        return crf_class_posteriors_from_potentials(
            emissions,
            self.start_scores,
            self.end_scores,
            self.transitions,
            lengths,
            self.grammar,
            temperature=temperature,
            min_tm_duration_aa=self.min_tm_duration_aa,
        )

    def weighted_loss(
        self,
        emissions: Tensor,
        label_masks: Tensor,
        lengths: Tensor,
        tier_weights: Tensor,
    ) -> Tensor:
        """Length-normalized, tier-weighted batch loss in nats/residue (fp32)."""
        with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
            nll = self.per_sequence_nll(emissions, label_masks, lengths)
            nll_per_res = nll / lengths.to(torch.float32)
            w = tier_weights.to(torch.float32)
            w_sum = w.sum().clamp_min(1.0e-8)
            return (w * nll_per_res).sum() / w_sum

    @torch.no_grad()
    def viterbi_decode(self, emissions: Tensor, lengths: Tensor) -> list[list[int]]:
        """Exact legal-path Viterbi decoding in fp32; guaranteed zero illegal transitions."""
        with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
            emit_t = emissions.to(torch.float32).transpose(0, 1).contiguous()
            if emit_t.shape[0] == 0:
                raise ValueError("CRF cannot Viterbi-decode 0-length sequences")
            ones_t = torch.ones_like(emit_t, dtype=torch.bool)
            emit_exp, start_exp, end_exp, trans_exp, _ = self._expand_potentials(emit_t, ones_t)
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
            last_list = best_last.cpu().tolist()
            lengths_list = lengths.cpu().tolist()
            base_map = self.exp_to_base.cpu().tolist()

            paths: list[list[int]] = []
            for b in range(len(lengths_list)):
                seq_len = int(lengths_list[b])
                curr = int(last_list[b])
                rev_path = [base_map[curr]]
                for t in range(seq_len - 1, 0, -1):
                    curr = int(bp_cpu[t, b, curr])
                    rev_path.append(base_map[curr])
                rev_path.reverse()
                paths.append(rev_path)
            return paths
