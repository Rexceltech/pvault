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

from .constants import ALL_VALID_CRF_MASK, NUM_CRF_STATES

_MASKED_SENTINEL = -1.0e30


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

    def is_legal_path(self, path: list[int] | Tensor) -> bool:
        """Checks whether a decoded state sequence satisfies start, transition, and end grammar."""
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
        return ((self.legal_end_mask >> last) & 1) != 0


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
) -> list[list[int]]:
    """Exact fp32 legal-path Viterbi decoding from explicit potential tensors."""
    with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
        emit_t = emissions.to(torch.float32).transpose(0, 1).contiguous()
        t_max = emit_t.shape[0]
        if t_max == 0:
            raise ValueError("CRF cannot Viterbi-decode 0-length sequences")
        if int(lengths.min().item()) <= 0 or int(lengths.max().item()) > t_max:
            raise ValueError(f"Invalid CRF sequence lengths for T={t_max}")
        dev = emit_t.device
        best_last, valid_end, backpointers = _viterbi_dp_script(
            emit_t,
            start_scores.to(device=dev, dtype=torch.float32),
            end_scores.to(device=dev, dtype=torch.float32),
            transitions.to(device=dev, dtype=torch.float32),
            lengths,
            grammar.start_allowed_bool().to(dev),
            grammar.end_allowed_bool().to(dev),
            grammar.trans_allowed_bool().to(dev),
        )
        if not bool(valid_end.all().item()):
            raise ValueError("No legal end state reachable during Viterbi decode")
        bp_cpu = backpointers.cpu().numpy()
        last_list = best_last.cpu().tolist()
        lengths_list = lengths.cpu().tolist()

        paths: list[list[int]] = []
        for b, seq_len_raw in enumerate(lengths_list):
            seq_len = int(seq_len_raw)
            curr = int(last_list[b])
            rev_path = [curr]
            for t in range(seq_len - 1, 0, -1):
                curr = int(bp_cpu[t, b, curr])
                rev_path.append(curr)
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
) -> tuple[Tensor, Tensor]:
    """Exact fp32 Forward-Backward marginals [B, T, S] and log Z(x) [B] at Gibbs temperature T."""
    t_val = _require_positive_temperature(temperature)
    inv_t = 1.0 / t_val
    with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
        emit_t = emissions.to(torch.float32).transpose(0, 1).contiguous()
        t_max = emit_t.shape[0]
        if t_max == 0:
            raise ValueError("CRF cannot compute marginals on 0-length sequences")
        if int(lengths.min().item()) <= 0 or int(lengths.max().item()) > t_max:
            raise ValueError(f"Invalid CRF sequence lengths for T={t_max}")
        dev = emit_t.device
        post, log_z, end_any = _crf_marginals_dp_script(
            emit_t * inv_t,
            start_scores.to(device=dev, dtype=torch.float32) * inv_t,
            end_scores.to(device=dev, dtype=torch.float32) * inv_t,
            transitions.to(device=dev, dtype=torch.float32) * inv_t,
            lengths,
            grammar.start_allowed_bool().to(dev),
            grammar.end_allowed_bool().to(dev),
            grammar.trans_allowed_bool().to(dev),
        )
        if not bool(end_any.all().item()):
            raise ValueError("No legal end state reachable during Forward-Backward marginals")
        return post, log_z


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
    """Exact fp32 partial-label linear-chain CRF with hard grammar masking."""

    start_allowed: Tensor
    end_allowed: Tensor
    trans_allowed: Tensor

    def __init__(self, grammar: CrfGrammar) -> None:
        super().__init__()
        self.grammar = grammar
        self.num_states = grammar.num_states

        self.start_scores = nn.Parameter(torch.zeros(self.num_states, dtype=torch.float32))
        self.end_scores = nn.Parameter(torch.zeros(self.num_states, dtype=torch.float32))
        self.transitions = nn.Parameter(
            torch.zeros(self.num_states, self.num_states, dtype=torch.float32)
        )

        self.register_buffer("start_allowed", grammar.start_allowed_bool())
        self.register_buffer("end_allowed", grammar.end_allowed_bool())
        self.register_buffer("trans_allowed", grammar.trans_allowed_bool())

        with torch.no_grad():
            for s in range(self.num_states):
                if bool(self.trans_allowed[s, s]):
                    self.transitions[s, s] = 1.0

    def _run_partition(self, emit_t: Tensor, lengths: Tensor, allowed_t: Tensor) -> Tensor:
        t_max = emit_t.shape[0]
        if t_max == 0:
            raise ValueError("CRF cannot evaluate 0-length sequences")
        if int(lengths.min().item()) <= 0 or int(lengths.max().item()) > t_max:
            raise ValueError(f"Invalid CRF sequence lengths for T={t_max}")
        out: Tensor = _CrfLogPartitionFn.apply(
            emit_t,
            self.start_scores.to(torch.float32),
            self.end_scores.to(torch.float32),
            self.transitions.to(torch.float32),
            lengths,
            allowed_t,
            self.start_allowed,
            self.end_allowed,
            self.trans_allowed,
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
            emit_scaled = emit_t * inv_t
            emit_both = torch.cat([emit_scaled, emit_scaled], dim=1)
            allowed_both = torch.cat([ones_t, allowed_constrained_t], dim=1)
            lengths_both = torch.cat([lengths, lengths], dim=0)

            log_z_both, end_any, _, _ = _crf_forward_dp_script(
                emit_both,
                self.start_scores.to(torch.float32) * inv_t,
                self.end_scores.to(torch.float32) * inv_t,
                self.transitions.to(torch.float32) * inv_t,
                lengths_both,
                allowed_both,
                self.start_allowed,
                self.end_allowed,
                self.trans_allowed,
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
        """Exact fp32 Forward-Backward marginal posteriors [B, T, S] and log Z_T(x) [B].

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
            post, log_z, end_any = _crf_marginals_dp_script(
                emit_t * inv_t,
                self.start_scores.to(torch.float32) * inv_t,
                self.end_scores.to(torch.float32) * inv_t,
                self.transitions.to(torch.float32) * inv_t,
                lengths,
                self.start_allowed,
                self.end_allowed,
                self.trans_allowed,
            )
            if not bool(end_any.all().item()):
                raise ValueError("No legal end state reachable during Forward-Backward marginals")
            return post, log_z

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
            best_last, valid_end, backpointers = _viterbi_dp_script(
                emit_t,
                self.start_scores.to(torch.float32),
                self.end_scores.to(torch.float32),
                self.transitions.to(torch.float32),
                lengths,
                self.start_allowed,
                self.end_allowed,
                self.trans_allowed,
            )
            if not bool(valid_end.all().item()):
                raise ValueError("No legal end state reachable during Viterbi decode")
            bp_cpu = backpointers.cpu().numpy()
            last_list = best_last.cpu().tolist()
            lengths_list = lengths.cpu().tolist()

            paths: list[list[int]] = []
            for b in range(len(lengths_list)):
                seq_len = int(lengths_list[b])
                curr = int(last_list[b])
                rev_path = [curr]
                for t in range(seq_len - 1, 0, -1):
                    curr = int(bp_cpu[t, b, curr])
                    rev_path.append(curr)
                rev_path.reverse()
                paths.append(rev_path)
            return paths
