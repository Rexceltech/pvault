# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exact brute-force & gradient verification tests for PartialLabelCrf."""

from __future__ import annotations

import itertools
import math
import unittest

import numpy as np
import torch

from topo_train.constants import ALPHA_TM_MASK, BETA_OMP_MASK, CrfState
from topo_train.crf import CrfGrammar, PartialLabelCrf


def _brute_force_crf_reference(
    emissions: np.ndarray,
    start_scores: np.ndarray,
    end_scores: np.ndarray,
    transitions: np.ndarray,
    grammar: CrfGrammar,
    label_masks: np.ndarray | None = None,
) -> tuple[float, list[int], float]:
    """Enumerates all 13^L state paths (filtering by legal grammar & optional partial masks)."""
    seq_len, num_states = emissions.shape
    legal_scores: list[float] = []
    best_score = -math.inf
    best_path: list[int] = []

    for path in itertools.product(range(num_states), repeat=seq_len):
        s0 = path[0]
        if ((grammar.legal_start_mask >> s0) & 1) == 0:
            continue
        if label_masks is not None and ((int(label_masks[0]) >> s0) & 1) == 0:
            continue
        ok = True
        score = float(start_scores[s0] + emissions[0, s0])
        for t in range(1, seq_len):
            u, v = path[t - 1], path[t]
            if ((grammar.next_state_masks[u] >> v) & 1) == 0:
                ok = False
                break
            if label_masks is not None and ((int(label_masks[t]) >> v) & 1) == 0:
                ok = False
                break
            score += float(transitions[u, v] + emissions[t, v])
        if not ok:
            continue
        slast = path[-1]
        if ((grammar.legal_end_mask >> slast) & 1) == 0:
            continue
        score += float(end_scores[slast])
        legal_scores.append(score)
        if score > best_score:
            best_score = score
            best_path = list(path)

    assert legal_scores, "No legal path in brute-force test case"
    m = max(legal_scores)
    log_z = m + math.log(sum(math.exp(s - m) for s in legal_scores))
    return log_z, best_path, best_score


class TestPartialLabelCrf(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(123)
        self.grammar = CrfGrammar.canonical()

    def test_exact_bruteforce_l4_and_l5_including_padded_batch(self) -> None:
        crf = PartialLabelCrf(self.grammar)
        with torch.no_grad():
            crf.start_scores.uniform_(-0.7, 0.7)
            crf.end_scores.uniform_(-0.7, 0.7)
            crf.transitions.uniform_(-0.5, 0.5)

        rng = np.random.default_rng(7)
        emit_4 = rng.normal(0.0, 0.6, size=(4, 13)).astype(np.float32)
        emit_5 = rng.normal(0.0, 0.6, size=(5, 13)).astype(np.float32)

        # Partial-label masks:
        # seq 0 (L=4): SecSpi(0..2) -> Outside(2..4)
        mask_4 = np.array(
            [
                1 << int(CrfState.SEC_SPI),
                (1 << int(CrfState.SEC_SPI)) | (1 << int(CrfState.OUTSIDE)),
                1 << int(CrfState.OUTSIDE),
                1 << int(CrfState.OUTSIDE),
            ],
            dtype=np.int32,
        )
        # seq 1 (L=5): Unoriented AlphaTM (loop -> TM -> TM -> loop -> loop)
        alpha_loop = (1 << int(CrfState.INSIDE)) | (1 << int(CrfState.OUTSIDE))
        mask_5 = np.array(
            [alpha_loop, ALPHA_TM_MASK, ALPHA_TM_MASK, alpha_loop, alpha_loop],
            dtype=np.int32,
        )

        ss = crf.start_scores.detach().numpy()
        es = crf.end_scores.detach().numpy()
        tr = crf.transitions.detach().numpy()

        ref_lz_4, ref_path_4, _ = _brute_force_crf_reference(emit_4, ss, es, tr, self.grammar, None)
        ref_lza_4, _, _ = _brute_force_crf_reference(emit_4, ss, es, tr, self.grammar, mask_4)
        ref_lz_5, ref_path_5, _ = _brute_force_crf_reference(emit_5, ss, es, tr, self.grammar, None)
        ref_lza_5, _, _ = _brute_force_crf_reference(emit_5, ss, es, tr, self.grammar, mask_5)

        # Padded batch of lengths [4, 5]
        emit_batch = np.zeros((2, 5, 13), dtype=np.float32)
        emit_batch[0, :4] = emit_4
        emit_batch[0, 4] = 99.0  # garbage in pad position must be completely ignored
        emit_batch[1, :5] = emit_5
        mask_batch = np.ones((2, 5), dtype=np.int32)
        mask_batch[0, :4] = mask_4
        mask_batch[1, :5] = mask_5
        lengths = torch.tensor([4, 5], dtype=torch.int64)

        e_t = torch.from_numpy(emit_batch)
        m_t = torch.from_numpy(mask_batch)
        lz = crf.log_partition(e_t, lengths)
        lza = crf.log_partition_allowed(e_t, m_t, lengths)
        nll = crf.per_sequence_nll(e_t, m_t, lengths)
        paths = crf.viterbi_decode(e_t, lengths)

        self.assertAlmostEqual(float(lz[0].detach().item()), ref_lz_4, places=5)
        self.assertAlmostEqual(float(lz[1].detach().item()), ref_lz_5, places=5)
        self.assertAlmostEqual(float(lza[0].detach().item()), ref_lza_4, places=5)
        self.assertAlmostEqual(float(lza[1].detach().item()), ref_lza_5, places=5)
        self.assertAlmostEqual(float(nll[0].detach().item()), ref_lz_4 - ref_lza_4, places=5)
        self.assertAlmostEqual(float(nll[1].detach().item()), ref_lz_5 - ref_lza_5, places=5)
        self.assertEqual(paths[0], ref_path_4)
        self.assertEqual(paths[1], ref_path_5)

    def test_viterbi_never_emits_illegal_or_chimeric_transitions(self) -> None:
        crf = PartialLabelCrf(self.grammar)
        rng = np.random.default_rng(99)
        # Adversarial emissions strongly alternating between AlphaTM and BetaOMP states.
        emit = rng.normal(0.0, 5.0, size=(32, 40, 13)).astype(np.float32)
        emit[:, 10:20, int(CrfState.ALPHA_TM_IN_TO_OUT)] += 25.0
        emit[:, 22:32, int(CrfState.BETA_OMP_IN_TO_OUT)] += 25.0
        lengths = torch.tensor([25 + (i % 15) for i in range(32)], dtype=torch.int64)

        paths = crf.viterbi_decode(torch.from_numpy(emit), lengths)
        alpha_set = {int(CrfState.ALPHA_TM_IN_TO_OUT), int(CrfState.ALPHA_TM_OUT_TO_IN)}
        beta_set = {int(CrfState.BETA_OMP_IN_TO_OUT), int(CrfState.BETA_OMP_OUT_TO_IN)}
        for b, path in enumerate(paths):
            self.assertEqual(len(path), int(lengths[b]))
            self.assertTrue(self.grammar.is_legal_path(path), f"Illegal path at {b}: {path}")
            self.assertFalse(
                any(s in alpha_set for s in path) and any(s in beta_set for s in path),
                f"Chimeric alpha/beta path at {b}: {path}",
            )

    def test_finite_gradients_zero_on_illegal_transitions_and_unsatisfiable_raises(self) -> None:
        crf = PartialLabelCrf(self.grammar)
        emit = torch.randn(3, 12, 13, requires_grad=True)
        lengths = torch.tensor([12, 8, 10], dtype=torch.int64)
        masks = torch.full((3, 12), 1 << int(CrfState.INSIDE), dtype=torch.int32)
        # Seq 1: SecSpi prefix (3 aa) -> Outside (5 aa)
        masks[1, :3] = 1 << int(CrfState.SEC_SPI)
        masks[1, 3:8] = 1 << int(CrfState.OUTSIDE)
        # Seq 2: Unoriented BetaOMP
        omp_loop = (1 << int(CrfState.OMP_PERIPLASM)) | (1 << int(CrfState.OMP_OUTSIDE))
        masks[2, :3] = omp_loop
        masks[2, 3:7] = BETA_OMP_MASK
        masks[2, 7:10] = omp_loop
        weights = torch.tensor([1.0, 0.7, 0.35], dtype=torch.float32)

        loss = crf.weighted_loss(emit, masks, lengths, weights)
        self.assertTrue(bool(torch.isfinite(loss).item()))
        loss.backward()

        assert emit.grad is not None
        assert crf.transitions.grad is not None
        self.assertTrue(bool(torch.isfinite(emit.grad).all().item()))
        self.assertTrue(bool(torch.isfinite(crf.transitions.grad).all().item()))
        # Illegal transitions MUST receive exact 0.0 gradient.
        illegal_grads = crf.transitions.grad[~crf.trans_allowed]
        self.assertEqual(float(illegal_grads.abs().max().item()), 0.0)

        # Verify analytical Forward-Backward gradients against central finite differences
        eps = 1.0e-3
        rng = np.random.default_rng(11)
        emit0 = torch.from_numpy(rng.normal(0.0, 0.4, size=(2, 6, 13)).astype(np.float32))
        masks0 = torch.full((2, 6), 1 << int(CrfState.INSIDE), dtype=torch.int32)
        masks0[1, :2] = 1 << int(CrfState.SEC_SPI)
        masks0[1, 2:5] = 1 << int(CrfState.OUTSIDE)
        lens0 = torch.tensor([6, 5], dtype=torch.int64)
        w0 = torch.tensor([1.0, 0.7], dtype=torch.float32)

        crf_fd = PartialLabelCrf(self.grammar)
        with torch.no_grad():
            crf_fd.start_scores.uniform_(-0.3, 0.3)
            crf_fd.end_scores.uniform_(-0.3, 0.3)
            crf_fd.transitions.uniform_(-0.3, 0.3)
        e_req = emit0.clone().requires_grad_(True)
        loss_an = crf_fd.weighted_loss(e_req, masks0, lens0, w0)
        loss_an.backward()
        assert e_req.grad is not None and crf_fd.transitions.grad is not None
        assert crf_fd.start_scores.grad is not None and crf_fd.end_scores.grad is not None

        # Check random emission, start, end, and legal transition entries via central differences
        for b, t, s in [(0, 0, 0), (0, 5, 1), (1, 1, 4), (1, 4, 1), (1, 5, 0)]:
            with torch.no_grad():
                ep = emit0.clone()
                ep[b, t, s] += eps
                em = emit0.clone()
                em[b, t, s] -= eps
                fd = float(
                    (crf_fd.weighted_loss(ep, masks0, lens0, w0) - crf_fd.weighted_loss(em, masks0, lens0, w0)).item()
                ) / (2.0 * eps)
            self.assertAlmostEqual(float(e_req.grad[b, t, s].item()), fd, places=3)

        for u, v in [(0, 0), (4, 1), (4, 4), (1, 1)]:
            with torch.no_grad():
                orig = float(crf_fd.transitions[u, v].item())
                crf_fd.transitions[u, v] = orig + eps
                lp = float(crf_fd.weighted_loss(emit0, masks0, lens0, w0).item())
                crf_fd.transitions[u, v] = orig - eps
                lm = float(crf_fd.weighted_loss(emit0, masks0, lens0, w0).item())
                crf_fd.transitions[u, v] = orig
                fd = (lp - lm) / (2.0 * eps)
            self.assertAlmostEqual(float(crf_fd.transitions.grad[u, v].item()), fd, places=3)

        for s in [0, 1, 4]:
            with torch.no_grad():
                orig = float(crf_fd.start_scores[s].item())
                crf_fd.start_scores[s] = orig + eps
                lp = float(crf_fd.weighted_loss(emit0, masks0, lens0, w0).item())
                crf_fd.start_scores[s] = orig - eps
                lm = float(crf_fd.weighted_loss(emit0, masks0, lens0, w0).item())
                crf_fd.start_scores[s] = orig
                fd = (lp - lm) / (2.0 * eps)
            self.assertAlmostEqual(float(crf_fd.start_scores.grad[s].item()), fd, places=3)

        for s in [0, 1, 9]:
            with torch.no_grad():
                orig = float(crf_fd.end_scores[s].item())
                crf_fd.end_scores[s] = orig + eps
                lp = float(crf_fd.weighted_loss(emit0, masks0, lens0, w0).item())
                crf_fd.end_scores[s] = orig - eps
                lm = float(crf_fd.weighted_loss(emit0, masks0, lens0, w0).item())
                crf_fd.end_scores[s] = orig
                fd = (lp - lm) / (2.0 * eps)
            self.assertAlmostEqual(float(crf_fd.end_scores.grad[s].item()), fd, places=3)

        # Unsatisfiable mask (ending in SecSpi, which is illegal end state) MUST fail closed.
        bad_masks = torch.full((1, 5), 1 << int(CrfState.SEC_SPI), dtype=torch.int32)
        with self.assertRaises(ValueError):
            crf.per_sequence_nll(torch.randn(1, 5, 13), bad_masks, torch.tensor([5]))

    def test_synthetic_toy_partial_label_convergence(self) -> None:
        torch.manual_seed(0)
        crf = PartialLabelCrf(self.grammar)
        proj = torch.nn.Linear(4, 13)
        opt = torch.optim.Adam(list(proj.parameters()) + list(crf.parameters()), lr=0.1)

        # Two clean toy classes encoded in 4-dim features:
        # 0: Globular (all Inside), 1: SecSpi(0..4) -> Outside(4..12)
        x = torch.zeros(2, 12, 4)
        x[0, :, 0] = 1.0
        x[1, :4, 1] = 1.0
        x[1, 4:, 2] = 1.0
        masks = torch.zeros(2, 12, dtype=torch.int32)
        masks[0, :] = 1 << int(CrfState.INSIDE)
        masks[1, :4] = 1 << int(CrfState.SEC_SPI)
        masks[1, 4:] = 1 << int(CrfState.OUTSIDE)
        lengths = torch.tensor([12, 12], dtype=torch.int64)
        weights = torch.ones(2, dtype=torch.float32)

        initial_loss = float(crf.weighted_loss(proj(x), masks, lengths, weights).item())
        for _ in range(80):
            opt.zero_grad()
            loss = crf.weighted_loss(proj(x), masks, lengths, weights)
            loss.backward()
            opt.step()
        final_loss = float(crf.weighted_loss(proj(x), masks, lengths, weights).item())
        self.assertLess(final_loss, 0.05)
        self.assertLess(final_loss, initial_loss * 0.1)

        paths = crf.viterbi_decode(proj(x), lengths)
        self.assertEqual(paths[0], [int(CrfState.INSIDE)] * 12)
        self.assertEqual(paths[1], [int(CrfState.SEC_SPI)] * 4 + [int(CrfState.OUTSIDE)] * 8)


if __name__ == "__main__":
    unittest.main()
