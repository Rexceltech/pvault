# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exact brute-force & gradient verification tests for PartialLabelCrf."""

from __future__ import annotations

import itertools
import math
import unittest

import numpy as np
import torch

from topo_train.constants import ALPHA_LOOP_MASK, ALPHA_TM_MASK, BETA_OMP_MASK, CrfState, TopoProteinClass
from topo_train.crf import (
    CrfGrammar,
    PartialLabelCrf,
    crf_class_log_partitions_from_potentials,
    crf_class_posteriors_from_potentials,
)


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
        loss.backward()  # type: ignore[no-untyped-call]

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
        loss_an.backward()  # type: ignore[no-untyped-call]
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
            loss.backward()  # type: ignore[no-untyped-call]
            opt.step()
        final_loss = float(crf.weighted_loss(proj(x), masks, lengths, weights).item())
        self.assertLess(final_loss, 0.05)
        self.assertLess(final_loss, initial_loss * 0.1)

        paths = crf.viterbi_decode(proj(x), lengths)
        self.assertEqual(paths[0], [int(CrfState.INSIDE)] * 12)
        self.assertEqual(paths[1], [int(CrfState.SEC_SPI)] * 4 + [int(CrfState.OUTSIDE)] * 8)

    def test_semi_markov_duration_bruteforce_and_gradients(self) -> None:
        for d_min in (2, 3):
            crf = PartialLabelCrf(self.grammar, min_tm_duration_aa=d_min)
            with torch.no_grad():
                crf.start_scores.uniform_(-0.5, 0.5)
                crf.end_scores.uniform_(-0.5, 0.5)
                crf.transitions.uniform_(-0.4, 0.5)

            rng = np.random.default_rng(100 + d_min)
            seq_len = 5
            emit_np = rng.normal(0.0, 0.5, size=(seq_len, 13)).astype(np.float32)
            ss = crf.start_scores.detach().numpy()
            es = crf.end_scores.detach().numpy()
            tr = crf.transitions.detach().numpy()

            # Enumerate all legal paths with all AlphaTM runs >= d_min
            legal_paths: list[tuple[list[int], float]] = []
            for path in itertools.product(range(13), repeat=seq_len):
                p_list = list(path)
                if not self.grammar.is_legal_path(p_list, min_tm_duration_aa=d_min):
                    continue
                sc = float(ss[p_list[0]] + emit_np[0, p_list[0]])
                for t in range(1, seq_len):
                    sc += float(tr[p_list[t - 1], p_list[t]] + emit_np[t, p_list[t]])
                sc += float(es[p_list[-1]])
                legal_paths.append((p_list, sc))

            max_sc = max(sc for _, sc in legal_paths)
            weights = [math.exp(sc - max_sc) for _, sc in legal_paths]
            z_shift = sum(weights)
            ref_lz = max_sc + math.log(z_shift)
            ref_best_path = max(legal_paths, key=lambda kv: kv[1])[0]
            ref_post = np.zeros((seq_len, 13), dtype=np.float64)
            ref_cls_w = np.zeros((8,), dtype=np.float64)
            for (p_list, _), w in zip(legal_paths, weights, strict=True):
                prob = w / z_shift
                for t, st in enumerate(p_list):
                    ref_post[t, st] += prob
                if any(s in (11, 12) for s in p_list):
                    cls = int(TopoProteinClass.BETA_OMP)
                elif any(s in (9, 10) for s in p_list):
                    cls = int(TopoProteinClass.ALPHA_TM)
                elif p_list[0] == 4:
                    cls = int(TopoProteinClass.SEC_SPI)
                elif p_list[0] == 5:
                    cls = int(TopoProteinClass.SEC_SPII)
                elif p_list[0] == 6:
                    cls = int(TopoProteinClass.TAT)
                elif p_list[0] == 7:
                    cls = int(TopoProteinClass.MTP)
                elif p_list[0] == 8:
                    cls = int(TopoProteinClass.CTP)
                else:
                    cls = int(TopoProteinClass.GLOBULAR)
                ref_cls_w[cls] += prob

            e_t = torch.from_numpy(emit_np).unsqueeze(0)
            lens = torch.tensor([seq_len], dtype=torch.int64)
            got_post, got_lz = crf.marginal_posteriors(e_t, lens, temperature=1.0)
            got_path = crf.viterbi_decode(e_t, lens)[0]
            got_cls = crf.class_posteriors(e_t, lens, temperature=1.0)[0].numpy()

            self.assertLess(abs(float(got_lz[0].item()) - ref_lz), 1.0e-5)
            self.assertLess(float(np.max(np.abs(got_post[0].numpy() - ref_post))), 1.0e-5)
            self.assertEqual(got_path, ref_best_path)
            self.assertLess(float(np.max(np.abs(got_cls - ref_cls_w))), 1.0e-5)

        # Central finite-difference gradient check for PartialLabelCrf(..., min_tm_duration_aa=3)
        crf_fd = PartialLabelCrf(self.grammar, min_tm_duration_aa=3)
        with torch.no_grad():
            crf_fd.start_scores.uniform_(-0.3, 0.3)
            crf_fd.end_scores.uniform_(-0.3, 0.3)
            crf_fd.transitions.uniform_(-0.3, 0.3)
        rng = np.random.default_rng(77)
        emit0 = torch.from_numpy(rng.normal(0.0, 0.4, size=(1, 6, 13)).astype(np.float32))
        masks0 = torch.tensor(
            [[ALPHA_LOOP_MASK, ALPHA_TM_MASK, ALPHA_TM_MASK, ALPHA_TM_MASK, ALPHA_LOOP_MASK, ALPHA_LOOP_MASK]],
            dtype=torch.int32,
        )
        lens0 = torch.tensor([6], dtype=torch.int64)
        w0 = torch.tensor([1.0], dtype=torch.float32)

        e_req = emit0.clone().requires_grad_(True)
        loss = crf_fd.weighted_loss(e_req, masks0, lens0, w0)
        loss.backward()  # type: ignore[no-untyped-call]
        assert e_req.grad is not None and crf_fd.transitions.grad is not None
        assert crf_fd.start_scores.grad is not None and crf_fd.end_scores.grad is not None

        eps = 1.0e-3
        for t, s in [(0, 0), (1, 9), (2, 9), (3, 10), (4, 1)]:
            with torch.no_grad():
                ep = emit0.clone()
                ep[0, t, s] += eps
                em = emit0.clone()
                em[0, t, s] -= eps
                fd = float(
                    (crf_fd.weighted_loss(ep, masks0, lens0, w0) - crf_fd.weighted_loss(em, masks0, lens0, w0)).item()
                ) / (2.0 * eps)
            self.assertAlmostEqual(float(e_req.grad[0, t, s].item()), fd, places=3)

        for u, v in [(0, 9), (9, 9), (9, 1), (1, 10), (10, 10), (10, 0)]:
            with torch.no_grad():
                orig = float(crf_fd.transitions[u, v].item())
                crf_fd.transitions[u, v] = orig + eps
                lp = float(crf_fd.weighted_loss(emit0, masks0, lens0, w0).item())
                crf_fd.transitions[u, v] = orig - eps
                lm = float(crf_fd.weighted_loss(emit0, masks0, lens0, w0).item())
                crf_fd.transitions[u, v] = orig
                fd = (lp - lm) / (2.0 * eps)
            self.assertAlmostEqual(float(crf_fd.transitions.grad[u, v].item()), fd, places=3)

    def test_semi_markov_d10_blocks_short_tm_spikes_and_admits_10aa(self) -> None:
        crf = PartialLabelCrf(self.grammar, min_tm_duration_aa=10)
        seq_len = 60
        lengths = torch.tensor([seq_len], dtype=torch.int64)
        for spike_len in (1, 5, 9):
            emit = torch.zeros((1, seq_len, 13), dtype=torch.float32)
            emit[0, :, int(CrfState.INSIDE)] = 10.0
            emit[0, 20 : 20 + spike_len, int(CrfState.ALPHA_TM_IN_TO_OUT)] = 50.0
            emit[0, 20 + spike_len :, int(CrfState.OUTSIDE)] = 10.0
            path = crf.viterbi_decode(emit, lengths)[0]
            self.assertTrue(
                self.grammar.is_legal_path(path, min_tm_duration_aa=10),
                f"Decoded illegal <10 aa TM path for spike_len={spike_len}: {path}",
            )
            # Verify zero <10 aa TM runs
            tm_count = sum(1 for s in path if s in (9, 10))
            self.assertTrue(tm_count == 0 or tm_count >= 10)

        # 10-aa spike MUST decode cleanly as a 10-aa AlphaTM helix!
        emit_10 = torch.zeros((1, seq_len, 13), dtype=torch.float32)
        emit_10[0, :20, int(CrfState.INSIDE)] = 10.0
        emit_10[0, 20:30, int(CrfState.ALPHA_TM_IN_TO_OUT)] = 50.0
        emit_10[0, 30:, int(CrfState.OUTSIDE)] = 10.0
        path_10 = crf.viterbi_decode(emit_10, lengths)[0]
        self.assertTrue(self.grammar.is_legal_path(path_10, min_tm_duration_aa=10))
        self.assertEqual(path_10[20:30], [int(CrfState.ALPHA_TM_IN_TO_OUT)] * 10)

    def test_exact_class_posteriors_partition_identity_and_non_canonical_guard(self) -> None:
        rng = np.random.default_rng(2026)
        for d_min in (1, 10):
            crf = PartialLabelCrf(self.grammar, min_tm_duration_aa=d_min)
            with torch.no_grad():
                crf.start_scores.uniform_(-0.4, 0.4)
                crf.end_scores.uniform_(-0.4, 0.4)
                crf.transitions.uniform_(-0.3, 0.5)
            for seq_len in (1, 5, 40, 200):
                emit = torch.from_numpy(rng.normal(0.0, 0.8, size=(1, seq_len, 13)).astype(np.float32))
                lens = torch.tensor([seq_len], dtype=torch.int64)
                _, log_z_all = crf.marginal_posteriors(emit, lens, temperature=1.3)
                cls_lz, cls_valid = crf_class_log_partitions_from_potentials(
                    emit,
                    crf.start_scores,
                    crf.end_scores,
                    crf.transitions,
                    lens,
                    self.grammar,
                    temperature=1.3,
                    min_tm_duration_aa=d_min,
                )
                cls_p = crf.class_posteriors(emit, lens, temperature=1.3)[0].numpy()
                self.assertAlmostEqual(float(cls_p.sum()), 1.0, places=5)
                if d_min > 1 and seq_len < d_min:
                    self.assertFalse(bool(cls_valid[0, int(TopoProteinClass.ALPHA_TM)].item()))
                    self.assertEqual(float(cls_p[int(TopoProteinClass.ALPHA_TM)]), 0.0)
                valid_vals = cls_lz[0][cls_valid[0]].numpy().astype(np.float64)
                m = float(np.max(valid_vals))
                lse_classes = m + math.log(float(np.sum(np.exp(valid_vals - m))))
                self.assertLess(abs(lse_classes - float(log_z_all[0].item())), 1.0e-4)

        # Non-canonical custom grammar (cross-edge AlphaTM -> BetaOMP) MUST fail closed!
        bad_next = list(self.grammar.next_state_masks)
        bad_next[int(CrfState.ALPHA_TM_IN_TO_OUT)] |= 1 << int(CrfState.BETA_OMP_IN_TO_OUT)
        bad_grammar = CrfGrammar(
            num_states=13,
            state_names=self.grammar.state_names,
            legal_start_mask=self.grammar.legal_start_mask,
            legal_end_mask=self.grammar.legal_end_mask,
            next_state_masks=tuple(bad_next),
        )
        self.assertFalse(bad_grammar.is_canonical_subgraph())
        with self.assertRaises(ValueError):
            crf_class_posteriors_from_potentials(
                torch.zeros((1, 10, 13)),
                torch.zeros((13,)),
                torch.zeros((13,)),
                torch.zeros((13, 13)),
                torch.tensor([10]),
                bad_grammar,
            )


    def test_native_c_crf_exact_parity_with_torchscript_reference(self) -> None:
        """Verifies C99+OpenMP sparse CRF matches @torch.jit.script reference (<1e-4) on 23-state D_min=10."""
        from topo_train.crf import (
            _crf_backward_dp_script,
            _crf_forward_dp_script,
            _crf_marginals_dp_script,
            _viterbi_dp_script,
            build_expanded_crf_spec,
        )
        from topo_train.crf_native import (
            crf_backward_dp_native,
            crf_forward_dp_native,
            crf_marginals_dp_native,
            crf_viterbi_dp_native,
            is_native_crf_available,
        )

        if not is_native_crf_available():
            self.skipTest("gcc native CRF unavailable in this environment")

        torch.manual_seed(123)
        grammar = CrfGrammar.latent23()
        e2b, s_al, e_al, t_al = build_expanded_crf_spec(grammar, min_tm_duration_aa=10)
        e_states = int(e2b.shape[0])
        t_max, batch_size = 64, 5
        lengths = torch.tensor([64, 48, 35, 22, 60], dtype=torch.int64)
        emit_t = torch.randn((t_max, batch_size, e_states), dtype=torch.float32) * 0.5
        start_s = torch.randn((e_states,), dtype=torch.float32) * 0.3
        end_s = torch.randn((e_states,), dtype=torch.float32) * 0.3
        trans_s = torch.randn((e_states, e_states), dtype=torch.float32) * 0.3
        allowed_t = torch.ones((t_max, batch_size, e_states), dtype=torch.bool)
        # Restrict one sequence to Globular-only states to exercise partial-mask gating.
        allowed_t[:, 1, 2:] = False

        lz_ref, ea_ref, a_ref, av_ref = _crf_forward_dp_script(
            emit_t, start_s, end_s, trans_s, lengths, allowed_t, s_al, e_al, t_al
        )
        nat_fwd = crf_forward_dp_native(
            emit_t, start_s, end_s, trans_s, lengths, allowed_t, s_al, e_al, t_al
        )
        self.assertIsNotNone(nat_fwd)
        assert nat_fwd is not None
        lz_nat, ea_nat, a_nat, av_nat = nat_fwd
        self.assertTrue(bool(torch.equal(ea_ref, ea_nat)))
        self.assertLess(float((lz_ref - lz_nat).abs().max().item()), 1.0e-4)

        grad_lz = torch.randn((batch_size,), dtype=torch.float32)
        ge_ref, gs_ref, gend_ref, gt_ref = _crf_backward_dp_script(
            grad_lz, emit_t, end_s, trans_s, lengths, allowed_t, e_al, t_al, lz_ref, a_ref, av_ref
        )
        nat_bwd = crf_backward_dp_native(
            grad_lz, emit_t, end_s, trans_s, lengths, allowed_t, e_al, t_al, lz_nat, a_nat, av_nat
        )
        self.assertIsNotNone(nat_bwd)
        assert nat_bwd is not None
        ge_nat, gs_nat, gend_nat, gt_nat = nat_bwd
        self.assertLess(float((ge_ref - ge_nat).abs().max().item()), 1.0e-4)
        self.assertLess(float((gs_ref - gs_nat).abs().max().item()), 1.0e-4)
        self.assertLess(float((gend_ref - gend_nat).abs().max().item()), 1.0e-4)
        self.assertLess(float((gt_ref - gt_nat).abs().max().item()), 1.0e-4)

        bl_ref, ve_ref, bp_ref = _viterbi_dp_script(
            emit_t, start_s, end_s, trans_s, lengths, s_al, e_al, t_al
        )
        nat_vit = crf_viterbi_dp_native(
            emit_t, start_s, end_s, trans_s, lengths, s_al, e_al, t_al
        )
        self.assertIsNotNone(nat_vit)
        assert nat_vit is not None
        bl_nat, ve_nat, bp_nat = nat_vit
        self.assertTrue(bool(torch.equal(ve_ref, ve_nat)))
        self.assertTrue(bool(torch.equal(bl_ref, bl_nat)))
        for b_idx, seq_len in enumerate(lengths.tolist()):
            cur_r, cur_n = int(bl_ref[b_idx].item()), int(bl_nat[b_idx].item())
            for t in range(seq_len - 1, 0, -1):
                cur_r = int(bp_ref[t, b_idx, cur_r].item())
                cur_n = int(bp_nat[t, b_idx, cur_n].item())
                self.assertEqual(cur_r, cur_n)

        p_ref, mlz_ref, mea_ref = _crf_marginals_dp_script(
            emit_t, start_s, end_s, trans_s, lengths, s_al, e_al, t_al
        )
        nat_marg = crf_marginals_dp_native(
            emit_t, start_s, end_s, trans_s, lengths, s_al, e_al, t_al
        )
        self.assertIsNotNone(nat_marg)
        assert nat_marg is not None
        p_nat, mlz_nat, mea_nat = nat_marg
        self.assertTrue(bool(torch.equal(mea_ref, mea_nat)))
        self.assertLess(float((mlz_ref - mlz_nat).abs().max().item()), 1.0e-4)
        self.assertLess(float((p_ref - p_nat).abs().max().item()), 1.0e-4)


if __name__ == "__main__":
    unittest.main()
