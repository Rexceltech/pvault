# SPDX-License-Identifier: AGPL-3.0-or-later
"""Architecture budgets, padding invariance, length generalization, int8 preview, and metric tests."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from topo_train.constants import (
    ALPHA_LOOP_MASK,
    ALPHA_TM_MASK,
    FEATURE_DIM,
    ArchKind,
    CrfState,
    LabelSourceTier,
    PresenceFlags,
    TopoProteinClass,
)
from topo_train.crf import CrfGrammar
from topo_train.dataset import ProteinIndexRef
from topo_train.metrics import (
    EvaluatedSample,
    compute_binary_mcc,
    evaluate_stratified,
    match_spans_greedy,
    predict_primary_class,
)
from topo_train.models import build_model, count_parameters
from topo_train.quantize import (
    clone_with_int8_weight_preview,
    estimate_weight_footprint,
    quantize_tensor_per_channel_sym_int8,
)


class TestModelsQuantizeAndMetrics(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.grammar = CrfGrammar.canonical()

    def test_all_four_architectures_budgets_shapes_and_bf16_grads(self) -> None:
        budgets = {
            ArchKind.A1: (400_000, 500_000),
            ArchKind.A2: (400_000, 500_000),
            ArchKind.B: (400_000, 500_000),
            ArchKind.A2_LARGE: (1_050_000, 1_350_000),
        }
        x = torch.randn(2, 48, FEATURE_DIM)
        lengths = torch.tensor([32, 48], dtype=torch.int64)
        masks = torch.full((2, 48), 1 << int(CrfState.INSIDE), dtype=torch.int32)
        weights = torch.tensor([1.0, 0.7], dtype=torch.float32)

        for arch, (lo, hi) in budgets.items():
            model = build_model(arch, self.grammar, dropout=0.0)
            n_params = count_parameters(model)
            self.assertGreaterEqual(n_params, lo, f"{arch} params {n_params} < {lo}")
            self.assertLessEqual(n_params, hi, f"{arch} params {n_params} > {hi}")

            fp = estimate_weight_footprint(model)
            self.assertLess(fp.int8_bytes, fp.fp16_bytes)
            self.assertLess(fp.fp16_bytes, fp.fp32_bytes)

            # Verify forward + backward under CPU bfloat16 autocast + fp32 CRF
            model.train()
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
                emissions = model.emit(x, lengths)
            self.assertEqual(tuple(emissions.shape), (2, 48, 13))
            loss = model.crf.weighted_loss(emissions, masks, lengths, weights)
            self.assertTrue(bool(torch.isfinite(loss).item()))
            loss.backward()  # type: ignore[no-untyped-call]
            for name, p in model.named_parameters():
                if p.grad is not None:
                    self.assertTrue(bool(torch.isfinite(p.grad).all().item()), f"{arch}.{name} non-finite grad")

    def test_strict_padding_invariance_all_architectures(self) -> None:
        x_short = torch.randn(1, 35, FEATURE_DIM)
        x_padded = torch.zeros(1, 160, FEATURE_DIM)
        x_padded[:, :35, :] = x_short
        x_padded[:, 35:, :] = 123.45  # adversarial garbage in padding slots

        len_t = torch.tensor([35], dtype=torch.int64)
        for arch in ArchKind:
            model = build_model(arch, self.grammar, dropout=0.0)
            model.eval()
            with torch.no_grad():
                e_short = model.emit(x_short, len_t)
                e_pad = model.emit(x_padded, len_t)[:, :35, :]
                max_diff = float((e_short - e_pad).abs().max().item())
                self.assertLess(max_diff, 1.0e-5, f"{arch} leaked padding into valid residues: {max_diff}")

    def test_length_generalization_32_400_4096_and_int8_preview(self) -> None:
        for arch in ArchKind:
            model = build_model(arch, self.grammar, dropout=0.0)
            model.eval()
            for seq_len in (32, 400, 4096):
                x = torch.randn(1, seq_len, FEATURE_DIM)
                lengths = torch.tensor([seq_len], dtype=torch.int64)
                with torch.no_grad():
                    e = model.emit(x, lengths)
                    self.assertEqual(tuple(e.shape), (1, seq_len, 13))
                    self.assertTrue(bool(torch.isfinite(e).all().item()))
                    if seq_len <= 400:
                        paths = model.crf.viterbi_decode(e, lengths)
                        self.assertTrue(self.grammar.is_legal_path(paths[0]))

            q_model = clone_with_int8_weight_preview(model)
            q_model.eval()
            x_q = torch.randn(1, 64, FEATURE_DIM)
            len_q = torch.tensor([64], dtype=torch.int64)
            with torch.no_grad():
                e_fp = model.emit(x_q, len_q)
                e_q = q_model.emit(x_q, len_q)
                self.assertTrue(bool(torch.isfinite(e_q).all().item()))
                self.assertLess(float((e_fp - e_q).abs().mean().item()), 0.1)

        # Zero-range channel must not produce NaN during per-channel symmetric int8 quantization
        w_zero = torch.tensor([[0.0, 0.0, 0.0], [1.0, -2.0, 0.5]], dtype=torch.float32)
        q_zero = quantize_tensor_per_channel_sym_int8(w_zero)
        self.assertTrue(bool(torch.isfinite(q_zero).all().item()))
        self.assertEqual(float(q_zero[0].abs().sum().item()), 0.0)

    def test_metrics_edge_cases_marginalized_wildcards_and_curated_stratification(self) -> None:
        # 1. Zero-denominator MCC returns 0.0 cleanly
        self.assertEqual(compute_binary_mcc(0, 10, 0, 0), 0.0)

        # 2. Span matching rules
        self.assertEqual(match_spans_greedy([(10, 30)], [(12, 32)]), 1)
        self.assertEqual(match_spans_greedy([(10, 70)], [(10, 30)]), 0)  # mega-span rejected (<50% of max, >5 aa)

        # 3. 13->8 precedence: SP + AlphaTM maps to AlphaTM (no spurious Sec/SPI FP)
        sp_tm_path = (
            [int(CrfState.SEC_SPI)] * 10
            + [int(CrfState.OUTSIDE)] * 5
            + [int(CrfState.ALPHA_TM_OUT_TO_IN)] * 15
            + [int(CrfState.INSIDE)] * 10
        )
        cls_pred, anomaly = predict_primary_class(sp_tm_path)
        self.assertEqual(cls_pred, TopoProteinClass.ALPHA_TM)
        self.assertFalse(anomaly)

        # 4. Full stratified evaluation:
        #   - Sample 0: SilverSlab3d AlphaTM with marginalized N-term (allows SecSpi) & unobserved C-term wildcard
        masks_slab = np.full(40, ALPHA_LOOP_MASK, dtype=np.uint16)
        masks_slab[:10] |= 1 << int(CrfState.SEC_SPI)
        masks_slab[15:30] = ALPHA_TM_MASK
        masks_slab[30:40] = ALPHA_LOOP_MASK | ALPHA_TM_MASK  # unobserved wildcard region
        ref_slab = ProteinIndexRef(0, 0, 40, int(TopoProteinClass.ALPHA_TM), int(LabelSourceTier.SILVER_SLAB_3D), 1, 0, int(PresenceFlags.HAS_ALPHA_TM), 0, 1, (1, 1))

        #   - Sample 1: Gold269 Sec/SPI with exact cleavage at 10
        masks_sp = np.array([1 << int(CrfState.SEC_SPI)] * 10 + [1 << int(CrfState.OUTSIDE)] * 20, dtype=np.uint16)
        ref_sp = ProteinIndexRef(0, 1, 30, int(TopoProteinClass.SEC_SPI), int(LabelSourceTier.GOLD_269), 1, 0, int(PresenceFlags.HAS_SEC_SPI | PresenceFlags.HAS_EXACT_CLEAVAGE), 10, 2, (1, 2))
        path_sp = [int(CrfState.SEC_SPI)] * 10 + [int(CrfState.OUTSIDE)] * 20

        #   - Sample 2: Gold269 Globular
        masks_glob = np.full(25, 1 << int(CrfState.INSIDE), dtype=np.uint16)
        ref_glob = ProteinIndexRef(0, 2, 25, int(TopoProteinClass.GLOBULAR), int(LabelSourceTier.GOLD_269), 1, 0, 0, 0, 3, (1, 3))
        path_glob = [int(CrfState.INSIDE)] * 25

        samples = [
            EvaluatedSample(ref_slab, masks_slab, sp_tm_path),
            EvaluatedSample(ref_sp, masks_sp, path_sp),
            EvaluatedSample(ref_glob, masks_glob, path_glob),
        ]
        res = evaluate_stratified(samples, self.grammar)
        all_m = res["all"]
        cur_m = res["swissprot_curated"]

        # Marginalized SilverSlab3d SP+TM MUST NOT count as Sec/SPI cleavage FP!
        self.assertEqual(all_m["cleavage"]["Sec/SPI"]["pred_pos"], 1)
        self.assertEqual(all_m["cleavage"]["Sec/SPI"]["exact_f1"], 1.0)
        self.assertEqual(all_m["macro_mcc"], 1.0)
        self.assertEqual(all_m["globular_fpr"], 0.0)
        self.assertEqual(cur_m["n_proteins"], 2)  # excludes SilverSlab3d
        self.assertEqual(all_m["segments"]["AlphaTM"]["f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
